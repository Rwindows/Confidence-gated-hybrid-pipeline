import pandas as pd
import json
from datetime import datetime
from confidence_gate import ConfidenceGate
from gpt4_reasoning import GPT4Reasoner
from explainability import StressExplainer
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class StressDetectionPipeline:
    """End-to-end confidence-gated stress detection pipeline."""
    
    def __init__(self, model_path, use_gpt4=True, use_explainability=True, api_key=None):
        """
        Initialize pipeline.
        
        Args:
            model_path: Path to trained ClinicalBERT model
            use_gpt4: Whether to use GPT-4 for uncertain cases
            use_explainability: Whether to generate explanations
            api_key: OpenAI API key (optional, will use OPENAI_API_KEY from .env)
        """
        self.model_path = model_path
        self.use_gpt4 = use_gpt4
        self.use_explainability = use_explainability
        
        # Initialize Stage-1 (ClinicalBERT with confidence gate)
        print("Initializing Stage-1: ClinicalBERT + Confidence Gate")
        self.stage1 = ConfidenceGate(model_path, tau_low=0.20, tau_high=0.891)
        
        # Initialize Stage-2 (GPT-4 reasoner)
        if use_gpt4:
            print("Initializing Stage-2: GPT-4 Reasoner")
            # Use API key from .env if not provided
            api_key = api_key or os.getenv('OPENAI_API_KEY')
            self.stage2 = GPT4Reasoner(api_key=api_key)
        else:
            self.stage2 = None
            print("Stage-2 disabled (no GPT-4)")
        
        # Initialize Explainability module
        if use_explainability:
            print("Initializing Explainability: Integrated Gradients")
            self.explainer = StressExplainer(model_path)
        else:
            self.explainer = None
            print("Explainability disabled")
        
        self.results = []
    
    def predict(self, clinical_text, note_id=None):
        """
        Make prediction with confidence-gated routing.
        
        Returns:
            dict with prediction details
        """
        # Stage 1: ClinicalBERT prediction
        stage1_result = self.stage1.predict(clinical_text)
        
        result = {
            'note_id': note_id,
            'stage1_label': stage1_result['label'],
            'stage1_confidence': stage1_result['confidence'],
            'route_decision': stage1_result['route_decision'],
            'timestamp': datetime.now().isoformat()
        }
        
        # Check if should route to GPT-4
        if self.stage1.should_route_to_gpt4(stage1_result):
            result['routed_to_gpt4'] = True

            if self.use_gpt4 and self.stage2 and self.stage2.client:
                # Stage 2: GPT-4 reasoning + severity spectrum
                stage2_result = self.stage2.reason(clinical_text, stage1_result)

                result['final_label'] = stage2_result['decision']
                result['final_stage'] = 'GPT-4'
                result['gpt4_reasoning'] = stage2_result.get('reasoning', '')
                result['gpt4_supporting_phrases'] = stage2_result.get('supporting_phrases', [])
                # Stage-4: Severity from GPT-4 output
                result['severity_level'] = stage2_result.get('severity_level', 'Moderate')
                result['severity_score'] = stage2_result.get('severity_score', 5)
                result['severity_score_basis'] = stage2_result.get('score_basis', '')
                result['severity_summary'] = stage2_result.get('summary', '')
            else:
                # No GPT-4 available — fall back to Stage-1 spectrum mapping
                result['final_label'] = stage1_result['label']
                result['final_stage'] = 'ClinicalBERT (fallback)'
                result['gpt4_reasoning'] = 'GPT-4 not available'
                result['gpt4_supporting_phrases'] = []
                spectrum = self.stage1.get_spectrum_level(
                    stage1_result['label'], stage1_result['confidence']
                )
                result['severity_level'] = spectrum['severity_level']
                result['severity_score'] = spectrum['severity_score']
                result['severity_score_basis'] = spectrum['score_basis']
                result['severity_summary'] = (
                    f"Stage-1 assessment: {spectrum['severity_level']} stress level. "
                    "GPT-4 unavailable for detailed reasoning."
                )
        else:
            # High confidence — accept Stage-1 directly, map to spectrum
            result['routed_to_gpt4'] = False
            result['final_label'] = stage1_result['label']
            result['final_stage'] = 'ClinicalBERT'
            result['gpt4_reasoning'] = None
            result['gpt4_supporting_phrases'] = []
            spectrum = self.stage1.get_spectrum_level(
                stage1_result['label'], stage1_result['confidence']
            )
            result['severity_level'] = spectrum['severity_level']
            result['severity_score'] = spectrum['severity_score']
            result['severity_score_basis'] = spectrum['score_basis']
            result['severity_summary'] = (
                f"ClinicalBERT high-confidence assessment: "
                f"{spectrum['severity_level']} stress level "
                f"(confidence {stage1_result['confidence']:.1%})."
            )
        
        # Generate explanation if enabled
        if self.use_explainability and self.explainer:
            pred_class = 1 if result['final_label'] == 'Stressed' else 0
            explanation = self.explainer.explain(clinical_text, pred_class, top_k=3)
            result['explanation'] = {
                'method': explanation['method'],
                'top_phrases': explanation['top_phrases'],
                'convergence_delta': explanation['convergence_delta']
            }
        else:
            result['explanation'] = None
        
        self.results.append(result)
        return result
    
    def predict_batch(self, data):
        """
        Predict on batch of clinical notes.
        
        Args:
            data: DataFrame or list of dicts with 'clinical_text' and optionally 'note_id'
        
        Returns:
            List of prediction results
        """
        if isinstance(data, pd.DataFrame):
            texts = data['clinical_text'].tolist()
            note_ids = data.get('note_id', [None] * len(texts)).tolist()
        else:
            texts = [d['clinical_text'] for d in data]
            note_ids = [d.get('note_id') for d in data]
        
        results = []
        total = len(texts)
        
        print(f"\nProcessing {total} clinical notes...")
        for i, (text, note_id) in enumerate(zip(texts, note_ids), 1):
            print(f"[{i}/{total}] Processing {note_id or f'note_{i}'}...", end=' ')
            
            result = self.predict(text, note_id)
            results.append(result)
            
            if result['routed_to_gpt4']:
                print(f"→ Routed to GPT-4 → {result['final_label']}")
            else:
                print(f"→ {result['final_label']} (confident)")
        
        return results
    
    def get_statistics(self):
        """Get pipeline statistics."""
        if not self.results:
            return {}
        
        total = len(self.results)
        routed = sum(1 for r in self.results if r['routed_to_gpt4'])
        stage1_only = total - routed
        
        stressed_count = sum(1 for r in self.results if r['final_label'] == 'Stressed')

        severity_counts = {'None': 0, 'Mild': 0, 'Moderate': 0, 'Severe': 0}
        for r in self.results:
            level = r.get('severity_level', 'None')
            if level in severity_counts:
                severity_counts[level] += 1

        return {
            'total_predictions': total,
            'stage1_only': stage1_only,
            'routed_to_gpt4': routed,
            'coverage': (stage1_only / total * 100) if total > 0 else 0,
            'stressed_count': stressed_count,
            'not_stressed_count': total - stressed_count,
            'stress_rate': (stressed_count / total * 100) if total > 0 else 0,
            'severity_distribution': severity_counts
        }
    
    def save_results(self, output_path):
        """Save results to JSON file."""
        with open(output_path, 'w') as f:
            json.dump({
                'results': self.results,
                'statistics': self.get_statistics()
            }, f, indent=2)
        print(f"\n✅ Saved results to {output_path}")
    
    def export_to_csv(self, output_path):
        """Export results to CSV."""
        df = pd.DataFrame(self.results)
        df.to_csv(output_path, index=False)
        print(f"✅ Exported to CSV: {output_path}")


def main():
    """Run inference pipeline on test data."""
    model_path = 'models/clinicalbert_stress'
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Please train the model first: python src/train_clinicalbert.py")
        return
    
    # Load test data
    data_path = 'data/labeled_data_complete.csv'
    if not os.path.exists(data_path):
        print(f"❌ Data not found at {data_path}")
        return
    
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} clinical notes")
    
    # Initialize pipeline
    use_gpt4 = os.getenv('OPENAI_API_KEY') is not None
    if not use_gpt4:
        print("\n⚠️  No OpenAI API key found. Running without GPT-4 (Stage-1 only)")
        print("Set OPENAI_API_KEY to enable GPT-4 reasoning for uncertain cases\n")
    
    pipeline = StressDetectionPipeline(model_path, use_gpt4=use_gpt4)
    
    # Run predictions
    print("\n" + "="*70)
    print("RUNNING INFERENCE PIPELINE")
    print("="*70)
    
    # Curated demo set: 4 clear Stressed + 3 clear Not-Stressed + 3 borderline (GPT-4 routed)
    DEMO_NOTE_IDS = [
        # Clear Stressed — Stage-1 confident → 🔴 Severe
        'Bernardo699_Trantow673_a39c5dd5-1337-83f2-fd65-22abeb26363a',   # PHQ=18, GAD=18
        'Carlo647_Moore224_e5c13c18-ab5e-1725-93b7-73ba39e0fced',        # PHQ=19, GAD=19
        "Clarence5_O'Hara248_e9307eeb-0143-9adb-d955-717b4cda079d",      # PHQ=20, GAD=15
        'Mariano761_Puga7_aa14a26a-276f-03ec-7e7b-ccf6c9a3e2d2',         # PHQ=25, GAD=21
        # Clear Not-Stressed — Stage-1 confident → 🟢 None
        'Buffy238_Lekisha909_Rosenbaum794_627cf421-1df4-b019-037b-fe447148f129',  # PHQ=3, GAD=3
        'Charlyn749_Yost751_79ba62f3-206a-ce64-70b8-bfebc179fc0f',       # no scores, physical only
        'Ernie189_Rippin620_dc422bac-4986-fc8a-1f4a-b30344282595',       # PHQ=4, GAD=4
        # Borderline — Stage-1 uncertain → routed to GPT-4 → 🟠 Moderate / 🟡 Mild
        'Elsy53_Kuphal363_ebfa8876-3ac8-fcd7-a949-4d4b5d721333',         # PHQ=5, GAD=4, Stressed
        'Natisha940_Dare640_8f2ed171-2e0d-69a8-585a-1da0d1bf74f7',       # PHQ=8, GAD=8, Stressed
        'Sarai636_Fannie183_Muller251_cfe00efc-89ed-ada3-3763-d710e99fe3c9',  # PHQ=7, GAD=7, Stressed
    ]
    demo_df = df[df['note_id'].isin(DEMO_NOTE_IDS)].copy()
    # Fall back to head(10) if IDs not found (e.g. different labeled CSV)
    if len(demo_df) < 5:
        print("⚠️  Demo note IDs not found in dataset, falling back to first 10")
        demo_df = df.head(10)
    results = pipeline.predict_batch(demo_df)
    
    # Show statistics
    stats = pipeline.get_statistics()
    print("\n" + "="*70)
    print("PIPELINE STATISTICS")
    print("="*70)
    print(f"Total predictions: {stats['total_predictions']}")
    print(f"Stage-1 only (confident): {stats['stage1_only']} ({stats['coverage']:.1f}%)")
    print(f"Routed to GPT-4 (uncertain): {stats['routed_to_gpt4']}")
    print(f"\nFinal predictions (binary):")
    print(f"  Stressed:     {stats['stressed_count']}")
    print(f"  Not-Stressed: {stats['not_stressed_count']}")
    print(f"  Stress rate:  {stats['stress_rate']:.1f}%")
    sev = stats.get('severity_distribution', {})
    print(f"\nSeverity spectrum distribution:")
    print(f"  🟢 None:     {sev.get('None', 0)}")
    print(f"  🟡 Mild:     {sev.get('Mild', 0)}")
    print(f"  🟠 Moderate: {sev.get('Moderate', 0)}")
    print(f"  🔴 Severe:   {sev.get('Severe', 0)}")
    
    # Save results
    pipeline.save_results('data/inference_results.json')
    pipeline.export_to_csv('data/inference_results.csv')
    
    # Show sample results
    print("\n" + "="*70)
    print("SAMPLE RESULTS")
    print("="*70)
    for i, result in enumerate(results[:3], 1):
        print(f"\n--- Result {i} ---")
        print(f"Note ID: {result['note_id']}")
        print(f"Stage-1: {result['stage1_label']} (confidence: {result['stage1_confidence']:.4f})")
        print(f"Routed to GPT-4: {result['routed_to_gpt4']}")
        print(f"Final: {result['final_label']} (from {result['final_stage']})")
        print(f"Severity: {result.get('severity_level')} (score {result.get('severity_score')}/10)")
        print(f"Summary:  {result.get('severity_summary', '')[:100]}")
        if result['gpt4_reasoning']:
            print(f"Reasoning: {result['gpt4_reasoning'][:100]}...")


if __name__ == "__main__":
    main()
