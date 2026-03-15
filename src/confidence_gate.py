import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
import os


class ConfidenceGate:
    """Confidence-based routing for stress detection."""
    
    def __init__(self, model_path, tau_low=0.20, tau_high=0.80):
        """
        Initialize confidence gate.
        
        Args:
            model_path: Path to trained ClinicalBERT model
            tau_low: Lower confidence threshold (below this = route to GPT-4)
            tau_high: Upper confidence threshold (above this = accept prediction)
        """
        self.tau_low = tau_low
        self.tau_high = tau_high
        
        # Load model and tokenizer
        print(f"Loading model from {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()
        
        # Load temperature if available
        temp_path = os.path.join(model_path, 'temperature.json')
        if os.path.exists(temp_path):
            with open(temp_path, 'r') as f:
                self.temperature = json.load(f)['temperature']
            print(f"Loaded temperature: {self.temperature:.4f}")
        else:
            self.temperature = 1.0
            print("No temperature file found, using 1.0")
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
    
    def predict(self, clinical_text):
        """
        Make prediction with confidence score.
        
        Returns:
            dict with keys: label, confidence, route_decision, logits
        """
        # Tokenize
        inputs = self.tokenizer(
            clinical_text,
            return_tensors='pt',
            max_length=512,
            truncation=True,
            padding='max_length'
        ).to(self.device)
        
        # Get prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits / self.temperature
            probs = torch.softmax(logits, dim=-1)
            confidence, pred_class = torch.max(probs, dim=-1)
            
            confidence = confidence.item()
            pred_class = pred_class.item()
        
        # Map to label
        label = 'Stressed' if pred_class == 1 else 'Not-Stressed'
        
        # Routing decision
        if confidence >= self.tau_high:
            route = 'accept_high'  # High confidence, accept
        elif confidence <= self.tau_low:
            route = 'accept_low'   # Very low confidence (high confidence in opposite), accept
        else:
            route = 'uncertain'    # Uncertain, route to GPT-4
        
        return {
            'label': label,
            'confidence': confidence,
            'route_decision': route,
            'logits': logits.cpu().numpy().tolist(),
            'probabilities': probs.cpu().numpy().tolist()
        }
    
    def should_route_to_gpt4(self, prediction):
        """Check if prediction should be routed to GPT-4."""
        return prediction['route_decision'] == 'uncertain'

    @staticmethod
    def get_spectrum_level(label, confidence):
        """
        Map Stage-1 binary label + confidence to a severity spectrum level.

        Used only for cases accepted directly by Stage-1 (not routed to GPT-4).
        Cases routed to GPT-4 receive their severity level from GPT-4 output.

        Mapping (grounded in PHQ-ADS composite thresholds, Kroenke et al. 2016):
            Not-Stressed + conf >= 0.80  -> None     (score 1)
            Not-Stressed + conf 0.20-0.80 -> Mild    (score 4)  [uncertain, lean negative]
            Stressed     + conf 0.20-0.80 -> Moderate (score 6) [uncertain, lean positive]
            Stressed     + conf >= 0.80   -> Severe   (score 9)

        Returns:
            dict with keys: severity_level (str), severity_score (int),
                            score_basis (str)
        """
        if label == 'Not-Stressed' and confidence >= 0.80:
            return {
                'severity_level': 'None',
                'severity_score': 1,
                'score_basis': f'Stage-1 high-confidence Not-Stressed (conf={confidence:.3f})'
            }
        elif label == 'Not-Stressed':
            return {
                'severity_level': 'Mild',
                'severity_score': 4,
                'score_basis': f'Stage-1 uncertain Not-Stressed (conf={confidence:.3f}); review recommended'
            }
        elif label == 'Stressed' and confidence >= 0.80:
            return {
                'severity_level': 'Severe',
                'severity_score': 9,
                'score_basis': f'Stage-1 high-confidence Stressed (conf={confidence:.3f})'
            }
        else:
            return {
                'severity_level': 'Moderate',
                'severity_score': 6,
                'score_basis': f'Stage-1 uncertain Stressed (conf={confidence:.3f}); GPT-4 unavailable'
            }
    
    def batch_predict(self, clinical_texts):
        """Predict on multiple texts."""
        results = []
        for text in clinical_texts:
            result = self.predict(text)
            results.append(result)
        return results


def main():
    """Test the confidence gate."""
    model_path = 'models/clinicalbert_stress'
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Please train the model first: python src/train_clinicalbert.py")
        return
    
    # Initialize gate
    gate = ConfidenceGate(model_path, tau_low=0.20, tau_high=0.80)
    
    # Test examples
    test_cases = [
        {
            'text': 'Patient has severe anxiety and depression. PHQ-9 score of 18. Reports feeling hopeless and overwhelmed.',
            'expected': 'Stressed'
        },
        {
            'text': 'Routine checkup. Patient is healthy. No mental health concerns. PHQ-9 score of 2.',
            'expected': 'Not-Stressed'
        },
        {
            'text': 'Patient reports mild stress at work. PHQ-9 score of 7. Some anxiety symptoms.',
            'expected': 'Uncertain (borderline)'
        }
    ]
    
    print("\n" + "="*70)
    print("TESTING CONFIDENCE GATE")
    print("="*70)
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i} ---")
        print(f"Text: {case['text'][:100]}...")
        print(f"Expected: {case['expected']}")
        
        result = gate.predict(case['text'])
        
        print(f"\nPrediction: {result['label']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Route Decision: {result['route_decision']}")
        
        if gate.should_route_to_gpt4(result):
            print("➡️  ROUTE TO GPT-4 (uncertain)")
        else:
            print("✅ ACCEPT PREDICTION (confident)")
    
    print("\n" + "="*70)
    print("Confidence thresholds:")
    print(f"  τ_low = {gate.tau_low} (below this → uncertain)")
    print(f"  τ_high = {gate.tau_high} (above this → accept)")
    print(f"  {gate.tau_low} < confidence < {gate.tau_high} → Route to GPT-4")
    print("="*70)


if __name__ == "__main__":
    main()
