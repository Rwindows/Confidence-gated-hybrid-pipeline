import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from captum.attr import LayerIntegratedGradients
import numpy as np
import json
import os


class StressExplainer:
    """Generate explanations for stress predictions using Integrated Gradients."""
    
    def __init__(self, model_path):
        """
        Initialize explainer.
        
        Args:
            model_path: Path to trained ClinicalBERT model
        """
        self.model_path = model_path
        
        # Load model and tokenizer
        print(f"Loading model from {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Initialize Integrated Gradients
        self.lig = LayerIntegratedGradients(
            self.forward_func,
            self.model.bert.embeddings
        )
    
    def forward_func(self, inputs):
        """Forward function for Integrated Gradients."""
        return self.model(inputs).logits
    
    def explain(self, clinical_text, predicted_class=None, top_k=3):
        """
        Generate explanation for a prediction.
        
        Args:
            clinical_text: Clinical note text
            predicted_class: Predicted class (0 or 1). If None, uses model prediction
            top_k: Number of top supporting phrases to return
            
        Returns:
            dict with explanation details
        """
        # Tokenize
        inputs = self.tokenizer(
            clinical_text,
            return_tensors='pt',
            max_length=512,
            truncation=True,
            padding='max_length'
        )
        
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        # Get prediction if not provided
        if predicted_class is None:
            with torch.no_grad():
                outputs = self.model(input_ids, attention_mask=attention_mask)
                predicted_class = torch.argmax(outputs.logits, dim=-1).item()
        
        # Compute attributions using Integrated Gradients
        attributions, delta = self.lig.attribute(
            inputs=input_ids,
            baselines=input_ids * 0,  # Baseline is all zeros (padding token)
            target=predicted_class,
            return_convergence_delta=True,
            n_steps=50
        )
        
        # Sum attributions across embedding dimensions
        attributions = attributions.sum(dim=-1).squeeze(0)
        attributions = attributions / torch.norm(attributions)
        attributions = attributions.cpu().detach().numpy()
        
        # Get tokens
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).cpu().numpy())
        
        # Filter out special tokens and padding
        valid_indices = []
        valid_tokens = []
        valid_attributions = []
        
        for i, (token, attr) in enumerate(zip(tokens, attributions)):
            if token not in ['[PAD]', '[CLS]', '[SEP]'] and attention_mask[0][i].item() == 1:
                valid_indices.append(i)
                valid_tokens.append(token)
                valid_attributions.append(attr)
        
        # Get top-k tokens by absolute attribution
        top_indices = np.argsort(np.abs(valid_attributions))[-top_k*5:][::-1]  # Get more for phrase extraction
        
        # Extract phrases (group consecutive tokens)
        phrases = self._extract_phrases(valid_tokens, valid_attributions, top_indices, top_k)
        
        return {
            'predicted_class': predicted_class,
            'predicted_label': 'Stressed' if predicted_class == 1 else 'Not-Stressed',
            'top_phrases': phrases,
            'convergence_delta': float(delta.item()),
            'method': 'Integrated Gradients'
        }
    
    def _extract_phrases(self, tokens, attributions, top_indices, top_k):
        """Extract meaningful phrases from top attributed tokens."""
        phrases = []
        used_indices = set()
        
        for idx in top_indices:
            if idx in used_indices or len(phrases) >= top_k:
                continue
            
            # Try to build a phrase around this token
            phrase_tokens = []
            phrase_scores = []
            
            # Look backward
            for i in range(max(0, idx-3), idx):
                if i not in used_indices:
                    phrase_tokens.append(tokens[i])
                    phrase_scores.append(attributions[i])
                    used_indices.add(i)
            
            # Add current token
            phrase_tokens.append(tokens[idx])
            phrase_scores.append(attributions[idx])
            used_indices.add(idx)
            
            # Look forward
            for i in range(idx+1, min(len(tokens), idx+4)):
                if i not in used_indices:
                    phrase_tokens.append(tokens[i])
                    phrase_scores.append(attributions[i])
                    used_indices.add(i)
            
            # Clean up phrase (remove ## from wordpiece tokens)
            phrase = ' '.join(phrase_tokens).replace(' ##', '')
            avg_score = float(np.mean(phrase_scores))
            
            if len(phrase.strip()) > 2:  # Only keep meaningful phrases
                phrases.append({
                    'phrase': phrase.strip(),
                    'attribution_score': avg_score
                })
        
        # Sort by absolute attribution score
        phrases.sort(key=lambda x: abs(x['attribution_score']), reverse=True)
        
        return phrases[:top_k]
    
    def explain_batch(self, clinical_texts, predicted_classes=None):
        """Generate explanations for multiple texts."""
        results = []
        for i, text in enumerate(clinical_texts):
            pred_class = predicted_classes[i] if predicted_classes else None
            result = self.explain(text, pred_class)
            results.append(result)
        return results


def main():
    """Test the explainability module."""
    model_path = 'models/clinicalbert_stress'
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Please train the model first: python src/train_clinicalbert.py")
        return
    
    # Initialize explainer
    explainer = StressExplainer(model_path)
    
    # Test case
    test_text = """CONDITIONS:
2025-01-15 - : Generalized anxiety disorder
2025-01-15 - : Major depressive disorder

REPORTS:
2025-01-15 : Patient Health Questionnaire-9: Modified Score
  Total score [Reported PHQ-9 CMS] 16.0 {score}

2025-01-15 : Generalized anxiety disorder 7 item (GAD-7)
  Total score [Reported GAD-7] 14.0 {score}

Patient reports feeling overwhelmed and hopeless. Difficulty sleeping and concentrating."""
    
    print("\n" + "="*70)
    print("TESTING EXPLAINABILITY MODULE")
    print("="*70)
    print(f"\nClinical Text:\n{test_text[:200]}...\n")
    
    print("Generating explanation with Integrated Gradients...")
    explanation = explainer.explain(test_text, top_k=3)
    
    print("\n" + "="*70)
    print("EXPLANATION")
    print("="*70)
    print(f"Prediction: {explanation['predicted_label']}")
    print(f"Method: {explanation['method']}")
    print(f"Convergence Delta: {explanation['convergence_delta']:.6f}")
    
    print(f"\nTop {len(explanation['top_phrases'])} Supporting Phrases:")
    for i, phrase_info in enumerate(explanation['top_phrases'], 1):
        print(f"\n{i}. \"{phrase_info['phrase']}\"")
        print(f"   Attribution Score: {phrase_info['attribution_score']:.4f}")
    
    print("\n" + "="*70)
    print("Explanation shows which parts of the clinical text")
    print("contributed most to the model's prediction.")
    print("="*70)


if __name__ == "__main__":
    main()
