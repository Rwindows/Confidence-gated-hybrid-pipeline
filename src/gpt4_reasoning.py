import os
from openai import OpenAI
import json
import re
from dotenv import load_dotenv
load_dotenv()


# Severity level to binary label mapping
SEVERITY_TO_LABEL = {
    'None': 'Not-Stressed',
    'Mild': 'Stressed',
    'Moderate': 'Stressed',
    'Severe': 'Stressed',
}


class GPT4Reasoner:
    """GPT-4 reasoning for uncertain stress detection cases with severity spectrum output."""

    def __init__(self, api_key=None, model="gpt-4o-mini"):
        """
        Initialize GPT-4 reasoner.

        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            model: Model to use (gpt-4o-mini, gpt-4, gpt-3.5-turbo)
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            print("⚠️  Warning: No OpenAI API key found. Set OPENAI_API_KEY environment variable.")
            self.client = None
        else:
            self.client = OpenAI(api_key=self.api_key)

        self.model = model

        # Load severity guidelines from file if available
        guidelines_path = os.path.join(
            os.path.dirname(__file__), '..', 'data', 'severity_guidelines.md'
        )
        if os.path.exists(guidelines_path):
            with open(guidelines_path, 'r') as f:
                guidelines_text = f.read()
        else:
            guidelines_text = (
                "PHQ-9/GAD-7 severity bands: "
                "None (scores <5), Mild (5-9), Moderate (10-14), Severe (>=15)."
            )

        self.system_prompt = f"""You are a clinical assistant specialized in mental health assessment.
Your task is to assess the severity of psychological stress in a patient's clinical note.

{guidelines_text}

Respond ONLY with a JSON object in this exact format:
{{
  "severity_level": "None" | "Mild" | "Moderate" | "Severe",
  "severity_score": <integer from 0 to 10 ONLY — NOT the raw PHQ-9/GAD-7 value. Use: None=1, Mild=4, Moderate=6, Severe=9>,
  "score_basis": "Brief statement of which score or language anchors this (e.g. 'GAD-7: 13.0 found in text')",
  "supporting_phrases": ["phrase1", "phrase2", "phrase3"],
  "reasoning": "1-2 sentence clinical explanation",
  "summary": "One plain-language sentence suitable for a clinician summary panel"
}}"""

    def reason(self, clinical_text, stage1_prediction=None):
        """
        Get GPT-4 severity assessment for a clinical note.

        Args:
            clinical_text: Clinical note text
            stage1_prediction: Optional dict with Stage-1 prediction info

        Returns:
            dict with keys: severity_level, severity_score, score_basis,
                            supporting_phrases, reasoning, summary, decision,
                            raw_response
        """
        if not self.client:
            return {
                'severity_level': 'None',
                'severity_score': 0,
                'score_basis': 'API key not configured',
                'supporting_phrases': ['GPT-4 API not available'],
                'reasoning': 'GPT-4 API not available. Please set OPENAI_API_KEY.',
                'summary': 'Unable to assess — API key missing.',
                'decision': 'Not-Stressed',
                'raw_response': None,
                'error': 'No API key'
            }

        user_prompt = f"""Clinical Note:
{clinical_text}

Please assess the severity of psychological stress in this clinical note."""

        if stage1_prediction:
            user_prompt += (
                f"\n\nContext: Stage-1 model predicted '{stage1_prediction.get('label')}' "
                f"with {stage1_prediction.get('confidence', 0):.2%} confidence."
            )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=500
            )

            raw_response = response.choices[0].message.content

            try:
                json_match = re.search(r'```json\s*(.*?)\s*```', raw_response, re.DOTALL)
                json_str = json_match.group(1) if json_match else raw_response
                result = json.loads(json_str)
                result['raw_response'] = raw_response
                # Derive binary label from severity for backward compatibility
                result['decision'] = SEVERITY_TO_LABEL.get(
                    result.get('severity_level', 'None'), 'Not-Stressed'
                )
                return result

            except json.JSONDecodeError:
                # Fallback: infer severity from text
                text_lower = raw_response.lower()
                if 'severe' in text_lower:
                    sev, score = 'Severe', 9
                elif 'moderate' in text_lower:
                    sev, score = 'Moderate', 6
                elif 'mild' in text_lower:
                    sev, score = 'Mild', 4
                else:
                    sev, score = 'None', 1
                return {
                    'severity_level': sev,
                    'severity_score': score,
                    'score_basis': 'Inferred from unstructured response',
                    'supporting_phrases': ['Unable to parse structured response'],
                    'reasoning': raw_response[:200],
                    'summary': raw_response[:100],
                    'decision': SEVERITY_TO_LABEL[sev],
                    'raw_response': raw_response
                }

        except Exception as e:
            return {
                'severity_level': 'None',
                'severity_score': 0,
                'score_basis': str(e),
                'supporting_phrases': [str(e)],
                'reasoning': f'Error calling GPT-4: {str(e)}',
                'summary': f'Error: {str(e)}',
                'decision': 'Not-Stressed',
                'raw_response': None,
                'error': str(e)
            }
    
    def batch_reason(self, clinical_texts):
        """Reason on multiple texts."""
        results = []
        for text in clinical_texts:
            result = self.reason(text)
            results.append(result)
        return results


def main():
    """Test GPT-4 reasoner."""
    reasoner = GPT4Reasoner()
    
    if not reasoner.client:
        print("\n❌ Cannot test without OpenAI API key")
        print("Set OPENAI_API_KEY environment variable to test GPT-4 integration")
        print("\nExample:")
        print("  export OPENAI_API_KEY='sk-...'")
        print("  python src/gpt4_reasoning.py")
        return
    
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
    print("TESTING GPT-4 REASONER")
    print("="*70)
    print(f"\nClinical Text:\n{test_text[:200]}...\n")
    
    print("Calling GPT-4...")
    result = reasoner.reason(test_text)

    print("\n" + "="*70)
    print("GPT-4 RESPONSE")
    print("="*70)
    print(f"Severity Level : {result.get('severity_level')}")
    print(f"Severity Score : {result.get('severity_score')}/10")
    print(f"Score Basis    : {result.get('score_basis')}")
    print(f"Binary Label   : {result.get('decision')}")
    print(f"\nSupporting Phrases:")
    for i, phrase in enumerate(result.get('supporting_phrases', []), 1):
        print(f"  {i}. {phrase}")
    print(f"\nReasoning : {result.get('reasoning')}")
    print(f"Summary   : {result.get('summary')}")

    if 'error' in result:
        print(f"\n⚠️  Error: {result['error']}")


if __name__ == "__main__":
    main()
