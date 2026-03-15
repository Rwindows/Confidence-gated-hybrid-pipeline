"""
auto_label.py — Silver labeling from raw Synthea .txt files.

Rules (grounded in validated clinical thresholds):
  Stressed     : PHQ-9 >= 15 OR GAD-7 >= 12 OR explicit MH diagnosis
  Not-Stressed : PHQ-9 <= 3 AND GAD-7 <= 3 (if present) AND no MH diagnosis
  Skipped      : Borderline (4-14 PHQ-9 / 4-11 GAD-7) without clear MH diagnosis

Outputs:
  data/auto_labeled.csv        — auto-labeled silver set
  data/combined_training.csv   — merged auto + human gold labels (deduplicated)
"""

import re
import pandas as pd
from pathlib import Path
from datetime import datetime


TEXT_DIR = Path("raw_synthea/output/text")
HUMAN_LABELS_CSV = Path("data/labeled_data_complete.csv")
AUTO_OUTPUT_CSV = Path("data/auto_labeled.csv")
COMBINED_OUTPUT_CSV = Path("data/combined_training.csv")

TARGET_PER_CLASS = 100  # 100 Stressed + 100 Not-Stressed = 200 auto-labeled

MH_DIAGNOSES = [
    'anxiety disorder', 'generalized anxiety', 'panic disorder', 'social anxiety',
    'depressive disorder', 'major depression', 'persistent depressive',
    'post-traumatic stress', 'ptsd', 'acute stress disorder',
    'adjustment disorder', 'bipolar', 'obsessive-compulsive',
    'severe anxiety', 'moderate anxiety',
]

SECTION_PATTERN = re.compile(
    r'(CONDITIONS|REPORTS):\s*\n(.*?)(?=\n-{50,}|\Z)', re.DOTALL
)
PHQ9_PATTERN = re.compile(
    r'Patient Health Questionnaire.9.*?total score.*?(\d+\.?\d*)\s*\{score\}',
    re.IGNORECASE | re.DOTALL
)
GAD7_PATTERN = re.compile(
    r'Generalized anxiety disorder 7.*?total score.*?(\d+\.?\d*)\s*\{score\}',
    re.IGNORECASE | re.DOTALL
)


def extract_sections(content: str):
    conditions, reports = "", ""
    for m in SECTION_PATTERN.finditer(content):
        name, body = m.group(1), m.group(2).strip()
        if name == "CONDITIONS":
            conditions = body
        elif name == "REPORTS":
            reports = body
    return conditions, reports


def max_score(pattern, text):
    matches = pattern.findall(text)
    return max(float(x) for x in matches) if matches else None


def has_mh_diagnosis(conditions: str) -> bool:
    lower = conditions.lower()
    return any(dx in lower for dx in MH_DIAGNOSES)


def auto_label_file(filepath: Path):
    """
    Returns dict with label, max_phq9, max_gad7, clinical_text
    or None if the case is borderline / should be skipped.
    """
    try:
        content = filepath.read_text(encoding='utf-8', errors='ignore')
    except Exception:
        return None

    conditions, reports = extract_sections(content)
    if not conditions and not reports:
        return None

    clinical_text = f"CONDITIONS:\n{conditions}\n\nREPORTS:\n{reports}"
    phq9 = max_score(PHQ9_PATTERN, reports)
    gad7 = max_score(GAD7_PATTERN, reports)
    mh_dx = has_mh_diagnosis(conditions)

    # --- Stressed: clear-cut cases only ---
    if phq9 is not None and phq9 >= 15:
        label = 'Stressed'
    elif gad7 is not None and gad7 >= 12:
        label = 'Stressed'
    elif mh_dx:
        # Only accept as Stressed if score supports it (≥5) or no scores at all
        if phq9 is None and gad7 is None:
            label = 'Stressed'
        elif (phq9 is not None and phq9 >= 5) or (gad7 is not None and gad7 >= 5):
            label = 'Stressed'
        else:
            return None  # MH diagnosis but very low scores — ambiguous, skip

    # --- Not-Stressed: clear-cut cases only ---
    elif (phq9 is not None and phq9 <= 3) and (gad7 is None or gad7 <= 3) and not mh_dx:
        label = 'Not-Stressed'
    elif phq9 is None and gad7 is None and not mh_dx:
        # No scores, no MH dx — likely purely physical patient
        label = 'Not-Stressed'
    else:
        return None  # Borderline — skip

    return {
        'note_id': filepath.stem,
        'label': label,
        'notes': 'auto-labeled (silver)',
        'timestamp': datetime.now().isoformat(),
        'clinical_text': clinical_text,
        'max_phq9': phq9,
        'max_gad7': gad7,
        'label_source': 'auto',
    }


def run_auto_labeling():
    print("=" * 70)
    print("AUTO-LABELING FROM RAW SYNTHEA FILES")
    print("=" * 70)

    if not TEXT_DIR.exists():
        print(f"❌ Text directory not found: {TEXT_DIR}")
        return

    # Load existing human-labeled note IDs to avoid duplicates
    human_ids = set()
    if HUMAN_LABELS_CSV.exists():
        human_df = pd.read_csv(HUMAN_LABELS_CSV)
        human_ids = set(human_df['note_id'].astype(str).tolist())
        print(f"Loaded {len(human_ids)} existing human-labeled notes (will skip these)")

    files = [f for f in TEXT_DIR.glob('*.txt') if f.stem not in human_ids]
    print(f"Scanning {len(files)} new patient files...\n")

    stressed = []
    not_stressed = []

    for filepath in files:
        if len(stressed) >= TARGET_PER_CLASS and len(not_stressed) >= TARGET_PER_CLASS:
            break

        result = auto_label_file(filepath)
        if result is None:
            continue

        if result['label'] == 'Stressed' and len(stressed) < TARGET_PER_CLASS:
            stressed.append(result)
        elif result['label'] == 'Not-Stressed' and len(not_stressed) < TARGET_PER_CLASS:
            not_stressed.append(result)

    print(f"Auto-labeled:")
    print(f"  Stressed:     {len(stressed)}")
    print(f"  Not-Stressed: {len(not_stressed)}")

    if not stressed and not not_stressed:
        print("❌ No auto-labeled records found. Check TEXT_DIR path.")
        return

    auto_df = pd.DataFrame(stressed + not_stressed)
    auto_df.to_csv(AUTO_OUTPUT_CSV, index=False)
    print(f"\n✅ Auto-labeled CSV saved: {AUTO_OUTPUT_CSV}")

    # --- Merge with human labels ---
    if HUMAN_LABELS_CSV.exists():
        human_df = pd.read_csv(HUMAN_LABELS_CSV)
        human_df['label_source'] = 'human'

        # Align columns
        keep_cols = ['note_id', 'label', 'notes', 'timestamp', 'clinical_text', 'label_source']
        for col in keep_cols:
            if col not in human_df.columns:
                human_df[col] = ''
            if col not in auto_df.columns:
                auto_df[col] = ''

        combined = pd.concat(
            [human_df[keep_cols], auto_df[keep_cols]],
            ignore_index=True
        ).drop_duplicates(subset='note_id')

        combined.to_csv(COMBINED_OUTPUT_CSV, index=False)

        print(f"\n✅ Combined training CSV saved: {COMBINED_OUTPUT_CSV}")
        print(f"\nCombined label distribution:")
        print(combined['label'].value_counts().to_string())
        print(f"\nTotal training samples: {len(combined)}")
        print(f"  Human-labeled (gold): {len(human_df)}")
        print(f"  Auto-labeled (silver): {len(auto_df)}")
    else:
        print("⚠️  No human labels CSV found — combined CSV not created")

    print("\n" + "=" * 70)
    print("NEXT STEP: Retrain ClinicalBERT")
    print("=" * 70)
    print("Run: python src/train_clinicalbert.py --csv data/combined_training.csv")


if __name__ == "__main__":
    run_auto_labeling()
