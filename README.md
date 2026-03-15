# Confidence-Gated Hybrid Pipeline for Stress Detection

A two-stage hybrid ML pipeline that detects psychological stress in clinical notes using fine-tuned **ClinicalBERT** (Stage-1) with confidence-based routing to **GPT-4o-mini** (Stage-2) for uncertain cases, plus an **Integrated Gradients** explainability layer.

---

## Results (Current)

| Metric | Stage-1 Only | Hybrid (Stage-1 + GPT-4) | Improvement |
|---|---|---|---|
| Accuracy | 50.0% | **70.0%** | +40% |
| F1 Score | 66.7% | **76.9%** | +15.4% |
| Recall | 100.0% | **100.0%** | — |
| Specificity | 0.0% | **40.0%** | +40pp |
| False Positives | 5 | **3** | −40% |

> Evaluated on 10 samples (5 Stressed, 5 Not-Stressed) from 55 labeled Synthea clinical notes.

---

## Pipeline Architecture

```
CLINICAL NOTE INPUT  (CONDITIONS + REPORTS sections)
           |
           v
  STAGE-1: ClinicalBERT (Fine-tuned, Bio_ClinicalBERT)
  Tokenization → Binary Classification → Temperature Calibration (T=1.192)
  Output: Predicted Label + Confidence Score [0.0 – 1.0]
           |
           v
  CONFIDENCE GATE  (τ_low=0.20 | τ_high=0.80)
  ┌─────────────────────────────────────────────┐
  │ Conf ≤ 0.20   → Accept: Not-Stressed        │
  │ 0.20–0.80     → Route to GPT-4 (uncertain)  │
  │ Conf ≥ 0.80   → Accept: Stressed            │
  └─────────────────────────────────────────────┘
           |
           v
  STAGE-2: GPT-4o-mini Reasoning (uncertain cases only)
  Structured clinical prompt → Chain-of-thought → Decision + Evidence
           |
           v
  EXPLAINABILITY: Integrated Gradients (Captum)
  Top-3 influential phrases + token-level attribution scores
           |
           v
  FINAL OUTPUT: Label | Confidence | Source | Reasoning | Evidence
```

---

## Project Structure

```
├── src/
│   ├── data_prep.py              # Extract Synthea .txt files → DuckDB
│   ├── merge_labels_with_text.py # Merge manual labels with full clinical text
│   ├── prepare_training_data.py  # Prepare train/dev/test splits
│   ├── train_clinicalbert.py     # Fine-tune Bio_ClinicalBERT + temperature calibration
│   ├── confidence_gate.py        # Stage-1 inference + confidence routing logic
│   ├── gpt4_reasoning.py         # Stage-2 GPT-4o-mini reasoning
│   ├── inference.py              # End-to-end pipeline runner
│   ├── explainability.py         # Integrated Gradients via Captum
│   ├── evaluate_pipeline.py      # Full evaluation: Stage-1 vs Hybrid metrics
│   ├── create_dashboard.py       # HTML dashboard for results
│   ├── export_labels.py          # Export labels from DuckDB
│   ├── reset_labels.py           # Reset labels with backup
│   └── generate_word_doc.py      # Generate research paper Word document
├── notebooks/
│   └── labeling_interface.ipynb  # Interactive labeling UI
├── data/
│   ├── clinical_notes.db         # DuckDB database (full clinical text)
│   ├── notes_for_labeling.csv    # Preview CSV for manual labeling
│   ├── labeled_data_complete.csv # Full text + labels (training input)
│   ├── inference_results.json    # Pipeline predictions (JSON)
│   ├── inference_results.csv     # Pipeline predictions (CSV)
│   └── dashboard.html            # Results dashboard
├── models/
│   └── clinicalbert_stress/      # Saved fine-tuned model + temperature.json
├── raw_synthea/output/text/      # 55 Synthea patient .txt files
├── LABELING_GUIDELINES.md        # Full labeling criteria and decision rules
├── RELABELING_GUIDE.md           # Step-by-step relabeling workflow
├── RESEARCH_PAPER_COMPLETE.md    # Full research paper (Markdown)
├── RESEARCH_RESULTS.md           # Paper-ready metrics summary
├── requirements.txt              # Python dependencies
└── pyproject.toml                # Project metadata
```

---

## Setup

### Prerequisites
- Python 3.10+
- `uv` (fast dependency manager) — install via `pip install uv`
- OpenAI API key (for Stage-2 GPT-4 routing)

### Installation

```bash
# 1. Create virtual environment
uv venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# 2. Install dependencies
uv pip install -e .

# 3. Set OpenAI API key
cp .env.example .env
# Edit .env and add: OPENAI_API_KEY=sk-...
```

---

## Usage

### Step 1 — Data Extraction
Extracts CONDITIONS + REPORTS from Synthea `.txt` files → stores in DuckDB:
```bash
python src/data_prep.py
```

### Step 2 — Manual Labeling
Open the interactive labeling notebook:
```bash
jupyter notebook notebooks/labeling_interface.ipynb
```
See `LABELING_GUIDELINES.md` for full criteria (PHQ-9, GAD-7, diagnoses, keywords).

### Step 3 — Merge Labels with Full Text
```bash
python src/merge_labels_with_text.py
```
Creates `data/labeled_data_complete.csv` with full clinical text + labels.

### Step 4 — Train ClinicalBERT
```bash
python src/train_clinicalbert.py
```
Trains on 37 samples, validates on 9, applies temperature calibration. Saves model to `models/clinicalbert_stress/`.

### Step 5 — Run Inference (Full Pipeline)
```bash
python src/inference.py
```
Runs Stage-1 → Confidence Gate → Stage-2 (GPT-4) → Explainability on all labeled notes.

### Step 6 — Evaluate
```bash
python src/evaluate_pipeline.py
```
Generates full comparison: Stage-1 vs Hybrid metrics, confusion matrix, routing stats.

### Step 7 — Dashboard
```bash
python src/create_dashboard.py
```
Opens `data/dashboard.html` with interactive results.

### Generate Word Document (Research Paper)
```bash
python src/generate_word_doc.py
```
Outputs `data/Research_Paper_Stress_Detection.docx`.

---

## Labeling Criteria Summary

| Signal | Stressed | Not-Stressed |
|---|---|---|
| PHQ-9 score | ≥ 10 | < 5 |
| GAD-7 score | ≥ 10 | < 5 |
| Mental health diagnosis | Anxiety, Depression, PTSD, Adjustment disorder | None |
| Stress keywords | overwhelmed, panic, hopeless, suicidal | None |
| Borderline (PHQ/GAD 5–9) | 2+ additional indicators → Stressed | 0–1 indicators → Not-Stressed |
| Physical-only conditions | — | Hypertension, Diabetes, Dental |

See `LABELING_GUIDELINES.md` for the complete decision tree including edge cases (substance abuse, chronic pain, dementia, missing scores).

---

## Dataset

- **Source**: Synthea synthetic patient generator (55 `.txt` files)
- **Input per patient**: Full `CONDITIONS` section + full `REPORTS` section (combined)
- **Labels**: Manually assigned (binary: Stressed / Not-Stressed)
- **Distribution**: 40 Stressed (72.7%) | 15 Not-Stressed (27.3%)
- **Splits**: Train 37 | Dev 9 | Test 9

---

## Key Configuration

| Parameter | Value |
|---|---|
| Base model | `emilyalsentzer/Bio_ClinicalBERT` |
| Max token length | 512 |
| Temperature (T) | 1.1920 |
| τ_low (confidence gate) | 0.20 |
| τ_high (confidence gate) | 0.80 |
| GPT-4 model | `gpt-4o-mini` |
| GPT-4 temperature | 0.3 |

---

## Success Criteria

| Criterion | Target | Achieved |
|---|---|---|
| F1 Score | ≥ 0.80 | 0.769 (close; needs more data) |
| FP/FN reduction | ≥ 30% | ✅ 40% FP reduction |
| Coverage (Stage-1 alone) | ≥ 50% | ⚠️ 0% (needs 75–100 samples) |

---

## License
Research project — see institution guidelines.
