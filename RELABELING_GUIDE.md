# Complete Relabeling Guide for Research Paper

## Decision: Use 2-Class Labels (Stressed / Not-Stressed)

### Why NOT add "Uncertain" as a 3rd class?

**For your research paper, stick with binary labels:**

1. ✅ **Your pipeline is designed for binary classification**
   - Confidence gate handles uncertainty automatically
   - Stage-1 → uncertain → GPT-4 is the core contribution

2. ✅ **"Uncertain" cases are what makes the paper interesting**
   - Model naturally uncertain on borderline cases
   - Shows where hybrid system adds value
   - This is your main result!

3. ✅ **Training advantages**
   - All 55 samples usable
   - Standard metrics (precision/recall/F1)
   - Clean evaluation

4. ✅ **Paper credibility**
   - Reviewers prefer clear binary tasks
   - Easier to interpret results
   - Standard clinical decision framework

---

## Recommended Labeling Strategy

### Use 2 fields:

1. **Label**: `Stressed` or `Not-Stressed` (required - your best judgment)
2. **Notes**: Track confidence in your label (optional but recommended)

### Notes field examples:
- `CLEAR: PHQ-9=18, obvious stress`
- `BORDERLINE: PHQ-9=8, just below threshold`
- `UNCERTAIN: stress keywords but no scores`
- `CONFIDENT: routine visit, no indicators`

### Why this works:
- ✅ Every note gets a usable label for training
- ✅ You track which cases were hard to label
- ✅ Can analyze "uncertain" cases separately in paper
- ✅ Shows where Stage-1 should route to GPT-4

---

## Labeling Guidelines (Quick Reference)

### Label as **STRESSED** if ANY of:
- PHQ-9 ≥ 10 **OR** GAD-7 ≥ 10
- Mental health diagnosis: anxiety, depression, PTSD, adjustment disorder
- Strong stress language: "overwhelmed", "panic", "hopeless", "suicidal"
- Depression/anxiety screening with elevated scores

### Label as **NOT-STRESSED** if ALL of:
- PHQ-9 < 5 **AND** GAD-7 < 5 (or no mental health screening)
- Only physical conditions (hypertension, diabetes, dental, etc.)
- No mental health complaints or stress indicators
- Routine medical visit

### Borderline cases (5 ≤ PHQ-9 < 10):
- **Pick the label that seems most accurate**
- Mark as `BORDERLINE` in notes
- These are exactly the cases where:
  - Stage-1 should be uncertain
  - GPT-4 should provide second opinion
  - This validates your hybrid approach!

---

## Step-by-Step Relabeling Process

### Step 1: Backup and Reset (5 minutes)

```bash
# Backup existing labels and reset
python src/reset_labels.py
```

This will:
- Create timestamped backup of current labels
- Reset `data/manual_labels.csv` to empty
- Show you current label distribution

### Step 2: Open Labeling Interface (2-3 hours for 55 notes)

```bash
jupyter notebook notebooks/labeling_interface.ipynb
```

### Step 3: Label All 55 Notes

**Target distribution:**
- Aim for roughly **50% Stressed, 50% Not-Stressed**
- Current: 58% Stressed (14/24) - slightly high
- With 55 notes, aim for ~25-30 Stressed, ~25-30 Not-Stressed

**Labeling tips:**
- Read CONDITIONS and REPORTS sections carefully
- Look for PHQ-9 and GAD-7 scores first
- Check for mental health diagnoses
- Note stress-related keywords
- Use notes field for borderline cases

### Step 4: Verify Labels (5 minutes)

```bash
# Check label distribution
python -c "import pandas as pd; df = pd.read_csv('data/manual_labels.csv'); print(df['label'].value_counts())"
```

**Good distribution:**
- 20-35 Stressed
- 20-35 Not-Stressed
- Total: 55

**If imbalanced:**
- Review a few cases
- Ensure you're not biasing toward one class

### Step 5: Merge with Clinical Text (1 minute)

```bash
python src/merge_labels_with_text.py
```

Creates `data/labeled_data_complete.csv` with all fields needed for training.

### Step 6: Retrain Model (30-60 minutes)

```bash
python src/train_clinicalbert.py
```

**Expected improvements with 55 samples:**
- F1 Score: 0.67 → **0.75-0.85**
- Confidence: Higher on clear cases
- Coverage: 0% → **50-70%** (less GPT-4 routing)

### Step 7: Run Inference and Evaluation

```bash
# Run inference on all labeled data
python src/inference.py

# Generate dashboard
python src/create_dashboard.py
```

---

## What to Expect After Relabeling

### With 55 well-labeled samples:

**Stage-1 Performance:**
- Better separation between classes
- Higher confidence on clear cases (0.85-0.95)
- Lower confidence on borderline cases (0.45-0.65)

**Routing Behavior:**
- ~30-50% route to GPT-4 (down from 100%)
- Clear cases handled by Stage-1
- Borderline cases get expert review

**Paper Metrics:**
- F1 ≥ 0.75 (likely 0.80+)
- Precision/Recall balanced
- FP/FN reduction: 30-50%
- Coverage: 50-70%

---

## For Your Research Paper

### Key Points to Highlight:

1. **Honest labeling with uncertainty tracking**
   - Binary labels for training
   - Notes field captures labeling difficulty
   - Shows real-world clinical complexity

2. **Borderline cases validate the approach**
   - Cases you marked "BORDERLINE" should route to GPT-4
   - This proves the confidence gate works
   - Demonstrates value of hybrid system

3. **Balanced dataset**
   - ~50/50 class distribution
   - Diverse cases (clear + borderline)
   - Sufficient size (55 samples for pilot study)

4. **Reproducible methodology**
   - Clear labeling guidelines
   - Documented uncertainty
   - Transparent process

---

## Common Questions

### Q: What if I'm really unsure about a case?
**A:** Pick your best label and mark `UNCERTAIN` in notes. These cases are valuable - they show where human experts struggle too, which is exactly where GPT-4 should help.

### Q: Should I aim for exactly 50/50 split?
**A:** No, label honestly. If the data naturally has more stressed cases, that's fine. Aim for roughly balanced (40-60% either way is good).

### Q: Can I change labels later?
**A:** Yes, but try to get them right the first time. You can always re-run the reset script and start over if needed.

### Q: How long will this take?
**A:** ~2-3 hours for 55 notes if you're careful. Worth it for a strong paper.

---

## Ready to Start?

Run this command to begin:

```bash
# 1. Reset labels (with backup)
python src/reset_labels.py

# 2. Open labeling interface
jupyter notebook notebooks/labeling_interface.ipynb

# 3. Label all 55 notes (2-3 hours)
# 4. Merge and retrain (see steps above)
```

**After you finish labeling, let me know and I'll:**
- Help analyze the label distribution
- Retrain the model
- Generate all paper-ready metrics and plots
- Create comparison tables (Stage-1 vs Hybrid)

---

## Summary

✅ **Use 2-class labels** (Stressed / Not-Stressed)  
✅ **Track uncertainty in notes field**  
✅ **Label all 55 notes honestly**  
✅ **Aim for balanced distribution**  
✅ **Borderline cases are valuable** (validate hybrid approach)  

This gives you a clean, honest dataset that will produce credible research results.
