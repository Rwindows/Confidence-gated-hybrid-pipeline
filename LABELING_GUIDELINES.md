# Clinical Notes Labeling Guidelines

## Objective
Label each clinical note as **Stressed** or **Not-Stressed** based on evidence of psychological stress.

## Quick Reference

### Label as STRESSED ✅
- **PHQ-9 ≥ 10** (moderate to severe depression)
- **GAD-7 ≥ 10** (moderate to severe anxiety)
- Mental health diagnoses: anxiety disorders, depression, PTSD, trauma
- Stress keywords: overwhelmed, panic, hopeless, suicidal ideation

### Label as NOT-STRESSED ✅
- **PHQ-9 < 5 AND GAD-7 < 5** (minimal symptoms)
- Only physical conditions (hypertension, diabetes, dental issues)
- No mental health indicators or stress-related symptoms

## Detailed Criteria

### 1. Mental Health Conditions (STRESSED)
Look for diagnoses in the CONDITIONS section:
- Generalized anxiety disorder (GAD)
- Panic disorder
- Social anxiety disorder
- Post-traumatic stress disorder (PTSD)
- Major depressive disorder
- Persistent depressive disorder
- Adjustment disorder
- Acute stress disorder

### 2. Assessment Scores

#### PHQ-9 (Patient Health Questionnaire - Depression)
- **0-4**: Minimal/none → Not-Stressed
- **5-9**: Mild → Review context (borderline)
- **10-14**: Moderate → **Stressed**
- **15-19**: Moderately severe → **Stressed**
- **20-27**: Severe → **Stressed**

#### GAD-7 (Generalized Anxiety Disorder)
- **0-4**: Minimal → Not-Stressed
- **5-9**: Mild → Review context (borderline)
- **10-14**: Moderate → **Stressed**
- **15-21**: Severe → **Stressed**

**Rule**: If **either** PHQ-9 OR GAD-7 is ≥ 10, lean toward **Stressed**

### 3. Stress-Related Keywords

#### Emotional States (STRESSED)
- anxiety, anxious, worried, nervous
- overwhelmed, panic, fear, distress
- agitated, irritable, restless

#### Depression Indicators (STRESSED)
- depressed, hopeless, helpless, worthless
- suicidal ideation, self-harm thoughts
- loss of interest, anhedonia
- persistent sadness

#### Stress Symptoms (STRESSED)
- insomnia, sleep disturbance
- difficulty concentrating
- fatigue (in mental health context)
- social withdrawal

#### Trauma (STRESSED)
- PTSD, traumatic event
- flashbacks, nightmares
- hypervigilance

### 4. Procedures Indicating Assessment
- Depression screening procedures
- Anxiety assessment procedures
- Mental health counseling referrals
- Psychiatric consultations

**Note**: Screening procedures alone don't indicate stress - check the scores!

## What is NOT Stressed

### Physical Conditions Only
- Essential hypertension
- Diabetes (without depression)
- Dental issues (gingivitis, caries)
- Routine medical conditions
- Medication reviews
- Immunizations

### Cognitive Disorders
- Alzheimer's disease (unless co-occurring anxiety/depression)
- Dementia (unless co-occurring mental health issues)

### Low Scores
- PHQ-9 < 5 AND GAD-7 < 5 with no other indicators

## Borderline Cases (5-9 scores)

When PHQ-9 or GAD-7 is between 5-9:
1. Check for mental health diagnoses in CONDITIONS
2. Count stress keywords in the text
3. Look for depression/anxiety screening procedures
4. Consider multiple mild indicators together

**Decision Rule**: 
- 2+ indicators → **Stressed**
- 0-1 indicators → **Not-Stressed**

## Examples from Dataset

### Example 1: NOT-STRESSED
```
Patient: Ernie189_Rippin620
PHQ-9: 1-3 (low)
GAD-7: 3-4 (low)
Conditions: Seizure disorder, dental issues
Procedures: Routine depression screening
→ Label: NOT-STRESSED (scores too low, routine screening)
```

### Example 2: STRESSED
```
Patient: Hypothetical
PHQ-9: 15 (moderately severe)
GAD-7: 12 (moderate)
Conditions: Major depressive disorder, Generalized anxiety disorder
Keywords: hopeless, overwhelmed, panic attacks
→ Label: STRESSED (high scores + diagnoses)
```

### Example 3: NOT-STRESSED
```
Patient: Hayley136_Nicolas769
Conditions: Alzheimer's disease, Essential hypertension
Medications: Donepezil, antihypertensives
PHQ-9/GAD-7: Not assessed
→ Label: NOT-STRESSED (cognitive disorder, no stress indicators)
```

### Example 4: STRESSED (Borderline)
```
Patient: Hypothetical
PHQ-9: 8 (mild)
GAD-7: 9 (mild)
Conditions: Adjustment disorder
Keywords: anxious, worried, sleep disturbance
Procedures: Mental health counseling referral
→ Label: STRESSED (multiple mild indicators + diagnosis)
```

## Edge Cases

### Substance Abuse
- If related to coping with stress/trauma → **Stressed**
- If unrelated to mental health → Review context

### Chronic Pain
- High pain scores alone ≠ psychological stress
- Chronic pain + depression → **Stressed**

### Alzheimer's/Dementia
- Not psychological stress unless co-occurring anxiety/depression
- Check for separate mental health diagnoses

### Missing Scores
- No PHQ-9/GAD-7 scores → Rely on CONDITIONS and keywords
- Look for explicit mental health diagnoses

## Quality Checks

Before finalizing your label, verify:
- [ ] Checked PHQ-9 and GAD-7 scores
- [ ] Reviewed CONDITIONS section for mental health diagnoses
- [ ] Scanned for stress-related keywords
- [ ] Considered context (not just isolated symptoms)
- [ ] Applied borderline rules if scores are 5-9

## Inter-Rater Reliability

For ambiguous cases:
1. Document your reasoning in notes
2. Flag for second review if uncertain
3. When in doubt, lean toward **Not-Stressed** (conservative approach)

## Using the Labeling Interface

1. Open `notebooks/labeling_interface.ipynb`
2. Review patient demographics and scores
3. Read clinical text with highlighted keywords
4. Follow recommendation (but use your judgment)
5. Click **STRESSED** or **NOT-STRESSED**
6. Add notes for borderline cases
7. Save labels periodically

## Summary Statistics Target

Aim for balanced dataset:
- Expected: ~40-60% Stressed, ~40-60% Not-Stressed
- If heavily skewed, review labeling criteria
- Document any systematic patterns observed
