# Clinical Severity Guidelines for Psychological Stress Detection

## Purpose
These guidelines define the four-level severity spectrum used by the pipeline.
They are loaded into the GPT-4o-mini system prompt at runtime.

## Theoretical Basis
- PHQ-ADS composite (Kroenke et al., 2016): combined PHQ-9 + GAD-7 as validated distress proxy
- HiTOP Internalizing framework (Kotov et al., 2017): stress/anxiety/depression on shared dimensional axis
- K6 distress severity bands (Kessler et al., 2002)

## Severity Levels and Score Bands

### NONE (Score: 0–2)
- PHQ-9 < 5 AND GAD-7 < 5
- PHQ-ADS equivalent: 0–9
- K6: 0–4
- Clinical language: No mental health diagnoses; routine physical visit only;
  historical stress entry that is resolved or not active

### MILD (Score: 3–5)
- PHQ-9 5–9 OR GAD-7 5–9
- PHQ-ADS equivalent: 10–19
- K6: 5–7
- Clinical language: Mild worry, some sleep disruption, work-related stress,
  part-time employment stress, limited social contact without isolation diagnosis

### MODERATE (Score: 6–7)
- PHQ-9 10–14 OR GAD-7 10–14
- PHQ-ADS equivalent: 20–29
- K6: 8–12
- Clinical language: Social isolation diagnosis, anxiety disorder diagnosis,
  GAD-7 or PHQ-9 in moderate band, stress (finding) with corroborating indicators

### SEVERE (Score: 8–10)
- PHQ-9 >= 15 OR GAD-7 >= 15
- PHQ-ADS equivalent: >= 30
- K6: >= 13
- Clinical language: Severe anxiety (panic), PTSD, suicidal ideation,
  victim of intimate partner abuse, PHQ-9 >= 15 or GAD-7 >= 15,
  acute psychiatric crisis

## Instructions for GPT-4

1. Search the clinical note for any PHQ-9 or GAD-7 numeric scores.
2. If found, map them directly to the severity bands above.
3. If not found, reason from clinical language (diagnoses, symptom descriptors).
4. Always cite which evidence (score or language) anchors the severity assignment.
5. When scores are absent, note this explicitly in score_basis.
6. None means no current stress — a historical stress finding alone does not
   qualify as current stress if scores are low or normal.
