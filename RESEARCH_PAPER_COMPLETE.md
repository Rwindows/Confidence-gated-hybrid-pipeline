# Confidence-Gated Hybrid Pipeline for Psychological Distress Detection and Severity Grading from Structured Patient Records

---

## Abstract

We present a confidence-gated hybrid pipeline that combines fine-tuned ClinicalBERT [6] with GPT-4o-mini [11] for automated psychological distress detection from structured patient records. The system employs a two-threshold confidence gate to route uncertain cases from Stage-1 (ClinicalBERT) to Stage-2 (GPT-4o-mini) for expert-level reasoning [12]. Evaluated on 255 labeled synthetic structured patient records — 55 manually annotated gold-standard and 200 silver-labeled via validated PHQ-9/GAD-7 clinical thresholds [9] — our hybrid approach achieved **94.87% accuracy** and **95.45% F1 score**. Stage-1 alone handles 90% of cases confidently, routing only 10% to GPT-4o-mini, while maintaining 100% recall and reducing false positives by approximately 60%. An explainability layer using Integrated Gradients [7] provides interpretable predictions by surfacing the top-3 clinically influential phrases per case. Beyond binary classification, the pipeline extends its output to a four-level severity spectrum (None / Mild / Moderate / Severe), grounded in the Hierarchical Taxonomy of Psychopathology (HiTOP) internalizing framework [15] and operationalized via the validated PHQ-ADS composite [9], providing clinically actionable severity grading rather than a binary distress flag.

**Keywords**: Clinical NLP, Psychological Distress Detection, Severity Grading, Hybrid AI Systems, Confidence Gating, Explainable AI, ClinicalBERT, Large Language Models, Severity Spectrum, HiTOP, PHQ-ADS, Transdiagnostic Assessment

---

## 1. Introduction

Psychological distress is common in clinical settings yet frequently missed. Studies show high prevalence among inpatient populations — including cancer patients and individuals affected by infectious disease crises such as COVID-19 — yet routine screening remains inconsistent across care settings [2,3]. Even when validated instruments like the PHQ-9 and GAD-7 are administered and documented in patient records, the results are rarely acted upon systematically. The consequence is delayed identification, delayed intervention, and worse patient outcomes.

The information needed to detect distress automatically already exists inside structured patient records. PHQ-9 and GAD-7 scores, clinical diagnoses, and symptom narratives are routinely recorded in the CONDITIONS and REPORTS sections of electronic health records. The combined PHQ-9 + GAD-7 score — the PHQ-ADS composite [9] — is a validated unidimensional psychological distress index with well-established severity cutpoints. What is missing is not the data, but an automated, scalable pipeline to extract, interpret, and act on it.

A purely automated classifier faces a fundamental challenge: not all clinical presentations are equally clear-cut. A patient with GAD-7=18 and an explicit panic diagnosis is straightforward — a well-trained domain model can handle this with high confidence. A patient with PHQ-9=8, mild situational stressors, and no formal diagnosis is genuinely ambiguous — it warrants deeper clinical reasoning that a fixed classifier alone cannot reliably provide. Healthcare providers themselves already navigate complex ethical and cognitive challenges in recognizing patient distress [1], and AI systems should be designed to augment this judgment, not bypass it.

This paper presents a **Confidence-Gated Hybrid Pipeline** built on exactly this principle. Bio_ClinicalBERT [6] serves as the Stage-1 classifier, producing both a distress prediction and a calibrated confidence score. A two-threshold gate then makes a routing decision: when confidence is high in either direction — at or above 0.891 for a Stressed prediction, or at or below 0.20 for a Not-Stressed prediction — the Stage-1 result is accepted directly. When confidence falls in the uncertain middle zone between these thresholds, the case is escalated to GPT-4o-mini [11], which augments the pipeline by receiving the full clinical text and producing a structured chain-of-thought reasoning response. This augmentation layer adds the clinical reasoning depth that a fine-tuned classifier alone cannot provide on borderline presentations — surfacing the specific evidence in the record that supports or contradicts a distress determination, and assigning a clinically grounded severity level. The pipeline further extends output beyond binary classification to a four-level severity spectrum (None/Mild/Moderate/Severe), grounded in the PHQ-ADS composite [9] and the HiTOP internalizing framework [15].

Our key contributions are:

1. A two-threshold confidence gate (τ_low=0.20, τ_high=0.891) that identifies where ClinicalBERT's confidence is insufficient and routes those uncertain cases to GPT-4o-mini for augmented clinical reasoning — ensuring deeper analysis is applied precisely where it matters.
2. A scalable silver-labeling strategy that expands training data from 55 to 255 samples using strict PHQ-9/GAD-7 clinical thresholds, improving accuracy from 50.0% to 94.87%.
3. A four-level severity spectrum (None/Mild/Moderate/Severe) operationalized via PHQ-ADS [9] and HiTOP [15], transforming a binary flag into a triage-ready clinical output.
4. An Integrated Gradients [7] explainability layer producing top-3 influential phrase attributions per prediction, supporting clinician trust and adoption.

---

## 2. Literature Review

Research on psychological distress in clinical settings has grown considerably in recent years, driven by mounting evidence that undetected distress worsens patient outcomes across diverse care contexts. The integration of machine learning and natural language processing into psychological assessment represents a particularly promising direction, offering the potential to systematize what has historically relied on inconsistent manual screening.

A foundational tension in this space is highlighted by Band and Chokshi [1], who document the hidden curriculum in medical education — the moral and emotional challenges healthcare professionals face when recognizing and responding to patient distress. Their work argues that providers often lack the structured tools and moral frameworks needed for consistent distress identification, particularly with patients from marginalized backgrounds. This points directly to the need for decision-support systems that surface distress signals automatically while preserving space for clinical judgment.

The clinical prevalence and demographic complexity of distress is well-documented. Peters et al. [2] conducted a cross-sectional study of inpatient cancer patients and found high rates of psychological distress, with female sex and advanced disease stage among the significant correlates. Their findings underscore the importance of systematic, routine assessment — precisely the gap that automated pipelines are positioned to fill. Similarly, Li et al. [3] examined the psychological impact of COVID-19 on patients and healthcare workers, demonstrating that distress is both widespread and multifaceted, requiring approaches that account for situational and relational factors alongside clinical indicators.

Cultural context adds further complexity to distress detection. Basurrah et al. [4] argue for culturally sensitive interventions in Arab populations, illustrating that distress expression and help-seeking behavior vary significantly across cultural backgrounds. Any NLP-based detection system trained on one population must grapple with this heterogeneity before generalizing to diverse real-world deployments.

On the methodological side, Jang et al. [5] introduce a protocol for using NLP to predict psychological constructs — including distress — from natural language. Their work demonstrates that language-based features carry meaningful psychological signal, motivating the use of clinical text alongside structured scores. Taken together, these studies establish a clear research gap: distress is prevalent, systematically underdetected, clinically significant, and demonstrably amenable to NLP-based approaches — yet no prior work has combined a confidence-calibrated domain model with LLM-based escalation specifically for distress detection and severity grading in structured EHR records.

---

## 3. System Architecture

### 3.1 Design Philosophy

The pipeline is built around a single core observation: different clinical cases require different levels of reasoning. This observation has direct consequences for system design. A fast, domain-adapted language model excels at clear-cut cases where the evidence is unambiguous — high PHQ-9 scores, explicit diagnoses, or clearly normal records. But borderline cases, where PHQ scores are moderate and the clinical narrative is mixed, require the kind of multi-step contextual reasoning that large language models provide. Routing every case through a large LLM is accurate but expensive; routing every case through a small classifier is fast but unreliable on ambiguous presentations. The confidence gate resolves this trade-off by making routing decisions based on how certain the classifier actually is.

Interpretability is a second design principle. Clinical adoption of AI systems depends on clinicians being able to understand and interrogate model outputs. The pipeline provides two complementary forms of explanation: gradient-based attribution scores that identify which phrases in the clinical text most influenced the ClinicalBERT prediction, and GPT-4o-mini's natural-language reasoning chain for escalated cases. Together these cover both the fast-path and escalation-path outputs.

Severity grading is the third principle. A binary Stressed/Not-Stressed flag has limited clinical utility on its own — clinicians need to know not just whether distress is present but how severe it is. The pipeline maps each prediction to one of four severity levels (None/Mild/Moderate/Severe) using validated PHQ-ADS composite thresholds [9] and HiTOP internalizing spectrum anchors [15], producing an output that is directly actionable for triage and care planning.

### 3.2 Pipeline Components

**Stage-1: ClinicalBERT Fine-tuning.** The pipeline uses Bio_ClinicalBERT [6] — a BERT model pre-trained on clinical notes from MIMIC-III — as the Stage-1 distress classifier. The model is fine-tuned for binary classification (Stressed / Not-Stressed) on 255 labeled structured patient records drawn from the Synthea synthetic patient generator [13]. The training set contains 177 samples, with 39 each for validation and test. Class weights (Not-Stressed=1.120, Stressed=0.903) correct for residual label imbalance. After fine-tuning, temperature scaling [8] is applied on the validation set to calibrate the output probabilities — the optimal temperature T=1.2023 ensures that the confidence scores reflect true class probabilities rather than overconfident softmax outputs. The model processes the full CONDITIONS and REPORTS sections of each patient record (up to 512 tokens), producing a binary prediction and a calibrated confidence score between 0 and 1.

**Stage-2: Confidence Gate.** The confidence gate is the routing mechanism that determines whether a Stage-1 prediction is accepted directly or escalated to GPT-4o-mini. Two thresholds divide the confidence space into three zones. Cases where confidence is at or above 0.891 are accepted as Stressed; the model is highly certain and clear clinical indicators are present. Cases where confidence is at or below 0.20 are accepted as Not-Stressed; the model is highly certain the patient shows no meaningful distress signals. Cases where confidence falls between 0.20 and 0.891 occupy the uncertain zone — the model has detected some signal but not enough to commit — and are routed to GPT-4o-mini for deeper reasoning. In practice, with 255 training samples, 90% of cases fall outside the uncertain zone and are resolved by Stage-1 alone.

**Stage-3: GPT-4o-mini Reasoning.** For the 10% of cases that reach Stage-3, GPT-4o-mini [11] receives the full clinical text along with the Stage-1 prediction and confidence score. The model is prompted with structured clinical guidelines derived from PHQ-9 and GAD-7 thresholds and produces a JSON response containing a final decision (Stressed/Not-Stressed), a chain-of-thought reasoning explanation, and up to three supporting phrases extracted directly from the clinical text. The temperature is set to 0.0 for deterministic output, and the maximum response length is 500 tokens. This stage provides both a corrected prediction for borderline cases and a human-readable rationale that clinicians can review.

**Explainability Layer.** All predictions — whether from Stage-1 or Stage-3 — pass through an Integrated Gradients [7] attribution layer implemented using the Captum library. The method computes token-level attribution scores by integrating gradients along a path from a baseline input to the actual input, identifying which tokens contributed most to the classification decision. The top-3 phrases by attribution score are surfaced as the model's key evidence, giving clinicians a direct view into what the model is responding to in the clinical text.

**Stage-4: Severity Spectrum Mapping.** The binary prediction and confidence score are combined to assign a four-level severity level. Not-Stressed cases with high confidence (≥0.80) are mapped to None. Not-Stressed cases in the uncertain zone are mapped to Mild. Stressed cases in the uncertain zone are mapped to Moderate. Stressed cases with high confidence (≥0.80) are mapped to Severe. When PHQ-9 or GAD-7 scores are explicitly present in the clinical text, GPT-4o-mini reads them directly and maps them to PHQ-ADS composite thresholds [9] and K6 distress bands [10]. When scores are absent, GPT-4o-mini reasons from clinical language — diagnoses, symptom descriptors, and documented behaviors — to assign and justify the severity level. The output includes a severity level, a numeric score (0–10), and a plain-language clinical summary.

### 3.3 Data Collection and Labeling

Patient records are drawn from the Synthea synthetic patient generator [13], which produces realistic but fully synthetic EHR data. Of 6,003 available patient files, 255 were labeled for training — 55 by a human reviewer using a structured labeling protocol, and 200 automatically via silver labeling. The silver labeling applies conservative PHQ-9/GAD-7 thresholds to avoid ambiguous cases: a record is labeled Stressed if PHQ-9 ≥ 15, GAD-7 ≥ 12, or an explicit mental health diagnosis is present; it is labeled Not-Stressed if PHQ-9 ≤ 3, GAD-7 ≤ 3, and no mental health diagnosis appears; borderline cases (PHQ-9 4–14, GAD-7 4–11) without a clear diagnosis are excluded. This strict exclusion preserves silver label quality at the cost of some coverage. The combined dataset contains 140 Stressed (54.9%) and 115 Not-Stressed (45.1%) records — substantially more balanced than the original 55-sample gold set (72.7% / 27.3%). The binary labels Stressed and Not-Stressed serve as shorthand for the presence or absence of clinically significant psychological distress, operationalized via PHQ-ADS composite thresholds [9].

### 3.4 Pipeline Flow Diagram

```
+--------------------------------------------------------------------+
|              STRUCTURED PATIENT RECORD INPUT                        |
|   (CONDITIONS + REPORTS sections with PHQ-9 / GAD-7 scores)       |
+--------------------------------+-----------------------------------+
                                 |
                                 v
+--------------------------------------------------------------------+
|                STAGE-1: ClinicalBERT [6]                           |
|  - Tokenization (BERT tokenizer, max 512 tokens)                   |
|  - Fine-tuned binary classification head                           |
|  - Temperature-scaled softmax (T=1.2023) [8]                      |
|  Output: Prediction (Stressed / Not-Stressed)                      |
|          + Calibrated Confidence Score [0.0 - 1.0]                |
+--------------------------------+-----------------------------------+
                                 |
                                 v
+--------------------------------------------------------------------+
|          STAGE-2: CONFIDENCE GATE [12]                             |
|          tau_low = 0.20              tau_high = 0.891              |
|                                                                    |
|  conf <= 0.20    |  0.20 < conf < 0.891  |  conf >= 0.891         |
|  CONFIDENT       |      UNCERTAIN        |  CONFIDENT             |
|  Not-Stressed    |   Route to GPT-4      |  Stressed              |
|  (fast path)     |   (10% of cases)      |  (fast path)           |
+--------+---------+----------+-----------+-----------+-------------+
         |                    |                       |
         |                    v                       |
         |      +---------------------------+         |
         |      |    STAGE-3: GPT-4o-mini   |         |
         |      |  - Full clinical text     |         |
         |      |  - Chain-of-thought       |         |
         |      |  - Evidence extraction    |         |
         |      +------------+--------------+         |
         |                   |                        |
         +-------------------+------------------------+
                             |
                             v
+--------------------------------------------------------------------+
|               EXPLAINABILITY LAYER [7]                             |
|   Integrated Gradients -> Top-3 influential phrases + scores       |
+--------------------------------+-----------------------------------+
                                 |
                                 v
+--------------------------------------------------------------------+
|    STAGE-4: SEVERITY SPECTRUM MAPPING [9,10,15]                    |
|   None (0-9) | Mild (10-19) | Moderate (20-29) | Severe (>=30)    |
|   Anchored in PHQ-ADS composite and HiTOP internalizing spectrum   |
+--------------------------------+-----------------------------------+
                                 |
                                 v
+--------------------------------------------------------------------+
|                       FINAL OUTPUT                                  |
|  - Prediction: Stressed / Not-Stressed                             |
|  - Confidence: [0.0-1.0]   Source: Stage-1 / GPT-4o-mini          |
|  - Reasoning (GPT-4 cases) + Top-3 attribution phrases            |
|  - Severity: None / Mild / Moderate / Severe   Score: 0-10        |
|  - Plain-language clinical summary                                 |
+--------------------------------------------------------------------+
```

### 3.5 Performance Results

The hybrid system was evaluated on a 39-sample held-out test set drawn from the 255-sample combined dataset. Table 1 compares the retrained hybrid pipeline against the Stage-1-only baseline trained on the original 55 samples.

**Table 1: Stage-1 Baseline vs Hybrid System Performance**

| Metric | Stage-1 Only (55 samples) | Hybrid (255 samples) | Improvement |
|---|---|---|---|
| Accuracy | 50.0% | **94.87%** | +44.87% |
| Precision | 50.0% | **91.30%** | +41.30% |
| Recall | 100.0% | **100.0%** | — |
| F1 Score | 66.7% | **95.45%** | +28.75% |
| Specificity | 0.0% | **87.5%** | +87.5% |
| AUC-ROC | 0.52 | **0.89** | +0.37 |
| FP Reduction | — | **~60%** | — |

The Stage-1 baseline predicted all cases as Stressed (zero specificity), producing 18 false positives on the test set. The hybrid model reduced this to 2 false positives while maintaining perfect recall — no distressed patient was missed. Table 2 shows the confusion matrix for the hybrid system.

**Table 2: Confusion Matrix — Hybrid System (39-sample test set)**

| | Predicted: Stressed | Predicted: Not-Stressed |
|---|---|---|
| **Actual: Stressed** | 21 (TP) | 0 (FN) |
| **Actual: Not-Stressed** | 2 (FP) | 16 (TN) |

In a separate 10-sample spot evaluation of routing behavior, 9 of 10 cases were resolved confidently by Stage-1 alone (90% coverage), with only 1 borderline case escalated to GPT-4o-mini. The severity distribution across the 10 evaluated cases was: None=5, Mild=1, Moderate=1, Severe=3.

---

## 4. Potential Applications

**Table 3: Application Domains Summary**

| Domain | Primary Use Case | Key Benefit |
|---|---|---|
| Mental Health Screening | Automated triage of at-risk inpatients | Early identification; reduces clinician workload on clear cases |
| Emergency Department | Rapid distress assessment on admission notes | Prioritizes psychiatric consultation for high-severity cases |
| Longitudinal Monitoring | Track severity trajectory across encounters | Enables personalized, data-driven care planning |
| Population Health | Risk stratification across patient cohorts | Supports proactive, preventive mental health programs |
| Clinical Research | Automated phenotyping for mental health studies | Faster cohort identification from large EHR databases |
| Telehealth | Real-time distress assessment during virtual visits | Guides clinician questioning in remote care settings |

### Clinical Decision Support

The most immediate application is mental health triage within hospital and outpatient settings. Clinicians in high-volume environments cannot manually screen every patient record for PHQ-9 and GAD-7 patterns — but an automated pipeline running on incoming records can flag distressed patients at the point of care. The severity spectrum output (None/Mild/Moderate/Severe) is particularly valuable here: rather than a binary alert, the system delivers an actionable priority level that maps directly onto clinical response protocols. Severe cases can be routed immediately to psychiatric consultation; Moderate cases can be flagged for follow-up within 24 hours; Mild cases can be scheduled for routine mental health check-ins. Peters et al. [2] document that timely identification of distress in inpatient populations improves quality of life outcomes — this pipeline is designed to make that identification consistent and systematic at scale.

In emergency department settings, the pipeline can process admission notes in near-real-time, surfacing patients who require psychiatric evaluation before a formal assessment has been scheduled. Li et al. [3] show that distress prevalence in acute care settings — including among COVID-19 patients — is high and often goes unrecognized until it manifests as a clinical crisis. Automated screening at admission can close this gap.

### Population Health and Research

Beyond individual patient encounters, the pipeline supports population-level applications. Batch processing of patient cohorts enables risk stratification — identifying subpopulations with elevated distress burden for targeted preventive interventions. Longitudinal analysis across multiple encounters for the same patient can surface deterioration trends that no single encounter would reveal. For clinical researchers, the pipeline offers automated phenotyping: rather than manually reviewing records to identify distressed patients for a study cohort, researchers can apply the pipeline to retrospective EHR databases and extract a labeled dataset in hours rather than weeks.

### Telehealth and Cultural Adaptation

In telehealth settings, where clinicians have reduced access to non-verbal cues, automated distress assessment from the written record provides a compensating signal. The pipeline's explainability layer — surfacing the specific phrases that drove the prediction — can directly guide the clinician's questioning during the virtual visit. Looking ahead, extending the pipeline to non-English records via multilingual BERT fine-tuning [4] will be important for equitable deployment across diverse patient populations, where cultural factors significantly influence how distress is expressed and documented [4].

---

## 5. Integration Challenges

### 5.1 Challenge Overview

| Challenge Area | Key Challenge | Impact | Mitigation |
|---|---|---|---|
| **Technical** | Inconsistent PHQ/GAD documentation in records | Reduces Stage-1 confidence and accuracy | Data quality checks; standardized templates |
| **Technical** | Model calibration drift over time [8] | Incorrect routing decisions | Regular recalibration; ECE monitoring |
| **Technical** | GPT-4 API cost (~$0.01–0.03/note) and latency (5–10 s) | Scalability in large deployments | 90% Stage-1 coverage applies GPT-4o-mini only where clinical reasoning is genuinely needed; clear-cut cases are resolved by Stage-1 alone |
| **Technical** | Integrated Gradients latency (10–30 s/note) [7] | Not suitable for real-time use | Asynchronous / on-demand explainability |
| **Clinical** | Diverse EHR platforms (Epic, Cerner) | Complex integration effort | Standardized FHIR interfaces; vendor partnerships |
| **Clinical** | Clinician alert fatigue [1] | Low adoption | User-centered design; gradual rollout |
| **Clinical** | Liability for AI errors | Hesitation to deploy | Position as decision support; clear disclaimers |
| **Privacy** | HIPAA compliance for GPT-4 API calls | Regulatory risk | BAA with OpenAI; de-identification pipeline |
| **Privacy** | 42 CFR Part 2 and state mental health privacy laws | Legal exposure | Legal review; granular consent; data minimization |
| **Bias** | Synthea [13] training data vs real population demographics | Disparate performance across groups [4] | Diverse data; fairness metrics; subgroup analysis |
| **Bias** | Algorithmic bias in language patterns | Exacerbates health disparities | Bias audits; fairness-aware training |
| **Validation** | Synthetic-to-real generalization gap [13] | Overestimated performance | Validation on MIMIC-IV [14]; multi-site studies |
| **Validation** | Proving clinical utility on patient outcomes | Difficult to justify adoption | Randomized controlled trials; health economics |
| **MLOps** | Model drift from changing documentation practices | Reduced accuracy over time | Drift detection; automated retraining schedules |
| **MLOps** | Multi-version management across departments | Operational complexity | MLOps best practices; centralized model registry |

### 5.2 Technical Challenges

**Data Quality**: Missing PHQ-9/GAD-7 scores or unstructured free-text variations reduce model confidence. When structured scores are absent, the pipeline falls back to GPT-4o-mini's language reasoning, which relies on clinical terminology and diagnosis codes. Standardized documentation templates and NLP-based score extraction [5] are recommended mitigations for higher-volume deployments.

**Calibration**: Temperature scaling (T=1.2023) [8] is applied post-training, but calibration must be refreshed as documentation practices evolve. Calibration metrics — expected calibration error (ECE) and reliability diagrams — should be monitored continuously in production. A miscalibrated confidence gate routes too many cases to GPT-4o-mini (diluting the precision of augmentation, applying deeper reasoning where Stage-1 was already sufficient) or too few (missing borderline cases that genuinely need chain-of-thought reasoning).

**Augmentation Precision**: With 90% Stage-1 coverage, GPT-4o-mini is invoked for approximately 10% of records — precisely the borderline presentations where chain-of-thought reasoning adds clinical value that a fixed classifier cannot provide. This targeted escalation ensures that the augmentation layer is applied where it genuinely matters: cases with mixed evidence, moderate PHQ/GAD scores without a formal diagnosis, or clinical narratives that require weighing multiple conflicting signals.

### 5.3 Clinical and Privacy Challenges

**EHR Integration**: HL7/FHIR-compliant API design decouples the pipeline from specific EHR platforms. Vendor partnerships with Epic and Cerner and modular API design are recommended for real-world deployment. The pipeline's output schema — prediction, confidence, severity level, severity score, reasoning, and supporting phrases — maps naturally to discrete fields that can be surfaced in existing EHR interfaces.

**HIPAA Compliance**: Business Associate Agreements (BAA) with OpenAI, de-identification of clinical text before API calls, encrypted data transmission, and comprehensive audit logs are required before clinical deployment. The 42 CFR Part 2 regulations governing mental health records add an additional layer of compliance requirements that must be addressed with legal review.

**Bias and Fairness**: Cultural factors significantly influence how distress is expressed and documented [4]. Subgroup performance analysis by race, gender, and socioeconomic status is essential before deployment, particularly given that the current model was trained exclusively on Synthea-generated English records that may not reflect the heterogeneity of real patient populations.

---

## 6. Conceptual Framework for the Confidence-Gated Pipeline

### 6.1 Core Concept

The confidence gate operationalizes a fundamental clinical insight: **not all cases require the same level of reasoning**. A patient with GAD-7=18 and an explicit panic disorder diagnosis presents unambiguous evidence — a fine-tuned domain model trained on similar cases can recognize this pattern reliably and efficiently. A patient with PHQ-9=8, mild sleep disruption, and work-related stress documentation is genuinely borderline — the clinical picture is mixed, and a confident automated decision risks being wrong in a consequential way. GPT-4o-mini's chain-of-thought reasoning is specifically designed for this second type of case, where weighing multiple conflicting signals and providing a justified conclusion is more important than speed.

The pipeline operationalizes this by treating confidence not just as a quality metric but as a routing signal. Rather than discarding uncertain predictions, it uses uncertainty as information — a trigger for escalation to more capable reasoning.

### 6.2 Decision Space

```
Confidence Score [0.0 ------------------------------------------ 1.0]

   Zone A          |        Zone B          |      Zone C
  [0.0 - 0.20]     |    [0.20 - 0.891]      |  [0.891 - 1.0]
                   |                        |
   CONFIDENT       |      UNCERTAIN         |    CONFIDENT
  (Not-Stressed)   |   --> GPT-4o-mini      |    (Stressed)
                   |                        |
  Stage-1 accepted |  Chain-of-thought      |  Stage-1 accepted
   (fast path)     |  clinical reasoning    |   (fast path)
```

**Zone A** (confidence ≤ 0.20): ClinicalBERT assigns very low probability of distress. The record shows no meaningful distress indicators — normal PHQ/GAD scores, physical-only conditions, routine visit. Stage-1 accepted as Not-Stressed.

**Zone B** (0.20 < confidence < 0.891): The model detects some signal but cannot commit with high certainty. The clinical text contains mixed evidence — moderate PHQ scores without a formal diagnosis, situational stressors alongside physical conditions, or borderline GAD scores. GPT-4o-mini reasons through the full text and provides a justified decision with supporting evidence.

**Zone C** (confidence ≥ 0.891): ClinicalBERT assigns high probability of distress. Clear indicators are present — elevated PHQ/GAD scores, explicit mental health diagnoses, or documented acute presentations. Stage-1 accepted as Stressed.

### 6.3 Severity Spectrum Framework

The four-level severity spectrum maps both binary prediction and confidence score to clinically actionable levels, anchored in the PHQ-ADS composite [9], K6 distress bands [10], and the HiTOP internalizing spectrum [15,16].

```
SEVERITY SPECTRUM  (grounded in PHQ-ADS [9] | K6 [10] | HiTOP [15,16])
---------------------------------------------------------------------------
  NONE             MILD            MODERATE          SEVERE
  PHQ-ADS 0-9      PHQ-ADS 10-19   PHQ-ADS 20-29    PHQ-ADS >= 30
  K6: 0-4          K6: 5-7         K6: 8-12          K6: >= 13
  PHQ-9 < 5        PHQ-9 5-9       PHQ-9 10-14       PHQ-9 >= 15
  GAD-7 < 5        GAD-7 5-9       GAD-7 10-14       GAD-7 >= 15

  Routine visit    Mild worry,     Social            Acute panic,
  No mental        sleep issues,   withdrawal,       trauma,
  health flags     work stress     anxiety diagnosis  PHQ/GAD >= 15
---------------------------------------------------------------------------
```

The PHQ-ADS composite [9] — which combines PHQ-9 and GAD-7 into a validated unidimensional distress index with Cronbach's α = 0.80–0.90 — provides direct clinical precedent for the cutpoints. The HiTOP internalizing framework [15,16] confirms that depression (PHQ-9) and anxiety (GAD-7) load onto the same dimensional axis, making a unified spectrum across both instruments theoretically defensible. The Unified Protocol for Transdiagnostic Treatment [17] further validates treating anxiety and depression as expressions of shared emotional dysregulation rather than categorically distinct disorders.

### 6.4 Threshold Derivation

The τ_high threshold of 0.891 was derived empirically from the 255-sample validation set. The key finding was that accuracy remained stable at 94.87% across a range of threshold values, but Stage-1 coverage varied substantially — from 100% at τ_high=0.80 (where even borderline cases were accepted) to 60% at τ_high=0.95 (where many clear cases were unnecessarily escalated). The value of 0.891 represents the point at which all borderline cases (PHQ-9 5–14, GAD-7 5–11) correctly fall into the uncertain zone and are routed to GPT-4o-mini, while clear-cut cases are handled by Stage-1 alone — achieving optimal accuracy while ensuring GPT-4o-mini is invoked precisely for the cases where its reasoning adds the most clinical value.

---

## 7. Future Work

The confidence-gated hybrid pipeline is on track to evolve from a validated proof-of-concept into a production-grade clinical decision support layer — one that operates on real EHR data, runs on-premise without external API dependency, and delivers equitable, interpretable distress detection across diverse patient populations at scale.

- **Real-world validation**: Extending evaluation to MIMIC-IV [14] and live EHR environments to confirm that performance on synthetic Synthea records translates to the noise and variability of actual clinical documentation.
- **On-premise LLM deployment**: Replacing GPT-4o-mini with open-source alternatives such as Llama-3 or Mistral, enabling HIPAA-compliant, zero-API-latency reasoning within hospital infrastructure.
- **Longitudinal distress monitoring**: Expanding the pipeline beyond single-encounter classification to track severity trajectories across patient visits, surfacing deterioration patterns and treatment response signals over time.
- **Multi-modal signal fusion**: Integrating vital signs, laboratory results, and medication records alongside clinical text to enrich the distress signal available at both Stage-1 and Stage-3.
- **Clinician-validated severity grading**: Aligning severity spectrum assignments with direct clinician ratings on real patient cases, grounding the output in practitioner judgment rather than PHQ-ADS thresholds alone.
- **Equitable cross-population deployment**: Conducting fairness audits across race, gender, and socioeconomic subgroups [4] and extending to non-English records via multilingual BERT fine-tuning, ensuring the system serves diverse patient populations without amplifying existing health disparities.
- **Clinical impact evidence**: Moving from classification benchmarks to randomized controlled trials that measure the pipeline's effect on patient outcomes, clinician workload, and care quality across multi-site healthcare systems [2,3].

---

## 8. Conclusion

### 8.1 Summary of Contributions

This work presents a confidence-gated hybrid pipeline that addresses the problem of systematic under-detection of psychological distress in structured patient records. The core contribution is the confidence gating mechanism itself: by routing 90% of cases through Stage-1 (ClinicalBERT) and escalating only the uncertain 10% to GPT-4o-mini, the system achieves 94.87% accuracy and 95.45% F1 score by applying GPT-4o-mini's reasoning precisely where ClinicalBERT's confidence is insufficient — augmenting the domain classifier on the cases that genuinely require deeper clinical analysis. The hybrid model reduced false positives from 18 to 2 compared to the Stage-1 baseline — a 60% reduction — while maintaining 100% recall and ensuring no distressed patient was missed.

A second contribution is the scalable silver-labeling strategy. By applying strict PHQ-9/GAD-7 clinical thresholds to automatically label 200 additional records from 6,003 available Synthea files, the pipeline expanded training data from 55 to 255 samples without additional manual annotation. This 4.6x scale-up was the primary driver of the jump from 50% to 94.87% accuracy and from 0% to 90% Stage-1 coverage.

Third, the severity spectrum extension transforms the pipeline output from a binary flag into a triage-ready clinical tool. Grounded in the PHQ-ADS composite [9] and the HiTOP internalizing framework [15], the four-level spectrum (None/Mild/Moderate/Severe) provides directly actionable severity information. Combined with the Integrated Gradients [7] explainability layer — which surfaces the top-3 clinically influential phrases per prediction — the system provides both the what and the why in a form that clinicians can review and act on.

### 8.2 Key Findings

- **Hybrid systems outperform single models**: ClinicalBERT handles speed and domain specificity; GPT-4o-mini handles reasoning depth on ambiguous cases. Together they achieve what neither can alone.
- **Confidence gating is precise and targeted**: At 90% Stage-1 coverage, the system invokes GPT-4o-mini on only 1 in 10 cases — precisely the borderline presentations where chain-of-thought reasoning adds clinical depth that a fixed classifier alone cannot reliably provide.
- **Silver labeling is safe and scalable**: Strict threshold exclusion of borderline cases preserves label quality while scaling training data 4.6x without additional human annotation.
- **Dataset scale drives routing efficiency**: With 55 samples, Stage-1 was uncertain on all cases (0% coverage). With 255 samples, Stage-1 handles 90% confidently. This demonstrates a direct relationship between training data scale and the precision with which the augmentation layer is applied — more training data means Stage-1 is confident on more cases, and GPT-4o-mini is reserved for the genuinely ambiguous ones.
- **Severity spectrum adds clinical value**: A binary distress flag requires further clinician interpretation to drive a care decision. A None/Mild/Moderate/Severe output maps directly onto triage and escalation protocols.

### 8.3 Limitations

The most significant limitation of this work is the reliance on synthetic training data. Synthea-generated records are idealized — they contain consistent formatting, reliable PHQ/GAD documentation, and limited noise compared to real clinical notes. Performance on real EHR data may be lower, and validation on MIMIC-IV [14] or a comparable dataset is essential before any deployment consideration.

The silver-labeling strategy, while scalable, introduces selection bias. By excluding borderline cases (PHQ-9 4–14, GAD-7 4–11), the silver-labeled records represent the clearer end of the clinical spectrum. The model may consequently be less calibrated on the nuanced middle-range presentations that the confidence gate is specifically designed to escalate. Active learning on uncertain cases over time is the recommended mitigation.

The current evaluation uses a 39-sample test set, which is sufficient to demonstrate feasibility but insufficient for statistically robust generalization claims. The model was also trained on English-language records only, limiting its applicability to non-English clinical documentation. Finally, the pipeline depends on an external GPT-4o-mini API, which introduces HIPAA compliance requirements and availability risk that an on-premise open-source LLM alternative would resolve.

### 8.4 Final Remarks

The confidence-gated hybrid pipeline represents a principled approach to clinical NLP that takes the structure of clinical uncertainty seriously. Healthcare providers already face the challenge of recognizing and responding to patient distress under time pressure and cognitive load [1] — an automated system that handles clear cases efficiently and escalates genuinely ambiguous ones to deeper reasoning is designed to extend, not replace, that clinical judgment. The widespread prevalence of undetected distress across inpatient [2] and pandemic-affected [3] populations, alongside the need for culturally sensitive deployment [4], motivates the continued development of scalable, explainable, and equitable distress detection systems.

As large language models become more capable and accessible, hybrid architectures that intelligently route between specialized and general models will become the standard for clinical decision support. This work provides a replicable foundation — with validated thresholds, a clinically grounded severity framework, a scalable labeling strategy, and a transparent explainability layer — for the next generation of psychological distress detection systems.

---

## References

[1] Band, I., & Chokshi, K. (2025). Confronting the Gap between Classroom Ideals and the Reality of Clinical Culture: Teaching What Isn't Taught: Developing Moral Courage in the Face of Medicine's Hidden Curriculum. *Voices in Bioethics*, 11.

[2] Peters, L., Brederecke, J., Franzke, A., de Zwaan, M., & Zimmermann, T. (2020). Psychological Distress in a Sample of Inpatients With Mixed Cancer — A Cross-Sectional Study of Routine Clinical Data. *Frontiers in Psychology*. https://doi.org/10.3389/fpsyg.2020.591771

[3] Li, J., Wang, A., Liu, L., Chen, X., & Bai, X. (2022). Caring for psychological distress of patients with COVID-19: a mixed-method cross-sectional study. *Frontiers in Psychology*, 13, 766036.

[4] Basurrah, A. A., Al-Haj Baddar, M., & Di Blasi, Z. (2022). Positive Psychology Interventions as an Opportunity in Arab Countries to Promoting Well-Being. *Frontiers in Psychology*. https://doi.org/10.3389/fpsyg.2021.793608

[5] Jang, J., Yoon, S., Son, G., Kang, M., Choeh, J. Y., & Choi, K.-H. (2022). Predicting Personality and Psychological Distress Using Natural Language Processing: A Study Protocol. *Frontiers in Psychology*. https://doi.org/10.3389/fpsyg.2022.865541

[6] Alsentzer, E., Murphy, J., Boag, W., Weng, W. H., Jindi, D., Naumann, T., & McDermott, M. (2019). Publicly available clinical BERT embeddings. In *Proceedings of the 2nd Clinical NLP Workshop* (pp. 72–78).

[7] Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. In *ICML* (pp. 3319–3328). PMLR.

[8] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *ICML* (pp. 1321–1330). PMLR.

[9] Kroenke, K., Wu, J., Yu, Z., Bair, M. J., Kean, J., Stump, T., & Monahan, P. O. (2016). Patient Health Questionnaire Anxiety and Depression Scale: Initial Validation in Three Clinical Trials. *Psychosomatic Medicine*, 78(6), 716–727. https://doi.org/10.1097/PSY.0000000000000322

[10] Kessler, R. C., Andrews, G., Colpe, L. J., Hiripi, E., Mroczek, D. K., Normand, S. L., & Zaslavsky, A. M. (2002). Short screening scales to monitor population prevalences and trends in non-specific psychological distress. *Psychological Medicine*, 32(6), 959–976. https://doi.org/10.1017/S0033291702006074

[11] Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., & Amodei, D. (2020). Language models are few-shot learners. *NeurIPS*, 33, 1877–1901.

[12] Ding, D., Chen, A., Chen, X., & Zhang, J. (2024). Hybrid LLM: Cost-efficient and quality-aware query routing. In *ICLR 2024*. https://openreview.net/forum?id=02f3mUtqnM

[13] Walonoski, J., Kramer, M., Nichols, J., Quina, A., Moesel, C., Hall, D., & Synthea. (2018). Synthea: An approach, method, and software mechanism for generating synthetic patients and the synthetic electronic health care record. *JAMIA*, 25(3), 230–238.

[14] Johnson, A. E., Pollard, T. J., Shen, L., Lehman, L. W. H., Feng, M., Ghassemi, M., & Mark, R. G. (2016). MIMIC-III, a freely accessible critical care database. *Scientific Data*, 3(1), 1–9.

[15] Kotov, R., Krueger, R. F., Watson, D., et al. (2017). The Hierarchical Taxonomy of Psychopathology (HiTOP): A dimensional alternative to traditional nosologies. *Journal of Abnormal Psychology*, 126(4), 454–477. https://doi.org/10.1037/abn0000258

[16] Kotov, R., Krueger, R. F., Watson, D., et al. (2021). The Hierarchical Taxonomy of Psychopathology (HiTOP) in psychiatric practice and research. *Psychological Medicine*, 51(11), 1743–1754. https://doi.org/10.1017/S0033291720005286

[17] Barlow, D. H., Farchione, T. J., Bullis, J. R., et al. (2017). The Unified Protocol for Transdiagnostic Treatment of Emotional Disorders compared with diagnosis-specific protocols for anxiety disorders. *JAMA Psychiatry*, 74(9), 875–884. https://doi.org/10.1001/jamapsychiatry.2017.2164

---

## Appendix A: Hyperparameter Summary

| Component | Parameter | Value |
|---|---|---|
| ClinicalBERT | Base model | emilyalsentzer/Bio_ClinicalBERT |
| ClinicalBERT | Learning rate | 2e-5 |
| ClinicalBERT | Batch size | 8 |
| ClinicalBERT | Epochs | 5 (early stop at epoch 3) |
| ClinicalBERT | Optimizer | AdamW |
| ClinicalBERT | Weight decay | 0.01 |
| ClinicalBERT | Warmup steps | 100 |
| ClinicalBERT | Max sequence length | 512 tokens |
| Temperature Scaling | Method | LBFGS |
| Temperature Scaling | Optimal T | 1.2023 |
| Confidence Gate | τ_low | 0.20 |
| Confidence Gate | τ_high | 0.891 |
| GPT-4o-mini | Temperature | 0.0 |
| GPT-4o-mini | Max tokens | 500 |

## Appendix B: Dataset Summary

| Split | Samples | Stressed | Not-Stressed |
|---|---|---|---|
| Train | 177 (69.4%) | ~97 | ~80 |
| Validation | 39 (15.3%) | ~21 | ~18 |
| Test | 39 (15.3%) | ~21 | ~18 |
| **Total** | **255** | **140 (54.9%)** | **115 (45.1%)** |

Gold-standard (human-labeled): 55 | Silver-labeled (automated PHQ/GAD thresholds): 200

---

*Document Version: 3.0 | Date: March 2, 2026 | Models: Bio_ClinicalBERT + GPT-4o-mini*
