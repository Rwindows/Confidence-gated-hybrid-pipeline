import pandas as pd
import numpy as np
import json
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve
)
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

def load_ground_truth():
    """Load ground truth labels from labeled dataset."""
    df = pd.read_csv('data/labeled_data_complete.csv')
    # Convert labels to binary
    df['label_binary'] = (df['label'] == 'Stressed').astype(int)
    return df[['note_id', 'label', 'label_binary']]

def load_inference_results():
    """Load inference results."""
    with open('data/inference_results.json', 'r') as f:
        data = json.load(f)
    return data

def calculate_metrics(y_true, y_pred, y_prob=None):
    """Calculate comprehensive metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }
    
    # Add AUC if probabilities available
    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            metrics['auc_roc'] = roc_auc_score(y_true, y_prob)
        except:
            metrics['auc_roc'] = None
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['true_positives'] = int(tp)
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return metrics

def evaluate_stage1_vs_hybrid():
    """Compare Stage-1 alone vs Hybrid system."""
    
    print("="*70)
    print("COMPREHENSIVE PIPELINE EVALUATION")
    print("="*70)
    
    # Load data
    ground_truth = load_ground_truth()
    inference_data = load_inference_results()
    results = inference_data['results']
    
    # Create results dataframe
    results_df = pd.DataFrame(results)
    
    # Merge with ground truth
    merged = results_df.merge(ground_truth, on='note_id', how='inner')
    
    print(f"\nEvaluating {len(merged)} samples with ground truth labels\n")
    
    # Convert predictions to binary
    merged['stage1_pred'] = (merged['stage1_label'] == 'Stressed').astype(int)
    merged['final_pred'] = (merged['final_label'] == 'Stressed').astype(int)
    
    # Stage-1 metrics
    print("="*70)
    print("STAGE-1 (ClinicalBERT) PERFORMANCE")
    print("="*70)
    stage1_metrics = calculate_metrics(
        merged['label_binary'],
        merged['stage1_pred'],
        merged['stage1_confidence']
    )
    
    for key, value in stage1_metrics.items():
        if isinstance(value, float):
            print(f"{key.replace('_', ' ').title()}: {value:.4f}")
        else:
            print(f"{key.replace('_', ' ').title()}: {value}")
    
    # Hybrid system metrics
    print("\n" + "="*70)
    print("HYBRID SYSTEM (Stage-1 + GPT-4) PERFORMANCE")
    print("="*70)
    hybrid_metrics = calculate_metrics(
        merged['label_binary'],
        merged['final_pred']
    )
    
    for key, value in hybrid_metrics.items():
        if isinstance(value, float):
            print(f"{key.replace('_', ' ').title()}: {value:.4f}")
        else:
            print(f"{key.replace('_', ' ').title()}: {value}")
    
    # Comparison
    print("\n" + "="*70)
    print("IMPROVEMENT: Hybrid vs Stage-1")
    print("="*70)
    
    improvements = {}
    for key in ['accuracy', 'precision', 'recall', 'f1']:
        if key in stage1_metrics and key in hybrid_metrics:
            diff = hybrid_metrics[key] - stage1_metrics[key]
            pct_change = (diff / stage1_metrics[key] * 100) if stage1_metrics[key] > 0 else 0
            improvements[key] = {'absolute': diff, 'percent': pct_change}
            print(f"{key.title()}: {diff:+.4f} ({pct_change:+.1f}%)")
    
    # FP/FN reduction
    fp_reduction = stage1_metrics.get('false_positives', 0) - hybrid_metrics.get('false_positives', 0)
    fn_reduction = stage1_metrics.get('false_negatives', 0) - hybrid_metrics.get('false_negatives', 0)
    total_error_reduction = fp_reduction + fn_reduction
    
    print(f"\nFalse Positives Reduction: {fp_reduction}")
    print(f"False Negatives Reduction: {fn_reduction}")
    print(f"Total Error Reduction: {total_error_reduction}")
    
    if stage1_metrics.get('false_positives', 0) + stage1_metrics.get('false_negatives', 0) > 0:
        error_reduction_pct = (total_error_reduction / 
                              (stage1_metrics['false_positives'] + stage1_metrics['false_negatives']) * 100)
        print(f"Error Reduction Rate: {error_reduction_pct:.1f}%")
    
    # Routing statistics
    print("\n" + "="*70)
    print("ROUTING STATISTICS")
    print("="*70)
    
    routed_count = merged['routed_to_gpt4'].sum()
    coverage = (len(merged) - routed_count) / len(merged) * 100
    
    print(f"Total samples: {len(merged)}")
    print(f"Handled by Stage-1 alone: {len(merged) - routed_count} ({coverage:.1f}%)")
    print(f"Routed to GPT-4: {routed_count} ({100-coverage:.1f}%)")
    
    # Confidence distribution
    print(f"\nStage-1 Confidence Statistics:")
    print(f"  Mean: {merged['stage1_confidence'].mean():.4f}")
    print(f"  Median: {merged['stage1_confidence'].median():.4f}")
    print(f"  Min: {merged['stage1_confidence'].min():.4f}")
    print(f"  Max: {merged['stage1_confidence'].max():.4f}")
    
    # Save results
    evaluation_results = {
        'timestamp': datetime.now().isoformat(),
        'n_samples': len(merged),
        'stage1_metrics': stage1_metrics,
        'hybrid_metrics': hybrid_metrics,
        'improvements': improvements,
        'routing': {
            'total': len(merged),
            'stage1_only': int(len(merged) - routed_count),
            'routed_to_gpt4': int(routed_count),
            'coverage_pct': float(coverage)
        },
        'error_reduction': {
            'fp_reduction': int(fp_reduction),
            'fn_reduction': int(fn_reduction),
            'total_reduction': int(total_error_reduction)
        }
    }
    
    with open('data/evaluation_results.json', 'w') as f:
        json.dump(evaluation_results, f, indent=2)
    
    print(f"\n✅ Evaluation results saved to data/evaluation_results.json")
    
    return evaluation_results, merged

if __name__ == "__main__":
    results, data = evaluate_stage1_vs_hybrid()
