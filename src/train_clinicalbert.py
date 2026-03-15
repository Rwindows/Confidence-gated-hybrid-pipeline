import os
import argparse
import duckdb
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import json
from datetime import datetime


class ClinicalNotesDataset(Dataset):
    """Dataset for clinical notes classification."""
    
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class TemperatureScaling(torch.nn.Module):
    """Temperature scaling for probability calibration."""
    
    def __init__(self):
        super(TemperatureScaling, self).__init__()
        self.temperature = torch.nn.Parameter(torch.ones(1) * 1.5)
    
    def forward(self, logits):
        return logits / self.temperature
    
    def fit(self, logits, labels, lr=0.01, max_iter=50):
        """Fit temperature parameter on validation set."""
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        
        def eval():
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(self.forward(logits), labels)
            loss.backward()
            return loss
        
        optimizer.step(eval)
        return self.temperature.item()


def load_labeled_data(csv_path=None, db_path=None):
    """Load labeled data from CSV or DuckDB."""
    if csv_path and os.path.exists(csv_path):
        print(f"Loading from CSV: {csv_path}")
        df = pd.read_csv(csv_path)
    elif db_path:
        print(f"Loading from DuckDB: {db_path}")
        try:
            conn = duckdb.connect(db_path, read_only=True)
            
            query = """
                SELECT 
                    cn.note_id,
                    cn.clinical_text,
                    l.label,
                    cn.max_phq9,
                    cn.max_gad7,
                    cn.stress_keywords
                FROM clinical_notes cn
                INNER JOIN labels l ON cn.note_id = l.note_id
                WHERE l.label IS NOT NULL
            """
            
            df = conn.execute(query).fetchdf()
            conn.close()
        except Exception as e:
            print(f"❌ Error accessing database: {e}")
            print("\n💡 Database is locked. Please:")
            print("   1. Close the Jupyter notebook labeling interface")
            print("   2. Or run: python src/export_labels.py")
            print("   3. Then try training again")
            raise
    else:
        raise ValueError("Must provide either csv_path or db_path")
    
    print(f"Loaded {len(df)} labeled notes")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    
    return df


def prepare_data_splits(df, test_size=0.15, dev_size=0.15, random_state=42):
    """Split data into train/dev/test sets."""
    # Convert labels to binary (0: Not-Stressed, 1: Stressed)
    label_map = {'Not-Stressed': 0, 'Stressed': 1}
    df['label_binary'] = df['label'].map(label_map)
    
    # First split: separate test set
    train_dev_df, test_df = train_test_split(
        df, 
        test_size=test_size, 
        random_state=random_state,
        stratify=df['label_binary']
    )
    
    # Second split: separate dev set from train
    dev_ratio = dev_size / (1 - test_size)
    train_df, dev_df = train_test_split(
        train_dev_df,
        test_size=dev_ratio,
        random_state=random_state,
        stratify=train_dev_df['label_binary']
    )
    
    print(f"\nData splits:")
    print(f"Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Dev: {len(dev_df)} ({len(dev_df)/len(df)*100:.1f}%)")
    print(f"Test: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    
    return train_df, dev_df, test_df


def compute_metrics(pred):
    """Compute evaluation metrics."""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    probs = torch.softmax(torch.tensor(pred.predictions), dim=-1)[:, 1].numpy()
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='binary'
    )
    acc = accuracy_score(labels, preds)
    
    try:
        auc = roc_auc_score(labels, probs)
    except:
        auc = 0.0
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'auc': auc
    }


class WeightedTrainer(Trainer):
    """Trainer subclass that applies class weights to handle label imbalance."""

    def __init__(self, class_weights=None, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get('labels')
        outputs = model(**inputs)
        logits = outputs.logits
        if self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
            loss = torch.nn.functional.cross_entropy(logits, labels, weight=weight)
        else:
            loss = torch.nn.functional.cross_entropy(logits, labels)
        return (loss, outputs) if return_outputs else loss


def train_model(train_df, dev_df, output_dir='models/clinicalbert_stress', epochs=5):
    """Train ClinicalBERT model."""
    print("\n" + "="*70)
    print("TRAINING CLINICALBERT MODEL")
    print("="*70)
    
    # Load tokenizer and model
    model_name = "emilyalsentzer/Bio_ClinicalBERT"
    print(f"\nLoading model: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        problem_type="single_label_classification",
        use_safetensors=True
    )
    
    # Create datasets
    train_dataset = ClinicalNotesDataset(
        train_df['clinical_text'].values,
        train_df['label_binary'].values,
        tokenizer
    )

    dev_dataset = ClinicalNotesDataset(
        dev_df['clinical_text'].values,
        dev_df['label_binary'].values,
        tokenizer
    )

    # Compute class weights to handle imbalance
    class_counts = train_df['label_binary'].value_counts().sort_index()
    total = len(train_df)
    class_weights = torch.tensor(
        [total / (2.0 * class_counts.get(i, 1)) for i in range(2)],
        dtype=torch.float
    )
    print(f"\nClass weights: Not-Stressed={class_weights[0]:.3f}, Stressed={class_weights[1]:.3f}")
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir=f'{output_dir}/logs',
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        learning_rate=2e-5,
        seed=42
    )
    
    # Initialize weighted trainer
    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )
    
    # Train
    print("\nStarting training...")
    trainer.train()
    
    # Save model and tokenizer
    print(f"\nSaving model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    return model, tokenizer, trainer


def calibrate_model(model, tokenizer, dev_df, output_dir):
    """Apply temperature scaling calibration."""
    print("\n" + "="*70)
    print("CALIBRATING MODEL WITH TEMPERATURE SCALING")
    print("="*70)
    
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # Get logits on dev set
    all_logits = []
    all_labels = []
    
    for idx, row in dev_df.iterrows():
        inputs = tokenizer(
            row['clinical_text'],
            return_tensors='pt',
            max_length=512,
            truncation=True,
            padding='max_length'
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            all_logits.append(outputs.logits.cpu())
            all_labels.append(row['label_binary'])
    
    logits = torch.cat(all_logits, dim=0)
    labels = torch.tensor(all_labels, dtype=torch.long)
    
    # Fit temperature
    temp_scaler = TemperatureScaling()
    optimal_temp = temp_scaler.fit(logits, labels)
    
    print(f"\nOptimal temperature: {optimal_temp:.4f}")
    
    # Save temperature
    temp_path = os.path.join(output_dir, 'temperature.json')
    with open(temp_path, 'w') as f:
        json.dump({'temperature': optimal_temp}, f)
    
    print(f"Saved temperature to {temp_path}")
    
    return optimal_temp


def evaluate_model(model, tokenizer, test_df, temperature=1.0):
    """Evaluate model on test set."""
    print("\n" + "="*70)
    print("EVALUATING ON TEST SET")
    print("="*70)
    
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    all_preds = []
    all_probs = []
    all_labels = []
    
    for idx, row in test_df.iterrows():
        inputs = tokenizer(
            row['clinical_text'],
            return_tensors='pt',
            max_length=512,
            truncation=True,
            padding='max_length'
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits / temperature
            probs = torch.softmax(logits, dim=-1)
            pred = torch.argmax(probs, dim=-1)
            
            all_preds.append(pred.cpu().item())
            all_probs.append(probs.cpu().numpy()[0])
            all_labels.append(row['label_binary'])
    
    # Calculate metrics
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary'
    )
    acc = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs[:, 1])
    
    print(f"\nTest Set Results:")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"AUC-ROC: {auc:.4f}")
    
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'predictions': all_preds,
        'probabilities': all_probs,
        'labels': all_labels
    }


def save_predictions_to_db(test_df, predictions, probabilities, db_path, temperature):
    """Save predictions to DuckDB (only for note_ids that exist in clinical_notes)."""
    conn = duckdb.connect(db_path)

    existing_ids = set(
        row[0] for row in conn.execute("SELECT note_id FROM clinical_notes").fetchall()
    )

    saved = 0
    for idx, (_, row) in enumerate(test_df.iterrows()):
        note_id = row['note_id']
        if note_id not in existing_ids:
            continue  # auto-labeled patient not in DB — skip
        pred_label = 'Stressed' if predictions[idx] == 1 else 'Not-Stressed'
        confidence = float(probabilities[idx][predictions[idx]])

        conn.execute("""
            INSERT INTO predictions 
            (prediction_id, note_id, model_stage, predicted_label, confidence, timestamp)
            VALUES (nextval('prediction_id_seq'), ?, ?, ?, ?, ?)
        """, [
            note_id,
            'ClinicalBERT',
            pred_label,
            confidence,
            datetime.now().isoformat()
        ])
        saved += 1

    conn.close()
    print(f"\nSaved {saved} predictions to database ({len(predictions)-saved} skipped — auto-labeled)")


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train ClinicalBERT stress classifier')
    parser.add_argument('--csv', type=str, default=None,
                        help='Path to labeled CSV (overrides default search order)')
    args = parser.parse_args()

    csv_path = args.csv if args.csv else 'data/combined_training.csv'
    fallback_csv = 'data/labeled_data_complete.csv'
    fallback2_csv = 'data/manual_labels.csv'
    db_path = 'data/clinical_notes.db'
    output_dir = 'models/clinicalbert_stress'

    # Load labeled data
    print("="*70)
    print("LOADING LABELED DATA")
    print("="*70)

    # Try in order: provided CSV → combined → complete → manual → DB
    if os.path.exists(csv_path):
        df = load_labeled_data(csv_path=csv_path)
    elif os.path.exists(fallback_csv):
        print(f"⚠️  {csv_path} not found, falling back to {fallback_csv}")
        df = load_labeled_data(csv_path=fallback_csv)
    elif os.path.exists(fallback2_csv):
        df = load_labeled_data(csv_path=fallback2_csv)
    else:
        df = load_labeled_data(db_path=db_path)
    
    if len(df) < 10:
        print("\n⚠️  WARNING: Very few labeled samples. Need at least 10 for training.")
        print("Please label more data before training.")
        return
    
    # Split data
    train_df, dev_df, test_df = prepare_data_splits(df)
    
    # Train model
    model, tokenizer, trainer = train_model(train_df, dev_df, output_dir)
    
    # Calibrate with temperature scaling
    temperature = calibrate_model(model, tokenizer, dev_df, output_dir)
    
    # Evaluate on test set
    results = evaluate_model(model, tokenizer, test_df, temperature)
    
    # Save predictions to database
    save_predictions_to_db(
        test_df, 
        results['predictions'], 
        results['probabilities'],
        db_path,
        temperature
    )
    
    # Save results
    results_path = os.path.join(output_dir, 'test_results.json')
    with open(results_path, 'w') as f:
        json.dump({
            'accuracy': float(results['accuracy']),
            'precision': float(results['precision']),
            'recall': float(results['recall']),
            'f1': float(results['f1']),
            'auc': float(results['auc']),
            'temperature': float(temperature),
            'num_train': len(train_df),
            'num_dev': len(dev_df),
            'num_test': len(test_df)
        }, f, indent=2)
    
    print(f"\n✅ Training complete! Results saved to {results_path}")
    print(f"✅ Model saved to {output_dir}")
    
    # Check if F1 meets success criteria
    if results['f1'] >= 0.80:
        print(f"\n🎉 SUCCESS: F1 score ({results['f1']:.4f}) meets target (≥ 0.80)")
    else:
        print(f"\n⚠️  F1 score ({results['f1']:.4f}) below target (0.80)")
        print("Consider: more labeled data, hyperparameter tuning, or data augmentation")


if __name__ == "__main__":
    main()
