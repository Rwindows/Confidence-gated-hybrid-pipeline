import pandas as pd
import re
from pathlib import Path

def extract_clinical_text(filepath):
    """Extract CONDITIONS and REPORTS sections from a text file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Extract CONDITIONS section
    conditions_pattern = r'CONDITIONS:\s*\n(.*?)(?=\n-{70,}|\Z)'
    conditions_match = re.search(conditions_pattern, content, re.DOTALL)
    conditions = conditions_match.group(1).strip() if conditions_match else ""
    
    # Extract REPORTS section
    reports_pattern = r'REPORTS:\s*\n(.*?)(?=\n-{70,}|\Z)'
    reports_match = re.search(reports_pattern, content, re.DOTALL)
    reports = reports_match.group(1).strip() if reports_match else ""
    
    # Combine sections
    clinical_text = f"CONDITIONS:\n{conditions}\n\nREPORTS:\n{reports}"
    
    return clinical_text

def merge_labels_with_text():
    """Merge manual labels with clinical text from raw files."""
    
    # Load manual labels
    labels_df = pd.read_csv('data/manual_labels.csv')
    print(f"Loaded {len(labels_df)} manual labels")
    print(f"Columns: {labels_df.columns.tolist()}")
    
    # Directory with raw text files
    text_dir = Path('raw_synthea/output/text')
    
    # Add clinical text column
    clinical_texts = []
    
    for idx, row in labels_df.iterrows():
        note_id = row['note_id']
        
        # Find the corresponding text file
        text_file = text_dir / f"{note_id}.txt"
        
        if text_file.exists():
            clinical_text = extract_clinical_text(text_file)
            clinical_texts.append(clinical_text)
        else:
            print(f"⚠️  Warning: File not found for {note_id}")
            clinical_texts.append("")
    
    labels_df['clinical_text'] = clinical_texts
    
    print(f"\n✅ Merged {len(labels_df)} notes with clinical text")
    print(f"\nLabel distribution:")
    print(labels_df['label'].value_counts())
    
    # Save complete dataset
    output_path = 'data/labeled_data_complete.csv'
    labels_df.to_csv(output_path, index=False)
    print(f"\n✅ Saved complete training data to {output_path}")
    
    # Show sample
    print(f"\nSample (first 200 chars of clinical text):")
    print(labels_df[['note_id', 'label']].head())
    print(f"\nFirst clinical text preview:")
    print(labels_df['clinical_text'].iloc[0][:200] + "...")
    
    return labels_df

if __name__ == "__main__":
    merge_labels_with_text()
