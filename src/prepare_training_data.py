import pandas as pd
import duckdb

def prepare_training_data():
    """Merge manual labels with clinical notes for training."""
    
    # Load manual labels
    labels_df = pd.read_csv('data/manual_labels.csv')
    print(f"Loaded {len(labels_df)} manual labels")
    
    # Connect to database to get clinical text
    conn = duckdb.connect('data/clinical_notes.db', read_only=True)
    
    # Get clinical notes
    notes_df = conn.execute("""
        SELECT 
            note_id,
            clinical_text,
            max_phq9,
            max_gad7,
            stress_keywords
        FROM clinical_notes
    """).fetchdf()
    
    conn.close()
    
    # Merge labels with clinical text
    merged_df = labels_df.merge(notes_df, on='note_id', how='inner')
    
    print(f"\nMerged dataset: {len(merged_df)} notes")
    print(f"\nLabel distribution:")
    print(merged_df['label'].value_counts())
    
    # Save complete dataset
    output_path = 'data/labeled_data_complete.csv'
    merged_df.to_csv(output_path, index=False)
    print(f"\n✅ Saved complete training data to {output_path}")
    
    return merged_df

if __name__ == "__main__":
    prepare_training_data()
