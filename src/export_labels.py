import duckdb
import pandas as pd
import sys
import os

def export_labels(db_path='data/clinical_notes.db', output_csv='data/labeled_data_complete.csv'):
    """Export labeled data from DuckDB to CSV."""
    
    # Check if database is locked, if so try to load from manual_labels.csv and merge
    if not os.path.exists(db_path):
        print(f"❌ Database not found: {db_path}")
        sys.exit(1)
    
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
        
        df.to_csv(output_csv, index=False)
        print(f"✅ Exported {len(df)} labeled notes to {output_csv}")
        print(f"\nLabel distribution:")
        print(df['label'].value_counts())
        
        return df
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n💡 Please close the Jupyter notebook labeling interface and try again.")
        sys.exit(1)

if __name__ == "__main__":
    export_labels()
