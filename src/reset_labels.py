"""
Reset labels for clean re-labeling of all 55 notes.
Creates backup of existing labels before resetting.
"""
import pandas as pd
from datetime import datetime
from pathlib import Path
import shutil

def reset_labels():
    """Reset manual labels with backup."""
    
    manual_labels_path = Path('data/manual_labels.csv')
    
    # Create backup if file exists
    if manual_labels_path.exists():
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_path = Path(f'data/manual_labels_backup_{timestamp}.csv')
        shutil.copy(manual_labels_path, backup_path)
        print(f"✅ Backup created: {backup_path}")
        
        # Show current stats
        df = pd.read_csv(manual_labels_path)
        print(f"\n📊 Current labels (backed up):")
        print(f"   Total labeled: {len(df)}")
        if 'label' in df.columns:
            print(f"   Label distribution:")
            print(df['label'].value_counts().to_string())
    
    # Create fresh empty labels file
    fresh_df = pd.DataFrame(columns=['note_id', 'label', 'notes', 'timestamp'])
    fresh_df.to_csv(manual_labels_path, index=False)
    
    print(f"\n✅ Reset complete: {manual_labels_path}")
    print(f"   Ready for fresh labeling of all 55 notes")
    print(f"\n📝 Next step:")
    print(f"   jupyter notebook notebooks/labeling_interface.ipynb")
    
    return manual_labels_path

if __name__ == "__main__":
    reset_labels()
