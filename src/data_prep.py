import os
import re
from pathlib import Path
from typing import Dict, List, Tuple
import duckdb
from datetime import datetime


class ClinicalNotesExtractor:
    """Extract clinical notes from Synthea text files."""
    
    def __init__(self, text_files_dir: str):
        self.text_files_dir = Path(text_files_dir)
        self.stress_keywords = [
            'anxiety', 'anxious', 'worried', 'nervous', 'overwhelmed', 'panic',
            'fear', 'distress', 'agitated', 'depressed', 'hopeless', 'helpless',
            'worthless', 'suicidal', 'PTSD', 'trauma', 'insomnia', 'depression'
        ]
    
    def extract_patient_info(self, content: str) -> Dict[str, str]:
        """Extract patient demographics from file header."""
        lines = content.split('\n')
        patient_info = {}
        
        # Extract patient name (first line)
        if lines:
            patient_info['patient_name'] = lines[0].strip()
        
        # Extract demographics
        for line in lines[:10]:
            if 'Race:' in line:
                patient_info['race'] = line.split('Race:')[1].strip()
            elif 'Gender:' in line:
                patient_info['gender'] = line.split('Gender:')[1].strip()
            elif 'Age:' in line:
                patient_info['age'] = line.split('Age:')[1].strip()
        
        return patient_info
    
    def extract_section(self, content: str, section_name: str) -> str:
        """Extract a specific section from the clinical text."""
        pattern = rf'{section_name}:\s*\n(.*?)(?=\n-{{70,}}|\Z)'
        match = re.search(pattern, content, re.DOTALL)
        if match:
            return match.group(1).strip()
        return ""
    
    def extract_phq9_gad7_scores(self, reports_section: str) -> Tuple[List[int], List[int]]:
        """Extract PHQ-9 and GAD-7 scores from REPORTS section."""
        phq9_scores = []
        gad7_scores = []
        
        # PHQ-9 pattern
        phq9_pattern = r'Patient Health Questionnaire-9.*?total score.*?(\d+\.?\d*)\s*\{score\}'
        phq9_matches = re.findall(phq9_pattern, reports_section, re.IGNORECASE)
        phq9_scores = [float(score) for score in phq9_matches]
        
        # GAD-7 pattern
        gad7_pattern = r'Generalized anxiety disorder 7 item.*?total score.*?(\d+\.?\d*)\s*\{score\}'
        gad7_matches = re.findall(gad7_pattern, reports_section, re.IGNORECASE)
        gad7_scores = [float(score) for score in gad7_matches]
        
        return phq9_scores, gad7_scores
    
    def highlight_stress_keywords(self, text: str) -> List[str]:
        """Find stress-related keywords in text."""
        found_keywords = []
        text_lower = text.lower()
        for keyword in self.stress_keywords:
            if keyword.lower() in text_lower:
                found_keywords.append(keyword)
        return list(set(found_keywords))
    
    def extract_clinical_note(self, filepath: Path) -> Dict:
        """Extract clinical note from a single text file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Extract patient info
        patient_info = self.extract_patient_info(content)
        
        # Extract CONDITIONS and REPORTS sections only
        conditions = self.extract_section(content, 'CONDITIONS')
        reports = self.extract_section(content, 'REPORTS')
        
        # Combine sections for clinical note
        clinical_text = f"CONDITIONS:\n{conditions}\n\nREPORTS:\n{reports}"
        
        # Extract PHQ-9 and GAD-7 scores
        phq9_scores, gad7_scores = self.extract_phq9_gad7_scores(reports)
        
        # Find stress keywords
        stress_keywords = self.highlight_stress_keywords(clinical_text)
        
        return {
            'patient_id': filepath.stem,
            'patient_name': patient_info.get('patient_name', ''),
            'age': patient_info.get('age', ''),
            'gender': patient_info.get('gender', ''),
            'clinical_text': clinical_text,
            'phq9_scores': phq9_scores,
            'gad7_scores': gad7_scores,
            'max_phq9': max(phq9_scores) if phq9_scores else None,
            'max_gad7': max(gad7_scores) if gad7_scores else None,
            'stress_keywords': ','.join(stress_keywords),
            'source_file': str(filepath.name),
            'extracted_date': datetime.now().isoformat()
        }
    
    def extract_all_notes(self) -> List[Dict]:
        """Extract clinical notes from all text files."""
        text_files = list(self.text_files_dir.glob('*.txt'))
        print(f"Found {len(text_files)} text files")
        
        notes = []
        for filepath in text_files:
            try:
                note = self.extract_clinical_note(filepath)
                notes.append(note)
                print(f"Extracted: {note['patient_id']}")
            except Exception as e:
                print(f"Error processing {filepath.name}: {e}")
        
        return notes


class DuckDBManager:
    """Manage DuckDB database for clinical notes."""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = None
    
    def connect(self):
        """Connect to DuckDB database."""
        self.conn = duckdb.connect(self.db_path)
        print(f"Connected to DuckDB: {self.db_path}")
    
    def create_schema(self):
        """Create database schema."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS clinical_notes (
                note_id VARCHAR PRIMARY KEY,
                patient_id VARCHAR,
                patient_name VARCHAR,
                age VARCHAR,
                gender VARCHAR,
                clinical_text TEXT,
                phq9_scores VARCHAR,
                gad7_scores VARCHAR,
                max_phq9 FLOAT,
                max_gad7 FLOAT,
                stress_keywords TEXT,
                source_file VARCHAR,
                extracted_date TIMESTAMP
            )
        """)
        
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS labels (
                note_id VARCHAR PRIMARY KEY,
                label VARCHAR,
                confidence FLOAT,
                reviewer VARCHAR,
                labeled_date TIMESTAMP,
                notes TEXT,
                FOREIGN KEY (note_id) REFERENCES clinical_notes(note_id)
            )
        """)
        
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id INTEGER PRIMARY KEY,
                note_id VARCHAR,
                model_stage VARCHAR,
                predicted_label VARCHAR,
                confidence FLOAT,
                timestamp TIMESTAMP,
                FOREIGN KEY (note_id) REFERENCES clinical_notes(note_id)
            )
        """)
        
        self.conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS prediction_id_seq START 1
        """)
        
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS explanations (
                explanation_id INTEGER PRIMARY KEY,
                note_id VARCHAR,
                top_phrases TEXT,
                attribution_scores TEXT,
                method VARCHAR,
                timestamp TIMESTAMP,
                FOREIGN KEY (note_id) REFERENCES clinical_notes(note_id)
            )
        """)
        
        self.conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS explanation_id_seq START 1
        """)
        
        print("Database schema created")
    
    def insert_clinical_notes(self, notes: List[Dict]):
        """Insert clinical notes into database."""
        for note in notes:
            # Convert lists to strings for storage
            note['phq9_scores'] = str(note['phq9_scores'])
            note['gad7_scores'] = str(note['gad7_scores'])
            note['note_id'] = note['patient_id']
            
            self.conn.execute("""
                INSERT OR REPLACE INTO clinical_notes 
                (note_id, patient_id, patient_name, age, gender, clinical_text, 
                 phq9_scores, gad7_scores, max_phq9, max_gad7, stress_keywords, 
                 source_file, extracted_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                note['note_id'], note['patient_id'], note['patient_name'],
                note['age'], note['gender'], note['clinical_text'],
                note['phq9_scores'], note['gad7_scores'], note['max_phq9'],
                note['max_gad7'], note['stress_keywords'], note['source_file'],
                note['extracted_date']
            ])
        
        print(f"Inserted {len(notes)} clinical notes")
    
    def export_for_labeling(self, output_csv: str):
        """Export clinical notes to CSV for manual labeling."""
        query = """
            SELECT 
                note_id,
                patient_name,
                age,
                gender,
                max_phq9,
                max_gad7,
                stress_keywords,
                SUBSTR(clinical_text, 1, 500) as clinical_text_preview,
                '' as label,
                '' as notes
            FROM clinical_notes
            ORDER BY note_id
        """
        
        result = self.conn.execute(query).fetchdf()
        result.to_csv(output_csv, index=False)
        print(f"Exported {len(result)} notes to {output_csv}")
    
    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            print("Database connection closed")


def main():
    """Main execution function."""
    # Paths
    text_files_dir = "raw_synthea/output/text"
    db_path = "data/clinical_notes.db"
    output_csv = "data/notes_for_labeling.csv"
    
    # Extract clinical notes
    print("=" * 70)
    print("STEP 1: Extracting clinical notes from text files")
    print("=" * 70)
    extractor = ClinicalNotesExtractor(text_files_dir)
    notes = extractor.extract_all_notes()
    
    # Setup database
    print("\n" + "=" * 70)
    print("STEP 2: Setting up DuckDB database")
    print("=" * 70)
    db_manager = DuckDBManager(db_path)
    db_manager.connect()
    db_manager.create_schema()
    
    # Insert notes
    print("\n" + "=" * 70)
    print("STEP 3: Inserting clinical notes into database")
    print("=" * 70)
    db_manager.insert_clinical_notes(notes)
    
    # Export for labeling
    print("\n" + "=" * 70)
    print("STEP 4: Exporting notes for manual labeling")
    print("=" * 70)
    db_manager.export_for_labeling(output_csv)
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total notes extracted: {len(notes)}")
    print(f"Database created: {db_path}")
    print(f"Labeling CSV created: {output_csv}")
    print("\nNext steps:")
    print("1. Review and label notes in: data/notes_for_labeling.csv")
    print("2. Use labeling guidelines in the plan document")
    print("3. Import labels back to database when complete")
    
    db_manager.close()


if __name__ == "__main__":
    main()
