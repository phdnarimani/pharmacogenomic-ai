# setup.py
import sqlite3
import os
from datetime import datetime

def initialize_system():
    """Initialize the system with sample data"""
    
    # Create database
    conn = sqlite3.connect('clinical_ai.db')
    c = conn.cursor()
    
    # Create tables first
    c.execute('''CREATE TABLE IF NOT EXISTS patients
                 (id INTEGER PRIMARY KEY, case_data TEXT, created_at TIMESTAMP)''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS recommendations
                 (id INTEGER PRIMARY KEY, patient_id INTEGER, drug_name TEXT, 
                  confidence REAL, dosing TEXT, rationale TEXT, warnings TEXT)''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS expert_feedback
                 (id INTEGER PRIMARY KEY, case_id INTEGER, appropriateness INTEGER,
                  safety INTEGER, comments TEXT, created_at TIMESTAMP)''')
    
    # Create sample expert feedback
    sample_feedback = [
        (1, 4, 5, 'Good recommendation for elderly patient', datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        (1, 5, 4, 'Appropriate dose adjustment for CYP2D6 PM', datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        (2, 3, 4, 'Consider drug interactions more carefully', datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    ]
    
    c.executemany('''INSERT OR IGNORE INTO expert_feedback 
                     (case_id, appropriateness, safety, comments, created_at)
                     VALUES (?, ?, ?, ?, ?)''', sample_feedback)
    
    conn.commit()
    conn.close()
    
    print("✅ System initialized successfully!")
    print("✅ Sample data loaded for demonstration.")
    print("✅ Database file: clinical_ai.db")

if __name__ == '__main__':
    initialize_system()
