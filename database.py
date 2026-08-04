import sqlite3
import os
from datetime import datetime

if os.environ.get('VERCEL') == '1':
    DB_FILE = "/tmp/medseg.db"
else:
    DB_FILE = "medseg.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT NOT NULL,
            age INTEGER,
            gender TEXT,
            scan_type TEXT,
            original_image TEXT NOT NULL,
            mask_image TEXT,
            prediction_disease TEXT,
            severity TEXT,
            confidence TEXT,
            recommendation TEXT,
            probabilities TEXT,
            report_path TEXT,
            date TEXT NOT NULL
        )
    ''')
    
    c.execute('''
        CREATE TABLE IF NOT EXISTS contact_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL,
            message TEXT NOT NULL,
            date TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def insert_contact_message(name, email, message):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute('''
        INSERT INTO contact_messages (full_name, email, message, date)
        VALUES (?, ?, ?, ?)
    ''', (name, email, message, date_str))
    conn.commit()
    conn.close()

def insert_patient_record(name, age, gender, scan_type, original, mask, disease, severity, confidence, recommendation, probabilities, report):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute('''
        INSERT INTO patients (
            patient_name, age, gender, scan_type, original_image, mask_image, 
            prediction_disease, severity, confidence, recommendation, probabilities, report_path, date
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (name, age, gender, scan_type, original, mask, disease, severity, confidence, recommendation, probabilities, report, date_str))

    record_id = c.lastrowid
    conn.commit()
    conn.close()
    return record_id

def get_patient_record(record_id):
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM patients WHERE id=?", (record_id,))
    record = c.fetchone()
    conn.close()
    return dict(record) if record else None

def get_all_patients(scan_type=None):
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    if scan_type:
        c.execute("SELECT * FROM patients WHERE scan_type=? ORDER BY date DESC", (scan_type,))
    else:
        c.execute("SELECT * FROM patients ORDER BY date DESC")
    rows = c.fetchall()
    conn.close()
    return [dict(row) for row in rows]

if __name__ == '__main__':
    init_db()
