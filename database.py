import sqlite3
import os
from datetime import datetime

if os.environ.get('VERCEL') == '1':
    DB_FILE = "/tmp/medseg.db"
elif os.environ.get('RENDER') == '1':
    DB_FILE = "/app/data/medseg.db"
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
    
    c.execute('''
        CREATE TABLE IF NOT EXISTS doctors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    ''')
    
    c.execute('''
        CREATE TABLE IF NOT EXISTS otps (
            email TEXT PRIMARY KEY,
            otp TEXT NOT NULL,
            expires_at TEXT NOT NULL
        )
    ''')
    
    # Migrate existing doctors table to include contact_number
    try:
        c.execute("ALTER TABLE doctors ADD COLUMN contact_number TEXT DEFAULT '9699362379'")
    except sqlite3.OperationalError:
        pass
        
    # Migrate existing patients table to include model_metrics
    try:
        c.execute("ALTER TABLE patients ADD COLUMN model_metrics TEXT")
    except sqlite3.OperationalError:
        pass
        
    conn.commit()
    conn.close()

def update_doctor_profile(doctor_id, new_email, new_number):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("UPDATE doctors SET email=?, contact_number=? WHERE id=?", (new_email, new_number, doctor_id))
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

def insert_patient_record(name, age, gender, scan_type, original, mask, disease, severity, confidence, recommendation, probabilities, report, model_metrics=None):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute('''
        INSERT INTO patients (
            patient_name, age, gender, scan_type, original_image, mask_image, 
            prediction_disease, severity, confidence, recommendation, probabilities, report_path, date, model_metrics
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (name, age, gender, scan_type, original, mask, disease, severity, confidence, recommendation, probabilities, report, date_str, model_metrics))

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

# --- DOCTOR AUTHENTICATION QUERIES ---

def create_doctor(full_name, email, password_hash):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        c.execute('''
            INSERT INTO doctors (full_name, email, password_hash, created_at)
            VALUES (?, ?, ?, ?)
        ''', (full_name, email, password_hash, date_str))
        conn.commit()
        success = True
    except sqlite3.IntegrityError:
        success = False # Email already exists
    conn.close()
    return success

def get_doctor_by_email(email):
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM doctors WHERE email=?", (email,))
    record = c.fetchone()
    conn.close()
    return dict(record) if record else None

def get_doctor_by_id(doctor_id):
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM doctors WHERE id=?", (doctor_id,))
    record = c.fetchone()
    conn.close()
    return dict(record) if record else None

def update_doctor_password(email, new_password_hash):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("UPDATE doctors SET password_hash=? WHERE email=?", (new_password_hash, email))
    conn.commit()
    conn.close()

def save_otp(email, otp, expires_at):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    # Insert or replace in case they request multiple times
    c.execute('''
        INSERT OR REPLACE INTO otps (email, otp, expires_at)
        VALUES (?, ?, ?)
    ''', (email, otp, expires_at))
    conn.commit()
    conn.close()

def get_otp(email):
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM otps WHERE email=?", (email,))
    record = c.fetchone()
    conn.close()
    return dict(record) if record else None

def delete_otp(email):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM otps WHERE email=?", (email,))
    conn.commit()
    conn.close()

if __name__ == '__main__':
    init_db()
    print("Database initialized successfully.")
