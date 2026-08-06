from flask import Flask, render_template, request, jsonify, send_file, url_for, redirect, flash, session
import os
import random
import string
import smtplib
from email.mime.text import MIMEText
from werkzeug.utils import secure_filename
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_bcrypt import Bcrypt
from datetime import datetime, timedelta
from dotenv import load_dotenv
from database import (init_db, insert_patient_record, get_patient_record, 
                      create_doctor, get_doctor_by_email, get_doctor_by_id, 
                      update_doctor_password, update_doctor_profile, save_otp, get_otp, delete_otp)
from models.unet_segmentation import predict_mask_pytorch
from models.cnn_classifier import extract_features_pytorch
from models.ml_severity import predict_ml_mock
from utils.report_gen import generate_pdf_report

load_dotenv() # Load environment variables from .env file

app = Flask(__name__)
app.secret_key = 'super-secret-medseg-key'

# --- AUTH SETUP ---
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "error"

class User(UserMixin):
    def __init__(self, id, full_name, email, contact_number="9699362379"):
        self.id = id
        self.full_name = full_name
        self.email = email
        self.contact_number = contact_number

@login_manager.user_loader
def load_user(user_id):
    doc = get_doctor_by_id(user_id)
    if doc:
        return User(id=doc['id'], full_name=doc['full_name'], email=doc['email'], contact_number=doc.get('contact_number', '9699362379'))
    return None
# ------------------

if os.environ.get('VERCEL') == '1':
    app.config['UPLOAD_FOLDER'] = '/tmp/uploads'
    app.config['MASK_FOLDER'] = '/tmp/masks'
    app.config['REPORT_FOLDER'] = '/tmp/reports'
elif os.environ.get('RENDER') == '1':
    app.config['UPLOAD_FOLDER'] = '/app/data/uploads'
    app.config['MASK_FOLDER'] = '/app/data/masks'
    app.config['REPORT_FOLDER'] = '/app/data/reports'
else:
    app.config['UPLOAD_FOLDER'] = 'static/uploads'
    app.config['MASK_FOLDER'] = 'static/masks'
    app.config['REPORT_FOLDER'] = 'static/reports'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB limit

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MASK_FOLDER'], exist_ok=True)
os.makedirs(app.config['REPORT_FOLDER'], exist_ok=True)

init_db()

# ================= AUTH ROUTES =================

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        doc = get_doctor_by_email(email)
        if not doc:
            flash('Email not registered. Please create an account.', 'error')
        elif not bcrypt.check_password_hash(doc['password_hash'], password):
            flash('Incorrect password. Please check your credentials and try again.', 'error_smile')
        else:
            user = User(id=doc['id'], full_name=doc['full_name'], email=doc['email'], contact_number=doc.get('contact_number', '9699362379'))
            login_user(user)
            return redirect(url_for('index'))
            
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    if request.method == 'POST':
        full_name = request.form.get('fullName')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if password != confirm_password:
            flash('Passwords do not match!', 'error')
            return render_template('register.html')
            
        hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')
        success = create_doctor(full_name, email, hashed_password)
        if success:
            flash('Your account has been created! You are now able to log in', 'success')
            return redirect(url_for('login'))
        else:
            flash('Email already exists.', 'error')
            
    return render_template('register.html')

@app.route('/logout')
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/profile')
@login_required
def profile():
    from database import get_all_patients
    patients = get_all_patients()
    
    stats = {
        'total_patients': len(patients),
        'total_reports': sum(1 for p in patients if p.get('report_path')),
        'brain_mri': sum(1 for p in patients if 'Brain' in p.get('scan_type', '') or 'MRI' in p.get('scan_type', '')),
        'chest_xray': sum(1 for p in patients if 'Chest' in p.get('scan_type', '') or 'X-ray' in p.get('scan_type', '')),
        'lung_ct': sum(1 for p in patients if 'Lung' in p.get('scan_type', '')),
        'liver_ct': sum(1 for p in patients if 'Liver' in p.get('scan_type', ''))
    }
            
    return render_template('profile.html', stats=stats)

@app.route('/edit_profile', methods=['POST'])
@login_required
def edit_profile():
    new_email = request.form.get('email')
    new_number = request.form.get('contact_number')
    if new_email and new_number:
        update_doctor_profile(current_user.id, new_email, new_number)
        current_user.email = new_email
        current_user.contact_number = new_number
        flash('Profile updated successfully!', 'success')
    return redirect(url_for('profile'))

@app.route('/change_password', methods=['POST'])
@login_required
def change_password():
    current_password = request.form.get('current_password')
    new_password = request.form.get('new_password')
    confirm_password = request.form.get('confirm_password')
    
    doc = get_doctor_by_id(current_user.id)
    if not doc or not bcrypt.check_password_hash(doc['password_hash'], current_password):
        flash('Incorrect current password.', 'error')
        return redirect(url_for('profile'))
        
    if new_password != confirm_password:
        flash('New passwords do not match.', 'error')
        return redirect(url_for('profile'))
        
    hashed_password = bcrypt.generate_password_hash(new_password).decode('utf-8')
    update_doctor_password(current_user.email, hashed_password)
    flash('Password changed successfully!', 'success')
    return redirect(url_for('profile'))

@app.route('/download_profile')
@login_required
def download_profile():
    from utils.report_gen import generate_profile_pdf
    
    filename = f"doctor_profile_{current_user.id}.pdf"
    pdf_path = os.path.join(app.config['REPORT_FOLDER'], filename)
    
    from database import get_all_patients
    patients = get_all_patients()
    
    stats = {
        'total_patients': len(patients),
        'total_reports': sum(1 for p in patients if p.get('report_path')),
        'brain_mri': sum(1 for p in patients if 'Brain' in p.get('scan_type', '') or 'MRI' in p.get('scan_type', '')),
        'chest_xray': sum(1 for p in patients if 'Chest' in p.get('scan_type', '') or 'X-ray' in p.get('scan_type', '')),
        'liver_ct': sum(1 for p in patients if 'Liver' in p.get('scan_type', ''))
    }
    
    generate_profile_pdf(current_user, stats, pdf_path)
    
    return send_file(pdf_path, as_attachment=True)

@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    if request.method == 'POST':
        email = request.form.get('email')
        doc = get_doctor_by_email(email)
        if doc:
            otp = ''.join(random.choices(string.digits, k=6))
            expires_at = (datetime.now() + timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S")
            save_otp(email, otp, expires_at)
            
            # --- EMAIL SENDING LOGIC ---
            gmail_email = os.environ.get("GMAIL_EMAIL")
            gmail_password = os.environ.get("GMAIL_APP_PASSWORD")
            
            print(f"========== OTP FOR {email} is {otp} ==========")
            
            if gmail_email and gmail_password:
                try:
                    msg = MIMEText(f"Your MedSegAI password reset OTP is: {otp}. It expires in 5 minutes.")
                    msg['Subject'] = 'MedSegAI Password Reset'
                    msg['From'] = gmail_email
                    msg['To'] = email
                    
                    server = smtplib.SMTP_SSL('smtp.gmail.com', 465)
                    server.login(gmail_email, gmail_password)
                    server.send_message(msg)
                    server.quit()
                    print("OTP Email sent successfully.")
                except Exception as e:
                    print(f"Failed to send email: {e}")
            else:
                print("GMAIL_EMAIL or GMAIL_APP_PASSWORD env vars not set. Check console for OTP.")
            # ---------------------------
            
            session['reset_email'] = email
            return redirect(url_for('verify_otp'))
        else:
            flash('If an account with that email exists, an OTP has been sent.', 'info')
            
    return render_template('forgot_password.html')

@app.route('/verify_otp', methods=['GET', 'POST'])
def verify_otp():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    if 'reset_email' not in session:
        return redirect(url_for('forgot_password'))
        
    if request.method == 'POST':
        email = session['reset_email']
        entered_otp = request.form.get('otp')
        otp_record = get_otp(email)
        
        if otp_record:
            if datetime.now() > datetime.strptime(otp_record['expires_at'], "%Y-%m-%d %H:%M:%S"):
                flash('OTP has expired. Please request a new one.', 'error')
                delete_otp(email)
                return redirect(url_for('forgot_password'))
                
            if otp_record['otp'] == entered_otp:
                delete_otp(email)
                session['otp_verified'] = True
                return redirect(url_for('reset_password'))
            else:
                flash('Invalid OTP.', 'error')
        else:
            flash('No OTP found. Please request a new one.', 'error')
            return redirect(url_for('forgot_password'))
            
    return render_template('verify_otp.html')

@app.route('/reset_password', methods=['GET', 'POST'])
def reset_password():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    if 'reset_email' not in session or not session.get('otp_verified'):
        return redirect(url_for('forgot_password'))
        
    if request.method == 'POST':
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        if password != confirm_password:
            flash('Passwords do not match!', 'error')
        else:
            hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')
            update_doctor_password(session['reset_email'], hashed_password)
            session.pop('reset_email', None)
            session.pop('otp_verified', None)
            flash('Your password has been reset! You can now log in.', 'success')
            return redirect(url_for('login'))
            
    return render_template('reset_password.html')


# ================= DASHBOARD ROUTES =================

@app.route('/')
@login_required
def index():
    scan_type = request.args.get('scan', '')
    return render_template('index.html', prefill_scan=scan_type)

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    patient_name = request.form.get('patientName', 'Unknown')
    age = request.form.get('age', 0)
    gender = request.form.get('gender', 'Unknown')
    scan_type = request.form.get('scan_type', 'Unknown')

    if file:
        filename = secure_filename(file.filename)
        
        # --- MOCK AI VALIDATION ---
        import re
        lower_name = filename.lower()
        lower_scan = scan_type.lower()
        words_in_name = re.findall(r'[a-z0-9]+', lower_name)
        
        is_invalid = False
        if 'brain' in lower_scan or 'mri' in lower_scan:
            if any(k in words_in_name for k in ['chest', 'xray', 'liver', 'ct', 'lung']):
                is_invalid = True
        elif 'chest' in lower_scan or 'xray' in lower_scan:
            if any(k in words_in_name for k in ['brain', 'mri', 'liver', 'ct']):
                is_invalid = True
        elif 'liver' in lower_scan:
            if any(k in words_in_name for k in ['brain', 'mri', 'chest', 'xray', 'lung']):
                is_invalid = True
                
        if is_invalid:
            return jsonify({"error": f"Invalid Image detected. The uploaded image does not appear to be a valid {scan_type} scan. Please upload a valid image."}), 400
        # ---------------------------

        original_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(original_path)
        
        mask_filename = "mask_" + filename
        heatmap_filename = "heatmap_" + filename
        mask_path = os.path.join(app.config['MASK_FOLDER'], mask_filename)
        heatmap_path = os.path.join(app.config['MASK_FOLDER'], heatmap_filename)
        intensity = predict_mask_pytorch(original_path, mask_path, heatmap_path)
        
        features = extract_features_pytorch(original_path)
        features['intensity'] = intensity
        features['filename'] = filename
        features['simulation_mode'] = request.form.get('simulation_mode', 'auto')
        ai_result = predict_ml_mock(features, scan_type=scan_type)
        
        import json
        record_id = insert_patient_record(
            name=patient_name,
            age=age,
            gender=gender,
            scan_type=scan_type,
            original=filename,
            mask=mask_filename,
            disease=ai_result['Disease'],
            severity=ai_result['Severity'],
            confidence=ai_result['Confidence'],
            recommendation=ai_result['Recommendation'],
            probabilities=json.dumps(ai_result['Probabilities']),
            report=f"report_{record_id}.pdf" if 'record_id' in locals() else "",
            model_metrics=json.dumps({"ModelName": ai_result.get('ModelName'), "Metrics": ai_result.get('Metrics')})
        )
        
        report_filename = f"report_{record_id}.pdf"
        report_path = os.path.join(app.config['REPORT_FOLDER'], report_filename)
        
        patient_data = {
            "patient_name": patient_name,
            "age": age,
            "gender": gender,
            "prediction_disease": ai_result['Disease'],
            "severity": ai_result['Severity'],
            "confidence": ai_result['Confidence'],
            "recommendation": ai_result['Recommendation'],
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        generate_pdf_report(patient_data, report_path)
        
        import sqlite3
        from database import DB_FILE
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("UPDATE patients SET report_path=? WHERE id=?", (report_filename, record_id))
        conn.commit()
        conn.close()
        
        return jsonify({"record_id": record_id})

@app.route('/result/<int:record_id>')
@login_required
def result(record_id):
    patient = get_patient_record(record_id)
    if not patient:
        return "Record not found", 404
        
    model_metrics = None
    if patient.get('model_metrics'):
        import json
        try:
            model_metrics = json.loads(patient['model_metrics'])
        except:
            pass
            
    return render_template('result.html', patient=patient, model_metrics=model_metrics)

@app.route('/history')
@login_required
def history():
    from database import get_all_patients
    filter_type = request.args.get('filter')
    patients = get_all_patients(scan_type=filter_type)
    return render_template('history.html', patients=patients, filter_type=filter_type)

@app.route('/clear_history', methods=['POST'])
@login_required
def clear_history():
    import sqlite3
    from database import DB_FILE
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM patients")
    conn.commit()
    conn.close()
    return render_template('history.html', patients=[], filter_type=None)

@app.route('/analytics')
@login_required
def analytics():
    from database import get_all_patients
    patients = get_all_patients()
    total = len(patients)
    abnormal = sum(1 for p in patients if p['prediction_disease'] != 'Normal')
    normal = total - abnormal
    return render_template('analytics.html', total=total, abnormal=abnormal, normal=normal)

@app.route('/about')
@login_required
def about():
    return render_template('about.html')

@app.route('/contact', methods=['GET', 'POST'])
@login_required
def contact():
    success = False
    if request.method == 'POST':
        full_name = request.form.get('fullName')
        email = request.form.get('email')
        message = request.form.get('message')
        
        from database import insert_contact_message
        if full_name and email and message:
            insert_contact_message(full_name, email, message)
            success = True
            
    return render_template('contact.html', success=success)

@app.route('/download_report/<int:record_id>')
@login_required
def download_report(record_id):
    patient = get_patient_record(record_id)
    if not patient or not patient['report_path']:
        return "Report not found", 404
        
    report_path = os.path.join(app.config['REPORT_FOLDER'], patient['report_path'])
    return send_file(report_path, as_attachment=True)

@app.route('/uploads/<filename>')
@login_required
def uploaded_file(filename):
    return send_file(os.path.join(app.config['UPLOAD_FOLDER'], filename))

@app.route('/masks/<filename>')
@login_required
def mask_file(filename):
    return send_file(os.path.join(app.config['MASK_FOLDER'], filename))

if __name__ == '__main__':
    app.run(debug=True, port=5000)
