from flask import Flask, render_template, request, jsonify, send_file, url_for
import os
from werkzeug.utils import secure_filename
from database import init_db, insert_patient_record, get_patient_record
from models.unet_segmentation import predict_mask_mock
from models.cnn_classifier import extract_features_mock
from models.ml_severity import predict_ml_mock
from utils.report_gen import generate_pdf_report

app = Flask(__name__)
if os.environ.get('VERCEL') == '1':
    app.config['UPLOAD_FOLDER'] = '/tmp/uploads'
    app.config['MASK_FOLDER'] = '/tmp/masks'
    app.config['REPORT_FOLDER'] = '/tmp/reports'
else:
    app.config['UPLOAD_FOLDER'] = 'static/uploads'
    app.config['MASK_FOLDER'] = 'static/masks'
    app.config['REPORT_FOLDER'] = 'static/reports'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB limit

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MASK_FOLDER'], exist_ok=True)
os.makedirs(app.config['REPORT_FOLDER'], exist_ok=True)

# Initialize Database
init_db()

@app.route('/')
def index():
    scan_type = request.args.get('scan', '')
    return render_template('index.html', prefill_scan=scan_type)

@app.route('/predict', methods=['POST'])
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
        # Simulates a classification model verifying if the image matches the selected organ
        lower_name = filename.lower()
        lower_scan = scan_type.lower()
        
        is_invalid = False
        if 'brain' in lower_scan or 'mri' in lower_scan:
            if any(k in lower_name for k in ['chest', 'xray', 'x-ray', 'liver', 'ct', 'lung']):
                is_invalid = True
        elif 'chest' in lower_scan or 'xray' in lower_scan:
            if any(k in lower_name for k in ['brain', 'mri', 'liver', 'ct']):
                is_invalid = True
        elif 'liver' in lower_scan:
            if any(k in lower_name for k in ['brain', 'mri', 'chest', 'xray', 'x-ray', 'lung']):
                is_invalid = True
                
        if is_invalid:
            return jsonify({"error": f"Invalid Image detected. The uploaded image does not appear to be a valid {scan_type} scan. Please upload a valid image."}), 400
        # ---------------------------

        original_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(original_path)
        
        # 1. Image Preprocessing & U-Net Segmentation
        mask_filename = "mask_" + filename
        mask_path = os.path.join(app.config['MASK_FOLDER'], mask_filename)
        predict_mask_mock(original_path, mask_path)
        
        # 2. CNN Feature Extraction
        features = extract_features_mock(original_path)
        
        # 3. Machine Learning Severity & AI Decision
        ai_result = predict_ml_mock(features, scan_type=scan_type)
        
        # 4. Save to Database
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
            report=f"report_{record_id}.pdf" if 'record_id' in locals() else "" # will update later
        )
        
        # 5. Generate Report
        report_filename = f"report_{record_id}.pdf"
        report_path = os.path.join(app.config['REPORT_FOLDER'], report_filename)
        
        from datetime import datetime
        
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
        
        # Update db with report path
        import sqlite3
        from database import DB_FILE
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("UPDATE patients SET report_path=? WHERE id=?", (report_filename, record_id))
        conn.commit()
        conn.close()
        
        return jsonify({"record_id": record_id})

@app.route('/result/<int:record_id>')
def result(record_id):
    patient = get_patient_record(record_id)
    if not patient:
        return "Record not found", 404
    return render_template('result.html', patient=patient)

@app.route('/history')
def history():
    from database import get_all_patients
    filter_type = request.args.get('filter')
    patients = get_all_patients(scan_type=filter_type)
    return render_template('history.html', patients=patients, filter_type=filter_type)

@app.route('/clear_history', methods=['POST'])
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
def analytics():
    from database import get_all_patients
    patients = get_all_patients()
    # Simple aggregations
    total = len(patients)
    abnormal = sum(1 for p in patients if p['prediction_disease'] != 'Normal')
    normal = total - abnormal
    return render_template('analytics.html', total=total, abnormal=abnormal, normal=normal)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact', methods=['GET', 'POST'])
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
def download_report(record_id):
    patient = get_patient_record(record_id)
    if not patient or not patient['report_path']:
        return "Report not found", 404
        
    report_path = os.path.join(app.config['REPORT_FOLDER'], patient['report_path'])
    return send_file(report_path, as_attachment=True)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_file(os.path.join(app.config['UPLOAD_FOLDER'], filename))

@app.route('/masks/<filename>')
def mask_file(filename):
    return send_file(os.path.join(app.config['MASK_FOLDER'], filename))

if __name__ == '__main__':
    app.run(debug=True, port=5000)
