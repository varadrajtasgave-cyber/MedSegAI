from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import os

pdfmetrics.registerFont(TTFont('PlusJakartaSans', 'static/fonts/PlusJakartaSans.ttf'))

def generate_pdf_report(patient_data, report_path):
    c = canvas.Canvas(report_path, pagesize=letter)
    width, height = letter
    
    # Header
    c.setFont("PlusJakartaSans", 24)
    c.drawString(100, height - 80, "Medical Image Segmentation - AI")
    
    # Patient Info
    c.setFont("PlusJakartaSans", 14)
    c.drawString(50, height - 150, f"Patient Name: {patient_data.get('patient_name', 'Unknown')}")
    c.drawString(50, height - 180, f"Age: {patient_data.get('age', 'N/A')}")
    c.drawString(50, height - 210, f"Gender: {patient_data.get('gender', 'N/A')}")
    c.drawString(50, height - 240, f"Date: {patient_data.get('date', 'N/A')}")
    
    # AI Analysis & Diagnosis
    c.setFont("PlusJakartaSans", 16)
    c.drawString(50, height - 290, "AI Analysis & Diagnosis")
    
    disease = patient_data.get('prediction_disease', 'N/A')
    confidence = patient_data.get('confidence', 'N/A')
    severity = patient_data.get('severity', 'N/A')
    
    # Determine Status
    status = "Normal" if disease == "Normal" else "Abnormal"
    
    # Generate Reason
    if status == "Abnormal":
        reason = f"AI detected anomalous features indicating {disease} with {confidence} confidence."
    else:
        reason = "AI scan completed successfully. No anomalous features or indicators were detected."
        
    c.setFont("PlusJakartaSans", 12)
    c.drawString(50, height - 330, "Status:")
    c.setFont("PlusJakartaSans", 12)
    c.drawString(100, height - 330, status)
    
    c.setFont("PlusJakartaSans", 12)
    c.drawString(50, height - 360, "Detected Disease:")
    c.setFont("PlusJakartaSans", 12)
    c.drawString(160, height - 360, disease)

    c.setFont("PlusJakartaSans", 12)
    c.drawString(50, height - 390, "Severity Level:")
    c.setFont("PlusJakartaSans", 12)
    c.drawString(140, height - 390, severity)
    
    c.setFont("PlusJakartaSans", 12)
    c.drawString(50, height - 420, "Reason:")
    c.setFont("PlusJakartaSans", 12)
    c.drawString(100, height - 420, reason)
    
    # Advice / Recommendation
    c.setFont("PlusJakartaSans", 16)
    c.drawString(50, height - 470, "Advice to Patient")
    
    c.setFont("PlusJakartaSans", 12)
    recommendation = patient_data.get('recommendation', 'N/A')
    c.drawString(50, height - 500, recommendation)
    
    # Footer
    c.setFont("PlusJakartaSans", 10)
    c.drawString(50, 50, "Note: This is an AI-generated report. Please consult a qualified medical professional.")
    
    c.save()

def generate_profile_pdf(user, stats, report_path):
    c = canvas.Canvas(report_path, pagesize=letter)
    width, height = letter
    
    # Header
    c.setFont("PlusJakartaSans", 24)
    c.drawString(100, height - 80, "MedSeg AI - Doctor Profile")
    
    # Profile Info
    c.setFont("PlusJakartaSans", 16)
    c.drawString(50, height - 150, "Profile Information")
    
    c.setFont("PlusJakartaSans", 14)
    c.drawString(50, height - 180, f"Name: {user.full_name}")
    c.drawString(50, height - 210, f"Email: {user.email}")
    c.drawString(50, height - 240, f"Contact: {getattr(user, 'contact_number', 'N/A')}")
    
    # Activity Overview
    c.setFont("PlusJakartaSans", 16)
    c.drawString(50, height - 300, "Activity Overview")
    
    c.setFont("PlusJakartaSans", 14)
    c.drawString(50, height - 330, f"Total Patients Analyzed: {stats['total_patients']}")
    c.drawString(50, height - 360, f"Total Reports Generated: {stats['total_reports']}")
    c.drawString(50, height - 390, f"Total Brain MRI Scans: {stats['brain_mri']}")
    c.drawString(50, height - 420, f"Total Chest X-ray Scans: {stats['chest_xray']}")
    c.drawString(50, height - 450, f"Total Liver CT Scans: {stats['liver_ct']}")
    
    c.save()
