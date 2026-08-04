from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import os

def generate_pdf_report(patient_data, report_path):
    c = canvas.Canvas(report_path, pagesize=letter)
    width, height = letter
    
    # Header
    c.setFont("Helvetica-Bold", 24)
    c.drawString(100, height - 80, "Medical Image Segmentation - AI")
    
    # Patient Info
    c.setFont("Helvetica", 14)
    c.drawString(50, height - 150, f"Patient Name: {patient_data.get('patient_name', 'Unknown')}")
    c.drawString(50, height - 180, f"Age: {patient_data.get('age', 'N/A')}")
    c.drawString(50, height - 210, f"Gender: {patient_data.get('gender', 'N/A')}")
    c.drawString(50, height - 240, f"Date: {patient_data.get('date', 'N/A')}")
    
    # AI Analysis & Diagnosis
    c.setFont("Helvetica-Bold", 16)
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
        
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height - 330, "Status:")
    c.setFont("Helvetica", 12)
    c.drawString(100, height - 330, status)
    
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height - 360, "Detected Disease:")
    c.setFont("Helvetica", 12)
    c.drawString(160, height - 360, disease)

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height - 390, "Severity Level:")
    c.setFont("Helvetica", 12)
    c.drawString(140, height - 390, severity)
    
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height - 420, "Reason:")
    c.setFont("Helvetica", 12)
    c.drawString(100, height - 420, reason)
    
    # Advice / Recommendation
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 470, "Advice to Patient")
    
    c.setFont("Helvetica", 12)
    recommendation = patient_data.get('recommendation', 'N/A')
    c.drawString(50, height - 500, recommendation)
    
    # Footer
    c.setFont("Helvetica-Oblique", 10)
    c.drawString(50, 50, "Note: This is an AI-generated report. Please consult a qualified medical professional.")
    
    c.save()
