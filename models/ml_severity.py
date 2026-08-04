import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Mock training function for ML Model
def train_rf_model():
    # Dummy data
    X = np.random.rand(100, 5) # 5 features
    y_disease = np.random.choice([0, 1, 2], 100) # 0: Normal, 1: Brain Tumor, 2: Pneumonia
    y_severity = np.random.choice([0, 1, 2], 100) # 0: Low, 1: Medium, 2: High
    
    clf_disease = RandomForestClassifier()
    clf_disease.fit(X, y_disease)
    
    clf_severity = RandomForestClassifier()
    clf_severity.fit(X, y_severity)
    
    return clf_disease, clf_severity

def predict_ml_mock(features, scan_type="Unknown"):
    """
    Mock ML Model that takes CNN features and the organ scan type
    to predict severity, confidence, and intelligent recommendations.
    """
    intensity = features.get('intensity', 0)
    
    # 1. Determine possible diseases based on scan type
    if scan_type == "Brain MRI":
        disease_opts = ["Brain Tumor", "Normal"]
        anomaly_prob = 0.6  # 60% chance of anomaly in this mock
    elif scan_type == "Chest X-ray":
        disease_opts = ["Pneumonia", "Normal"]
        anomaly_prob = 0.5
    elif scan_type == "Lung CT":
        disease_opts = ["Lung Cancer", "Normal"]
        anomaly_prob = 0.4
    else:
        disease_opts = ["Unknown Anomaly", "Normal"]
        anomaly_prob = 0.5

    # 2. Mock prediction logic
    has_anomaly = np.random.rand() < anomaly_prob
    
    if has_anomaly:
        disease = disease_opts[0]
        confidence = round(np.random.uniform(85.0, 99.9), 2)
        if confidence > 95:
            severity = "High"
            recommendation = f"Immediate medical attention required for suspected {disease}. Consult a specialist immediately."
        elif confidence > 90:
            severity = "Medium"
            recommendation = f"Moderate indications of {disease}. Schedule a follow-up biopsy or detailed scan."
        else:
            severity = "Low"
            recommendation = f"Early signs of {disease}. Monitor closely and schedule a follow-up in 4 weeks."
    else:
        disease = disease_opts[1]
        confidence = round(np.random.uniform(90.0, 99.9), 2)
        severity = "Low"
        recommendation = "No anomalies detected in the scan. Maintain a healthy lifestyle."
        
    # Generate mock probabilities for the graph based on the scan type
    probabilities = {
        disease_opts[0]: round(np.random.uniform(1.0, 15.0), 2),
        disease_opts[1]: round(np.random.uniform(1.0, 15.0), 2),
        "Other/Artifact": round(np.random.uniform(1.0, 5.0), 2)
    }
    # Set the highest probability to the detected disease
    probabilities[disease] = confidence
    
    # Normalize probabilities
    total = sum(probabilities.values())
    probabilities = {k: round((v / total) * 100, 2) for k, v in probabilities.items()}
        
    return {
        "Disease": disease,
        "Confidence": f"{confidence}%",
        "Severity": severity,
        "Recommendation": recommendation,
        "Probabilities": probabilities
    }
