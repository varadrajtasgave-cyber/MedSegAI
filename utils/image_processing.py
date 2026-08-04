import cv2
import numpy as np

def preprocess_image(image_path, target_size=(256, 256)):
    """
    Reads an image, removes noise, normalizes, and resizes it.
    Returns a preprocessed numpy array.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
        
    # Resize
    img_resized = cv2.resize(img, target_size)
    
    # Noise Removal (Gaussian Blur)
    img_denoised = cv2.GaussianBlur(img_resized, (5, 5), 0)
    
    # Normalization
    img_normalized = img_denoised / 255.0
    
    return img_normalized

def get_base64_image(image_path):
    import base64
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')
