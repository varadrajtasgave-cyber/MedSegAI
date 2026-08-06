try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    
    class CNNClassifier(nn.Module):
        def __init__(self, num_classes=3):
            super(CNNClassifier, self).__init__()
            
            # Feature Extraction Layer
            self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(32)
            self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
            
            self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(64)
            self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
            
            self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm2d(128)
            self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
            
            # Fully Connected Layer
            self.fc1 = nn.Linear(128 * 32 * 32, 512)
            self.dropout = nn.Dropout(0.5)
            self.fc2 = nn.Linear(512, num_classes)
    
        def forward(self, x):
            # Convolution + BatchNorm + ReLU + Pooling
            x = self.pool1(F.relu(self.bn1(self.conv1(x))))
            x = self.pool2(F.relu(self.bn2(self.conv2(x))))
            x = self.pool3(F.relu(self.bn3(self.conv3(x))))
            
            # Flatten
            x = x.view(-1, 128 * 32 * 32)
            
            # Dense Layers
            x = F.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.fc2(x)
            
            return x
except ImportError:
    pass

except ImportError:
    pass

import os
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms

def extract_features_pytorch(image_path):
    # 1. Load PyTorch Model
    model = CNNClassifier(num_classes=3)
    weights_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'static', 'weights', 'cnn_weights.pth')
    
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu'), weights_only=True))
    model.eval()
    
    # 2. Image Preprocessing
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {}
        
    img_resized = cv2.resize(img, (256, 256))
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    input_tensor = transform(img_resized).unsqueeze(0)
    
    # 3. PyTorch Forward Pass
    with torch.no_grad():
        output_tensor = model(input_tensor) # Logits [1, 3]
        probs = F.softmax(output_tensor, dim=1).squeeze().cpu().numpy()
        
    # --- DEMO MODE MATH ---
    # The raw probabilities will be relatively random. 
    # We still calculate some OpenCV features to ensure our ML model generates 
    # logical "Severity" values for the user's dashboard based on the image properties.
    area = np.sum(img > 180)
    perimeter = np.sum(cv2.Canny(img, 100, 200))
    compactness = (perimeter ** 2) / (area + 1e-5)
    
    return {
        "Shape": "Irregular" if compactness > 50 else "Regular",
        "Area": float(area),
        "Texture": float(np.std(img)),
        "Color_Intensity": float(np.mean(img)),
        "Edge_Density": float(perimeter / (img.shape[0] * img.shape[1])),
        # Including the actual PyTorch output tensor data as features
        "Pytorch_Prob_0": float(probs[0]),
        "Pytorch_Prob_1": float(probs[1]),
        "Pytorch_Prob_2": float(probs[2])
    }
