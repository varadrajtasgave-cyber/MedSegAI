try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    
    class CNNClassifier(nn.Module):
        def __init__(self, num_classes=3):
            super(CNNClassifier, self).__init__()
            
            # Feature Extraction Layer
            self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
            self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
            
            self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
            self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
            
            self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
            self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
            
            # Fully Connected Layer
            self.fc1 = nn.Linear(128 * 32 * 32, 512)
            self.dropout = nn.Dropout(0.5)
            self.fc2 = nn.Linear(512, num_classes)
    
        def forward(self, x):
            # Convolution + ReLU + Pooling
            x = self.pool1(F.relu(self.conv1(x)))
            x = self.pool2(F.relu(self.conv2(x)))
            x = self.pool3(F.relu(self.conv3(x)))
            
            # Flatten
            x = x.view(-1, 128 * 32 * 32)
            
            # Dense Layers
            x = F.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.fc2(x)
            
            return x
except ImportError:
    pass

def extract_features_mock(image_path):
    import cv2
    import numpy as np
    
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {}
        
    # Mock Feature Extraction (Simulating CNN Output / Image Properties)
    area = np.sum(img > 180)
    perimeter = np.sum(cv2.Canny(img, 100, 200))
    compactness = (perimeter ** 2) / (area + 1e-5)
    
    return {
        "Shape": "Irregular" if compactness > 50 else "Regular",
        "Area": float(area),
        "Texture": float(np.std(img)),
        "Color_Intensity": float(np.mean(img)),
        "Edge_Density": float(perimeter / (img.shape[0] * img.shape[1]))
    }
