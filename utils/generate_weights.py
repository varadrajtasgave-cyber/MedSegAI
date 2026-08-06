import torch
import os
import sys

# Add parent directory to path to import models
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.unet_segmentation import UNet
from models.cnn_classifier import CNNClassifier

def generate_dummy_weights():
    weights_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'static', 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    
    print("Initializing PyTorch UNet Model...")
    unet = UNet(in_channels=1, out_channels=1)
    unet_path = os.path.join(weights_dir, 'unet_weights.pth')
    torch.save(unet.state_dict(), unet_path)
    print(f"Saved UNet weights to {unet_path}")
    
    print("Initializing PyTorch CNN Classifier...")
    cnn = CNNClassifier(num_classes=3)
    cnn_path = os.path.join(weights_dir, 'cnn_weights.pth')
    torch.save(cnn.state_dict(), cnn_path)
    print(f"Saved CNN weights to {cnn_path}")
    
    print("Successfully generated dummy PyTorch weights.")

if __name__ == '__main__':
    generate_dummy_weights()
