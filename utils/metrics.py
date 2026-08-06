import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceBCELoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceBCELoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        # Flatten label and prediction tensors
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        # BCE with Logits (more numerically stable than Sigmoid + BCE)
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets)
        
        # Apply sigmoid for Dice calculation since inputs are logits
        inputs_sigmoid = torch.sigmoid(inputs)
        
        intersection = (inputs_sigmoid * targets).sum()                            
        dice_loss = 1 - (2.*intersection + smooth)/(inputs_sigmoid.sum() + targets.sum() + smooth)  
        
        # Combine losses
        return bce_loss + dice_loss

def calculate_dice_coefficient(inputs, targets, smooth=1):
    inputs = torch.sigmoid(inputs) # Convert logits to probabilities
    inputs = (inputs > 0.5).float() # Binarize
    
    inputs = inputs.view(-1)
    targets = targets.view(-1)
    
    intersection = (inputs * targets).sum()                            
    dice = (2.*intersection + smooth)/(inputs.sum() + targets.sum() + smooth)  
    return dice.item()

def calculate_iou(inputs, targets, smooth=1e-6):
    inputs = torch.sigmoid(inputs)
    inputs = (inputs > 0.5).float()
    
    inputs = inputs.view(-1)
    targets = targets.view(-1)
    
    intersection = (inputs * targets).sum()
    total = (inputs + targets).sum()
    union = total - intersection 
    
    IoU = (intersection + smooth) / (union + smooth)
    return IoU.item()

def calculate_accuracy(outputs, targets):
    _, predicted = torch.max(outputs.data, 1)
    total = targets.size(0)
    correct = (predicted == targets).sum().item()
    return correct / total
