import torch
import torch.nn as nn
import torch.nn.functional as F

class DICELoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
        
    def forward(self, inputs, targets):
        intersection = (inputs * targets).sum()
        return 1 - (2 * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)

class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.dice_loss = DICELoss()
        self.ce_loss = nn.BCEWithLogitsLoss()
        
    def forward(self, outputs, targets):
        dice = self.dice_loss(outputs, targets)
        ce = self.ce_loss(outputs, targets)
        return dice + ce

def calc_iou(prediction, ground_truth):
    n_images = len(prediction)
    intersection, union = 0, 0
    for i in range(n_images):
        intersection += ((prediction[i] > 0) & (ground_truth[i] > 0)).float().sum()
        union += ((prediction[i] > 0) | (ground_truth[i] > 0)).float().sum()
    return float(intersection) / (union + 1e-6)