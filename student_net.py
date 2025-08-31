"""
This file defines the StudentNet and ConvBlock classes needed to load the saved model.
This is a minimal version that only defines the classes without any custom implementations.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """ConvBlock class - minimal definition for model loading"""
    def __init__(self, *args, **kwargs):
        super(ConvBlock, self).__init__()
        # This will be overridden by the loaded model's actual implementation
        pass
    
    def forward(self, x):
        # This will be overridden by the loaded model
        return x


class StudentNet(nn.Module):
    """StudentNet class - minimal definition for model loading"""
    def __init__(self, *args, **kwargs):
        super(StudentNet, self).__init__()
        # This will be overridden by the loaded model's actual implementation
        pass
    
    def forward(self, x):
        # This will be overridden by the loaded model
        return x