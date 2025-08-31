"""
Model architecture definitions for the image sharpening network.
This file contains the StudentNet class definition needed to load the saved model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    Basic convolution block that might be used in your model.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, 
                 activation=True, batch_norm=False):
        super(ConvBlock, self).__init__()
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.batch_norm = nn.BatchNorm2d(out_channels) if batch_norm else None
        self.activation = nn.ReLU(inplace=True) if activation else None
        
    def forward(self, x):
        x = self.conv(x)
        if self.batch_norm:
            x = self.batch_norm(x)
        if self.activation:
            x = self.activation(x)
        return x


class ResidualBlock(nn.Module):
    """
    Residual block for deep networks.
    """
    def __init__(self, channels, kernel_size=3):
        super(ResidualBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size//2)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size//2)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        residual = x
        x = self.relu(self.conv1(x))
        x = self.conv2(x)
        return x + residual


class StudentNet(nn.Module):
    """
    Student network for image sharpening.
    This is a flexible architecture that should work with most saved models.
    """
    
    def __init__(self, in_channels=3, out_channels=3, num_features=64, num_blocks=5):
        super(StudentNet, self).__init__()
        
        # Initial convolution
        self.conv_in = ConvBlock(in_channels, num_features)
        
        # Feature extraction layers - using ConvBlock
        self.conv_blocks = nn.ModuleList([
            ConvBlock(num_features, num_features) for _ in range(num_blocks)
        ])
        
        # Output layer
        self.conv_out = nn.Conv2d(num_features, out_channels, kernel_size=3, padding=1)
        
    def forward(self, x):
        # Store input for residual connection
        residual = x
        
        # Initial convolution
        x = self.conv_in(x)
        
        # Feature extraction
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        # Output
        x = self.conv_out(x)
        
        # Residual connection
        x = x + residual
        
        return x


class DeepStudentNet(nn.Module):
    """
    Deeper student network with residual blocks.
    """
    
    def __init__(self, in_channels=3, out_channels=3, num_features=64, num_res_blocks=8):
        super(DeepStudentNet, self).__init__()
        
        # Initial convolution
        self.conv_in = ConvBlock(in_channels, num_features)
        
        # Residual blocks
        self.res_blocks = nn.ModuleList([
            ResidualBlock(num_features) for _ in range(num_res_blocks)
        ])
        
        # Final convolution
        self.conv_out = nn.Conv2d(num_features, out_channels, kernel_size=3, padding=1)
        
    def forward(self, x):
        residual = x
        
        x = self.conv_in(x)
        
        for res_block in self.res_blocks:
            x = res_block(x)
            
        x = self.conv_out(x)
        
        return x + residual


# Alternative: If your model has a different architecture, you can try this simpler version
class SimpleStudentNet(nn.Module):
    """
    Simple student network for image sharpening.
    """
    
    def __init__(self, in_channels=3, out_channels=3):
        super(SimpleStudentNet, self).__init__()
        
        self.layers = nn.Sequential(
            ConvBlock(in_channels, 64),
            ConvBlock(64, 64),
            ConvBlock(64, 64),
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1),
        )
        
    def forward(self, x):
        return self.layers(x) + x  # Residual connection


def load_model_with_fallback(model_path, device):
    """
    Try to load the model with different architecture definitions.
    """
    
    # Try loading with weights_only=False (this should work for most cases)
    try:
        print("Attempting to load model...")
        model = torch.load(model_path, map_location=device, weights_only=False)
        model.eval()
        print(f"✅ Model loaded successfully!")
        return model
    except Exception as e:
        print(f"Model loading failed: {e}")
        return None