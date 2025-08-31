"""
Simple model loading utility for the image sharpening network.
This file provides a clean way to load the saved PyTorch model without any class conflicts.
"""

import torch


def load_sharpening_model(model_path, device):
    """
    Load the image sharpening model from the given path.
    
    Args:
        model_path (str): Path to the saved model file
        device (torch.device): Device to load the model on
        
    Returns:
        torch.nn.Module or None: Loaded model or None if loading failed
    """
    try:
        print("Attempting to load model...")
        # Load the model with weights_only=False to allow custom classes
        model = torch.load(model_path, map_location=device, weights_only=False)
        model.eval()
        print("Model loaded successfully!")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


def test_model_inference(model, device):
    """
    Test the loaded model with a dummy input to ensure it works correctly.
    
    Args:
        model (torch.nn.Module): The loaded model
        device (torch.device): Device to run the test on
        
    Returns:
        bool: True if test passed, False otherwise
    """
    try:
        # Create a dummy input tensor (batch_size=1, channels=3, height=256, width=256)
        dummy_input = torch.randn(1, 3, 256, 256).to(device)
        
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"Model inference test passed!")
        print(f"   Input shape: {dummy_input.shape}")
        print(f"   Output shape: {output.shape}")
        return True
        
    except Exception as e:
        print(f"Model inference test failed: {e}")
        return False