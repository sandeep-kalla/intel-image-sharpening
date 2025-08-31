"""
Simple test to verify model loading and inference
"""
import torch
from model import load_model_with_fallback

def test_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = load_model_with_fallback('Sharpening.pth', device)
    
    if model is None:
        print("❌ Failed to load model")
        return False
        
    # Test inference
    try:
        dummy_input = torch.randn(1, 3, 256, 256).to(device)
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"✅ Model test successful!")
        print(f"   Input shape: {dummy_input.shape}")
        print(f"   Output shape: {output.shape}")
        return True
        
    except Exception as e:
        print(f"❌ Model inference failed: {e}")
        return False

if __name__ == "__main__":
    if test_model():
        print("🎉 Model is ready for use!")
    else:
        print("❌ Model test failed")