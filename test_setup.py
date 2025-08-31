"""
Test script to verify the model loading and basic functionality
Run this before starting the web application to ensure everything works
"""

import torch
import numpy as np
from PIL import Image
import os
from model import StudentNet, ConvBlock, ResidualBlock, DeepStudentNet, SimpleStudentNet, load_model_with_fallback

def test_model_loading():
    """Test if the model can be loaded successfully"""
    print("Testing model loading...")
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        # Load the model
        model = load_model_with_fallback('Sharpening.pth', device)
        if model is None:
            print("❌ Failed to load model with any architecture")
            return False
        print("✅ Model loaded successfully!")
        
        # Test with a dummy input
        print("Testing model inference...")
        dummy_input = torch.randn(1, 3, 256, 256).to(device)
        
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"✅ Model inference successful!")
        print(f"   Input shape: {dummy_input.shape}")
        print(f"   Output shape: {output.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def test_image_processing():
    """Test image processing pipeline with a synthetic image"""
    print("\nTesting image processing pipeline...")
    
    try:
        # Create a synthetic test image
        test_img_array = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        test_img = Image.fromarray(test_img_array, 'RGB')
        
        # Save test image
        test_img.save('test_input.png')
        print("✅ Test image created successfully!")
        
        # Test processing steps
        img_arr = np.array(test_img)
        img_mod = torch.from_numpy(img_arr.astype(np.float32) / 255.0).permute(2, 0, 1)
        
        c, h, w = img_mod.shape
        print(f"✅ Image tensor created: {img_mod.shape}")
        
        # Test padding
        pad_H = ((h + 255) // 256) * 256 - h
        pad_W = ((w + 255) // 256) * 256 - w
        print(f"   Padding: H={pad_H}, W={pad_W}")
        
        # Clean up
        if os.path.exists('test_input.png'):
            os.remove('test_input.png')
            
        print("✅ Image processing pipeline test successful!")
        return True
        
    except Exception as e:
        print(f"❌ Error in image processing: {e}")
        return False

def test_dependencies():
    """Test if all required dependencies are available"""
    print("\nTesting dependencies...")
    
    required_packages = {
        'torch': 'PyTorch',
        'PIL': 'Pillow',
        'numpy': 'NumPy',
        'flask': 'Flask'
    }
    
    missing_packages = []
    
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✅ {name} is available")
        except ImportError:
            print(f"❌ {name} is missing")
            missing_packages.append(name)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Please install them using: pip install -r requirements.txt")
        return False
    else:
        print("✅ All dependencies are available!")
        return True

def main():
    """Run all tests"""
    print("🔍 AI Image Sharpening - Setup Verification")
    print("=" * 50)
    
    # Test dependencies
    deps_ok = test_dependencies()
    
    if not deps_ok:
        print("\n❌ Please install missing dependencies before proceeding.")
        return
    
    # Test model loading
    model_ok = test_model_loading()
    
    if not model_ok:
        print("\n❌ Model loading failed. Please check your Sharpening.pth file.")
        return
    
    # Test image processing
    processing_ok = test_image_processing()
    
    if not processing_ok:
        print("\n❌ Image processing test failed.")
        return
    
    print("\n" + "=" * 50)
    print("🎉 All tests passed! Your setup is ready.")
    print("You can now run the web application with: python app.py")
    print("=" * 50)

if __name__ == "__main__":
    main()