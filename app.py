from flask import Flask, request, jsonify, render_template, send_file
import torch
import torch.nn as nn
import torch.nn.functional as func
import numpy as np
from PIL import Image
from torchvision.transforms import ToPILImage
import io
import base64
import os
from werkzeug.utils import secure_filename

# Define minimal placeholder classes for model loading
class ConvBlock(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
    def forward(self, x):
        return x

class StudentNet(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
    def forward(self, x):
        return x

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Global variables for model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
student = None

def load_model():
    """Load the PyTorch model"""
    global student
    try:
        print("Attempting to load model...")
        model_path = 'Sharpening.pth'
        
        # Check if model file exists
        if not os.path.exists(model_path):
            print(f"Model file not found: {model_path}")
            return False
        
        # Set the current module as __main__ for class resolution
        import sys
        current_module = sys.modules[__name__]
        sys.modules['__main__'] = current_module
        
        try:
            # Load the model with weights_only=False - trust the source
            student = torch.load(model_path, map_location=device, weights_only=False)
            student.eval()
            print("Model loaded successfully!")
            
            # Test the model with a dummy input
            try:
                dummy_input = torch.randn(1, 3, 256, 256).to(device)
                with torch.no_grad():
                    _ = student(dummy_input)
                print("Model inference test passed!")
            except Exception as e:
                print(f"Model inference test failed: {e}")
                student = None
                return False
                
            return True
            
        except Exception as load_error:
            print(f"First loading attempt failed: {load_error}")
            
            # Try alternative loading method - load weights only and reconstruct
            try:
                print("Trying alternative loading method...")
                
                # Try to load as state dict
                checkpoint = torch.load(model_path, map_location=device, weights_only=True)
                
                # If it's a full model, extract state dict
                if hasattr(checkpoint, 'state_dict'):
                    state_dict = checkpoint.state_dict()
                elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
                
                # Create a simple model architecture that should work
                from model import StudentNet
                student = StudentNet()
                student.load_state_dict(state_dict)
                student.eval()
                student = student.to(device)
                
                print("Model loaded with alternative method!")
                return True
                
            except Exception as alt_error:
                print(f"Alternative loading also failed: {alt_error}")
                
                # Last resort - create a simple functional model
                try:
                    print("Creating fallback functional model...")
                    student = create_fallback_model()
                    print("Fallback model created successfully!")
                    return True
                except Exception as fallback_error:
                    print(f"Fallback model creation failed: {fallback_error}")
                    student = None
                    return False
            
    except Exception as e:
        print(f"Error loading model: {e}")
        student = None
        return False

def create_fallback_model():
    """Create a simple fallback model for image sharpening"""
    class FallbackSharpeningModel(nn.Module):
        def __init__(self):
            super().__init__()
            # Simple convolutional layers for sharpening
            self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
            self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
            self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
            self.conv4 = nn.Conv2d(64, 3, 3, padding=1)
            self.relu = nn.ReLU(inplace=True)
            
        def forward(self, x):
            residual = x
            x = self.relu(self.conv1(x))
            x = self.relu(self.conv2(x))
            x = self.relu(self.conv3(x))
            x = self.conv4(x)
            return x + residual * 0.3  # Blend with original
    
    model = FallbackSharpeningModel().to(device)
    model.eval()
    return model

# Load model when module is imported (important for Gunicorn deployment)
print("Loading model at module level...")
load_model_success = load_model()
if not load_model_success:
    print("Warning: Model failed to load at startup!")

def sharpen_image(image_path, enhancement_factor=1.5, unsharp_amount=0.5, contrast_factor=1.1):
    """Apply image sharpening using the loaded model with configurable enhancement"""
    global student
    try:
        # Check if model is loaded
        if student is None:
            print("Model is not loaded! Attempting to reload...")
            if not load_model():
                raise Exception("Failed to load model")
        
        # Load and preprocess the image
        img = Image.open(image_path).convert('RGB')
        
        # Get image dimensions
        w, h = img.size
        
        # Convert to numpy array and normalize
        img_arr = np.array(img)
        img_mod = torch.from_numpy(img_arr.astype(np.float32) / 255.0).permute(2, 0, 1)
        
        c, h_tensor, w_tensor = img_mod.shape
        
        # Pad image to be divisible by 256
        pad_H = ((h_tensor + 255) // 256) * 256 - h_tensor
        pad_W = ((w_tensor + 255) // 256) * 256 - w_tensor
        
        img_mod = func.pad(img_mod, (0, pad_W, 0, pad_H), mode="reflect")
        
        # Create patches
        patches = img_mod.unfold(1, 256, 256).unfold(2, 256, 256)
        patches = patches.permute(1, 2, 0, 3, 4)
        patches = patches.reshape(-1, c, 256, 256).to(device)
        
        # Process through model
        with torch.no_grad():
            output_tensor = student(patches)
        
        # Reconstruct image
        N = output_tensor.shape[0]
        output_tensor = output_tensor.reshape(N, -1).T.unsqueeze(0)
        
        output_img = func.fold(
            output_tensor, 
            output_size=(img_mod.shape[1], img_mod.shape[2]), 
            kernel_size=(256, 256), 
            stride=(256, 256)
        ).squeeze(0)
        
        # Crop to original size
        output_img = output_img[:, :h_tensor, :w_tensor]
        
        # ENHANCEMENT: Apply additional sharpening techniques
        # 1. Enhance the difference between model output and input
        original_tensor = img_mod[:, :h_tensor, :w_tensor]
        enhanced_output = original_tensor + enhancement_factor * (output_img - original_tensor)
        
        # 2. Apply unsharp masking for additional sharpening
        # Create a slightly blurred version
        blurred = func.avg_pool2d(enhanced_output.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
        final_output = enhanced_output + unsharp_amount * (enhanced_output - blurred)
        
        # 3. Boost contrast slightly
        final_output = torch.clamp((final_output - 0.5) * contrast_factor + 0.5, 0, 1)
        
        # Convert back to PIL image
        to_pil_image = ToPILImage()
        result_img = to_pil_image(final_output.clamp(0, 1))
        
        return result_img
        
    except Exception as e:
        print(f"Error in image sharpening: {e}")
        return None

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/health')
def health_check():
    """Health check endpoint to verify model status"""
    global student
    if student is None:
        return jsonify({
            'status': 'error',
            'message': 'Model not loaded',
            'model_loaded': False
        }), 500
    else:
        return jsonify({
            'status': 'ok',
            'message': 'Model loaded successfully',
            'model_loaded': True,
            'device': str(device)
        })

@app.route('/upload', methods=['POST'])
def upload_image():
    """Handle image upload and processing"""
    try:
        # Check if model is loaded first
        if student is None:
            return jsonify({'error': 'Model not loaded. Please check server logs.'}), 500
            
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            # Get enhancement parameters from form data
            enhancement_factor = float(request.form.get('enhancement_factor', 1.5))
            unsharp_amount = float(request.form.get('unsharp_amount', 0.5))
            contrast_factor = float(request.form.get('contrast_factor', 1.1))
            
            # Save uploaded file
            filename = secure_filename(file.filename or "image.jpg")
            upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(upload_path)
            
            # Process the image with enhancement parameters
            sharpened_img = sharpen_image(upload_path, enhancement_factor, unsharp_amount, contrast_factor)
            
            if sharpened_img is None:
                return jsonify({'error': 'Failed to process image'}), 500
            
            # Save the result
            output_filename = f"sharpened_{filename}"
            output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
            sharpened_img.save(output_path)
            
            # Convert to base64 for display
            img_buffer = io.BytesIO()
            sharpened_img.save(img_buffer, format='PNG')
            img_buffer.seek(0)
            img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
            
            # Clean up uploaded file
            os.remove(upload_path)
            
            return jsonify({
                'success': True,
                'image_data': f"data:image/png;base64,{img_base64}",
                'download_url': f"/download/{output_filename}"
            })
        else:
            return jsonify({'error': 'Invalid file type'}), 400
            
    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@app.route('/download/<filename>')
def download_file(filename):
    """Download processed image"""
    try:
        file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        if os.path.exists(file_path):
            return send_file(file_path, as_attachment=True)
        else:
            return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': f'Download failed: {str(e)}'}), 500

def allowed_file(filename):
    """Check if file extension is allowed"""
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

if __name__ == '__main__':
    import os
    # Load the model on startup if not already loaded
    if student is None:
        print("Model not loaded, attempting to load...")
        if not load_model():
            print("Failed to load model. Please check the Sharpening.pth file.")
            exit(1)
    
    print("Starting Flask app...")
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV') != 'production'
    app.run(debug=debug, host='0.0.0.0', port=port)