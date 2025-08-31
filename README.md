# AI Image Sharpening Web Application

A web application that uses a PyTorch deep learning model to sharpen images uploaded by users.

## Features

- **Easy Upload**: Drag and drop or click to upload images
- **AI Processing**: Uses your trained PyTorch model for image sharpening
- **Real-time Preview**: See original and sharpened images side by side
- **Download Results**: Download the sharpened image
- **Responsive Design**: Works on desktop and mobile devices
- **Multiple Formats**: Supports PNG, JPG, JPEG, GIF, BMP, TIFF

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- Your trained model file (`Sharpening.pth`)

### Installation

1. **Install Python dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure your model file is in the project directory:**

   - Make sure `Sharpening.pth` is in the same directory as `app.py`

3. **Run the application:**

   ```bash
   python app.py
   ```

4. **Open your browser and visit:**
   ```
   http://localhost:5000
   ```

## How to Use

1. **Upload an Image**:

   - Drag and drop an image onto the upload area, or
   - Click "Choose Image" to browse and select a file

2. **Process the Image**:

   - Click the "Sharpen Image" button
   - Wait for the AI model to process your image

3. **Download Results**:
   - View the comparison between original and sharpened images
   - Click "Download Sharpened Image" to save the result

## Technical Details

### Model Requirements

The application expects your `Sharpening.pth` file to contain both the model architecture and trained weights. The model should:

- Accept input tensors of shape `(batch_size, channels, height, width)`
- Process 256x256 patches
- Return tensors of the same spatial dimensions

### Image Processing Pipeline

1. **Input Processing**:

   - Convert uploaded image to RGB format
   - Normalize pixel values to [0, 1] range
   - Pad image to be divisible by 256

2. **Patch-based Processing**:

   - Split image into 256x256 patches
   - Process each patch through the neural network
   - Reconstruct the full image from processed patches

3. **Output Generation**:
   - Clamp output values to [0, 1] range
   - Convert back to PIL Image format
   - Save and return the sharpened result

## File Structure

```
intel-image-sharpening/
│
├── app.py                 # Flask web application
├── Sharpening.pth        # Your trained PyTorch model
├── requirements.txt      # Python dependencies
├── templates/
│   └── index.html       # Web interface
├── uploads/             # Temporary upload directory (auto-created)
└── outputs/             # Processed images directory (auto-created)
```

## Configuration

### File Size Limits

- Maximum upload size: 16MB
- Supported formats: PNG, JPG, JPEG, GIF, BMP, TIFF

### Performance Notes

- **GPU Support**: The application automatically uses CUDA if available
- **Memory Usage**: Large images are processed in 256x256 patches to manage memory
- **Processing Time**: Depends on image size and hardware capabilities

## Troubleshooting

### Common Issues

1. **Model Loading Error**:

   - Ensure `Sharpening.pth` is in the correct directory
   - Check that the model file is not corrupted
   - Verify the model was saved correctly with both architecture and weights

2. **CUDA Out of Memory**:

   - The application will automatically fall back to CPU if CUDA memory is insufficient
   - For very large images, consider reducing the input size

3. **Slow Processing**:
   - Processing time depends on image size and hardware
   - GPU processing is significantly faster than CPU

### Error Messages

- **"No image file provided"**: Make sure to select an image before clicking process
- **"File size must be less than 16MB"**: Reduce the image file size
- **"Please select a valid image file"**: Only image formats are supported

## Development

### Running in Development Mode

The Flask app runs with `debug=True` by default, which enables:

- Automatic reloading on code changes
- Detailed error messages
- Debug toolbar

### Customization

You can modify the application by:

- Updating the HTML template in `templates/index.html`
- Adjusting processing parameters in `app.py`
- Adding new image processing features
- Implementing user authentication
- Adding image format conversion options

## Deployment

For production deployment:

1. **Set debug mode to False** in `app.py`
2. **Use a production WSGI server** like Gunicorn
3. **Configure reverse proxy** with Nginx
4. **Set up proper logging**
5. **Implement security measures** (HTTPS, input validation, etc.)

## License

This project is provided as-is for educational and research purposes.
