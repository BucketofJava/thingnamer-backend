from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image
import io
import os
import torch
import transformers
import torch.nn as nn
from get_embeddings import load_model, get_pyvene_model, process_single
app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

# Global variables
classifiers = {}
model = None
processor = None
collected=None
col_num=1
# Create upload directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
def get_ensemble_classification(data, classifiers):
    global collected, col_num
    A=torch.stack([torch.tensor([model(data[i].to(torch.float32)) for model in classifiers[i].values()]) for i in range(len([0, 16, 27, 28, 29, 30, 31]))])
    if(collected==None):
        collected=torch.ones_like(A)/2
    if(not col_num):
        col_num=1
    print(A)
    print(torch.sum(torch.round(A), dim=0))
    B=A
    A=A/collected
    print(A)
    print(collected)
    col_num+=1
    collected=((collected*(col_num-1))+B)/col_num
    return torch.argmax(torch.sum(A, dim=0), dim=-1)
def process_image(image):
    global classifiers
    global model, processor
    
    # Check if model and processor are loaded
    if model is None or processor is None or not classifiers:
        initialize_models()
        return "initializing models..."
        #raise Exception("Model or processor not loaded. Please ensure the server has finished initializing.")
    
    
    print('processing image...')
    data=process_single(model, processor, "USER: <image>\nName what is shown in this image", image, [0, 16, 27, 28, 29, 30, 31])
    # Convert dict_keys to list for indexing
    classifier_names = list(classifiers[0].keys())
    classification_index = get_ensemble_classification(data, classifiers)
    print(classifier_names)
    return classifier_names[classification_index.item()]

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "message": "Flask backend is running"})

@app.route('/process-image', methods=['POST'])
def process_image_endpoint():
    """
    Endpoint to process uploaded images.
    Expects a multipart/form-data request with an 'image' field.
    """
    try:
        # Check if image file is present in request
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided"}), 400
        
        file = request.files['image']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Check if file has allowed extension
        if not allowed_file(file.filename):
            return jsonify({"error": f"File type not allowed. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"}), 400
        
        # Read image data
        image_data = file.read()
        
        # Open image with Pillow
        try:
            image = Image.open(io.BytesIO(image_data))
        except Exception as e:
            return jsonify({"error": f"Invalid image file: {str(e)}"}), 400
        
        # Process the image
        try:
            result = process_image(image)
            return jsonify({
                "success": True,
                "result": result,
                "image_info": {
                    "size": image.size,
                    "mode": image.mode,
                    "format": image.format
                }
            })
        except Exception as e:
            print(e)
            return jsonify({"error": f"Error processing image: {str(e)}"}), 500
            
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error."""
    return jsonify({"error": "File too large. Maximum size is 16MB"}), 413

@app.errorhandler(400)
def bad_request(e):
    """Handle bad request error."""
    return jsonify({"error": "Bad request"}), 400

# @app.errorhandler(500)
# def internal_error(e):
#     """Handle internal server error."""
#     return jsonify({"error": "Internal server error"}), 500
class LinearClassifier(nn.Module):
    def __init__(self, input_dim):
        super(LinearClassifier, self).__init__()
        self.lin=nn.Linear(input_dim, int(input_dim/2))
        # self.rel=nn.ReLU()
        # self.lin2=nn.Linear(input_dim*2, input_dim)
        self.rel2=nn.ReLU()
        self.lin3=nn.Linear(int(input_dim/2), 1)
        self.act=nn.Sigmoid()
    def forward(self, x):
        X=self.lin(x)
        # X=self.rel(X)
        # X=self.lin2(X)
        X=self.rel2(X)
        X=self.lin3(X)
        X=self.act(X)
        return X
def load_classifier(model_path):
    """Load a PyTorch model from the given path."""
    try:
        model=LinearClassifier(4096)
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        model.eval()  # Set to evaluation mode
        return model
    except Exception as e:
        print(f"Error loading model {model_path}: {str(e)}")
        return None

def load_classifiers(layer):
    """
    Load the classifiers of the given layer.
    Files should be in format: Classifiers/classifier_{name}_{layer}.pt
    Returns a dictionary {name: model}
    """
    classifiers = {}
    classifiers_dir = "Classifiers"
    
    if not os.path.exists(classifiers_dir):
        print(f"Classifiers directory '{classifiers_dir}' does not exist")
        return classifiers
    
    # Get all .pt files in the Classifiers directory
    for filename in os.listdir(classifiers_dir):
        if filename.endswith('.pt'):
            # Check if file matches the expected pattern: classifier_{name}_{layer}.pt
            if filename.startswith('classifier_') and filename.endswith(f'_{layer}.pt'):
                # Extract the name from the filename
                # Remove 'classifier_' prefix and '_{layer}.pt' suffix
                name = filename[11:-len(f'_{layer}.pt')]  # 11 = len('classifier_')
                
                model_path = os.path.join(classifiers_dir, filename)
                classifier = load_classifier(model_path)
                
                if classifier is not None:
                    classifiers[name] = classifier
                    print(f"Loaded classifier: {name} (layer {layer})")
                else:
                    print(f"Failed to load classifier: {name} (layer {layer})")
    
    print(f"Loaded {len(classifiers)} classifiers for layer {layer}")
    return classifiers

def initialize_models():
    """Initialize the models and classifiers."""
    global classifiers, model, processor
    
    print('loading classifiers...')
    classifiers = [load_classifiers(layer) for layer in [0, 16, 27, 28, 29, 30, 31]]
    print('classifiers loaded')
    print('loading model...')
    model, processor = load_model()
    print('model loaded')
    model = get_pyvene_model(model, [0, 16, 27, 28, 29, 30, 31])
    print('model interventioned')

if __name__ == '__main__':
    print("Starting Flask backend...")
    print("Available endpoints:")
    print("  GET  /health - Health check")
    print("  POST /process-image - Process uploaded image")
    print("\nTo test the API, you can use curl:")
    print('curl -X POST -F "image=@your_image.jpg" http://localhost:5000/process-image')
    
    # Initialize models before starting the server
   # initialize_models()
    
    app.run(debug=True, host='0.0.0.0', port=5000)
