import os
from datetime import timedelta

class Config:
    # Flask settings
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'fake-art-detection-secret-key-2024'
    
    # Upload settings
    UPLOAD_FOLDER = 'uploads'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    
    # Allowed file extensions
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
    
    # Model paths
    MODEL_PATH = 'model/fake_art_detector.pkl'
    SCALER_PATH = 'model/scaler.pkl'
    
    # Dataset paths
    DATASET_PATH = 'data/artwork_dataset.csv'
    SAMPLE_IMAGES_DIR = 'data/sample_images'
    
    # Analysis settings
    BRUSHSTROKE_FEATURES = [
        'stroke_length_mean', 'stroke_width_mean', 'stroke_curvature_mean',
        'texture_energy', 'texture_entropy', 'contrast', 'homogeneity',
        'impasto_level', 'stroke_direction_consistency', 'edge_sharpness',
        'color_variation', 'paint_thickness_variance'
    ]
    
    # Create directories if they don't exist
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs('model', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    os.makedirs(SAMPLE_IMAGES_DIR, exist_ok=True)

def allowed_file(filename):
    """Check if the file has an allowed extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS