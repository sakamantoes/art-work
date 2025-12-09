import os
from datetime import timedelta

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'fake-art-detection-secret-key-2024'
    UPLOAD_FOLDER = 'uploads'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tiff', 'bmp'}
    
    # Model paths
    MODEL_PATH = 'model/fake_art_cnn.pkl'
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

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS