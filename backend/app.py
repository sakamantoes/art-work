from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
from datetime import datetime
import uuid
import json
import numpy as np
from config import Config, allowed_file
from utils.image_features import BrushstrokeFeatureExtractor
from model.train_model import FakeArtDetector
import joblib

# Initialize Flask app
app = Flask(__name__)
app.config.from_object(Config)
CORS(app)

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('model', exist_ok=True)
os.makedirs('data', exist_ok=True)

# Initialize components
feature_extractor = BrushstrokeFeatureExtractor()
detector = FakeArtDetector()

# Try to load pre-trained model
try:
    detector.load_model(app.config['MODEL_PATH'], app.config['SCALER_PATH'])
    print("✅ Pre-trained model loaded successfully")
except Exception as e:
    print(f"⚠️ Could not load pre-trained model: {e}")
    print("Using fallback model for predictions")

# Custom JSON encoder to handle numpy types and datetime
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, datetime):
            return obj.isoformat()
        elif hasattr(obj, '__dict__'):
            return obj.__dict__
        return super(NumpyEncoder, self).default(obj)

# Database file path
DB_FILE = 'data/artworks_db.json'

# Ensure database file exists
def init_database():
    if not os.path.exists(DB_FILE):
        with open(DB_FILE, 'w') as f:
            json.dump([], f, indent=2)
        print(f"✅ Created new database file: {DB_FILE}")

# Initialize database on startup
init_database()

def load_artworks():
    """Load artworks from JSON database"""
    try:
        with open(DB_FILE, 'r') as f:
            data = json.load(f)
            print(f"✅ Loaded {len(data) if isinstance(data, list) else 0} artworks from database")
            return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"⚠️ Error loading database: {e}, creating new database")
        return []

def save_artworks(artworks):
    """Save artworks to JSON database"""
    try:
        # Convert all data to serializable format
        serializable_artworks = convert_to_serializable(artworks)
        
        with open(DB_FILE, 'w') as f:
            json.dump(serializable_artworks, f, indent=2, cls=NumpyEncoder)
        
        print(f"✅ Saved {len(artworks)} artworks to database")
        return True
    except Exception as e:
        print(f"❌ Error saving to database: {e}")
        import traceback
        traceback.print_exc()
        return False

# Helper function to convert numpy types to Python native types
def convert_to_serializable(obj):
    """Recursively convert numpy types to Python native types"""
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, datetime):
        return obj.isoformat()
    else:
        return obj

# Routes
@app.route('/')
def home():
    return jsonify({
        'message': 'Fake Art Detection API',
        'version': '1.0.0',
        'endpoints': {
            '/analyze': 'POST - Analyze artwork image',
            '/history': 'GET - Get analysis history',
            '/history/<id>': 'DELETE - Delete specific analysis',
            '/history/bulk': 'DELETE - Delete multiple analyses',
            '/stats': 'GET - Get system statistics',
            '/health': 'GET - Health check',
            '/model/status': 'GET - Check model status',
            '/sample': 'GET - Get sample prediction'
        },
        'database': DB_FILE
    })

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy', 
        'timestamp': datetime.now().isoformat(),
        'database_exists': os.path.exists(DB_FILE),
        'database_size': os.path.getsize(DB_FILE) if os.path.exists(DB_FILE) else 0
    })

@app.route('/analyze', methods=['POST'])
def analyze_artwork():
    """Analyze uploaded artwork image"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': f'File type not allowed. Allowed: {Config.ALLOWED_EXTENSIONS}'}), 400
    
    try:
        # Read file bytes
        file_bytes = file.read()
        print(f"📁 File received: {file.filename} ({len(file_bytes)} bytes)")
        
        # Extract brushstroke features
        print("🔍 Extracting features...")
        features = feature_extractor.extract_features(file_bytes)
        
        # Check if features were extracted successfully
        if not features:
            return jsonify({'error': 'Failed to extract features from image'}), 400
        
        print(f"✅ Features extracted: {len(features)} features")
        
        # Get metadata from form
        metadata = {
            'artist': request.form.get('artist', 'Unknown'),
            'title': request.form.get('title', 'Untitled'),
            'year': request.form.get('year', 'Unknown'),
            'medium': request.form.get('medium', 'Unknown'),
            'uploaded_by': request.form.get('uploaded_by', 'Anonymous'),
            'filename': file.filename
        }
        
        # Prepare feature array for prediction
        feature_names = feature_extractor.feature_names
        feature_values = []
        
        # Ensure all required features are present
        for name in feature_names:
            if name in features:
                feature_values.append(float(features[name]))  # Convert to float
            else:
                print(f"⚠️ Missing feature {name}, using default value 0")
                feature_values.append(0.0)
        
        print(f"📊 Feature values prepared: {feature_values}")
        
        # Predict authenticity
        print("🤖 Making prediction...")
        try:
            if detector.model is None:
                print("⚠️ Model not loaded, using fallback prediction")
                prediction = generate_fallback_prediction(feature_values, features)
                prediction['is_fallback'] = True
            else:
                # Check feature length
                if len(feature_values) != len(detector.feature_names):
                    print(f"⚠️ Feature mismatch: got {len(feature_values)}, expected {len(detector.feature_names)}")
                    print("Using rule-based prediction")
                    prediction = generate_fallback_prediction(feature_values, features)
                    prediction['is_fallback'] = True
                else:
                    prediction = detector.predict(feature_values)
                    prediction['is_fallback'] = False
                    
            print(f"✅ Prediction result: {prediction}")
            
        except Exception as pred_error:
            print(f"⚠️ Model prediction failed: {pred_error}, using fallback")
            prediction = generate_fallback_prediction(feature_values, features)
            prediction['is_fallback'] = True
        
        # Ensure prediction values are floats
        prediction['authenticity_score'] = float(prediction.get('authenticity_score', 0.5))
        prediction['confidence'] = float(prediction.get('confidence', 0.5))
        prediction['is_authentic'] = bool(prediction.get('is_authentic', False))
        
        # Generate analysis result
        analysis_id = str(uuid.uuid4())
        timestamp = datetime.now()
        
        result = {
            'id': analysis_id,
            'timestamp': timestamp.isoformat(),
            'filename': file.filename,
            'metadata': metadata,
            'features': features,
            'prediction': prediction,
            'analysis': {
                'verdict': 'AUTHENTIC' if prediction.get('is_authentic', False) else 'FAKE',
                'score': prediction['authenticity_score'],
                'confidence': prediction['confidence'],
                'anomalies': detect_anomalies(features),
                'recommendation': generate_recommendation(prediction, features),
                'is_fallback': prediction.get('is_fallback', False)
            }
        }
        
        # Convert to serializable format
        serializable_result = convert_to_serializable(result)
        
        # Save to history
        artworks = load_artworks()
        artworks.append(serializable_result)
        
        # Keep only last 100 analyses
        if len(artworks) > 100:
            artworks = artworks[-100:]
            print(f"📊 Database trimmed to last 100 analyses")
        
        # Save to database
        if save_artworks(artworks):
            print(f"💾 Analysis saved to database with ID: {analysis_id}")
            print(f"📈 Total analyses in database: {len(artworks)}")
            
            # Return successful response
            return jsonify({
                'success': True,
                'message': 'Analysis completed successfully',
                'analysis_id': analysis_id,
                'result': serializable_result
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to save analysis to database',
                'analysis': serializable_result
            }), 500
        
    except Exception as e:
        print(f"❌ Error analyzing artwork: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': f'Analysis failed: {str(e)}'
        }), 500

def generate_fallback_prediction(feature_values, features):
    """Generate a fallback prediction when model fails"""
    # Simple rule-based fallback
    score = 0.5  # Default neutral score
    
    # Adjust score based on features
    if 'stroke_direction_consistency' in features:
        score += (float(features['stroke_direction_consistency']) - 0.5) * 0.3
    
    if 'texture_energy' in features:
        score += (float(features['texture_energy']) - 0.5) * 0.2
    
    if 'impasto_level' in features:
        score += (float(features['impasto_level']) - 0.5) * 0.2
    
    if 'edge_sharpness' in features:
        edge_norm = min(float(features['edge_sharpness']) / 100, 1.0)
        score += (edge_norm - 0.5) * 0.3
    
    # Ensure score is between 0 and 1
    score = max(0.0, min(1.0, score))
    
    is_authentic = score > 0.5
    confidence = abs(score - 0.5) * 2  # Convert to confidence
    
    return {
        'is_authentic': bool(is_authentic),
        'authenticity_score': float(score),
        'confidence': float(confidence),
        'top_features': [],
        'is_fallback': True
    }

def detect_anomalies(features):
    """Detect specific anomalies in brushstroke features"""
    anomalies = []
    
    # Check for common forgery indicators
    if features.get('stroke_direction_consistency', 1) < 0.6:
        anomalies.append('Inconsistent brushstroke direction')
    
    if features.get('impasto_level', 0) < 0.3:
        anomalies.append('Low impasto (paint thickness)')
    
    if features.get('edge_sharpness', 100) < 60:
        anomalies.append('Unnaturally soft brushstroke edges')
    
    if features.get('color_variation', 30) > 50:
        anomalies.append('Abnormal color variation')
    
    if features.get('texture_energy', 0.8) < 0.5:
        anomalies.append('Low texture energy')
    
    if features.get('stroke_length_mean', 25) < 15:
        anomalies.append('Unusually short brushstrokes')
    
    return anomalies

def generate_recommendation(prediction, features):
    """Generate recommendation based on analysis"""
    score = prediction.get('authenticity_score', 0.5)
    is_authentic = prediction.get('is_authentic', False)
    
    if is_authentic:
        if score > 0.9:
            return "HIGH CONFIDENCE - Likely authentic. Recommend provenance verification."
        elif score > 0.7:
            return "MODERATE CONFIDENCE - Possibly authentic. Further expert analysis recommended."
        else:
            return "LOW CONFIDENCE - Borderline case. Comprehensive analysis required."
    else:
        if score < 0.3:
            return "HIGH RISK - Strong indications of forgery. Professional authentication required."
        elif score < 0.5:
            return "SUSPICIOUS - Multiple anomalies detected. Recommend comprehensive analysis."
        else:
            return "UNCERTAIN - Some anomalies present. Additional testing recommended."

@app.route('/history', methods=['GET'])
def get_history():
    """Get analysis history"""
    try:
        artworks = load_artworks()
        
        # Apply filters if provided
        artist = request.args.get('artist')
        verdict = request.args.get('verdict')
        limit = int(request.args.get('limit', 20))
        page = int(request.args.get('page', 1))
        
        filtered = artworks
        
        if artist:
            filtered = [a for a in filtered 
                       if a.get('metadata', {}).get('artist', '').lower() == artist.lower()]
        
        if verdict:
            filtered = [a for a in filtered 
                       if a.get('analysis', {}).get('verdict', '').upper() == verdict.upper()]
        
        # Pagination
        total = len(filtered)
        start_idx = (page - 1) * limit
        end_idx = start_idx + limit
        paginated = filtered[start_idx:end_idx]
        
        return jsonify({
            'success': True,
            'count': len(paginated),
            'total': total,
            'page': page,
            'total_pages': (total + limit - 1) // limit,
            'analyses': paginated
        })
        
    except Exception as e:
        print(f"❌ Error fetching history: {e}")
        return jsonify({
            'success': False,
            'error': str(e),
            'analyses': []
        }), 500

@app.route('/history/<analysis_id>', methods=['GET'])
def get_analysis_by_id(analysis_id):
    """Get specific analysis by ID"""
    try:
        artworks = load_artworks()
        analysis = next((a for a in artworks if a.get('id') == analysis_id), None)
        
        if analysis:
            return jsonify({
                'success': True,
                'analysis': analysis
            })
        else:
            return jsonify({
                'success': False,
                'error': f'Analysis with ID {analysis_id} not found'
            }), 404
            
    except Exception as e:
        print(f"❌ Error fetching analysis: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/history/<analysis_id>', methods=['DELETE'])
def delete_analysis(analysis_id):
    """Delete specific analysis by ID"""
    try:
        artworks = load_artworks()
        
        # Find the analysis to delete
        analysis_to_delete = None
        updated_artworks = []
        
        for artwork in artworks:
            if artwork.get('id') == analysis_id:
                analysis_to_delete = artwork
                print(f"🗑️ Found analysis to delete: {analysis_id}")
                print(f"   Title: {artwork.get('metadata', {}).get('title', 'Unknown')}")
                print(f"   Artist: {artwork.get('metadata', {}).get('artist', 'Unknown')}")
            else:
                updated_artworks.append(artwork)
        
        if analysis_to_delete:
            # Also try to delete the associated image file if it exists
            try:
                filename = analysis_to_delete.get('filename') or analysis_to_delete.get('metadata', {}).get('filename')
                if filename:
                    image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    if os.path.exists(image_path):
                        os.remove(image_path)
                        print(f"🗑️ Deleted image file: {filename}")
            except Exception as img_error:
                print(f"⚠️ Could not delete image file: {img_error}")
            
            # Save updated artworks
            if save_artworks(updated_artworks):
                print(f"✅ Analysis {analysis_id} deleted successfully")
                return jsonify({
                    'success': True,
                    'message': f'Analysis {analysis_id} deleted successfully',
                    'deleted_analysis': analysis_to_delete,
                    'remaining_analyses': len(updated_artworks)
                })
            else:
                return jsonify({
                    'success': False,
                    'error': 'Failed to save database after deletion'
                }), 500
        else:
            return jsonify({
                'success': False,
                'error': f'Analysis with ID {analysis_id} not found'
            }), 404
            
    except Exception as e:
        print(f"❌ Error deleting analysis: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/history/bulk', methods=['DELETE'])
def delete_bulk_analyses():
    """Delete multiple analyses at once"""
    try:
        data = request.get_json()
        if not data or 'analysis_ids' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing analysis_ids in request body'
            }), 400
        
        analysis_ids = data['analysis_ids']
        if not isinstance(analysis_ids, list):
            return jsonify({
                'success': False,
                'error': 'analysis_ids must be a list'
            }), 400
        
        artworks = load_artworks()
        initial_count = len(artworks)
        
        # Separate analyses to keep and delete
        analyses_to_keep = []
        analyses_to_delete = []
        
        for artwork in artworks:
            if artwork.get('id') in analysis_ids:
                analyses_to_delete.append(artwork)
            else:
                analyses_to_keep.append(artwork)
        
        # Try to delete associated image files
        deleted_files = []
        for analysis in analyses_to_delete:
            try:
                filename = analysis.get('filename') or analysis.get('metadata', {}).get('filename')
                if filename:
                    image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    if os.path.exists(image_path):
                        os.remove(image_path)
                        deleted_files.append(filename)
            except Exception as img_error:
                print(f"⚠️ Could not delete image file for {analysis.get('id')}: {img_error}")
        
        # Save updated artworks
        if save_artworks(analyses_to_keep):
            deleted_count = len(analyses_to_delete)
            print(f"✅ Deleted {deleted_count} analyses")
            
            if deleted_files:
                print(f"🗑️ Also deleted {len(deleted_files)} image files")
            
            return jsonify({
                'success': True,
                'message': f'Successfully deleted {deleted_count} analyses',
                'deleted_count': deleted_count,
                'remaining_count': len(analyses_to_keep),
                'deleted_files': deleted_files,
                'deleted_analyses': [a.get('id') for a in analyses_to_delete]
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to save database after bulk deletion'
            }), 500
            
    except Exception as e:
        print(f"❌ Error in bulk deletion: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/history/clear', methods=['DELETE'])
def clear_all_history():
    """Clear all analysis history (with confirmation)"""
    try:
        data = request.get_json()
        
        # Require confirmation flag
        if not data or data.get('confirm') != True:
            return jsonify({
                'success': False,
                'error': 'Confirmation required. Send {"confirm": true} in request body',
                'warning': 'This will delete ALL analysis data'
            }), 400
        
        artworks = load_artworks()
        total_analyses = len(artworks)
        
        # Delete all image files
        deleted_files = []
        for artwork in artworks:
            try:
                filename = artwork.get('filename') or artwork.get('metadata', {}).get('filename')
                if filename:
                    image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    if os.path.exists(image_path):
                        os.remove(image_path)
                        deleted_files.append(filename)
            except Exception as img_error:
                print(f"⚠️ Could not delete image file: {img_error}")
        
        # Clear database
        if save_artworks([]):
            print(f"🗑️ Cleared all {total_analyses} analyses from database")
            
            if deleted_files:
                print(f"🗑️ Also deleted {len(deleted_files)} image files")
            
            return jsonify({
                'success': True,
                'message': f'Successfully cleared all {total_analyses} analyses',
                'deleted_analyses': total_analyses,
                'deleted_files_count': len(deleted_files)
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to clear database'
            }), 500
            
    except Exception as e:
        print(f"❌ Error clearing history: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get system statistics"""
    try:
        artworks = load_artworks()
        
        if not artworks:
            return jsonify({
                'success': True,
                'message': 'No analyses yet',
                'total_analyses': 0,
                'database_file': DB_FILE
            })
        
        total = len(artworks)
        authentic = sum(1 for a in artworks if a.get('prediction', {}).get('is_authentic', False))
        fake = total - authentic
        
        # Average scores
        try:
            scores = [a.get('prediction', {}).get('authenticity_score', 0.5) for a in artworks]
            confidences = [a.get('prediction', {}).get('confidence', 0.5) for a in artworks]
            avg_authenticity = sum(scores) / len(scores) if scores else 0.5
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.5
        except:
            avg_authenticity = 0.5
            avg_confidence = 0.5
        
        # Most analyzed artists
        artists = {}
        for a in artworks:
            artist = a.get('metadata', {}).get('artist', 'Unknown')
            artists[artist] = artists.get(artist, 0) + 1
        
        top_artists = sorted(artists.items(), key=lambda x: x[1], reverse=True)[:5]
        
        # Recent activity (today)
        try:
            today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
            recent = len([a for a in artworks 
                         if datetime.fromisoformat(a.get('timestamp', '2000-01-01')) > today])
        except:
            recent = 0
        
        # Database info
        db_size = os.path.getsize(DB_FILE) if os.path.exists(DB_FILE) else 0
        db_modified = datetime.fromtimestamp(os.path.getmtime(DB_FILE)).isoformat() if os.path.exists(DB_FILE) else None
        
        return jsonify({
            'success': True,
            'total_analyses': total,
            'authentic_count': authentic,
            'fake_count': fake,
            'authentic_percentage': (authentic / total * 100) if total > 0 else 0,
            'average_authenticity_score': float(avg_authenticity),
            'average_confidence': float(avg_confidence),
            'top_artists': [{'artist': a[0], 'count': a[1]} for a in top_artists],
            'recent_activity': recent,
            'database_info': {
                'file': DB_FILE,
                'size_bytes': db_size,
                'size_mb': round(db_size / (1024 * 1024), 2) if db_size > 0 else 0,
                'last_modified': db_modified
            }
        })
        
    except Exception as e:
        print(f"❌ Error fetching stats: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/features', methods=['GET'])
def get_features():
    """Get available brushstroke features"""
    return jsonify({
        'success': True,
        'features': feature_extractor.feature_names,
        'description': 'These features are extracted from brushstroke analysis'
    })

@app.route('/model/status', methods=['GET'])
def get_model_status():
    """Get model loading status"""
    model_loaded = detector.model is not None
    scaler_loaded = detector.scaler is not None
    
    return jsonify({
        'success': True,
        'model_loaded': model_loaded,
        'scaler_loaded': scaler_loaded,
        'feature_names': detector.feature_names if hasattr(detector, 'feature_names') else None,
        'num_features': len(detector.feature_names) if detector.feature_names else 0,
        'model_type': type(detector.model).__name__ if detector.model else 'No model loaded',
        'model_path': Config.MODEL_PATH,
        'model_exists': os.path.exists(Config.MODEL_PATH),
        'scaler_exists': os.path.exists(Config.SCALER_PATH)
    })

@app.route('/sample', methods=['GET'])
def get_sample_prediction():
    """Get a sample prediction for testing"""
    # Create sample features
    sample_features = {
        'stroke_length_mean': 25.3,
        'stroke_width_mean': 3.8,
        'stroke_curvature_mean': 0.67,
        'texture_energy': 0.82,
        'texture_entropy': 2.1,
        'contrast': 42.3,
        'homogeneity': 0.71,
        'impasto_level': 0.65,
        'stroke_direction_consistency': 0.85,
        'edge_sharpness': 79.2,
        'color_variation': 34.8,
        'paint_thickness_variance': 13.2
    }
    
    feature_values = [sample_features[name] for name in feature_extractor.feature_names]
    
    try:
        if detector.model is None:
            prediction = generate_fallback_prediction(feature_values, sample_features)
        else:
            prediction = detector.predict(feature_values)
    except Exception as e:
        print(f"⚠️ Sample prediction failed: {e}")
        prediction = generate_fallback_prediction(feature_values, sample_features)
    
    # Create sample result
    sample_result = {
        'id': 'sample_' + str(uuid.uuid4())[:8],
        'timestamp': datetime.now().isoformat(),
        'filename': 'sample_image.jpg',
        'metadata': {
            'artist': 'Sample Artist',
            'title': 'Sample Artwork',
            'year': '2024',
            'medium': 'Oil on Canvas',
            'uploaded_by': 'System'
        },
        'features': sample_features,
        'prediction': convert_to_serializable(prediction),
        'analysis': {
            'verdict': 'AUTHENTIC' if prediction.get('is_authentic', False) else 'FAKE',
            'score': float(prediction.get('authenticity_score', 0.5)),
            'confidence': float(prediction.get('confidence', 0.5)),
            'anomalies': detect_anomalies(sample_features),
            'recommendation': generate_recommendation(prediction, sample_features),
            'is_fallback': prediction.get('is_fallback', False)
        }
    }
    
    return jsonify({
        'success': True,
        'message': 'Sample prediction generated',
        'sample': sample_result
    })

@app.route('/debug/database', methods=['GET'])
def debug_database():
    """Debug endpoint to check database status"""
    try:
        artworks = load_artworks()
        
        # Check file permissions
        db_exists = os.path.exists(DB_FILE)
        db_readable = os.access(DB_FILE, os.R_OK) if db_exists else False
        db_writable = os.access(DB_FILE, os.W_OK) if db_exists else False
        
        return jsonify({
            'success': True,
            'database_file': DB_FILE,
            'exists': db_exists,
            'readable': db_readable,
            'writable': db_writable,
            'size': os.path.getsize(DB_FILE) if db_exists else 0,
            'num_artworks': len(artworks),
            'sample_artwork': artworks[0] if artworks else None,
            'current_directory': os.getcwd(),
            'data_directory_contents': os.listdir('data') if os.path.exists('data') else []
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': str(e.__traceback__)
        }), 500

@app.route('/debug/clear', methods=['POST'])
def clear_database():
    """Clear the database (for testing)"""
    try:
        with open(DB_FILE, 'w') as f:
            json.dump([], f, indent=2)
        
        return jsonify({
            'success': True,
            'message': 'Database cleared successfully'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("🚀 Starting Fake Art Detection API...")
    print("=" * 50)
    print(f"📁 Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"🖼️ Allowed extensions: {app.config['ALLOWED_EXTENSIONS']}")
    print(f"🤖 Model path: {app.config['MODEL_PATH']}")
    print(f"💾 Database file: {DB_FILE}")
    print("=" * 50)
    
    # Check model loading
    try:
        detector.load_model(app.config['MODEL_PATH'], app.config['SCALER_PATH'])
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"⚠️ Model not loaded: {e}")
        print("Using fallback rule-based predictions")
    
    # Check database
    init_database()
    artworks = load_artworks()
    print(f"📊 Database contains {len(artworks)} analyses")
    
    print("\n🌐 API Endpoints:")
    print("  GET    /                   - API information")
    print("  GET    /health             - Health check")
    print("  POST   /analyze            - Analyze artwork")
    print("  GET    /history            - Analysis history")
    print("  GET    /history/<id>       - Get specific analysis")
    print("  DELETE /history/<id>       - Delete specific analysis")
    print("  DELETE /history/bulk       - Delete multiple analyses")
    print("  DELETE /history/clear      - Clear all history")
    print("  GET    /stats              - Statistics")
    print("  GET    /model/status       - Model status")
    print("  GET    /sample             - Sample prediction")
    print("  GET    /debug/database     - Debug database")
    print("\n🔗 API is running at: http://localhost:5000")
    print("=" * 50)
    
    app.run(debug=True, port=5000)