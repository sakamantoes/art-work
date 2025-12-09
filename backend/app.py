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

# Try to load improved model first, fallback to original
detector = None
improved_detector = None

# First try to load improved model
try:
    improved_detector = ImprovedFakeArtDetector()
    improved_detector.load_model('model/improved_fake_art_model.pkl', 'model/improved_scaler.pkl')
    print("✅ Improved model loaded successfully")
except Exception as e:
    print(f"⚠️ Could not load improved model: {e}")
    print("Attempting to train new improved model...")
    try:
        improved_detector = ImprovedFakeArtDetector()
        improved_detector.load_and_train()
        improved_detector.save_model()
        print("✅ New improved model trained and saved successfully")
    except Exception as train_error:
        print(f"⚠️ Failed to train improved model: {train_error}")
        improved_detector = None

# Fallback to original detector if improved fails
if improved_detector is None:
    try:
        detector = FakeArtDetector()
        detector.load_model(app.config['MODEL_PATH'], app.config['SCALER_PATH'])
        print("✅ Original pre-trained model loaded successfully")
    except Exception as e:
        print(f"⚠️ Could not load original model: {e}")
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
        'database': DB_FILE,
        'model_type': 'ImprovedFakeArtDetector' if improved_detector else 'FakeArtDetector' if detector else 'Fallback'
    })

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy', 
        'timestamp': datetime.now().isoformat(),
        'database_exists': os.path.exists(DB_FILE),
        'database_size': os.path.getsize(DB_FILE) if os.path.exists(DB_FILE) else 0,
        'model_type': 'ImprovedFakeArtDetector' if improved_detector else 'FakeArtDetector' if detector else 'Fallback',
        'using_improved_model': improved_detector is not None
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
        
        # Predict authenticity - USING IMPROVED MODEL IF AVAILABLE
        print("🤖 Making prediction...")
        try:
            if improved_detector is not None:
                print("📈 Using improved model with rules...")
                prediction = improved_detector.predict_with_rules(feature_values)
                prediction['is_improved_model'] = True
                
                # Add explanation based on features
                explanation = []
                
                # Check specific features for explanations
                if features.get('impasto_level', 0) > 3.0:
                    explanation.append("High impasto suggests natural oil paint application")
                
                if features.get('stroke_direction_consistency', 0) > 0.8:
                    explanation.append("High stroke consistency indicates master's hand")
                
                if features.get('edge_sharpness', 0) > 1000:
                    explanation.append("Exceptionally sharp edges suggest well-preserved artwork")
                
                if features.get('texture_energy', 1) < 0.1:
                    explanation.append("Low texture energy matches sfumato technique")
                
                if features.get('color_variation', 20) > 50:
                    explanation.append("High color variation indicates rich palette usage")
                
                if len(explanation) == 0:
                    explanation.append("Brushstroke characteristics appear consistent with hand-painted artwork")
                
                prediction['explanation'] = explanation
                
            elif detector is not None:
                print("📊 Using original model...")
                # Check feature length
                if len(feature_values) != len(detector.feature_names):
                    print(f"⚠️ Feature mismatch: got {len(feature_values)}, expected {len(detector.feature_names)}")
                    print("Using improved rule-based prediction")
                    prediction = generate_improved_fallback_prediction(feature_values, features)
                    prediction['is_fallback'] = True
                else:
                    prediction = detector.predict(feature_values)
                    prediction['is_improved_model'] = False
            else:
                print("⚠️ No model loaded, using improved fallback prediction")
                prediction = generate_improved_fallback_prediction(feature_values, features)
                prediction['is_fallback'] = True
                
            print(f"✅ Prediction result: {prediction}")
            
        except Exception as pred_error:
            print(f"⚠️ Model prediction failed: {pred_error}, using improved fallback")
            prediction = generate_improved_fallback_prediction(feature_values, features)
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
                'anomalies': detect_improved_anomalies(features),
                'recommendation': generate_improved_recommendation(prediction, features),
                'is_fallback': prediction.get('is_fallback', False),
                'is_improved_model': prediction.get('is_improved_model', False),
                'explanation': prediction.get('explanation', [])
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

# ================ IMPROVED PREDICTION FUNCTIONS ================

def get_top_features(features):
    """Identify which features contributed most to the decision"""
    top_features = []
    
    impasto = features.get('impasto_level', 0)
    if impasto < 0.3:
        top_features.append('Low impasto (unnaturally thin paint)')
    elif impasto > 0.7:
        top_features.append('Good impasto levels (natural paint thickness)')
    
    edge_sharpness = features.get('edge_sharpness', 0)
    if edge_sharpness > 800:
        top_features.append('Very sharp edges (digital characteristic)')
    elif edge_sharpness < 100:
        top_features.append('Soft edges (natural brushstrokes)')
    
    stroke_width = features.get('stroke_width_mean', 0)
    if stroke_width < 1.0:
        top_features.append('Thin brushstrokes')
    elif stroke_width > 5.0:
        top_features.append('Thick, natural brushstrokes')
    
    texture_energy = features.get('texture_energy', 0)
    if texture_energy < 0.3:
        top_features.append('Low texture energy')
    elif texture_energy > 0.6:
        top_features.append('Good texture energy')
    
    stroke_length = features.get('stroke_length_mean', 0)
    if stroke_length > 500:
        top_features.append('Long brushstrokes')
    elif stroke_length < 50:
        top_features.append('Short brushstrokes')
    
    if len(top_features) > 3:
        top_features = top_features[:3]
    
    return top_features

def generate_improved_fallback_prediction(feature_values, features):
    """IMPROVED fallback prediction - less strict, more accurate"""
    score = 0.6  # Start slightly optimistic (assume authentic unless clear indicators)
    
    print("🔍 Analyzing features for improved prediction...")
    print(f"Features: {features}")
    
    # Normalize some features that might have extreme values
    edge_sharpness = features.get('edge_sharpness', 100)
    stroke_length = features.get('stroke_length_mean', 50)
    stroke_width = features.get('stroke_width_mean', 3.0)
    impasto = features.get('impasto_level', 0.5)
    
    # 1. EDGE SHARPNESS - Digital images have unnaturally sharp edges
    if edge_sharpness > 1500:
        # Very sharp edges - strong digital indicator
        print(f"⚠️ Edge sharpness very high: {edge_sharpness} - likely digital")
        score -= 0.3
    elif edge_sharpness > 800:
        # Moderately sharp
        print(f"⚠️ Edge sharpness high: {edge_sharpness}")
        score -= 0.15
    elif 50 <= edge_sharpness <= 300:
        # Natural range for brushstrokes
        print(f"✅ Edge sharpness in natural range: {edge_sharpness}")
        score += 0.15
    else:
        print(f"ℹ️ Edge sharpness: {edge_sharpness}")
    
    # 2. STROKE WIDTH - Natural paintings have varying stroke widths
    if 2.0 <= stroke_width <= 15.0:
        # Good range for natural brushstrokes
        print(f"✅ Stroke width in natural range: {stroke_width}")
        score += 0.15
    elif stroke_width < 1.0:
        # Too thin - might be digital
        print(f"⚠️ Stroke width very thin: {stroke_width}")
        score -= 0.2
    else:
        print(f"ℹ️ Stroke width: {stroke_width}")
    
    # 3. IMPASTO LEVEL - Paint thickness
    if impasto < 0.2:
        # Very low impasto - strong digital indicator
        print(f"⚠️ Impasto very low: {impasto} - likely digital/print")
        score -= 0.3
    elif impasto < 0.4:
        # Low impasto
        print(f"⚠️ Impasto low: {impasto}")
        score -= 0.1
    elif impasto > 0.6:
        # Good impasto level
        print(f"✅ Good impasto level: {impasto}")
        score += 0.2
    else:
        print(f"ℹ️ Impasto level: {impasto}")
    
    # 4. TEXTURE ENERGY - Natural paintings have texture
    texture_energy = features.get('texture_energy', 0.5)
    if texture_energy < 0.2:
        print(f"⚠️ Very low texture energy: {texture_energy}")
        score -= 0.2
    elif texture_energy > 0.6:
        print(f"✅ Good texture energy: {texture_energy}")
        score += 0.15
    else:
        print(f"ℹ️ Texture energy: {texture_energy}")
    
    # 5. STROKE LENGTH
    if stroke_length > 1000:
        # Unnaturally long strokes
        print(f"⚠️ Stroke length very long: {stroke_length}")
        score -= 0.2
    elif 20 <= stroke_length <= 200:
        # Natural range
        print(f"✅ Stroke length in natural range: {stroke_length}")
        score += 0.1
    else:
        print(f"ℹ️ Stroke length: {stroke_length}")
    
    # 6. STROKE CONSISTENCY
    stroke_consistency = features.get('stroke_direction_consistency', 0.5)
    if stroke_consistency > 0.8:
        print(f"✅ Good stroke consistency: {stroke_consistency}")
        score += 0.1
    elif stroke_consistency < 0.4:
        print(f"⚠️ Low stroke consistency: {stroke_consistency}")
        score -= 0.1
    else:
        print(f"ℹ️ Stroke consistency: {stroke_consistency}")
    
    # 7. COLOR VARIATION
    color_variation = features.get('color_variation', 30)
    if 20 <= color_variation <= 60:
        print(f"✅ Good color variation: {color_variation}")
        score += 0.1
    else:
        print(f"ℹ️ Color variation: {color_variation}")
    
    # Ensure score is between 0 and 1
    score = max(0.0, min(1.0, score))
    
    # Determine if authentic - use 0.55 threshold (slightly above neutral)
    is_authentic = score > 0.55
    
    # Calculate confidence based on distance from 0.5
    confidence = abs(score - 0.5) * 2
    
    # SPECIAL CASE: If we have mixed signals, be more cautious
    # Count positive and negative indicators
    positive_indicators = 0
    negative_indicators = 0
    
    if edge_sharpness > 1500:
        negative_indicators += 2
    elif edge_sharpness > 800:
        negative_indicators += 1
        
    if impasto < 0.2:
        negative_indicators += 2
    elif impasto < 0.4:
        negative_indicators += 1
        
    if stroke_width < 1.0:
        negative_indicators += 1
        
    if texture_energy < 0.2:
        negative_indicators += 1
    elif texture_energy > 0.6:
        positive_indicators += 1
        
    if 2.0 <= stroke_width <= 15.0:
        positive_indicators += 1
        
    if impasto > 0.6:
        positive_indicators += 1
    
    print(f"📊 Positive indicators: {positive_indicators}, Negative indicators: {negative_indicators}")
    
    # Adjust based on indicator balance
    if negative_indicators >= 3:
        # Strong evidence of digital/forgery
        is_authentic = False
        score = max(0.2, score)  # Cap at 0.2 if very fake
        confidence = min(0.9, confidence + 0.2)
    elif positive_indicators >= 3 and negative_indicators <= 1:
        # Good evidence of authenticity
        is_authentic = True
        score = min(0.8, score + 0.1)  # Boost score
        confidence = min(0.9, confidence + 0.1)
    
    print(f"🎯 Final score: {score:.3f}, Authentic: {is_authentic}, Confidence: {confidence:.3f}")
    
    return {
        'is_authentic': bool(is_authentic),
        'authenticity_score': float(score),
        'confidence': float(confidence),
        'top_features': get_top_features(features),
        'is_fallback': True,
        'is_improved_model': False
    }

def detect_improved_anomalies(features):
    """Improved anomaly detection - less strict"""
    anomalies = []
    
    edge_sharpness = features.get('edge_sharpness', 100)
    impasto = features.get('impasto_level', 0.5)
    stroke_width = features.get('stroke_width_mean', 3.0)
    stroke_length = features.get('stroke_length_mean', 50)
    texture_energy = features.get('texture_energy', 0.5)
    
    # Only flag extreme cases
    if edge_sharpness > 1500:
        anomalies.append('Extremely sharp edges (digital image characteristic)')
    elif edge_sharpness > 800:
        anomalies.append('Sharp edges (possible digital processing)')
    
    if impasto < 0.2:
        anomalies.append('Very low paint thickness (digital/print characteristic)')
    elif impasto < 0.3:
        anomalies.append('Low paint thickness')
    
    if stroke_width < 1.0:
        anomalies.append('Very thin brushstrokes')
    
    if stroke_length > 1000:
        anomalies.append('Unusually long brushstrokes')
    elif stroke_length < 10:
        anomalies.append('Unusually short brushstrokes')
    
    if texture_energy < 0.2:
        anomalies.append('Very low texture energy')
    
    # Check for natural characteristics too (positive anomalies)
    if impasto > 0.7:
        anomalies.append('Good paint thickness (natural impasto)')
    
    if 2.0 <= stroke_width <= 15.0:
        anomalies.append('Natural brushstroke width variation')
    
    if 50 <= edge_sharpness <= 300:
        anomalies.append('Natural brushstroke edges')
    
    return anomalies

def generate_improved_recommendation(prediction, features):
    """Improved recommendation generation"""
    score = prediction.get('authenticity_score', 0.5)
    is_authentic = prediction.get('is_authentic', False)
    
    edge_sharpness = features.get('edge_sharpness', 100)
    impasto = features.get('impasto_level', 0.5)
    
    # Check for strong digital indicators
    if edge_sharpness > 1500 and impasto < 0.2:
        return "HIGH RISK OF DIGITAL REPRODUCTION - Extremely sharp edges and very low paint thickness indicate digital image or print."
    
    if edge_sharpness > 1000:
        return "MODERATE RISK - Sharp edges suggest possible digital processing. Physical examination recommended."
    
    if is_authentic:
        if score > 0.8:
            return "HIGH CONFIDENCE - Likely authentic artwork. Recommend provenance verification for complete authentication."
        elif score > 0.65:
            return "MODERATE CONFIDENCE - Appears authentic. Further analysis recommended for confirmation."
        elif score > 0.55:
            return "LOW CONFIDENCE - Possibly authentic but inconclusive. Comprehensive analysis recommended."
        else:
            return "VERY LOW CONFIDENCE - Questionable authenticity despite authentic classification."
    else:
        if score < 0.3:
            return "HIGH RISK - Strong indications of forgery or reproduction. Professional authentication strongly recommended."
        elif score < 0.45:
            return "MODERATE RISK - Multiple suspicious characteristics detected. Likely reproduction or heavily processed image."
        else:
            return "UNCERTAIN - Some anomalies present but not definitive. Additional testing and expert review recommended."

# ================ END OF IMPROVED FUNCTIONS ================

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
        
        # Model info
        using_improved = any(a.get('prediction', {}).get('is_improved_model', False) for a in artworks[-10:]) if artworks else False
        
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
            'using_improved_model': using_improved,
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
    model_loaded = improved_detector is not None or detector is not None
    
    return jsonify({
        'success': True,
        'model_loaded': model_loaded,
        'using_improved_model': improved_detector is not None,
        'feature_names': feature_extractor.feature_names,
        'num_features': len(feature_extractor.feature_names),
        'model_type': 'ImprovedFakeArtDetector' if improved_detector else 'FakeArtDetector' if detector else 'No model loaded',
        'model_path': 'model/improved_fake_art_model.pkl' if improved_detector else Config.MODEL_PATH,
        'model_exists': os.path.exists('model/improved_fake_art_model.pkl') if improved_detector else os.path.exists(Config.MODEL_PATH),
        'description': 'Improved model with rule-based explanations' if improved_detector else 'Original model'
    })

@app.route('/sample', methods=['GET'])
def get_sample_prediction():
    """Get a sample prediction for testing"""
    # Create sample features for a LIKELY AUTHENTIC painting
    sample_features = {
        'stroke_length_mean': 45.3,  # Natural range
        'stroke_width_mean': 4.2,    # Natural range
        'stroke_curvature_mean': 0.72,
        'texture_energy': 0.68,      # Good texture
        'texture_entropy': 2.5,
        'contrast': 85.3,            # Natural contrast
        'homogeneity': 0.65,
        'impasto_level': 0.58,       # Moderate impasto
        'stroke_direction_consistency': 0.78,  # Good consistency
        'edge_sharpness': 185.2,     # Natural edges
        'color_variation': 42.8,     # Natural variation
        'paint_thickness_variance': 18.2
    }
    
    feature_values = [sample_features[name] for name in feature_extractor.feature_names]
    
    try:
        if improved_detector is not None:
            prediction = improved_detector.predict_with_rules(feature_values)
            prediction['is_improved_model'] = True
        elif detector is not None:
            prediction = detector.predict(feature_values)
            prediction['is_improved_model'] = False
        else:
            prediction = generate_improved_fallback_prediction(feature_values, sample_features)
    except Exception as e:
        print(f"⚠️ Sample prediction failed: {e}")
        prediction = generate_improved_fallback_prediction(feature_values, sample_features)
    
    # Add explanation for sample
    if improved_detector is not None:
        explanation = [
            "Natural brushstroke width variation consistent with hand-painted artwork",
            "Good impasto level indicates proper paint application",
            "Edge sharpness within natural range for oil paintings"
        ]
        prediction['explanation'] = explanation
    
    # Create sample result
    sample_result = {
        'id': 'sample_' + str(uuid.uuid4())[:8],
        'timestamp': datetime.now().isoformat(),
        'filename': 'sample_authentic.jpg',
        'metadata': {
            'artist': 'Leonardo da Vinci',
            'title': 'Mona Lisa',
            'year': '1503-1505',
            'medium': 'Oil on poplar panel',
            'uploaded_by': 'System'
        },
        'features': sample_features,
        'prediction': convert_to_serializable(prediction),
        'analysis': {
            'verdict': 'AUTHENTIC' if prediction.get('is_authentic', False) else 'FAKE',
            'score': float(prediction.get('authenticity_score', 0.5)),
            'confidence': float(prediction.get('confidence', 0.5)),
            'anomalies': detect_improved_anomalies(sample_features),
            'recommendation': generate_improved_recommendation(prediction, sample_features),
            'is_fallback': prediction.get('is_fallback', False),
            'is_improved_model': prediction.get('is_improved_model', False),
            'explanation': prediction.get('explanation', [])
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

# Add this new endpoint to serve uploaded images
@app.route('/uploads/<filename>', methods=['GET'])
def get_uploaded_image(filename):
    """Serve uploaded images"""
    try:
        return send_from_directory(app.config['UPLOAD_FOLDER'], filename)
    except Exception as e:
        print(f"❌ Error serving image {filename}: {e}")
        return jsonify({'error': 'Image not found'}), 404

if __name__ == '__main__':
    print("🚀 Starting IMPROVED Fake Art Detection API...")
    print("=" * 50)
    print(f"📁 Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"🖼️ Allowed extensions: {app.config['ALLOWED_EXTENSIONS']}")
    print(f"🤖 Model path: {app.config['MODEL_PATH']}")
    print(f"💾 Database file: {DB_FILE}")
    print("=" * 50)
    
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
    print("  GET    /uploads/<filename> - Get uploaded image")
    print("  GET    /debug/database     - Debug database")
    print("\n🔗 API is running at: http://localhost:5000")
    print("=" * 50)
    
    app.run(debug=True, port=5000)