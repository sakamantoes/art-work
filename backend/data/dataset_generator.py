import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
import json
from pathlib import Path

class BalancedArtworkDatasetGenerator:
    def __init__(self, output_csv='data/balanced_artwork_dataset.csv', num_samples=500):
        # Convert to absolute path
        base_dir = Path(__file__).parent.parent
        self.output_csv = str(base_dir / output_csv)
        self.num_samples = num_samples
        self.artists = ['Van Gogh', 'Rembrandt', 'Picasso', 'Monet', 'Vermeer', 'Leonardo da Vinci', 'Michelangelo', 'Caravaggio']
        self.styles = ['Impressionism', 'Baroque', 'Cubism', 'Renaissance', 'Expressionism', 'Realism', 'Surrealism']
        
    def generate_authentic_features(self):
        """Generate realistic features for AUTHENTIC artworks"""
        np.random.seed(hash(str(datetime.now())) % 2**32)
        
        # Authentic artwork features - consistent patterns
        features = {
            'stroke_length_mean': np.random.normal(35.5, 8.2),  # Moderate stroke length
            'stroke_width_mean': np.random.normal(4.5, 1.2),    # Natural brush thickness
            'stroke_curvature_mean': np.random.normal(0.72, 0.12),  # Organic curves
            'texture_energy': np.random.normal(0.78, 0.10),     # Good texture energy
            'texture_entropy': np.random.normal(2.8, 0.5),      # Moderate entropy
            'contrast': np.random.normal(58.2, 12.7),           # Good contrast
            'homogeneity': np.random.normal(0.68, 0.12),        # Moderate homogeneity
            'impasto_level': np.random.normal(0.72, 0.15),      # Good paint thickness
            'stroke_direction_consistency': np.random.normal(0.82, 0.09),  # Consistent strokes
            'edge_sharpness': np.random.normal(68.5, 8.3),      # Natural edges
            'color_variation': np.random.normal(42.8, 6.2),     # Balanced color variation
            'paint_thickness_variance': np.random.normal(15.3, 3.8)  # Natural variation
        }
        
        # Ensure positive values
        for key in features:
            features[key] = max(0.01, features[key])
            
        return features
    
    def generate_fake_features(self):
        """Generate features for FAKE/FORGERY artworks"""
        np.random.seed(hash(str(datetime.now())) % 2**32)
        
        # Fake artwork features - inconsistent patterns
        features = {
            'stroke_length_mean': np.random.normal(12.2, 5.7),  # Short, inconsistent strokes
            'stroke_width_mean': np.random.normal(2.1, 1.1),    # Too thin or thick
            'stroke_curvature_mean': np.random.normal(0.35, 0.25),  # Mechanical curves
            'texture_energy': np.random.normal(0.42, 0.18),     # Low texture energy
            'texture_entropy': np.random.normal(3.9, 0.7),      # High entropy (inconsistent)
            'contrast': np.random.normal(22.7, 10.3),           # Poor contrast
            'homogeneity': np.random.normal(0.41, 0.22),        # Low homogeneity
            'impasto_level': np.random.normal(0.28, 0.18),      # Low paint thickness
            'stroke_direction_consistency': np.random.normal(0.51, 0.24),  # Inconsistent strokes
            'edge_sharpness': np.random.normal(52.2, 18.8),     # Very sharp or blurry edges
            'color_variation': np.random.normal(58.6, 15.3),    # Too much color variation
            'paint_thickness_variance': np.random.normal(28.7, 12.9)  # Uneven thickness
        }
        
        # Ensure positive values
        for key in features:
            features[key] = max(0.01, features[key])
            
        return features
    
    def generate_metadata(self, artist=None):
        """Generate artwork metadata"""
        if artist is None:
            artist = np.random.choice(self.artists)
        
        year = np.random.randint(1500, 2023)
        style = np.random.choice(self.styles)
        
        # Sample titles based on artist
        title_dict = {
            'Van Gogh': ['Starry Night', 'Sunflowers', 'Wheat Field with Cypresses', 'The Potato Eaters'],
            'Rembrandt': ['The Night Watch', 'The Anatomy Lesson', 'Self-Portrait', 'The Storm on the Sea of Galilee'],
            'Picasso': ['Guernica', 'Les Demoiselles d\'Avignon', 'The Weeping Woman', 'Blue Nude'],
            'Monet': ['Water Lilies', 'Impression, Sunrise', 'The Japanese Bridge', 'Rouen Cathedral Series'],
            'Vermeer': ['Girl with a Pearl Earring', 'The Milkmaid', 'View of Delft', 'The Art of Painting'],
            'Leonardo da Vinci': ['Mona Lisa', 'The Last Supper', 'Vitruvian Man', 'Lady with an Ermine'],
            'Michelangelo': ['The Creation of Adam', 'David', 'Pietà', 'The Last Judgment'],
            'Caravaggio': ['The Calling of St Matthew', 'Judith Beheading Holofernes', 'Basket of Fruit', 'The Crucifixion of St Peter']
        }
        
        title = np.random.choice(title_dict.get(artist, ['Untitled', 'Composition', 'Study']))
        
        return {
            'artist': artist,
            'title': title,
            'style': style,
            'year': str(year),
            'medium': np.random.choice(['Oil on Canvas', 'Acrylic on Canvas', 'Watercolor', 'Tempera', 'Mixed Media']),
            'uploaded_by': np.random.choice(['Art Institute', 'Private Collector', 'Museum', 'Gallery', 'Researcher']),
            'filename': f'{artist.lower().replace(" ", "_")}_{title.lower().replace(" ", "_")}.jpg'
        }
    
    def generate_analysis_result(self, is_authentic, features, metadata):
        """Generate analysis result with verdict"""
        if is_authentic:
            authenticity_score = np.random.normal(0.85, 0.08)
            confidence = np.random.normal(0.88, 0.07)
            verdict = 'AUTHENTIC'
            
            # Common authentic anomalies
            anomalies = []
            if features['edge_sharpness'] < 60:
                anomalies.append('Slightly soft edges')
            if features['impasto_level'] < 0.5:
                anomalies.append('Light paint application')
            if features['stroke_direction_consistency'] < 0.7:
                anomalies.append('Minor stroke inconsistencies')
                
            recommendation = "HIGH CONFIDENCE - Likely authentic. Minor variations within expected range."
        else:
            authenticity_score = np.random.normal(0.25, 0.12)
            confidence = np.random.normal(0.72, 0.15)
            verdict = 'FAKE'
            
            # Common forgery anomalies
            anomalies = []
            if features['stroke_direction_consistency'] < 0.6:
                anomalies.append('Inconsistent brushstroke direction')
            if features['impasto_level'] < 0.3:
                anomalies.append('Unnaturally flat paint surface')
            if features['texture_energy'] < 0.5:
                anomalies.append('Low texture energy')
            if features['edge_sharpness'] > 90 or features['edge_sharpness'] < 40:
                anomalies.append('Abnormal edge characteristics')
            if features['color_variation'] > 55:
                anomalies.append('Excessive color variation')
                
            recommendation = "HIGH RISK - Multiple forgery indicators detected. Professional authentication required."
        
        # Ensure scores are within bounds
        authenticity_score = max(0.01, min(0.99, authenticity_score))
        confidence = max(0.5, min(0.99, confidence))
        
        return {
            'verdict': verdict,
            'score': float(authenticity_score),
            'confidence': float(confidence),
            'anomalies': anomalies,
            'recommendation': recommendation
        }
    
    def generate_dataset(self):
        """Generate complete balanced dataset"""
        data = []
        
        print(f"Generating {self.num_samples} balanced artwork samples...")
        
        # Ensure 50% authentic, 50% fake
        num_authentic = self.num_samples // 2
        num_fake = self.num_samples - num_authentic
        
        # Generate authentic samples
        for i in range(num_authentic):
            is_authentic = True
            artist = np.random.choice(self.artists)
            metadata = self.generate_metadata(artist)
            features = self.generate_authentic_features()
            analysis = self.generate_analysis_result(is_authentic, features, metadata)
            
            sample = {
                'id': f'auth_{i:06d}_{int(datetime.now().timestamp())}',
                'timestamp': datetime.now().isoformat(),
                'filename': metadata['filename'],
                'metadata': metadata,
                'features': features,
                'prediction': {
                    'is_authentic': True,
                    'authenticity_score': analysis['score'],
                    'confidence': analysis['confidence'],
                    'top_features': ['stroke_direction_consistency', 'impasto_level', 'texture_energy']
                },
                'analysis': analysis
            }
            
            data.append(sample)
            
            if (i + 1) % 50 == 0:
                print(f"Generated {i + 1} authentic samples...")
        
        # Generate fake samples
        for i in range(num_fake):
            is_authentic = False
            artist = np.random.choice(self.artists)
            metadata = self.generate_metadata(artist)
            features = self.generate_fake_features()
            analysis = self.generate_analysis_result(is_authentic, features, metadata)
            
            sample = {
                'id': f'fake_{i:06d}_{int(datetime.now().timestamp())}',
                'timestamp': datetime.now().isoformat(),
                'filename': metadata['filename'],
                'metadata': metadata,
                'features': features,
                'prediction': {
                    'is_authentic': False,
                    'authenticity_score': analysis['score'],
                    'confidence': analysis['confidence'],
                    'top_features': ['stroke_direction_consistency', 'impasto_level', 'texture_energy']
                },
                'analysis': analysis
            }
            
            data.append(sample)
            
            if (i + 1) % 50 == 0:
                print(f"Generated {i + 1} fake samples...")
        
        # Shuffle the data
        np.random.shuffle(data)
        
        # Create output directory
        output_dir = Path(self.output_csv).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save to JSON (matching your backend format)
        json_data = data
        
        # Save as JSON file
        with open(self.output_csv.replace('.csv', '.json'), 'w') as f:
            json.dump(json_data, f, indent=2)
        
        print(f"JSON dataset saved to {self.output_csv.replace('.csv', '.json')}")
        
        # Also create CSV for analysis
        flat_data = []
        for item in data:
            flat_item = {
                'id': item['id'],
                'timestamp': item['timestamp'],
                'filename': item['filename'],
                'artist': item['metadata']['artist'],
                'title': item['metadata']['title'],
                'year': item['metadata']['year'],
                'medium': item['metadata']['medium'],
                'is_authentic': 1 if item['prediction']['is_authentic'] else 0,
                'authenticity_score': item['prediction']['authenticity_score'],
                'confidence': item['prediction']['confidence'],
                'verdict': item['analysis']['verdict'],
                **item['features']
            }
            flat_data.append(flat_item)
        
        df = pd.DataFrame(flat_data)
        df.to_csv(self.output_csv, index=False)
        print(f"CSV dataset saved to {self.output_csv}")
        
        return data

def main():
    generator = BalancedArtworkDatasetGenerator(num_samples=100)  # Generate 100 samples
    try:
        dataset = generator.generate_dataset()
        
        print(f"\n{'='*50}")
        print("BALANCED DATASET GENERATION COMPLETE")
        print(f"{'='*50}")
        
        # Count authentic vs fake
        authentic_count = sum(1 for item in dataset if item['prediction']['is_authentic'])
        fake_count = len(dataset) - authentic_count
        
        print(f"Total samples: {len(dataset)}")
        print(f"Authentic samples: {authentic_count} ({authentic_count/len(dataset)*100:.1f}%)")
        print(f"Fake samples: {fake_count} ({fake_count/len(dataset)*100:.1f}%)")
        
        print(f"\n{'='*50}")
        print("SAMPLE DATA (first 5 items)")
        print(f"{'='*50}")
        for i, item in enumerate(dataset[:5]):
            print(f"\nItem {i+1}:")
            print(f"  Artist: {item['metadata']['artist']}")
            print(f"  Title: {item['metadata']['title']}")
            print(f"  Authentic: {item['prediction']['is_authentic']}")
            print(f"  Score: {item['prediction']['authenticity_score']:.2f}")
            print(f"  Verdict: {item['analysis']['verdict']}")
            print(f"  Anomalies: {len(item['analysis']['anomalies'])} detected")
            
    except Exception as e:
        print(f"\n❌ Error generating dataset: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()