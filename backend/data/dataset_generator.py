import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
import json
from pathlib import Path

class ArtworkDatasetGenerator:
    def __init__(self, output_csv='data/artwork_dataset.csv', num_samples=500):
        # Convert to absolute path
        base_dir = Path(__file__).parent.parent
        self.output_csv = str(base_dir / output_csv)
        self.num_samples = num_samples
        self.artists = ['Van Gogh', 'Rembrandt', 'Picasso', 'Monet', 'Vermeer']
        self.styles = ['Impressionism', 'Baroque', 'Cubism', 'Renaissance', 'Expressionism']
        
    def generate_brushstroke_features(self, is_authentic=True):
        """Generate realistic brushstroke features for authentic vs fake artworks"""
        np.random.seed(hash(str(datetime.now())) % 2**32)
        
        if is_authentic:
            # Authentic artwork features
            features = {
                'stroke_length_mean': np.random.normal(25.5, 5.2),
                'stroke_width_mean': np.random.normal(3.8, 0.9),
                'stroke_curvature_mean': np.random.normal(0.65, 0.15),
                'texture_energy': np.random.normal(0.85, 0.08),
                'texture_entropy': np.random.normal(2.1, 0.3),
                'contrast': np.random.normal(45.2, 8.7),
                'homogeneity': np.random.normal(0.72, 0.1),
                'impasto_level': np.random.normal(0.68, 0.12),
                'stroke_direction_consistency': np.random.normal(0.88, 0.07),
                'edge_sharpness': np.random.normal(82.5, 6.3),
                'color_variation': np.random.normal(35.8, 4.2),
                'paint_thickness_variance': np.random.normal(12.3, 2.8)
            }
        else:
            # Fake/forgery features
            features = {
                'stroke_length_mean': np.random.normal(18.2, 8.7),
                'stroke_width_mean': np.random.normal(2.9, 1.4),
                'stroke_curvature_mean': np.random.normal(0.41, 0.22),
                'texture_energy': np.random.normal(0.62, 0.15),
                'texture_entropy': np.random.normal(2.9, 0.4),
                'contrast': np.random.normal(28.7, 12.3),
                'homogeneity': np.random.normal(0.51, 0.18),
                'impasto_level': np.random.normal(0.32, 0.21),
                'stroke_direction_consistency': np.random.normal(0.61, 0.19),
                'edge_sharpness': np.random.normal(64.2, 15.8),
                'color_variation': np.random.normal(45.6, 10.3),
                'paint_thickness_variance': np.random.normal(23.7, 8.9)
            }
        
        # Add some noise
        for key in features:
            current_value = features[key]
            scale = abs(current_value * 0.05)
            if scale < 0.001:
                scale = 0.001
            features[key] = max(0.01, current_value + np.random.normal(0, scale))
            
        return features
    
    def generate_metadata(self):
        """Generate artwork metadata"""
        year = np.random.randint(1500, 2023)
        artist = np.random.choice(self.artists)
        style = np.random.choice(self.styles)
        
        return {
            'artist': artist,
            'style': style,
            'year_created': year,
            'medium': np.random.choice(['Oil on Canvas', 'Acrylic', 'Watercolor', 'Tempera']),
            'dimensions': f"{np.random.randint(30, 200)}x{np.random.randint(40, 250)} cm",
            'provenance': 'Gallery' if np.random.random() > 0.5 else 'Private Collection'
        }
    
    def generate_dataset(self):
        """Generate complete dataset"""
        data = []
        
        print(f"Generating {self.num_samples} artwork samples...")
        
        for i in range(self.num_samples):
            is_authentic = np.random.random() > 0.35  # 65% authentic, 35% fake
            
            # Generate features
            features = self.generate_brushstroke_features(is_authentic)
            
            # Generate metadata
            metadata = self.generate_metadata()
            
            # Create sample
            sample = {
                'id': f'ART_{i:06d}',
                'is_authentic': 1 if is_authentic else 0,
                'authenticity_score': np.random.normal(0.85, 0.1) if is_authentic else np.random.normal(0.35, 0.2),
                'confidence': np.random.normal(0.92, 0.05) if is_authentic else np.random.normal(0.65, 0.15),
                **features,
                **metadata,
                'image_path': f'sample_images/artwork_{i:04d}.jpg',
                'analysis_date': datetime.now().strftime('%Y-%m-%d'),
                'notes': 'Genuine masterpiece' if is_authentic else 'Suspected forgery - brushstroke anomalies detected'
            }
            
            # Ensure authenticity score is between 0 and 1
            sample['authenticity_score'] = max(0.01, min(0.99, sample['authenticity_score']))
            sample['confidence'] = max(0.5, min(0.99, sample['confidence']))
            
            data.append(sample)
            
            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1} samples...")
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Create directories if they don't exist
        output_dir = Path(self.output_csv).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save to CSV
        df.to_csv(self.output_csv, index=False)
        print(f"Dataset saved to {self.output_csv}")
        
        # Also save as JSON for frontend
        base_dir = Path(__file__).parent.parent.parent
        json_path = base_dir / 'frontend' / 'src' / 'data' / 'artworks.json'
        json_path.parent.mkdir(parents=True, exist_ok=True)
        
        json_data = df.to_dict('records')
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        print(f"JSON data saved to {json_path}")
        
        return df

def main():
    generator = ArtworkDatasetGenerator(num_samples=500)
    try:
        dataset = generator.generate_dataset()
        print(f"\n{'='*50}")
        print("DATASET GENERATION COMPLETE")
        print(f"{'='*50}")
        print(f"Total samples: {len(dataset)}")
        print(f"Authentic samples: {dataset['is_authentic'].sum()}")
        print(f"Fake samples: {len(dataset) - dataset['is_authentic'].sum()}")
        print(f"Authentic ratio: {(dataset['is_authentic'].sum() / len(dataset) * 100):.1f}%")
        
        print(f"\n{'='*50}")
        print("DATASET PREVIEW (first 3 rows)")
        print(f"{'='*50}")
        print(dataset.head(3).to_string())
        
        print(f"\n{'='*50}")
        print("COLUMNS IN DATASET")
        print(f"{'='*50}")
        for i, col in enumerate(dataset.columns, 1):
            print(f"{i:2}. {col}")
            
    except Exception as e:
        print(f"\n❌ Error generating dataset: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()