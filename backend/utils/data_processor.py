import os
import json
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import cv2
from skimage import feature, filters, measure
from skimage.feature import graycomatrix, graycoprops
from PIL import Image
import io
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    """
    Data processing pipeline for fake art detection system.
    Handles data loading, preprocessing, feature engineering, and dataset management.
    """
    
    def __init__(self, data_dir: str = 'data'):
        self.data_dir = data_dir
        self.processed_dir = os.path.join(data_dir, 'processed')
        self.features_dir = os.path.join(data_dir, 'features')
        self.samples_dir = os.path.join(data_dir, 'samples')
        
        # Create directories if they don't exist
        os.makedirs(self.processed_dir, exist_ok=True)
        os.makedirs(self.features_dir, exist_ok=True)
        os.makedirs(self.samples_dir, exist_ok=True)
        
        # Define feature names
        self.feature_names = [
            'stroke_length_mean', 'stroke_width_mean', 'stroke_curvature_mean',
            'texture_energy', 'texture_entropy', 'contrast', 'homogeneity',
            'impasto_level', 'stroke_direction_consistency', 'edge_sharpness',
            'color_variation', 'paint_thickness_variance',
            'stroke_density', 'stroke_complexity', 'gradient_magnitude',
            'laplacian_variance', 'gabor_energy', 'haralick_correlation'
        ]
        
        # Artist style profiles (for generating synthetic data)
        self.artist_profiles = {
            'Van Gogh': {
                'stroke_length_mean': (22, 30),
                'stroke_width_mean': (3.5, 4.5),
                'stroke_curvature_mean': (0.6, 0.8),
                'texture_energy': (0.8, 0.95),
                'impasto_level': (0.6, 0.8),
                'stroke_direction_consistency': (0.85, 0.95)
            },
            'Rembrandt': {
                'stroke_length_mean': (18, 25),
                'stroke_width_mean': (2.8, 3.8),
                'stroke_curvature_mean': (0.4, 0.6),
                'texture_energy': (0.7, 0.85),
                'impasto_level': (0.4, 0.6),
                'stroke_direction_consistency': (0.75, 0.85)
            },
            'Picasso': {
                'stroke_length_mean': (25, 35),
                'stroke_width_mean': (4.0, 5.0),
                'stroke_curvature_mean': (0.3, 0.5),
                'texture_energy': (0.6, 0.8),
                'impasto_level': (0.3, 0.5),
                'stroke_direction_consistency': (0.65, 0.75)
            },
            'Monet': {
                'stroke_length_mean': (15, 22),
                'stroke_width_mean': (2.5, 3.5),
                'stroke_curvature_mean': (0.5, 0.7),
                'texture_energy': (0.75, 0.9),
                'impasto_level': (0.5, 0.7),
                'stroke_direction_consistency': (0.8, 0.9)
            }
        }
    
    def load_dataset(self, csv_path: str = None) -> pd.DataFrame:
        """
        Load and validate dataset from CSV file.
        
        Args:
            csv_path: Path to CSV file. If None, uses default path.
            
        Returns:
            pandas.DataFrame: Loaded and validated dataset.
        """
        if csv_path is None:
            csv_path = os.path.join(self.data_dir, 'artwork_dataset.csv')
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Dataset file not found: {csv_path}")
        
        print(f"Loading dataset from {csv_path}...")
        df = pd.read_csv(csv_path)
        
        # Validate required columns
        required_cols = ['id', 'is_authentic', 'artist', 'title']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Dataset missing required columns: {missing_cols}")
        
        print(f"Dataset loaded: {len(df)} samples")
        print(f"Authentic samples: {df['is_authentic'].sum()} ({df['is_authentic'].mean():.1%})")
        
        # Check for missing values
        missing_values = df.isnull().sum().sum()
        if missing_values > 0:
            print(f"Warning: Dataset has {missing_values} missing values")
            # Fill missing values with column means for numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        
        return df
    
    def preprocess_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess features for model training.
        
        Args:
            df: Input DataFrame with features.
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Features (X) and labels (y).
        """
        # Extract feature columns
        feature_cols = [col for col in self.feature_names if col in df.columns]
        
        if not feature_cols:
            raise ValueError("No feature columns found in dataset")
        
        # Extract features and labels
        X = df[feature_cols].values
        y = df['is_authentic'].values
        
        print(f"Extracted {len(feature_cols)} features from dataset")
        print(f"Feature matrix shape: {X.shape}")
        print(f"Label vector shape: {y.shape}")
        
        return X, y, feature_cols
    
    def extract_features_from_image(self, image_bytes: bytes) -> Dict[str, float]:
        """
        Extract brushstroke features from image bytes.
        
        Args:
            image_bytes: Image data as bytes.
            
        Returns:
            Dict[str, float]: Extracted features.
        """
        try:
            # Convert bytes to numpy array
            image = Image.open(io.BytesIO(image_bytes))
            
            # Ensure image is in RGB mode
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            image_np = np.array(image)
            
            # Resize if too large for processing
            max_size = 2000
            h, w = image_np.shape[:2]
            if max(h, w) > max_size:
                scale = max_size / max(h, w)
                new_h, new_w = int(h * scale), int(w * scale)
                image_np = cv2.resize(image_np, (new_w, new_h))
            
            # Convert to grayscale for some features
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
            
            features = {}
            
            # 1. Edge detection and contour analysis
            edges = self._detect_edges(gray)
            contours = self._extract_contours(edges)
            
            if contours:
                # Stroke morphology features
                features.update(self._calculate_stroke_morphology(contours))
            else:
                # Default values if no contours found
                features.update({
                    'stroke_length_mean': 0,
                    'stroke_width_mean': 0,
                    'stroke_curvature_mean': 0,
                    'stroke_density': 0,
                    'stroke_complexity': 0
                })
            
            # 2. Texture features
            features.update(self._calculate_texture_features(gray))
            
            # 3. Color features
            features.update(self._calculate_color_features(image_np))
            
            # 4. Gradient and edge features
            features.update(self._calculate_gradient_features(gray))
            
            # 5. Advanced texture features
            features.update(self._calculate_advanced_texture_features(gray))
            
            # Ensure all features are present
            for feature_name in self.feature_names:
                if feature_name not in features:
                    features[feature_name] = 0.0
            
            return features
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            # Return default values
            return {name: 0.0 for name in self.feature_names}
    
    def _detect_edges(self, gray_image: np.ndarray) -> np.ndarray:
        """Detect edges using multiple methods and combine results."""
        # Canny edge detection
        edges_canny = cv2.Canny(gray_image, 30, 100)
        
        # Sobel edge detection
        sobel_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        edges_sobel = np.sqrt(sobel_x**2 + sobel_y**2)
        edges_sobel = np.uint8(edges_sobel / edges_sobel.max() * 255)
        
        # Laplacian edge detection
        laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
        edges_laplacian = np.uint8(np.absolute(laplacian))
        
        # Combine edges (weighted average)
        edges_combined = cv2.addWeighted(edges_canny, 0.5, edges_sobel, 0.3, 0)
        edges_combined = cv2.addWeighted(edges_combined, 0.7, edges_laplacian, 0.3, 0)
        
        return edges_combined
    
    def _extract_contours(self, edges: np.ndarray) -> List:
        """Extract contours from edge image."""
        # Apply threshold
        _, thresh = cv2.threshold(edges, 50, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter small contours (noise)
        min_contour_length = 10
        filtered_contours = [cnt for cnt in contours if cv2.arcLength(cnt, True) > min_contour_length]
        
        return filtered_contours
    
    def _calculate_stroke_morphology(self, contours: List) -> Dict[str, float]:
        """Calculate stroke morphology features from contours."""
        if not contours:
            return {}
        
        lengths = []
        widths = []
        curvatures = []
        complexities = []
        
        for contour in contours:
            # Calculate contour length
            length = cv2.arcLength(contour, True)
            lengths.append(length)
            
            # Approximate contour to calculate complexity
            epsilon = 0.01 * length
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Calculate complexity as ratio of original to approximated perimeter
            approx_length = cv2.arcLength(approx, True)
            complexity = length / max(approx_length, 1)
            complexities.append(complexity)
            
            # Calculate average width (area / length approximation)
            area = cv2.contourArea(contour)
            width = area / max(length, 1)
            widths.append(width)
            
            # Calculate curvature (using derivative approximation)
            if len(contour) > 10:
                curvature = self._calculate_contour_curvature(contour)
                curvatures.append(curvature)
        
        return {
            'stroke_length_mean': np.mean(lengths) if lengths else 0,
            'stroke_width_mean': np.mean(widths) if widths else 0,
            'stroke_curvature_mean': np.mean(curvatures) if curvatures else 0,
            'stroke_density': len(contours) / 1000,  # Normalized density
            'stroke_complexity': np.mean(complexities) if complexities else 0
        }
    
    def _calculate_contour_curvature(self, contour: np.ndarray) -> float:
        """Calculate average curvature of a contour."""
        if len(contour) < 10:
            return 0
        
        # Reshape contour
        points = contour.reshape(-1, 2)
        
        # Calculate curvature using three-point method
        curvatures = []
        for i in range(1, len(points) - 1):
            p1 = points[i-1]
            p2 = points[i]
            p3 = points[i+1]
            
            # Calculate vectors
            v1 = p1 - p2
            v2 = p3 - p2
            
            # Calculate angle between vectors
            dot_product = np.dot(v1, v2)
            norm_v1 = np.linalg.norm(v1)
            norm_v2 = np.linalg.norm(v2)
            
            if norm_v1 > 0 and norm_v2 > 0:
                cos_angle = dot_product / (norm_v1 * norm_v2)
                # Clamp to avoid numerical issues
                cos_angle = np.clip(cos_angle, -1, 1)
                angle = np.arccos(cos_angle)
                curvatures.append(angle)
        
        return np.mean(curvatures) if curvatures else 0
    
    def _calculate_texture_features(self, gray_image: np.ndarray) -> Dict[str, float]:
        """Calculate texture features using GLCM."""
        # Normalize image for GLCM
        gray_norm = cv2.normalize(gray_image, None, 0, 255, cv2.NORM_MINMAX)
        gray_norm = gray_norm.astype(np.uint8)
        
        # Calculate GLCM
        distances = [1, 2, 3]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        glcm = graycomatrix(gray_norm, distances=distances, angles=angles, symmetric=True, normed=True)
        
        # Calculate texture properties
        properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
        texture_features = {}
        
        for prop in properties:
            values = graycoprops(glcm, prop)
            texture_features[f'texture_{prop}'] = float(np.mean(values))
        
        # Calculate entropy separately
        hist = cv2.calcHist([gray_norm], [0], None, [256], [0, 256])
        hist = hist / hist.sum()
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        texture_features['texture_entropy'] = float(entropy)
        
        # Rename for consistency with feature names
        return {
            'texture_energy': texture_features.get('texture_energy', 0),
            'texture_entropy': texture_features.get('texture_entropy', 0),
            'contrast': texture_features.get('texture_contrast', 0),
            'homogeneity': texture_features.get('texture_homogeneity', 0),
            'haralick_correlation': texture_features.get('texture_correlation', 0)
        }
    
    def _calculate_color_features(self, rgb_image: np.ndarray) -> Dict[str, float]:
        """Calculate color-based features."""
        # Convert to different color spaces
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
        
        features = {}
        
        # Color variation in RGB
        color_variation = np.std(rgb_image, axis=(0, 1)).mean()
        features['color_variation'] = float(color_variation)
        
        # Impasto level (simulated from local color variation)
        blurred = cv2.GaussianBlur(rgb_image, (5, 5), 0)
        diff = np.abs(rgb_image - blurred)
        impasto_level = np.mean(diff) / 255.0
        features['impasto_level'] = float(impasto_level)
        
        # Paint thickness variance (simulated)
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        local_var = cv2.resize(gray, (50, 50))
        paint_thickness_variance = np.var(local_var) / 100.0
        features['paint_thickness_variance'] = float(paint_thickness_variance)
        
        # Color consistency in HSV space
        hue_std = np.std(hsv[:,:,0])
        features['color_consistency'] = float(1.0 / (1.0 + hue_std))
        
        return features
    
    def _calculate_gradient_features(self, gray_image: np.ndarray) -> Dict[str, float]:
        """Calculate gradient-based features."""
        # Calculate gradients
        gx = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        
        # Gradient magnitude
        gradient_magnitude = np.sqrt(gx**2 + gy**2)
        features = {
            'gradient_magnitude': float(np.mean(gradient_magnitude))
        }
        
        # Stroke direction consistency
        orientation = np.arctan2(np.abs(gy), np.abs(gx))
        orientation_std = np.std(orientation)
        stroke_direction_consistency = 1.0 / (1.0 + orientation_std)
        features['stroke_direction_consistency'] = float(stroke_direction_consistency)
        
        # Edge sharpness using Laplacian
        laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
        features['edge_sharpness'] = float(np.var(laplacian))
        features['laplacian_variance'] = float(np.var(laplacian))
        
        return features
    
    def _calculate_advanced_texture_features(self, gray_image: np.ndarray) -> Dict[str, float]:
        """Calculate advanced texture features."""
        features = {}
        
        # Gabor filter energy
        try:
            gabor_real, gabor_imag = filters.gabor(gray_image, frequency=0.1)
            gabor_energy = np.sqrt(gabor_real**2 + gabor_imag**2)
            features['gabor_energy'] = float(np.mean(gabor_energy))
        except:
            features['gabor_energy'] = 0.0
        
        # Local binary patterns
        try:
            radius = 3
            n_points = 8 * radius
            lbp = feature.local_binary_pattern(gray_image, n_points, radius, method='uniform')
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))
            lbp_hist = lbp_hist.astype("float")
            lbp_hist /= (lbp_hist.sum() + 1e-10)
            features['lbp_entropy'] = float(-np.sum(lbp_hist * np.log2(lbp_hist + 1e-10)))
        except:
            features['lbp_entropy'] = 0.0
        
        return features
    
    def create_train_test_split(self, X: np.ndarray, y: np.ndarray, 
                               test_size: float = 0.2, 
                               random_state: int = 42) -> Tuple:
        """
        Create train-test split while maintaining class distribution.
        
        Args:
            X: Feature matrix.
            y: Label vector.
            test_size: Proportion of test samples.
            random_state: Random seed for reproducibility.
            
        Returns:
            Tuple: X_train, X_test, y_train, y_test
        """
        from sklearn.model_selection import train_test_split
        
        return train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=y
        )
    
    def augment_dataset(self, df: pd.DataFrame, n_augmented: int = 1000) -> pd.DataFrame:
        """
        Create augmented dataset by applying transformations to existing samples.
        
        Args:
            df: Original dataset.
            n_augmented: Number of augmented samples to create.
            
        Returns:
            pandas.DataFrame: Augmented dataset.
        """
        print(f"Creating {n_augmented} augmented samples...")
        
        augmented_samples = []
        
        # For each original sample, create multiple augmented versions
        for _, row in df.iterrows():
            if len(augmented_samples) >= n_augmented:
                break
            
            # Create 5 augmented versions per original sample
            for i in range(5):
                if len(augmented_samples) >= n_augmented:
                    break
                
                # Create augmented sample
                augmented_row = row.copy()
                
                # Add random noise to features (simulating different brushstroke variations)
                noise_factor = 0.1  # 10% noise
                
                for feature_name in self.feature_names:
                    if feature_name in augmented_row:
                        original_value = augmented_row[feature_name]
                        if isinstance(original_value, (int, float)):
                            noise = np.random.normal(0, original_value * noise_factor)
                            augmented_row[feature_name] = original_value + noise
                
                # Add small variations to authenticity score
                if 'authenticity_score' in augmented_row:
                    original_score = augmented_row['authenticity_score']
                    noise = np.random.normal(0, 0.05)
                    augmented_row['authenticity_score'] = np.clip(original_score + noise, 0, 1)
                
                # Update ID
                augmented_row['id'] = f"{augmented_row['id']}_aug_{i}"
                
                augmented_samples.append(augmented_row)
        
        # Create augmented DataFrame
        augmented_df = pd.DataFrame(augmented_samples)
        
        # Combine with original
        combined_df = pd.concat([df, augmented_df], ignore_index=True)
        
        print(f"Dataset augmented: {len(combined_df)} total samples")
        print(f"Original: {len(df)}, Augmented: {len(augmented_df)}")
        
        return combined_df
    
    def save_features(self, features: Dict[str, float], filename: str):
        """
        Save extracted features to file.
        
        Args:
            features: Dictionary of features.
            filename: Output filename.
        """
        filepath = os.path.join(self.features_dir, filename)
        
        with open(filepath, 'wb') as f:
            pickle.dump(features, f)
        
        print(f"Features saved to {filepath}")
    
    def load_features(self, filename: str) -> Dict[str, float]:
        """
        Load features from file.
        
        Args:
            filename: Input filename.
            
        Returns:
            Dict[str, float]: Loaded features.
        """
        filepath = os.path.join(self.features_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Features file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            features = pickle.load(f)
        
        return features
    
    def create_feature_importance_report(self, df: pd.DataFrame, 
                                        model_features: List[str] = None) -> Dict:
        """
        Create a report on feature importance and correlations.
        
        Args:
            df: Dataset DataFrame.
            model_features: List of features used in the model.
            
        Returns:
            Dict: Feature importance and correlation report.
        """
        if model_features is None:
            model_features = [col for col in self.feature_names if col in df.columns]
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'total_features': len(model_features),
            'features': {}
        }
        
        # Calculate basic statistics for each feature
        for feature in model_features:
            if feature in df.columns:
                feature_data = df[feature]
                report['features'][feature] = {
                    'mean': float(feature_data.mean()),
                    'std': float(feature_data.std()),
                    'min': float(feature_data.min()),
                    'max': float(feature_data.max()),
                    'correlation_with_target': float(
                        df[[feature, 'is_authentic']].corr().iloc[0, 1]
                        if 'is_authentic' in df.columns else 0
                    )
                }
        
        # Calculate feature correlations
        feature_df = df[model_features]
        correlation_matrix = feature_df.corr().values
        
        report['correlation_matrix'] = correlation_matrix.tolist()
        report['highly_correlated_features'] = []
        
        # Identify highly correlated features (|r| > 0.8)
        for i in range(len(model_features)):
            for j in range(i+1, len(model_features)):
                corr = abs(correlation_matrix[i, j])
                if corr > 0.8:
                    report['highly_correlated_features'].append({
                        'feature1': model_features[i],
                        'feature2': model_features[j],
                        'correlation': float(corr)
                    })
        
        return report
    
    def normalize_features(self, X: np.ndarray, method: str = 'standard') -> np.ndarray:
        """
        Normalize features using specified method.
        
        Args:
            X: Feature matrix.
            method: Normalization method ('standard', 'minmax', or 'robust').
            
        Returns:
            np.ndarray: Normalized feature matrix.
        """
        from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        X_normalized = scaler.fit_transform(X)
        
        # Save scaler for later use
        scaler_path = os.path.join(self.processed_dir, f'{method}_scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        
        print(f"Features normalized using {method} scaling")
        print(f"Scaler saved to {scaler_path}")
        
        return X_normalized
    
    def detect_outliers(self, df: pd.DataFrame, feature_cols: List[str] = None) -> pd.DataFrame:
        """
        Detect outliers in the dataset using IQR method.
        
        Args:
            df: Input DataFrame.
            feature_cols: List of feature columns to check.
            
        Returns:
            pandas.DataFrame: DataFrame with outlier information.
        """
        if feature_cols is None:
            feature_cols = [col for col in self.feature_names if col in df.columns]
        
        outlier_info = []
        
        for feature in feature_cols:
            if feature in df.columns:
                Q1 = df[feature].quantile(0.25)
                Q3 = df[feature].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = df[(df[feature] < lower_bound) | (df[feature] > upper_bound)]
                
                if len(outliers) > 0:
                    outlier_info.append({
                        'feature': feature,
                        'n_outliers': len(outliers),
                        'lower_bound': float(lower_bound),
                        'upper_bound': float(upper_bound),
                        'outlier_ids': outliers['id'].tolist() if 'id' in df.columns else []
                    })
        
        # Create outlier report
        outlier_df = pd.DataFrame(outlier_info)
        
        if len(outlier_df) > 0:
            print(f"Found outliers in {len(outlier_df)} features")
            total_outliers = sum(outlier_df['n_outliers'])
            print(f"Total outlier instances: {total_outliers}")
        else:
            print("No outliers detected")
        
        return outlier_df
    
    def export_dataset_for_training(self, df: pd.DataFrame, 
                                   output_path: str = None) -> str:
        """
        Export processed dataset for model training.
        
        Args:
            df: Processed DataFrame.
            output_path: Output file path.
            
        Returns:
            str: Path to exported file.
        """
        if output_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = os.path.join(self.processed_dir, f'training_dataset_{timestamp}.csv')
        
        # Select relevant columns
        feature_cols = [col for col in self.feature_names if col in df.columns]
        metadata_cols = ['id', 'is_authentic', 'artist', 'title', 'year', 'medium']
        
        # Keep only columns that exist
        export_cols = []
        for col in metadata_cols + feature_cols:
            if col in df.columns:
                export_cols.append(col)
        
        # Create export DataFrame
        export_df = df[export_cols].copy()
        
        # Save to CSV
        export_df.to_csv(output_path, index=False)
        
        print(f"Dataset exported for training: {output_path}")
        print(f"Features exported: {len(feature_cols)}")
        print(f"Samples exported: {len(export_df)}")
        
        return output_path


# Example usage
if __name__ == "__main__":
    # Initialize data processor
    processor = DataProcessor()
    
    # Load dataset
    try:
        df = processor.load_dataset()
        
        # Extract features for model training
        X, y, feature_cols = processor.preprocess_features(df)
        print(f"Features extracted: {feature_cols}")
        
        # Create train-test split
        X_train, X_test, y_train, y_test = processor.create_train_test_split(X, y)
        print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        
        # Normalize features
        X_train_norm = processor.normalize_features(X_train, method='standard')
        X_test_norm = processor.normalize_features(X_test, method='standard')
        
        # Detect outliers
        outliers = processor.detect_outliers(df, feature_cols)
        
        # Create feature importance report
        report = processor.create_feature_importance_report(df, feature_cols)
        
        # Export dataset for training
        export_path = processor.export_dataset_for_training(df)
        
        print("\nData processing pipeline completed successfully!")
        
    except Exception as e:
        print(f"Error in data processing pipeline: {e}")