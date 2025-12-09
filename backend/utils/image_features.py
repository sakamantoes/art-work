import cv2
import numpy as np
from skimage import feature, filters, measure
from skimage.feature import graycomatrix, graycoprops
import joblib
from PIL import Image
import io

class BrushstrokeFeatureExtractor:
    def __init__(self):
        self.feature_names = [
            'stroke_length_mean', 'stroke_width_mean', 'stroke_curvature_mean',
            'texture_energy', 'texture_entropy', 'contrast', 'homogeneity',
            'impasto_level', 'stroke_direction_consistency', 'edge_sharpness',
            'color_variation', 'paint_thickness_variance'
        ]
    
    def extract_features(self, image_bytes):
        """Extract brushstroke features from image"""
        try:
            # Convert bytes to numpy array
            image = Image.open(io.BytesIO(image_bytes))
            image_np = np.array(image.convert('RGB'))
            
            # Convert to grayscale for some features
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
            
            features = {}
            
            # 1. Edge detection for stroke analysis
            edges = cv2.Canny(gray, 50, 150)
            
            # 2. Stroke length and width estimation
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                lengths = [cv2.arcLength(cnt, True) for cnt in contours]
                features['stroke_length_mean'] = np.mean(lengths) if lengths else 0
                
                # Approximate stroke width
                areas = [cv2.contourArea(cnt) for cnt in contours]
                perimeters = [cv2.arcLength(cnt, True) for cnt in contours]
                widths = [area/perimeter if perimeter > 0 else 0 for area, perimeter in zip(areas, perimeters)]
                features['stroke_width_mean'] = np.mean(widths) if widths else 0
                
                # Stroke curvature
                curvatures = []
                for cnt in contours:
                    if len(cnt) > 4:
                        # Approximate curvature
                        curvature = self._calculate_curvature(cnt)
                        curvatures.append(curvature)
                features['stroke_curvature_mean'] = np.mean(curvatures) if curvatures else 0
            else:
                features['stroke_length_mean'] = 0
                features['stroke_width_mean'] = 0
                features['stroke_curvature_mean'] = 0
            
            # 3. Texture analysis using GLCM
            glcm = graycomatrix(gray, distances=[1], angles=[0], symmetric=True, normed=True)
            features['texture_energy'] = graycoprops(glcm, 'energy')[0, 0]
            features['texture_entropy'] = self._calculate_entropy(gray)
            features['contrast'] = graycoprops(glcm, 'contrast')[0, 0]
            features['homogeneity'] = graycoprops(glcm, 'homogeneity')[0, 0]
            
            # 4. Impasto level (paint thickness) - estimated from local variance
            features['impasto_level'] = np.var(cv2.GaussianBlur(gray, (5, 5), 0)) / 1000
            
            # 5. Stroke direction consistency using gradient orientation
            gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            orientation = np.arctan2(np.abs(gy), np.abs(gx))
            features['stroke_direction_consistency'] = 1.0 - (np.std(orientation) / np.pi)
            
            # 6. Edge sharpness
            features['edge_sharpness'] = np.mean(cv2.Laplacian(gray, cv2.CV_64F).var())
            
            # 7. Color variation
            features['color_variation'] = np.std(image_np, axis=(0, 1)).mean()
            
            # 8. Paint thickness variance (simulated)
            features['paint_thickness_variance'] = np.var(cv2.resize(gray, (50, 50))) / 100
            
            return features
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            # Return default values
            return {name: 0 for name in self.feature_names}
    
    def _calculate_curvature(self, contour):
        """Calculate approximate curvature of a contour"""
        if len(contour) < 5:
            return 0
        # Simple curvature estimation
        curvature = []
        for i in range(1, len(contour) - 1):
            dx1 = contour[i][0][0] - contour[i-1][0][0]
            dy1 = contour[i][0][1] - contour[i-1][0][1]
            dx2 = contour[i+1][0][0] - contour[i][0][0]
            dy2 = contour[i+1][0][1] - contour[i][0][1]
            
            dot = dx1*dx2 + dy1*dy2
            norm1 = np.sqrt(dx1*dx1 + dy1*dy1)
            norm2 = np.sqrt(dx2*dx2 + dy2*dy2)
            
            if norm1 > 0 and norm2 > 0:
                cos_angle = dot / (norm1 * norm2)
                curvature.append(np.arccos(np.clip(cos_angle, -1, 1)))
        
        return np.mean(curvature) if curvature else 0
    
    def _calculate_entropy(self, image):
        """Calculate image entropy"""
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        hist = hist / hist.sum()
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        return entropy