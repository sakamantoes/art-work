import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class FakeArtDetector:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.feature_importance = None
        
    def load_data(self, csv_path):
        """Load and prepare dataset"""
        df = pd.read_csv(csv_path)
        
        # Features (brushstroke characteristics)
        feature_columns = [
            'stroke_length_mean', 'stroke_width_mean', 'stroke_curvature_mean',
            'texture_energy', 'texture_entropy', 'contrast', 'homogeneity',
            'impasto_level', 'stroke_direction_consistency', 'edge_sharpness',
            'color_variation', 'paint_thickness_variance'
        ]
        
        # Ensure all feature columns exist
        missing_cols = [col for col in feature_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns in dataset: {missing_cols}")
        
        X = df[feature_columns].values
        y = df['is_authentic'].values
        
        self.feature_names = feature_columns
        return X, y, df
    
    def create_neural_network(self):
        """Create a neural network using sklearn MLP"""
        return MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            alpha=0.0001,
            batch_size='auto',
            learning_rate='adaptive',
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        )
    
    def train_ensemble_model(self, X_train, y_train, use_voting=True):
        """Train an ensemble of models"""
        print("Training ensemble model...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if use_voting:
            # Create individual models for voting classifier
            rf = RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
            
            gb = GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
            
            svm = SVC(
                C=1.0,
                kernel='rbf',
                probability=True,
                random_state=42
            )
            
            mlp = self.create_neural_network()
            
            # Create voting classifier
            self.model = VotingClassifier(
                estimators=[
                    ('rf', rf),
                    ('gb', gb),
                    ('svm', svm),
                    ('mlp', mlp)
                ],
                voting='soft',
                weights=[2, 2, 1, 1]
            )
            
            print("Training voting classifier ensemble...")
            self.model.fit(X_train_scaled, y_train)
            
            # Get feature importance from Random Forest
            rf.fit(X_train_scaled, y_train)
            self.feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': rf.feature_importances_
            }).sort_values('importance', ascending=False)
            
        else:
            # Train individual models and select best
            models = {
                'rf': RandomForestClassifier(n_estimators=200, random_state=42),
                'gb': GradientBoostingClassifier(n_estimators=150, random_state=42),
                'svm': SVC(probability=True, random_state=42),
                'mlp': self.create_neural_network(),
                'logistic': LogisticRegression(max_iter=1000, random_state=42)
            }
            
            best_model = None
            best_score = 0
            
            for name, model in models.items():
                print(f"\nTraining {name}...")
                
                # Cross-validation
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
                print(f"{name} CV Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
                
                # Train on full training set
                model.fit(X_train_scaled, y_train)
                
                if cv_scores.mean() > best_score:
                    best_score = cv_scores.mean()
                    best_model = model
            
            self.model = best_model
            print(f"\nSelected best model: {type(best_model).__name__} with CV accuracy: {best_score:.3f}")
        
        return self.model
    
    def tune_hyperparameters(self, X_train, y_train):
        """Tune hyperparameters for Random Forest"""
        print("\nTuning hyperparameters...")
        
        X_train_scaled = self.scaler.transform(X_train)
        
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        rf = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(
            rf, 
            param_grid, 
            cv=5, 
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train_scaled, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.3f}")
        
        self.model = grid_search.best_estimator_
        return self.model
    
    def evaluate_model(self, X_test, y_test, plot=True):
        """Evaluate model performance"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        X_test_scaled = self.scaler.transform(X_test)
        
        # Predictions
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        print("\n" + "="*60)
        print("MODEL EVALUATION METRICS")
        print("="*60)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Fake', 'Authentic']))
        
        if plot:
            self.plot_confusion_matrix(y_test, y_pred)
            if self.feature_importance is not None:
                self.plot_feature_importance()
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Fake', 'Authentic'],
                   yticklabels=['Fake', 'Authentic'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self, top_n=10):
        """Plot feature importance"""
        if self.feature_importance is None:
            print("No feature importance available")
            return
        
        plt.figure(figsize=(10, 6))
        top_features = self.feature_importance.head(top_n)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Most Important Features')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, model_path='fake_art_model.pkl', scaler_path='scaler.pkl'):
        """Save trained model and scaler"""
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        print(f"\nModel saved to {model_path}")
        print(f"Scaler saved to {scaler_path}")
        
        # Save feature importance
        if self.feature_importance is not None:
            self.feature_importance.to_csv('feature_importance.csv', index=False)
            print("Feature importance saved to feature_importance.csv")
    
    def load_model(self, model_path='fake_art_model.pkl', scaler_path='scaler.pkl'):
        """Load trained model and scaler"""
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        print("Model and scaler loaded successfully")
        
        # Try to load feature importance
        try:
            self.feature_importance = pd.read_csv('feature_importance.csv')
            print("Feature importance loaded")
        except:
            self.feature_importance = None
    
    def predict(self, features):
        """Predict authenticity from features"""
        if self.model is None:
            raise ValueError("Model not loaded!")
        
        if len(features) != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {len(features)}")
        
        features_scaled = self.scaler.transform([features])
        
        # Get prediction and probability
        prediction = self.model.predict(features_scaled)[0]
        
        # Handle models that might not have predict_proba
        try:
            probability = self.model.predict_proba(features_scaled)[0][1]
        except:
            # For some models, use decision function
            if hasattr(self.model, 'decision_function'):
                decision = self.model.decision_function(features_scaled)[0]
                probability = 1 / (1 + np.exp(-decision))
            else:
                probability = 1.0 if prediction == 1 else 0.0
        
        # Calculate confidence based on probability
        confidence = probability if prediction == 1 else (1 - probability)
        
        # Get top contributing features
        top_features = self.get_top_contributing_features(features)
        
        return {
            'is_authentic': bool(prediction),
            'authenticity_score': float(probability),
            'confidence': float(confidence),
            'top_features': top_features
        }
    
    def get_top_contributing_features(self, features, top_n=3):
        """Get top contributing features for the prediction"""
        if self.feature_importance is None:
            return []
        
        # Normalize features
        features_scaled = self.scaler.transform([features])[0]
        
        # Calculate contribution as importance * scaled feature value
        contributions = []
        for i, (feature, importance) in enumerate(zip(self.feature_names, 
                                                     self.feature_importance['importance'])):
            contributions.append({
                'feature': feature,
                'value': features[i],
                'scaled_value': features_scaled[i],
                'contribution': importance * abs(features_scaled[i])
            })
        
        # Sort by contribution
        contributions.sort(key=lambda x: x['contribution'], reverse=True)
        
        return contributions[:top_n]
    
    def generate_report(self, X_test, y_test):
        """Generate detailed evaluation report"""
        results = self.evaluate_model(X_test, y_test, plot=False)
        
        report = {
            'model_type': type(self.model).__name__,
            'metrics': {
                'accuracy': results['accuracy'],
                'precision': results['precision'],
                'recall': results['recall'],
                'f1_score': results['f1_score'],
                'roc_auc': results['roc_auc']
            },
            'feature_count': len(self.feature_names),
            'feature_names': self.feature_names
        }
        
        if self.feature_importance is not None:
            report['top_features'] = self.feature_importance.head(5).to_dict('records')
        
        return report

def main():
    # Initialize detector
    detector = FakeArtDetector()
    
    # Load data
    print("Loading dataset...")
    try:
        X, y, df = detector.load_data('../data/artwork_dataset.csv')
    except FileNotFoundError:
        print("Dataset not found. Please generate the dataset first.")
        print("Run: python data/dataset_generator.py")
        return
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nDataset Statistics:")
    print(f"Total samples: {len(X)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Authentic samples: {y.sum()} ({y.mean():.2%})")
    print(f"Fake samples: {len(y) - y.sum()} ({1 - y.mean():.2%})")
    
    # Train model (using voting classifier ensemble)
    detector.train_ensemble_model(X_train, y_train, use_voting=True)
    
    # Optional: Tune hyperparameters
    tune_choice = input("\nDo you want to tune hyperparameters? (y/n): ").lower()
    if tune_choice == 'y':
        detector.tune_hyperparameters(X_train, y_train)
    
    # Evaluate model
    print("\n" + "="*60)
    print("FINAL MODEL EVALUATION")
    print("="*60)
    metrics = detector.evaluate_model(X_test, y_test)
    
    # Save model
    detector.save_model('fake_art_model.pkl', 'scaler.pkl')
    
    # Test with sample predictions
    print("\n" + "="*60)
    print("SAMPLE PREDICTIONS")
    print("="*60)
    
    # Test a few samples
    for i in range(min(3, len(X_test))):
        sample_features = X_test[i]
        true_label = y_test[i]
        
        prediction = detector.predict(sample_features)
        
        print(f"\nSample {i+1}:")
        print(f"True label: {'Authentic' if true_label else 'Fake'}")
        print(f"Prediction: {'Authentic' if prediction['is_authentic'] else 'Fake'}")
        print(f"Authenticity Score: {prediction['authenticity_score']:.3f}")
        print(f"Confidence: {prediction['confidence']:.3f}")
        
        if prediction['top_features']:
            print("Top contributing features:")
            for feat in prediction['top_features']:
                print(f"  - {feat['feature']}: {feat['value']:.3f}")
    
    # Generate and save report
    print("\n" + "="*60)
    print("GENERATING FINAL REPORT")
    print("="*60)
    
    report = detector.generate_report(X_test, y_test)
    
    # Save report to JSON
    import json
    with open('model_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print("Model report saved to model_report.json")
    
    return detector

def quick_test():
    """Quick test function for development"""
    print("Running quick test...")
    
    # Create a small synthetic dataset for testing
    np.random.seed(42)
    n_samples = 100
    n_features = 12
    
    # Generate synthetic data
    X = np.random.randn(n_samples, n_features)
    # Make authentic samples have higher values for some features
    X[:n_samples//2, [0, 1, 4, 7]] += 1.5  # Authentic samples
    y = np.array([1] * (n_samples//2) + [0] * (n_samples//2))
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create and train detector
    detector = FakeArtDetector()
    detector.feature_names = [f'feature_{i}' for i in range(n_features)]
    
    # Train simple model
    detector.model = RandomForestClassifier(n_estimators=50, random_state=42)
    detector.scaler.fit(X_train)
    X_train_scaled = detector.scaler.transform(X_train)
    detector.model.fit(X_train_scaled, y_train)
    
    # Test prediction
    test_features = X_test[0]
    prediction = detector.predict(test_features)
    
    print(f"\nQuick test results:")
    print(f"Prediction: {'Authentic' if prediction['is_authentic'] else 'Fake'}")
    print(f"Score: {prediction['authenticity_score']:.3f}")
    print(f"Confidence: {prediction['confidence']:.3f}")
    
    return detector

if __name__ == "__main__":
    print("FAKE ART DETECTION MODEL TRAINING")
    print("="*60)
    
    # Check if dataset exists
    import os
    if not os.path.exists('../data/artwork_dataset.csv'):
        print("Dataset not found. Running quick test instead...")
        detector = quick_test()
    else:
        detector = main()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("="*60)