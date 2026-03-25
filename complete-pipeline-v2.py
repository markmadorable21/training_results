#!/usr/bin/env python3
"""
Complete Eggplant Quality Classification Pipeline
Features: Curvature (threshold-based), Shape, Color, Texture, Defects
Models: XGBoost, Random Forest, Decision Tree, KNN, SVM, Stacking Ensemble, Voting Ensemble

Classes: Super Class, Class I, Class II, Defective
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

# XGBoost
import xgboost as xgb

# Feature extraction
from scipy.spatial import distance
from scipy import stats
from scipy.spatial.distance import euclidean
from scipy.fft import fft
from scipy.signal import find_peaks
from skimage.morphology import skeletonize
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import gabor
from skimage.measure import shannon_entropy
from skimage import exposure
from scipy.stats import skew, kurtosis

# Try importing optional libraries
try:
    from sklearn.cluster import KMeans
except:
    KMeans = None

try:
    from scipy.interpolate import CubicSpline
except:
    CubicSpline = None

# ============================================================================
# 1. FEATURE EXTRACTION FUNCTIONS
# ============================================================================

def calculate_straightness_from_polygon(points):
    """
    Calculate straightness score from polygon points.
    Score range: 0.0 to 1.0 (higher = straighter)
    Based on the curvature testing script methodology.
    
    Args:
        points: Nx2 array of polygon points
        
    Returns:
        float: Straightness score (higher = straighter)
    """
    if len(points) < 3:
        return 0.5
    
    try:
        # Calculate chord length (straight line between furthest points)
        dist_matrix = distance.cdist(points, points, 'euclidean')
        chord_len = np.max(dist_matrix)
        
        # Calculate perimeter (approximating the curve)
        perimeter = 0
        for i in range(len(points)):
            perimeter += np.linalg.norm(points[i] - points[(i + 1) % len(points)])
        
        arc_len = perimeter / 2
        
        # Straightness = chord length / arc length
        # 1.0 = perfectly straight, < 1.0 = curved
        if arc_len > 0:
            return chord_len / arc_len
        else:
            return 0.5
    except:
        return 0.5

def get_quality_class_from_curvature(score, thresholds=None):
    """
    Determine quality class based on curvature score thresholds.
    
    Args:
        score: Straightness score (0.0 to 1.0)
        thresholds: Dictionary with class thresholds
        
    Returns:
        str: Quality class name
    """
    if thresholds is None:
        # Default thresholds based on curvature testing script
        thresholds = {
            'Super Class': 0.813,
            'Class I': 0.781,
            'Class II': 0.701
        }
    
    if score >= thresholds['Super Class']:
        return 'Super Class'
    elif score >= thresholds['Class I']:
        return 'Class I'
    elif score >= thresholds['Class II']:
        return 'Class II'
    else:
        return 'Defective'

def extract_curvature_features(poly_points, curvature_thresholds=None):
    """Extract comprehensive curvature and shape features from polygon."""
    features = {}
    
    if len(poly_points) < 10:
        return features
    
    try:
        # 1. Straightness score (from curvature testing script)
        straightness = calculate_straightness_from_polygon(poly_points)
        features['straightness_score'] = straightness
        
        # 2. Quality class based on curvature thresholds
        if curvature_thresholds:
            curvature_class = get_quality_class_from_curvature(straightness, curvature_thresholds)
            # Convert to one-hot encoding or ordinal
            class_mapping = {'Super Class': 3, 'Class I': 2, 'Class II': 1, 'Defective': 0}
            features['curvature_quality_score'] = class_mapping.get(curvature_class, 0)
        
        # 3. Polynomial fitting for additional curvature info
        pca = PCA(n_components=2)
        projected = pca.fit_transform(poly_points)
        x, y = projected[:, 0], projected[:, 1]
        coeffs = np.polyfit(x, y, 2)
        poly_func = np.poly1d(coeffs)
        
        features['poly_mse'] = np.mean((y - poly_func(x))**2)
        features['poly_coeff_a'] = coeffs[0]
        features['poly_coeff_b'] = coeffs[1]
        features['poly_coeff_c'] = coeffs[2]
        features['poly_r2'] = 1 - np.sum((y - poly_func(x))**2) / np.sum((y - np.mean(y))**2)
        
        # 4. Arc-Chord Ratio (Straightness alternative)
        x_norm = (x - x.min()) / (x.max() - x.min() + 1e-6)
        y_norm = (y - y.min()) / (y.max() - y.min() + 1e-6)
        x_grid = (x_norm * 100).astype(int)
        y_grid = (y_norm * 100).astype(int)
        x_grid = np.clip(x_grid, 0, 100)
        y_grid = np.clip(y_grid, 0, 100)
        
        grid = np.zeros((101, 101), dtype=bool)
        grid[x_grid, y_grid] = True
        skeleton = skeletonize(grid)
        skel_coords = np.argwhere(skeleton)
        
        if len(skel_coords) >= 2:
            arc_len = len(skel_coords)
            chord_len = euclidean(skel_coords[0], skel_coords[-1])
            features['arc_chord_ratio'] = chord_len / arc_len if arc_len > 0 else 1.0
        else:
            features['arc_chord_ratio'] = 1.0
        
        # 5. Curvature calculation using cubic spline
        if CubicSpline is not None:
            t = np.zeros(len(poly_points))
            for i in range(1, len(poly_points)):
                t[i] = t[i-1] + np.linalg.norm(poly_points[i] - poly_points[i-1])
            if t[-1] > 0:
                t = t / t[-1]
                
                cs_x = CubicSpline(t, poly_points[:, 0])
                cs_y = CubicSpline(t, poly_points[:, 1])
                t_sample = np.linspace(0, 1, 100)
                x_prime = cs_x.derivative()(t_sample)
                y_prime = cs_y.derivative()(t_sample)
                x_dprime = cs_x.derivative(2)(t_sample)
                y_dprime = cs_y.derivative(2)(t_sample)
                
                curvature = np.abs(x_prime * y_dprime - y_prime * x_dprime) / (x_prime**2 + y_prime**2 + 1e-6)**1.5
                
                features['curvature_mean'] = np.mean(curvature)
                features['curvature_max'] = np.max(curvature)
                features['curvature_std'] = np.std(curvature)
                features['curvature_skew'] = skew(curvature) if len(curvature) > 1 else 0
                features['curvature_kurtosis'] = kurtosis(curvature) if len(curvature) > 1 else 0
        
        # 6. Geometric properties
        hull = cv2.convexHull(poly_points.astype(np.int32))
        hull_area = cv2.contourArea(hull)
        poly_area = cv2.contourArea(poly_points.astype(np.int32))
        features['convexity'] = poly_area / hull_area if hull_area > 0 else 0
        
        # Aspect ratio from rotated rectangle
        rect = cv2.minAreaRect(poly_points.astype(np.int32))
        w, h = rect[1]
        features['aspect_ratio'] = max(w, h) / min(w, h) if min(w, h) > 0 else 1
        
        # Perimeter
        perimeter = 0
        for i in range(len(poly_points)):
            perimeter += np.linalg.norm(poly_points[i] - poly_points[(i+1) % len(poly_points)])
        features['perimeter'] = perimeter
        features['area'] = poly_area
        features['compactness'] = perimeter**2 / (4 * np.pi * poly_area) if poly_area > 0 else 0
        
        # Circularity
        features['circularity'] = 4 * np.pi * poly_area / (perimeter**2) if perimeter > 0 else 0
        
        # 7. Elongation
        from sklearn.decomposition import PCA as PCA2
        pca_elong = PCA2(n_components=2)
        pca_elong.fit(poly_points)
        eigenvalues = pca_elong.explained_variance_
        features['elongation'] = eigenvalues[0] / (eigenvalues[1] + 1e-6)
        
    except Exception as e:
        pass
    
    return features


def extract_color_features(image):
    """Extract color features from isolated eggplant image."""
    features = {}
    
    if image is None:
        return features
    
    try:
        # Convert to different color spaces
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        # RGB statistics
        for i, channel in enumerate(['r', 'g', 'b']):
            values = image[:, :, i].flatten()
            features[f'rgb_{channel}_mean'] = np.mean(values)
            features[f'rgb_{channel}_std'] = np.std(values)
        
        # HSV statistics
        for i, channel in enumerate(['h', 's', 'v']):
            values = hsv[:, :, i].flatten()
            features[f'hsv_{channel}_mean'] = np.mean(values)
            features[f'hsv_{channel}_std'] = np.std(values)
        
        # LAB statistics
        for i, channel in enumerate(['l', 'a', 'b']):
            values = lab[:, :, i].flatten()
            features[f'lab_{channel}_mean'] = np.mean(values)
            features[f'lab_{channel}_std'] = np.std(values)
        
        # Color uniformity
        features['color_uniformity'] = np.std(hsv[:, :, 1])
        features['color_entropy'] = shannon_entropy(image)
        
        # Histogram features
        for i, channel in enumerate(['r', 'g', 'b']):
            hist = cv2.calcHist([image], [i], None, [32], [0, 256])
            hist = hist.flatten() / hist.sum()
            features[f'hist_{channel}_mean'] = np.sum(hist * np.arange(32))
            features[f'hist_{channel}_std'] = np.sqrt(np.sum(hist * (np.arange(32) - features[f'hist_{channel}_mean'])**2))
        
        # Dominant colors using KMeans (if available)
        if KMeans is not None:
            pixels = image.reshape(-1, 3).astype(np.float32)
            # Sample if too many pixels
            if len(pixels) > 10000:
                idx = np.random.choice(len(pixels), 10000, replace=False)
                pixels = pixels[idx]
            
            kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
            kmeans.fit(pixels)
            for i, center in enumerate(kmeans.cluster_centers_):
                features[f'dominant_{i}_r'] = center[0]
                features[f'dominant_{i}_g'] = center[1]
                features[f'dominant_{i}_b'] = center[2]
        
    except Exception as e:
        pass
    
    return features


def extract_texture_features(image):
    """Extract texture features from isolated eggplant image."""
    features = {}
    
    if image is None:
        return features
    
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 1. GLCM features
        distances = [1, 2]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        
        try:
            glcm = graycomatrix(gray, distances=distances, angles=angles, 
                              levels=256, symmetric=True, normed=True)
            
            for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
                props = graycoprops(glcm, prop)
                for i, val in enumerate(props.flatten()[:4]):  # First 4 combinations
                    features[f'glcm_{prop}_{i}'] = val
        except:
            pass
        
        # 2. LBP (Local Binary Pattern)
        radius = 2
        n_points = 8 * radius
        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
        lbp_hist, _ = np.histogram(lbp, bins=np.arange(0, n_points + 3), density=True)
        for i, val in enumerate(lbp_hist[:8]):
            features[f'lbp_{i}'] = val
        
        # 3. Gabor filters
        thetas = [0, np.pi/4, np.pi/2]
        frequencies = [0.1, 0.3]
        
        for theta in thetas:
            for freq in frequencies:
                try:
                    real, imag = gabor(gray, frequency=freq, theta=theta)
                    features[f'gabor_theta_{theta:.1f}_freq_{freq}_mean'] = np.mean(real)
                    features[f'gabor_theta_{theta:.1f}_freq_{freq}_std'] = np.std(real)
                except:
                    pass
        
        # 4. Edge features
        edges = cv2.Canny(gray, 50, 150)
        features['edge_density'] = np.sum(edges > 0) / edges.size
        
        # 5. Gradient features
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        features['smoothness'] = np.mean(grad_magnitude)
        features['gradient_std'] = np.std(grad_magnitude)
        
    except Exception as e:
        pass
    
    return features


def extract_defect_features(image):
    """Extract defect-related features."""
    features = {}
    
    if image is None:
        return features
    
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 1. Surface irregularity
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        features['surface_irregularity'] = np.mean(np.abs(laplacian))
        features['surface_irregularity_std'] = np.std(laplacian)
        
        # 2. Blob detection
        params = cv2.SimpleBlobDetector_Params()
        params.filterByArea = True
        params.minArea = 50
        params.maxArea = 500
        params.filterByCircularity = True
        params.minCircularity = 0.1
        
        detector = cv2.SimpleBlobDetector_create(params)
        keypoints = detector.detect(gray)
        features['blob_count'] = len(keypoints)
        
        if keypoints:
            sizes = [kp.size for kp in keypoints]
            features['blob_mean_size'] = np.mean(sizes)
            features['blob_std_size'] = np.std(sizes) if len(sizes) > 1 else 0
        
        # 3. Intensity anomalies (z-score)
        z_scores = np.abs(stats.zscore(gray.flatten()))
        features['anomaly_percentage'] = np.mean(z_scores > 2) * 100
        features['max_z_score'] = np.max(z_scores)
        
        # 4. Asymmetry
        h, w = gray.shape
        if h > 10 and w > 10:
            left = gray[:, :w//2]
            right = cv2.flip(gray[:, w//2:], 1)
            if left.size > 0 and right.size > 0 and left.size == right.size:
                features['left_right_similarity'] = np.corrcoef(left.flatten(), right.flatten())[0, 1]
            
            top = gray[:h//2, :]
            bottom = cv2.flip(gray[h//2:, :], 0)
            if top.size > 0 and bottom.size > 0 and top.size == bottom.size:
                features['top_bottom_similarity'] = np.corrcoef(top.flatten(), bottom.flatten())[0, 1]
        
        # 5. Histogram peaks (indicates potential defects)
        hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).flatten()
        peaks, _ = find_peaks(hist, height=np.max(hist)*0.3)
        features['histogram_peaks'] = len(peaks)
        
    except Exception as e:
        pass
    
    return features


def extract_hu_moments(poly_points):
    """Extract Hu moments from polygon."""
    features = {}
    
    try:
        mask = np.zeros((500, 500), dtype=np.uint8)
        points = (poly_points * 250 + 250).astype(np.int32)
        cv2.fillPoly(mask, [points], 255)
        
        moments = cv2.moments(mask)
        hu_moments = cv2.HuMoments(moments).flatten()
        
        # Log transform for better scaling
        for i, moment in enumerate(hu_moments[:7]):
            if moment != 0:
                features[f'hu_moment_{i+1}'] = -np.sign(moment) * np.log10(np.abs(moment))
            else:
                features[f'hu_moment_{i+1}'] = 0
    except:
        pass
    
    return features


def extract_fourier_descriptors(poly_points, n_descriptors=10):
    """Extract Fourier descriptors for shape analysis."""
    features = {}
    
    try:
        # Center and normalize
        center = np.mean(poly_points, axis=0)
        centered = poly_points - center
        
        # Convert to complex numbers
        z = centered[:, 0] + 1j * centered[:, 1]
        
        # FFT
        f = fft(z)
        
        # Normalize by first descriptor
        if np.abs(f[1]) > 0:
            descriptors = np.abs(f[2:2+n_descriptors]) / np.abs(f[1])
            for i, desc in enumerate(descriptors):
                features[f'fourier_desc_{i+1}'] = desc
    except:
        pass
    
    return features


class EggplantFeatureExtractor:
    """Complete feature extractor for eggplant images and labels."""
    
    def __init__(self, curvature_thresholds=None):
        self.feature_names = []
        self.curvature_thresholds = curvature_thresholds or {
            'Super Class': 0.813,
            'Class I': 0.781,
            'Class II': 0.701
        }
    
    def extract_all_features(self, label_path, image_path):
        """Extract all features from label and image."""
        features = {}
        
        # 1. Curvature and shape features (from polygon)
        try:
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 3:
                        continue
                    # Skip first element if it's a class ID
                    coords = np.array([float(x) for x in parts[1:]]).reshape(-1, 2)
                    curvature_feats = extract_curvature_features(coords, self.curvature_thresholds)
                    features.update(curvature_feats)
                    
                    # Add Hu moments and Fourier descriptors
                    hu_feats = extract_hu_moments(coords)
                    features.update(hu_feats)
                    
                    fourier_feats = extract_fourier_descriptors(coords)
                    features.update(fourier_feats)
        except Exception as e:
            pass
        
        # 2. Load image and extract features
        try:
            img = cv2.imread(str(image_path))
            if img is not None and img.size > 0:
                # Color features
                color_feats = extract_color_features(img)
                features.update(color_feats)
                
                # Texture features
                texture_feats = extract_texture_features(img)
                features.update(texture_feats)
                
                # Defect features
                defect_feats = extract_defect_features(img)
                features.update(defect_feats)
        except Exception as e:
            pass
        
        return features


# ============================================================================
# 2. TRAINING PIPELINE (UPDATED FOR TRAIN/TEST SPLIT)
# ============================================================================

class EggplantQualityTrainer:
    """Complete training pipeline for eggplant quality classification."""
    
    def __init__(self, base_path, output_dir=None, curvature_thresholds=None):
        self.base_path = Path(base_path)
        self.output_dir = Path(output_dir) if output_dir else self.base_path / "training_results"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.classes = ['Super Class', 'Class I', 'Class II', 'Defective']
        self.curvature_thresholds = curvature_thresholds or {
            'Super Class': 0.813,
            'Class I': 0.781,
            'Class II': 0.701
        }
        self.extractor = EggplantFeatureExtractor(self.curvature_thresholds)
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        
        print("="*70)
        print("EGGPLANT QUALITY CLASSIFICATION TRAINING PIPELINE")
        print("="*70)
        print(f"Base folder: {self.base_path}")
        print(f"Output folder: {self.output_dir}")
        print(f"Classes: {', '.join(self.classes)}")
        print(f"Curvature thresholds: Super ≥ {self.curvature_thresholds['Super Class']}, "
              f"Class I ≥ {self.curvature_thresholds['Class I']}, "
              f"Class II ≥ {self.curvature_thresholds['Class II']}")
        print("="*70)
    
    def load_data_from_split(self, split='train'):
        """Load data from train or test split folder."""
        data = []
        failed = 0
        processed = 0
        
        split_path = self.base_path / split
        
        if not split_path.exists():
            print(f"  ⚠ {split} folder not found: {split_path}")
            return None
        
        for class_name in self.classes:
            class_path = split_path / class_name
            if not class_path.exists():
                print(f"  ⚠ Class folder not found in {split}: {class_name}")
                continue
            
            segmented_dir = class_path / "segmented_eggplants"
            labels_dir = class_path / "yolo_labels"
            
            if not segmented_dir.exists() or not labels_dir.exists():
                print(f"  ⚠ Missing directories for {class_name} in {split}")
                continue
            
            # Get all segmented images
            image_files = list(segmented_dir.glob("*.png")) + list(segmented_dir.glob("*.jpg"))
            print(f"  {split.capitalize()} - {class_name}: {len(image_files)} images")
            
            for img_file in image_files:
                base_name = img_file.stem
                label_file = labels_dir / f"{base_name}.txt"
                
                if not label_file.exists():
                    failed += 1
                    continue
                
                try:
                    features = self.extractor.extract_all_features(label_file, img_file)
                    if features:
                        features['class'] = class_name
                        data.append(features)
                    processed += 1
                except Exception as e:
                    failed += 1
                    
                if processed % 100 == 0:
                    print(f"    Processed: {processed} images")
        
        print(f"  {split.capitalize()} - Successfully processed: {processed} images")
        if failed > 0:
            print(f"  {split.capitalize()} - Failed: {failed} images")
        
        return data
    
    def load_and_extract_features(self):
        """Load all images from train and test splits and extract features."""
        print("\n🔍 Extracting features from dataset...")
        
        # Load training data
        print("\n📂 Loading TRAINING data:")
        train_data = self.load_data_from_split('train')
        
        # Load test data
        print("\n📂 Loading TEST data:")
        test_data = self.load_data_from_split('test')
        
        if not train_data:
            print("❌ No training data found. Check your data structure.")
            return None, None, None, None
        
        if not test_data:
            print("⚠ No test data found. Using train/test split from training data.")
            # If no test data, split from training data
            all_data = train_data
            train_data, test_data = train_test_split(all_data, test_size=0.2, random_state=42)
            print(f"  Created train/test split: {len(train_data)} train, {len(test_data)} test")
        
        # Convert to DataFrames
        train_df = pd.DataFrame(train_data)
        test_df = pd.DataFrame(test_data)
        
        # Handle missing values
        train_df = train_df.fillna(0)
        test_df = test_df.fillna(0)
        
        # Encode labels
        y_train = self.label_encoder.fit_transform(train_df['class'])
        y_test = self.label_encoder.transform(test_df['class'])
        
        # Separate features
        X_train = train_df.drop('class', axis=1)
        X_test = test_df.drop('class', axis=1)
        
        # Ensure same columns in train and test
        common_cols = X_train.columns.intersection(X_test.columns)
        X_train = X_train[common_cols]
        X_test = X_test[common_cols]
        
        print(f"\n📊 Feature matrix shape:")
        print(f"  Training: {X_train.shape}")
        print(f"  Test: {X_test.shape}")
        print(f"  Number of features: {X_train.shape[1]}")
        
        print(f"\n📊 Training samples per class:")
        for class_name in self.classes:
            count = sum(train_df['class'] == class_name)
            print(f"    {class_name}: {count}")
        
        print(f"\n📊 Test samples per class:")
        for class_name in self.classes:
            count = sum(test_df['class'] == class_name)
            print(f"    {class_name}: {count}")
        
        # Save feature names
        self.feature_names = X_train.columns.tolist()
        
        # Save features to CSV
        train_features_path = self.output_dir / "train_features.csv"
        test_features_path = self.output_dir / "test_features.csv"
        train_df.to_csv(train_features_path, index=False)
        test_df.to_csv(test_features_path, index=False)
        print(f"\n✅ Features saved to:")
        print(f"  Training: {train_features_path}")
        print(f"  Test: {test_features_path}")
        
        return X_train, X_test, y_train, y_test
    
    def train_models(self, X_train, X_test, y_train, y_test):
        """Train multiple models and compare."""
        print("\n" + "="*70)
        print("TRAINING MODELS")
        print("="*70)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models (including Decision Tree and KNN)
        models = {
            'XGBoost': xgb.XGBClassifier(
                n_estimators=300,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                use_label_encoder=False,
                eval_metric='mlogloss'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_split=5,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight='balanced',
                random_state=42
            ),
            'KNN': KNeighborsClassifier(
                n_neighbors=5,
                weights='distance',
                metric='minkowski',
                p=2,
                n_jobs=-1
            ),
            'SVM (RBF)': SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                class_weight='balanced',
                random_state=42
            ),
            'MLP Neural Network': MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation='relu',
                batch_size=32,
                max_iter=500,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1
            ),
            'Naive Bayes': GaussianNB()
        }
        
        # Train and evaluate each model
        results = {}
        
        for name, model in models.items():
            print(f"\n{'='*60}")
            print(f"Training: {name}")
            print(f"{'='*60}")
            
            try:
                # Train
                import time
                start_time = time.time()
                
                if name in ['XGBoost', 'Random Forest', 'Decision Tree', 'KNN', 'SVM (RBF)', 'MLP Neural Network']:
                    model.fit(X_train_scaled, y_train)
                else:
                    model.fit(X_train, y_train)
                
                train_time = time.time() - start_time
                
                # Predict
                if name in ['XGBoost', 'Random Forest', 'Decision Tree', 'KNN', 'SVM (RBF)', 'MLP Neural Network']:
                    y_pred = model.predict(X_test_scaled)
                    y_pred_train = model.predict(X_train_scaled)
                else:
                    y_pred = model.predict(X_test)
                    y_pred_train = model.predict(X_train)
                
                # Calculate metrics
                test_acc = accuracy_score(y_test, y_pred)
                train_acc = accuracy_score(y_train, y_pred_train)
                test_f1 = f1_score(y_test, y_pred, average='weighted')
                
                results[name] = {
                    'model': model,
                    'test_accuracy': test_acc,
                    'train_accuracy': train_acc,
                    'test_f1': test_f1,
                    'train_time': train_time,
                    'y_pred': y_pred
                }
                
                print(f"  Train accuracy: {train_acc:.4f}")
                print(f"  Test accuracy: {test_acc:.4f}")
                print(f"  Test F1-score: {test_f1:.4f}")
                print(f"  Training time: {train_time:.2f}s")
                
                # Confusion matrix
                cm = confusion_matrix(y_test, y_pred)
                print(f"\n  Confusion Matrix:")
                print(f"  {'':12}", end='')
                for c in self.classes:
                    print(f"{c[:8]:>8}", end='')
                print()
                for i, class_name in enumerate(self.classes):
                    print(f"  {class_name:12}", end='')
                    for j in range(len(self.classes)):
                        print(f"{cm[i, j]:8d}", end='')
                    print()
                
            except Exception as e:
                print(f"  ❌ Error: {e}")
                results[name] = None
        
        # Train ensemble models
        print(f"\n{'='*60}")
        print("Training: Stacking Ensemble")
        print(f"{'='*60}")
        
        try:
            # Stacking classifier with more diverse base models
            base_models = [
                ('xgb', models['XGBoost']),
                ('rf', models['Random Forest']),
                ('dt', models['Decision Tree']),
                ('knn', models['KNN'])
            ]
            
            stacking = StackingClassifier(
                estimators=base_models,
                final_estimator=LogisticRegression(max_iter=1000),
                cv=5,
                stack_method='predict_proba'
            )
            
            start_time = time.time()
            stacking.fit(X_train_scaled, y_train)
            train_time = time.time() - start_time
            
            y_pred = stacking.predict(X_test_scaled)
            test_acc = accuracy_score(y_test, y_pred)
            train_acc = accuracy_score(y_train, stacking.predict(X_train_scaled))
            test_f1 = f1_score(y_test, y_pred, average='weighted')
            
            results['Stacking Ensemble'] = {
                'model': stacking,
                'test_accuracy': test_acc,
                'train_accuracy': train_acc,
                'test_f1': test_f1,
                'train_time': train_time,
                'y_pred': y_pred
            }
            
            print(f"  Train accuracy: {train_acc:.4f}")
            print(f"  Test accuracy: {test_acc:.4f}")
            print(f"  Test F1-score: {test_f1:.4f}")
            print(f"  Training time: {train_time:.2f}s")
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
        
        # Voting classifier
        print(f"\n{'='*60}")
        print("Training: Voting Ensemble (Soft)")
        print(f"{'='*60}")
        
        try:
            voting = VotingClassifier(
                estimators=[
                    ('xgb', models['XGBoost']),
                    ('rf', models['Random Forest']),
                    ('dt', models['Decision Tree']),
                    ('knn', models['KNN']),
                    ('svm', models['SVM (RBF)'])
                ],
                voting='soft'
            )
            
            start_time = time.time()
            voting.fit(X_train_scaled, y_train)
            train_time = time.time() - start_time
            
            y_pred = voting.predict(X_test_scaled)
            test_acc = accuracy_score(y_test, y_pred)
            train_acc = accuracy_score(y_train, voting.predict(X_train_scaled))
            test_f1 = f1_score(y_test, y_pred, average='weighted')
            
            results['Voting Ensemble'] = {
                'model': voting,
                'test_accuracy': test_acc,
                'train_accuracy': train_acc,
                'test_f1': test_f1,
                'train_time': train_time,
                'y_pred': y_pred
            }
            
            print(f"  Train accuracy: {train_acc:.4f}")
            print(f"  Test accuracy: {test_acc:.4f}")
            print(f"  Test F1-score: {test_f1:.4f}")
            print(f"  Training time: {train_time:.2f}s")
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
        
        return results, X_test_scaled, y_test
    
    def plot_results(self, results, X_test, y_test):
        """Plot and save results."""
        print("\n" + "="*70)
        print("GENERATING VISUALIZATIONS")
        print("="*70)
        
        # Filter valid results
        valid_results = {k: v for k, v in results.items() if v is not None}
        
        # 1. Accuracy comparison bar chart
        fig, ax = plt.subplots(figsize=(14, 8))
        
        model_names = list(valid_results.keys())
        test_acc = [valid_results[m]['test_accuracy'] * 100 for m in model_names]
        train_acc = [valid_results[m]['train_accuracy'] * 100 for m in model_names]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, train_acc, width, label='Train Accuracy', color='#2ecc71', alpha=0.8)
        bars2 = ax.bar(x + width/2, test_acc, width, label='Test Accuracy', color='#3498db', alpha=0.8)
        
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
        for bar in bars2:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'model_comparison.png', dpi=150)
        plt.close()
        print("  ✅ Model comparison saved")
        
        # 2. Best model confusion matrix
        best_model_name = max(valid_results, key=lambda x: valid_results[x]['test_accuracy'])
        best_model = valid_results[best_model_name]
        
        cm = confusion_matrix(y_test, best_model['y_pred'])
        cm_perc = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Counts
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=self.classes, 
                   yticklabels=self.classes, cmap='Greens', ax=ax1)
        ax1.set_title(f'{best_model_name} - Confusion Matrix (Counts)', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('True')
        
        # Percentages
        sns.heatmap(cm_perc, annot=True, fmt='.1f', xticklabels=self.classes, 
                   yticklabels=self.classes, cmap='Blues', ax=ax2)
        ax2.set_title(f'{best_model_name} - Confusion Matrix (%)', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Predicted')
        ax2.set_ylabel('True')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'best_model_confusion_matrix.png', dpi=150)
        plt.close()
        print(f"  ✅ Best model ({best_model_name}) confusion matrix saved")
        
        # 3. Training time comparison
        fig, ax = plt.subplots(figsize=(10, 8))
        
        times = [valid_results[m]['train_time'] for m in model_names]
        colors = plt.cm.viridis(np.linspace(0, 0.8, len(model_names)))
        
        bars = ax.barh(model_names, times, color=colors)
        ax.set_xlabel('Training Time (seconds)', fontsize=12)
        ax.set_title('Model Training Time Comparison', fontsize=14, fontweight='bold')
        
        for bar, time_val in zip(bars, times):
            ax.annotate(f'{time_val:.1f}s', xy=(time_val, bar.get_y() + bar.get_height()/2),
                       xytext=(5, 0), textcoords="offset points", ha='left', va='center')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'training_time_comparison.png', dpi=150)
        plt.close()
        print("  ✅ Training time comparison saved")
        
        # 4. Feature importance for tree-based models
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        plot_idx = 0
        for model_name in ['XGBoost', 'Random Forest', 'Decision Tree']:
            if model_name in valid_results and valid_results[model_name] is not None:
                model = valid_results[model_name]['model']
                if hasattr(model, 'feature_importances_'):
                    importance_df = pd.DataFrame({
                        'feature': self.feature_names[:len(model.feature_importances_)],
                        'importance': model.feature_importances_
                    }).sort_values('importance', ascending=False).head(15)
                    
                    axes[plot_idx].barh(importance_df['feature'][::-1], importance_df['importance'][::-1])
                    axes[plot_idx].set_xlabel('Importance')
                    axes[plot_idx].set_title(f'Top 15 Features - {model_name}')
                    axes[plot_idx].set_xlim(0, importance_df['importance'].max() * 1.1)
                    plot_idx += 1
        
        # Remove unused subplots
        for idx in range(plot_idx, 4):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_importance_comparison.png', dpi=150)
        plt.close()
        print("  ✅ Feature importance comparison saved")
        
        return best_model_name
    
    def save_results(self, results, best_model_name, y_test):
        """Save all results to files."""
        print("\n" + "="*70)
        print("SAVING RESULTS")
        print("="*70)
        
        # Save summary to CSV
        summary_data = []
        for name, result in results.items():
            if result is not None:
                summary_data.append({
                    'Model': name,
                    'Train Accuracy': f"{result['train_accuracy']:.4f}",
                    'Test Accuracy': f"{result['test_accuracy']:.4f}",
                    'Test F1-Score': f"{result['test_f1']:.4f}",
                    'Training Time (s)': f"{result['train_time']:.2f}"
                })
        
        df_summary = pd.DataFrame(summary_data)
        df_summary = df_summary.sort_values('Test Accuracy', ascending=False)
        df_summary.to_csv(self.output_dir / 'model_summary.csv', index=False)
        print("  ✅ Model summary saved to model_summary.csv")
        
        # Save classification report for best model
        best_result = results[best_model_name]
        y_pred = best_result['y_pred']
        
        report = classification_report(y_test, y_pred, target_names=self.classes, output_dict=True)
        df_report = pd.DataFrame(report).transpose()
        df_report.to_csv(self.output_dir / 'best_model_classification_report.csv')
        print(f"  ✅ Classification report saved for {best_model_name}")
        
        # Save feature importance for all tree-based models
        for model_name in ['XGBoost', 'Random Forest', 'Decision Tree']:
            if model_name in results and results[model_name] is not None:
                model = results[model_name]['model']
                if hasattr(model, 'feature_importances_'):
                    importance_df = pd.DataFrame({
                        'feature': self.feature_names[:len(model.feature_importances_)],
                        'importance': model.feature_importances_
                    }).sort_values('importance', ascending=False).head(30)
                    
                    importance_df.to_csv(self.output_dir / f'feature_importance_{model_name.lower().replace(" ", "_")}.csv', index=False)
                    print(f"  ✅ Feature importance saved for {model_name}")
        
        print(f"\n✅ All results saved to: {self.output_dir}")
    
    def run(self):
        """Run complete training pipeline."""
        # Step 1: Extract features from train/test splits
        X_train, X_test, y_train, y_test = self.load_and_extract_features()
        
        if X_train is None:
            return
        
        # Step 2: Train models
        results, X_test_scaled, y_test = self.train_models(X_train, X_test, y_train, y_test)
        
        # Step 3: Plot results
        best_model_name = self.plot_results(results, X_test_scaled, y_test)
        
        # Step 4: Save results
        self.save_results(results, best_model_name, y_test)
        
        # Final summary
        print("\n" + "="*70)
        print("TRAINING COMPLETE!")
        print("="*70)
        print(f"\n🏆 Best Model: {best_model_name}")
        print(f"   Test Accuracy: {results[best_model_name]['test_accuracy']:.4f} ({results[best_model_name]['test_accuracy']*100:.2f}%)")
        print(f"   Test F1-Score: {results[best_model_name]['test_f1']:.4f}")
        print(f"\n📁 Results saved to: {self.output_dir}")
        
        # Generate final report
        self.generate_report(results, best_model_name)
    
    def generate_report(self, results, best_model_name):
        """Generate final training report."""
        report_path = self.output_dir / "training_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("EGGPLANT QUALITY CLASSIFICATION TRAINING REPORT\n")
            f.write("="*70 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Base folder: {self.base_path}\n")
            f.write(f"Curvature thresholds: Super ≥ {self.curvature_thresholds['Super Class']}, "
                   f"Class I ≥ {self.curvature_thresholds['Class I']}, "
                   f"Class II ≥ {self.curvature_thresholds['Class II']}\n\n")
            
            f.write("MODEL PERFORMANCE SUMMARY\n")
            f.write("-"*70 + "\n")
            f.write(f"{'Model':25} {'Train Acc':>12} {'Test Acc':>12} {'Test F1':>12} {'Time (s)':>12}\n")
            f.write("-"*70 + "\n")
            
            # Sort by test accuracy
            sorted_results = sorted([(name, res) for name, res in results.items() if res is not None], 
                                   key=lambda x: x[1]['test_accuracy'], reverse=True)
            
            for name, result in sorted_results:
                f.write(f"{name:25} {result['train_accuracy']:12.4f} "
                       f"{result['test_accuracy']:12.4f} "
                       f"{result['test_f1']:12.4f} "
                       f"{result['train_time']:12.2f}\n")
            
            f.write("\n" + "-"*70 + "\n")
            f.write(f"\n🏆 BEST MODEL: {best_model_name}\n")
            f.write(f"   Test Accuracy: {results[best_model_name]['test_accuracy']*100:.2f}%\n")
            f.write(f"   Test F1-Score: {results[best_model_name]['test_f1']:.4f}\n")
            
            # Add curvature threshold information
            f.write("\n" + "="*70 + "\n")
            f.write("CURVATURE THRESHOLDS USED\n")
            f.write("="*70 + "\n")
            f.write(f"Super Class (Premium) ≥ {self.curvature_thresholds['Super Class']:.3f}\n")
            f.write(f"Class I (Good) ≥ {self.curvature_thresholds['Class I']:.3f}\n")
            f.write(f"Class II (Acceptable) ≥ {self.curvature_thresholds['Class II']:.3f}\n")
            f.write("Defective < {:.3f}\n".format(self.curvature_thresholds['Class II']))
        
        print(f"\n✅ Training report saved to: {report_path}")


# ============================================================================
# 3. MAIN EXECUTION
# ============================================================================

def main():
    """Main function."""
    
    # ============= CONFIGURATION =============
    BASE_PATH = "/home/saib/ml_project/notebooks/training/train-test-split"
    OUTPUT_DIR = "/home/saib/ml_project/notebooks/training/training_results"
    
    # Curvature thresholds from your curvature testing script
    # Higher score = straighter eggplant
    CURVATURE_THRESHOLDS = {
        'Super Class': 0.813,   # Premium quality - very straight
        'Class I': 0.781,       # Good quality - slight curvature
        'Class II': 0.701       # Acceptable - noticeable curvature
    }
    # =========================================
    
    # Check if base path exists
    if not Path(BASE_PATH).exists():
        print(f"❌ Base folder not found: {BASE_PATH}")
        print("Please ensure the train-test-split folder exists with train/ and test/ subfolders.")
        return
    
    # Check train and test folders
    for split in ['train', 'test']:
        split_path = Path(BASE_PATH) / split
        if not split_path.exists():
            print(f"⚠ Warning: {split} folder not found: {split_path}")
    
    # Create trainer and run
    trainer = EggplantQualityTrainer(
        base_path=BASE_PATH,
        output_dir=OUTPUT_DIR,
        curvature_thresholds=CURVATURE_THRESHOLDS
    )
    
    try:
        trainer.run()
    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()