# CICIDS2017 IDS – Complete Production-Ready Pipeline
# Preprocessing, Enhanced CNN, IsolationForest, and Artifact Management

import os
import glob
import json
import pickle
import warnings
import zipfile
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest
from sklearn.utils import class_weight
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score
)

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# Suppress warnings
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("=" * 60)
print("CICIDS2017 INTRUSION DETECTION SYSTEM")
print("Production-Ready CNN + Anomaly Detection Pipeline")
print("=" * 60)
print(f"TensorFlow version: {tf.__version__}")
print(f"Available GPUs: {len(tf.config.list_physical_devices('GPU'))}")

# =============================================================================
# 1. CONFIGURATION AND PATHS SETUP
# =============================================================================

# Setup project paths (relative, not hardcoded)
PROJECT_ROOT = Path.cwd()
DATA_DIR = PROJECT_ROOT / "data_cicids"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

print(f"Project root: {PROJECT_ROOT}")
print(f"Data directory: {DATA_DIR}")
print(f"Artifacts directory: {ARTIFACTS_DIR}")

# Configuration parameters
CONFIG = {
    'TOP_K_FEATURES': 40,
    'CORRELATION_THRESHOLD': 0.95,
    'TEST_SIZE': 0.2,
    'VAL_SIZE': 0.1,
    'BATCH_SIZE': 256,
    'MAX_EPOCHS': 30,
    'PATIENCE': 7,
    'CONTAMINATION': 0.01,
    'DROPOUT_RATE': 0.3,
    'LEARNING_RATE': 0.001
}

print(f"Configuration: {json.dumps(CONFIG, indent=2)}")

# =============================================================================
# 2. DATA EXTRACTION AND LOADING
# =============================================================================

def extract_archive(archive_path, extract_dir):
    """Extract zip archive to specified directory"""
    try:
        extract_dir = Path(extract_dir)
        extract_dir.mkdir(exist_ok=True)
        
        if Path(archive_path).exists():
            with zipfile.ZipFile(archive_path, 'r') as z:
                z.extractall(extract_dir)
            print(f"Archive extracted to: {extract_dir}")
            return True
        else:
            print(f"Archive not found at: {archive_path}")
            return False
    except Exception as e:
        print(f"Error extracting archive: {e}")
        return False

def load_cicids_data(folder):
    """Load CICIDS2017 data from CSV or Parquet files"""
    folder = Path(folder)
    
    # Find all data files
    csv_files = list(folder.rglob('*.csv'))
    parquet_files = list(folder.rglob('*.parquet'))
    
    print(f'Found {len(csv_files)} CSV files and {len(parquet_files)} Parquet files')
    
    if len(csv_files) == 0 and len(parquet_files) == 0:
        raise FileNotFoundError(f'No CSV or Parquet files found in {folder}')
    
    dfs = []
    total_memory = 0
    
    # Load all files
    all_files = sorted(csv_files) + sorted(parquet_files)
    for file_path in all_files:
        try:
            if file_path.suffix.lower() == '.csv':
                df = pd.read_csv(file_path, low_memory=False)
                print(f'Loaded CSV {file_path.name} -> {df.shape}')
            else:
                df = pd.read_parquet(file_path)
                print(f'Loaded Parquet {file_path.name} -> {df.shape}')
            
            memory_mb = df.memory_usage(deep=True).sum() / 1024**2
            total_memory += memory_mb
            print(f'  Memory usage: {memory_mb:.1f} MB')
            
            dfs.append(df)
            
        except Exception as e:
            print(f'Failed to load {file_path}: {e}')
    
    # Combine all dataframes
    if dfs:
        data = pd.concat(dfs, ignore_index=True)
        print(f'\nCombined dataset shape: {data.shape}')
        print(f'Total memory usage: {total_memory:.1f} MB')
        return data
    else:
        raise RuntimeError("No data files could be loaded successfully")

# Extract and load data
archive_path = PROJECT_ROOT / "archive (2).zip"
if archive_path.exists():
    extract_archive(archive_path, DATA_DIR)

# Load the dataset
try:
    df = load_cicids_data(DATA_DIR)
    print(f"\nDataset loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {len(df.columns)}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
except Exception as e:
    print(f"Error loading data: {e}")
    raise

# =============================================================================
# 3. DATA EXPLORATION AND VALIDATION
# =============================================================================

def validate_data_integrity(df):
    """Validate data before processing"""
    print("\n" + "="*50)
    print("DATA VALIDATION")
    print("="*50)
    
    issues = []
    
    # Check for required columns
    if 'Label' not in df.columns:
        issues.append("Missing 'Label' column")
    
    # Check data types
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < 10:
        issues.append(f"Too few numeric columns: {len(numeric_cols)}")
    
    # Check for extreme missing values
    missing_pct = df.isnull().sum() / len(df) * 100
    high_missing = missing_pct[missing_pct > 50]
    if len(high_missing) > 0:
        issues.append(f"Columns with >50% missing: {len(high_missing)}")
    
    # Check class distribution
    if 'Label' in df.columns:
        label_counts = df['Label'].value_counts()
        print(f"Number of classes: {len(label_counts)}")
        print(f"Class distribution:\n{label_counts}")
        
        # Check for extreme imbalance
        min_samples = label_counts.min()
        max_samples = label_counts.max()
        imbalance_ratio = max_samples / min_samples
        print(f"Imbalance ratio: {imbalance_ratio:.1f}:1")
        
        if imbalance_ratio > 10000:
            issues.append(f"Extreme class imbalance: {imbalance_ratio:.0f}:1")
    
    # Report issues
    if issues:
        print("\nValidation Issues Found:")
        for issue in issues:
            print(f"- {issue}")
        return False
    else:
        print("✓ Data validation passed")
        return True

# Validate data
is_valid = validate_data_integrity(df)

# =============================================================================
# 4. ENHANCED DATA PREPROCESSING
# =============================================================================

def preprocess_data(df, config):
    """Enhanced preprocessing pipeline"""
    print("\n" + "="*50)
    print("DATA PREPROCESSING")
    print("="*50)
    
    print(f"Original shape: {df.shape}")
    
    # 1. Drop columns with excessive missing values
    thresh = int(0.5 * len(df))
    high_missing_cols = df.columns[df.isna().sum() > thresh].tolist()
    if high_missing_cols:
        print(f"Dropping {len(high_missing_cols)} columns with >50% missing values")
        df = df.drop(columns=high_missing_cols)
    
    # 2. Drop constant columns
    const_cols = df.columns[df.nunique() <= 1].tolist()
    if const_cols:
        print(f"Dropping {len(const_cols)} constant columns")
        df = df.drop(columns=const_cols)
    
    # 3. Handle infinite values
    print("Handling infinite values...")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # 4. Remove rows with too many missing values
    original_rows = len(df)
    df.dropna(inplace=True)
    rows_dropped = original_rows - len(df)
    if rows_dropped > 0:
        print(f"Dropped {rows_dropped} rows with missing values")
    
    print(f"Shape after cleaning: {df.shape}")
    return df

# Apply preprocessing
df_clean = preprocess_data(df, CONFIG)

# =============================================================================
# 5. FEATURE ENGINEERING AND SELECTION
# =============================================================================

def prepare_features_and_target(df):
    """Prepare feature matrix and target vector"""
    print("\n" + "="*50)
    print("FEATURE PREPARATION")
    print("="*50)
    
    # Separate features and target
    X = df.drop(columns=['Label'])
    y = df['Label'].astype(str)
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Identify categorical columns (if any)
    cat_cols = [c for c in X.select_dtypes(include=['object', 'category']).columns 
                if X[c].nunique() <= 30]
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    
    print(f"Numeric columns: {len(numeric_cols)}")
    print(f"Categorical columns: {len(cat_cols)}")
    
    # Create preprocessing pipeline
    if cat_cols:
        cat_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', SimpleImputer(strategy='median'), numeric_cols),
                ('cat', cat_transformer, cat_cols)
            ],
            remainder='drop'
        )
        
        X_prep = preprocessor.fit_transform(X)
        
        # Get feature names
        ohe_names = (preprocessor.named_transformers_['cat']
                    .named_steps['onehot']
                    .get_feature_names_out(cat_cols).tolist())
        feature_names = numeric_cols + ohe_names
        
    else:
        preprocessor = SimpleImputer(strategy='median')
        X_prep = preprocessor.fit_transform(X)
        feature_names = numeric_cols
    
    X_df = pd.DataFrame(X_prep, columns=feature_names)
    print(f"Preprocessed shape: {X_df.shape}")
    
    return X_df, y, preprocessor, feature_names

def remove_highly_correlated_features(X, threshold=0.95):
    """Remove highly correlated features"""
    print(f"\nRemoving features with correlation > {threshold}")
    
    corr_matrix = X.corr().abs()
    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    
    to_drop = [column for column in upper_triangle.columns 
               if any(upper_triangle[column] > threshold)]
    
    X_filtered = X.drop(columns=to_drop)
    
    print(f"Dropped {len(to_drop)} highly correlated features")
    print(f"Shape after correlation filter: {X_filtered.shape}")
    
    return X_filtered, to_drop

def select_top_features(X, y, top_k=40):
    """Select top K most important features"""
    if top_k is None or top_k >= X.shape[1]:
        print("Using all available features")
        return X.copy(), list(X.columns)
    
    print(f"\nSelecting top {top_k} features using ExtraTreesClassifier...")
    
    # Encode target for feature selection
    le_temp = LabelEncoder()
    y_encoded = le_temp.fit_transform(y)
    
    # Feature selection
    selector = ExtraTreesClassifier(
        n_estimators=200, 
        n_jobs=-1, 
        random_state=42
    )
    
    # Handle any remaining NaN values
    X_filled = X.fillna(0)
    selector.fit(X_filled, y_encoded)
    
    # Get top features
    importance_scores = selector.feature_importances_
    top_indices = np.argsort(importance_scores)[::-1][:top_k]
    selected_features = [X.columns[i] for i in top_indices]
    
    X_selected = X[selected_features].copy()
    
    print(f"Selected {len(selected_features)} features")
    print(f"Top 5 features: {selected_features[:5]}")
    
    return X_selected, selected_features

# Apply feature engineering
X_df, y, preprocessor, feature_names = prepare_features_and_target(df_clean)

# Remove highly correlated features
X_filtered, dropped_corr = remove_highly_correlated_features(
    X_df, CONFIG['CORRELATION_THRESHOLD']
)

# Select top features
X_selected, selected_features = select_top_features(
    X_filtered, y, CONFIG['TOP_K_FEATURES']
)

# =============================================================================
# 6. DATA SCALING AND SPLITTING
# =============================================================================

def prepare_final_datasets(X, y, config):
    """Final data preparation: encoding, scaling, and splitting"""
    print("\n" + "="*50)
    print("FINAL DATA PREPARATION")
    print("="*50)
    
    # Encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    print(f"Number of classes: {len(label_encoder.classes_)}")
    print(f"Class names: {label_encoder.classes_.tolist()}")
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"Scaled features shape: {X_scaled.shape}")
    
    # Stratified train/validation/test split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X_scaled, y_encoded, 
        test_size=config['TEST_SIZE'], 
        stratify=y_encoded, 
        random_state=42
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=config['VAL_SIZE']/(1-config['TEST_SIZE']),
        stratify=y_train_val,
        random_state=42
    )
    
    print(f"Training set: {X_train.shape[0]:,} samples")
    print(f"Validation set: {X_val.shape[0]:,} samples") 
    print(f"Test set: {X_test.shape[0]:,} samples")
    
    # Reshape for CNN
    X_train_cnn = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_val_cnn = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))
    X_test_cnn = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    
    print(f"CNN input shape: {X_train_cnn.shape}")
    
    return (X_train, X_val, X_test, y_train, y_val, y_test,
            X_train_cnn, X_val_cnn, X_test_cnn, 
            X_train_val, y_train_val,  # Add these variables
            scaler, label_encoder)

# Prepare final datasets
(X_train, X_val, X_test, y_train, y_val, y_test,
 X_train_cnn, X_val_cnn, X_test_cnn, 
 X_train_val, y_train_val,  # These are needed for anomaly detection
 scaler, label_encoder) = prepare_final_datasets(X_selected, y, CONFIG)

n_classes = len(label_encoder.classes_)

# =============================================================================
# 7. ENHANCED CNN MODEL ARCHITECTURE
# =============================================================================

def build_enhanced_cnn(input_shape, n_classes, config):
    """Build enhanced CNN architecture with better regularization"""
    print("\n" + "="*50)
    print("CNN MODEL ARCHITECTURE")
    print("="*50)
    
    inp = layers.Input(shape=input_shape, name='input')
    
    # First convolutional block
    x = layers.Conv1D(64, 3, activation='relu', padding='same', name='conv1d_1')(inp)
    x = layers.BatchNormalization(name='bn_1')(x)
    x = layers.MaxPooling1D(2, name='maxpool_1')(x)
    x = layers.SpatialDropout1D(0.1, name='spatial_dropout_1')(x)
    
    # Second convolutional block
    x = layers.Conv1D(128, 3, activation='relu', padding='same', name='conv1d_2')(x)
    x = layers.BatchNormalization(name='bn_2')(x)
    x = layers.MaxPooling1D(2, name='maxpool_2')(x)
    x = layers.SpatialDropout1D(0.1, name='spatial_dropout_2')(x)
    
    # Third convolutional block
    x = layers.Conv1D(256, 3, activation='relu', padding='same', name='conv1d_3')(x)
    x = layers.BatchNormalization(name='bn_3')(x)
    x = layers.GlobalAveragePooling1D(name='global_avg_pool')(x)
    
    # Dense layers with dropout
    x = layers.Dense(256, activation='relu', name='dense_1')(x)
    x = layers.Dropout(config['DROPOUT_RATE'], name='dropout_1')(x)
    
    x = layers.Dense(128, activation='relu', name='dense_2')(x)
    x = layers.Dropout(config['DROPOUT_RATE'], name='dropout_2')(x)
    
    # Output layer
    out = layers.Dense(n_classes, activation='softmax', name='output')(x)
    
    # Create model
    model = models.Model(inputs=inp, outputs=out, name='Enhanced_CNN_IDS')
    
    # Compile with custom optimizer
    optimizer = tf.keras.optimizers.Adam(learning_rate=config['LEARNING_RATE'])
    
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Build model
input_shape = (X_train_cnn.shape[1], 1)
model = build_enhanced_cnn(input_shape, n_classes, CONFIG)
model.summary()

# =============================================================================
# 8. TRAINING WITH ENHANCED CALLBACKS
# =============================================================================

def setup_training_callbacks(artifacts_dir, config):
    """Setup comprehensive training callbacks"""
    model_path = artifacts_dir / "best_cnn_model.h5"
    
    callbacks_list = [
        callbacks.ModelCheckpoint(
            str(model_path),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        ),
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=config['PATIENCE'],
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        callbacks.CSVLogger(
            str(artifacts_dir / "training_log.csv")
        )
    ]
    
    return callbacks_list

def train_model_with_monitoring(model, train_data, val_data, config, callbacks_list):
    """Train model with comprehensive monitoring"""
    print("\n" + "="*50)
    print("MODEL TRAINING")
    print("="*50)
    
    X_train_cnn, y_train = train_data
    X_val_cnn, y_val = val_data
    
    # Compute class weights for imbalanced dataset
    class_weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = dict(enumerate(class_weights))
    
    print(f"Class weights computed for {len(class_weight_dict)} classes")
    print("Sample class weights:", {k: f"{v:.3f}" for k, v in list(class_weight_dict.items())[:5]})
    
    # Train the model
    print(f"Starting training for up to {config['MAX_EPOCHS']} epochs...")
    
    try:
        history = model.fit(
            X_train_cnn, y_train,
            validation_data=(X_val_cnn, y_val),
            epochs=config['MAX_EPOCHS'],
            batch_size=config['BATCH_SIZE'],
            class_weight=class_weight_dict,
            callbacks=callbacks_list,
            verbose=1
        )
        
        print("Training completed successfully!")
        return history
        
    except Exception as e:
        print(f"Training failed: {e}")
        raise

# Setup and run training
training_callbacks = setup_training_callbacks(ARTIFACTS_DIR, CONFIG)

history = train_model_with_monitoring(
    model, 
    (X_train_cnn, y_train),
    (X_val_cnn, y_val),
    CONFIG,
    training_callbacks
)

# =============================================================================
# 9. TRAINING VISUALIZATION
# =============================================================================

def plot_comprehensive_training_history(history, save_path=None):
    """Plot comprehensive training history"""
    print("\n" + "="*50)
    print("TRAINING VISUALIZATION")
    print("="*50)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))  # Changed to 1x2 layout
    
    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Training', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot loss
    axes[1].plot(history.history['loss'], label='Training', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validation', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to: {save_path}")
    
    plt.show()

# Plot training history
plot_comprehensive_training_history(history, ARTIFACTS_DIR / "training_history.png")

# =============================================================================
# 10. COMPREHENSIVE MODEL EVALUATION
# =============================================================================

def predict_in_batches(model, X, batch_size=1000):
    """Memory-efficient batch prediction"""
    predictions = []
    n_samples = len(X)
    
    print(f"Making predictions in batches of {batch_size}...")
    
    for i in range(0, n_samples, batch_size):
        end_idx = min(i + batch_size, n_samples)
        batch = X[i:end_idx]
        batch_pred = model.predict(batch, verbose=0)
        predictions.append(batch_pred)
        
        if (i // batch_size + 1) % 10 == 0:
            print(f"  Processed {end_idx}/{n_samples} samples")
    
    return np.vstack(predictions)

def comprehensive_model_evaluation(model, X_test, y_test, label_encoder, save_dir=None):
    """Comprehensive model evaluation with multiple metrics"""
    print("\n" + "="*50)
    print("CNN MODEL EVALUATION")
    print("="*50)
    
    # Get predictions
    y_pred_proba = predict_in_batches(model, X_test, batch_size=1000)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Calculate comprehensive metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
        'precision_weighted': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall_weighted': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1_weighted': f1_score(y_test, y_pred, average='weighted', zero_division=0)
    }
    
    print("CNN Model Performance Metrics:")
    print("-" * 40)
    for metric, value in metrics.items():
        print(f"{metric.replace('_', ' ').title():<25}: {value:.4f}")
    
    # Detailed classification report
    class_names = label_encoder.classes_
    print(f"\nDetailed Classification Report:")
    print("-" * 60)
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))
    
    # Plot confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(16, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('CNN Model Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(save_dir / "cnn_confusion_matrix.png", dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_dir}/cnn_confusion_matrix.png")
    
    plt.show()
    
    return y_pred, y_pred_proba, metrics

# Load best model and evaluate
best_model_path = ARTIFACTS_DIR / "best_cnn_model.h5"
model = tf.keras.models.load_model(best_model_path)

# Comprehensive evaluation
y_pred_cnn, y_pred_proba, cnn_metrics = comprehensive_model_evaluation(
    model, X_test_cnn, y_test, label_encoder, ARTIFACTS_DIR
)

# =============================================================================
# 11. ANOMALY DETECTION SETUP
# =============================================================================

def setup_anomaly_detector(X_train_val, y_train_val, label_encoder, config):
    """Setup and train anomaly detector on benign traffic"""
    print("\n" + "="*50)
    print("ANOMALY DETECTOR SETUP")
    print("="*50)
    
    # Find benign class
    class_names = label_encoder.classes_
    benign_class_idx = None
    
    # Try different variations of benign class names
    benign_variants = ['BENIGN', 'Benign', 'benign', 'NORMAL', 'Normal', 'normal']
    
    for variant in benign_variants:
        if variant in class_names:
            benign_class_idx = np.where(class_names == variant)[0][0]
            print(f"Found benign class: '{variant}' at index {benign_class_idx}")
            break
    
    if benign_class_idx is None:
        # Fallback: use most frequent class
        class_counts = np.bincount(y_train_val)
        benign_class_idx = np.argmax(class_counts)
        print(f"Warning: No explicit benign class found. Using most frequent class at index {benign_class_idx}")
        print(f"Class name: '{class_names[benign_class_idx]}'")
    
    # Extract benign samples
    benign_mask = (y_train_val == benign_class_idx)
    X_benign = X_train_val[benign_mask]
    
    print(f"Training anomaly detector on {len(X_benign):,} benign samples")
    print(f"Contamination rate: {config['CONTAMINATION']}")
    
    # Train Isolation Forest
    anomaly_detector = IsolationForest(
        n_estimators=200,
        contamination=config['CONTAMINATION'],
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    anomaly_detector.fit(X_benign)
    
    print("Anomaly detector training completed!")
    
    return anomaly_detector, benign_class_idx

# Setup anomaly detector
anomaly_detector, benign_class_idx = setup_anomaly_detector(
    X_train_val, y_train_val, label_encoder, CONFIG
)

# =============================================================================
# 12. INTEGRATED IDS PREDICTION SYSTEM
# =============================================================================

def integrated_ids_predict(X, cnn_model, anomaly_detector, benign_class_idx, 
                          confidence_threshold=0.8, batch_size=1000):
    """
    Integrated IDS prediction combining CNN and anomaly detection
    """
    print(f"Running integrated IDS prediction on {len(X):,} samples...")
    
    # Get CNN predictions in batches
    cnn_proba = predict_in_batches(cnn_model, X.reshape((X.shape[0], X.shape[1], 1)), batch_size)
    cnn_preds = np.argmax(cnn_proba, axis=1)
    cnn_confidence = np.max(cnn_proba, axis=1)
    
    # Get anomaly scores in batches
    print("Computing anomaly scores...")
    anomaly_scores = []
    is_anomaly = []
    
    for i in range(0, len(X), batch_size):
        end_idx = min(i + batch_size, len(X))
        batch = X[i:end_idx]
        
        batch_scores = anomaly_detector.decision_function(batch)
        batch_anomaly = anomaly_detector.predict(batch) == -1
        
        anomaly_scores.extend(batch_scores)
        is_anomaly.extend(batch_anomaly)
        
        if (i // batch_size + 1) % 10 == 0:
            print(f"  Processed {end_idx}/{len(X)} samples for anomaly detection")
    
    anomaly_scores = np.array(anomaly_scores)
    is_anomaly = np.array(is_anomaly)
    
    # Combine predictions
    final_preds = []
    final_confidence = []
    unknown_attack_label = len(np.unique(y_train_val))  # New label for unknown attacks
    
    for i in range(len(cnn_preds)):
        cnn_pred = cnn_preds[i]
        cnn_conf = cnn_confidence[i]
        
        # If CNN predicts benign with high confidence
        if cnn_pred == benign_class_idx and cnn_conf > confidence_threshold:
            # Check for anomaly
            if is_anomaly[i]:
                final_preds.append(unknown_attack_label)
                # Convert anomaly score to confidence (higher negative score = more anomalous)
                final_confidence.append(min(0.95, abs(anomaly_scores[i]) / 2))
            else:
                final_preds.append(cnn_pred)
                final_confidence.append(cnn_conf)
        else:
            # Trust CNN prediction for attacks or low-confidence benign
            final_preds.append(cnn_pred)
            final_confidence.append(cnn_conf)
    
    return np.array(final_preds), np.array(final_confidence)

# Apply integrated prediction
print("\n" + "="*50)
print("INTEGRATED IDS EVALUATION")
print("="*50)

y_pred_ids, confidence_scores = integrated_ids_predict(
    X_test, model, anomaly_detector, benign_class_idx
)

# =============================================================================
# 13. FINAL EVALUATION AND COMPARISON
# =============================================================================

def compare_cnn_vs_ids_performance(y_test, y_pred_cnn, y_pred_ids, label_encoder, save_dir=None):
    """Compare CNN vs IDS performance"""
    
    # Create extended class names for IDS (includes unknown attacks)
    extended_classes = list(label_encoder.classes_) + ['UNKNOWN_ATTACK']
    
    print("PERFORMANCE COMPARISON: CNN vs Integrated IDS")
    print("="*60)
    
    # CNN Performance (original classes only)
    print("CNN MODEL PERFORMANCE:")
    print("-" * 30)
    cnn_accuracy = accuracy_score(y_test, y_pred_cnn)
    cnn_f1_weighted = f1_score(y_test, y_pred_cnn, average='weighted')
    cnn_f1_macro = f1_score(y_test, y_pred_cnn, average='macro')
    
    print(f"Accuracy:           {cnn_accuracy:.4f}")
    print(f"F1-Score (Weighted): {cnn_f1_weighted:.4f}")
    print(f"F1-Score (Macro):   {cnn_f1_macro:.4f}")
    
    # IDS Performance (for known classes)
    print("\nINTEGRATED IDS PERFORMANCE:")
    print("-" * 30)
    
    # Filter out unknown attacks for fair comparison
    known_mask = y_pred_ids < len(label_encoder.classes_)
    if np.sum(known_mask) > 0:
        ids_accuracy = accuracy_score(y_test[known_mask], y_pred_ids[known_mask])
        ids_f1_weighted = f1_score(y_test[known_mask], y_pred_ids[known_mask], average='weighted')
        ids_f1_macro = f1_score(y_test[known_mask], y_pred_ids[known_mask], average='macro')
        
        print(f"Accuracy (Known):   {ids_accuracy:.4f}")
        print(f"F1-Score (Weighted): {ids_f1_weighted:.4f}")
        print(f"F1-Score (Macro):   {ids_f1_macro:.4f}")
    
    # Unknown attack detection
    unknown_attacks_detected = np.sum(y_pred_ids == len(label_encoder.classes_))
    print(f"\nUnknown Attacks Detected: {unknown_attacks_detected}")
    print(f"Percentage of Total:     {unknown_attacks_detected/len(y_test)*100:.2f}%")
    
    # Detailed classification report for IDS
    print(f"\nDetailed IDS Classification Report:")
    print("-" * 50)
    print(classification_report(y_test, y_pred_ids, target_names=extended_classes, zero_division=0))
    
    # Plot comparison confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # CNN Confusion Matrix
    cm_cnn = confusion_matrix(y_test, y_pred_cnn)
    sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
    axes[0].set_title('CNN Model Confusion Matrix', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    
    # IDS Confusion Matrix
    cm_ids = confusion_matrix(y_test, y_pred_ids, labels=range(len(extended_classes)))
    sns.heatmap(cm_ids, annot=True, fmt='d', cmap='Oranges', ax=axes[1],
                xticklabels=extended_classes, yticklabels=extended_classes)
    axes[1].set_title('Integrated IDS Confusion Matrix', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    
    # Rotate x-axis labels
    for ax in axes:
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(save_dir / "cnn_vs_ids_comparison.png", dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to: {save_dir}/cnn_vs_ids_comparison.png")
    
    plt.show()
    
    return {
        'cnn_accuracy': cnn_accuracy,
        'cnn_f1_weighted': cnn_f1_weighted,
        'ids_accuracy': ids_accuracy if 'ids_accuracy' in locals() else 0,
        'ids_f1_weighted': ids_f1_weighted if 'ids_f1_weighted' in locals() else 0,
        'unknown_attacks': unknown_attacks_detected
    }

# Compare performances
comparison_results = compare_cnn_vs_ids_performance(
    y_test, y_pred_cnn, y_pred_ids, label_encoder, ARTIFACTS_DIR
)

# =============================================================================
# 14. PRODUCTION-READY ARTIFACT SAVING
# =============================================================================

def save_production_artifacts(model, scaler, label_encoder, selected_features, 
                            anomaly_detector, benign_class_idx, config, 
                            comparison_results, save_dir):
    """Save all artifacts needed for production deployment"""
    
    print("\n" + "="*50)
    print("SAVING PRODUCTION ARTIFACTS")
    print("="*50)
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
    
    # 1. Save the trained CNN model
    model_path = save_dir / "final_cnn_ids_model.h5"
    model.save(model_path)
    print(f"✓ CNN model saved: {model_path}")
    
    # 2. Save preprocessors
    with open(save_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("✓ Feature scaler saved: scaler.pkl")
    
    with open(save_dir / "label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)
    print("✓ Label encoder saved: label_encoder.pkl")
        
    with open(save_dir / "anomaly_detector.pkl", "wb") as f:
        pickle.dump(anomaly_detector, f)
    print("✓ Anomaly detector saved: anomaly_detector.pkl")
    
    # 3. Save configuration and metadata
    model_metadata = {
        "model_info": {
            "architecture": "Enhanced CNN + Isolation Forest",
            "framework": "TensorFlow/Keras",
            "version": tf.__version__,
            "input_shape": [len(selected_features), 1],
            "n_classes": len(label_encoder.classes_),
            "n_features": len(selected_features)
        },
        "data_info": {
            "dataset": "CICIDS2017",
            "total_samples": len(y_train) + len(y_val) + len(y_test),
            "train_samples": len(y_train),
            "val_samples": len(y_val), 
            "test_samples": len(y_test),
            "benign_class_idx": int(benign_class_idx)
        },
        "feature_info": {
            "selected_features": selected_features,
            "n_selected_features": len(selected_features),
            "correlation_threshold": config['CORRELATION_THRESHOLD'],
            "feature_selection_method": "ExtraTreesClassifier"
        },
        "model_config": config,
        "class_info": {
            "class_names": label_encoder.classes_.tolist(),
            "extended_classes": list(label_encoder.classes_) + ['UNKNOWN_ATTACK'],
            "benign_class_name": label_encoder.classes_[benign_class_idx]
        },
        "performance": comparison_results,
        "training_info": {
            "timestamp": pd.Timestamp.now().isoformat(),
            "epochs_trained": len(history.history['accuracy']),
            "best_val_accuracy": max(history.history['val_accuracy']),
            "best_val_loss": min(history.history['val_loss'])
        }
    }
    
    # Save metadata as JSON
    with open(save_dir / "model_metadata.json", "w") as f:
        json.dump(model_metadata, f, indent=2, default=str)
    print("✓ Model metadata saved: model_metadata.json")
    
    # 4. Save training history
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(save_dir / "training_history.csv", index=False)
    print("✓ Training history saved: training_history.csv")
    
    # 5. Create deployment README
    readme_content = f"""# CICIDS2017 Intrusion Detection System - Production Artifacts

## Model Information
- **Architecture**: Enhanced CNN + Isolation Forest Anomaly Detection
- **Dataset**: CICIDS2017
- **Framework**: TensorFlow {tf.__version__}
- **Training Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## Performance Summary
- **CNN Accuracy**: {comparison_results['cnn_accuracy']:.4f}
- **IDS Accuracy**: {comparison_results.get('ids_accuracy', 'N/A'):.4f}
- **CNN F1-Score**: {comparison_results['cnn_f1_weighted']:.4f}
- **Unknown Attacks Detected**: {comparison_results['unknown_attacks']}

## Files Description
- `final_cnn_ids_model.h5` - Trained CNN model
- `scaler.pkl` - Feature scaler (StandardScaler)
- `label_encoder.pkl` - Label encoder for attack classes
- `anomaly_detector.pkl` - Isolation Forest for unknown attack detection
- `model_metadata.json` - Complete model configuration and metadata
- `training_history.csv` - Training metrics per epoch
- `training_history.png` - Training visualization
- `cnn_confusion_matrix.png` - CNN model confusion matrix
- `cnn_vs_ids_comparison.png` - Performance comparison plots

## Usage in Production
```python
import tensorflow as tf
import pickle
import json
import numpy as np

# Load model and artifacts
model = tf.keras.models.load_model('final_cnn_ids_model.h5')
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)
with open('anomaly_detector.pkl', 'rb') as f:
    anomaly_detector = pickle.load(f)
with open('model_metadata.json', 'r') as f:
    metadata = json.load(f)

# Extract feature vector (ensure correct feature order from metadata)
selected_features = metadata['feature_info']['selected_features']
```

## Integration Notes
- Ensure input features match the exact order in `selected_features`
- Scale input features using the saved scaler
- Reshape for CNN: (n_samples, n_features, 1)
- Use anomaly detector for benign traffic validation
- Check `benign_class_idx` in metadata for anomaly detection logic

## Model Classes
{chr(10).join([f"- {i}: {class_name}" for i, class_name in enumerate(label_encoder.classes_)])}
- {len(label_encoder.classes_)}: UNKNOWN_ATTACK (anomaly detection)
"""
    
    with open(save_dir / "README.md", "w", encoding='utf-8') as f:
        f.write(readme_content)
    print("✓ Deployment README saved: README.md")
    
    print(f"\n🎉 All production artifacts saved successfully!")
    print(f"📁 Artifacts location: {save_dir}")
    print(f"💾 Total files created: {len(list(save_dir.glob('*')))}")
    
    # Show directory contents
    print(f"\n📋 Files created:")
    for file_path in sorted(save_dir.glob('*')):
        file_size = file_path.stat().st_size / (1024*1024)  # MB
        print(f"   {file_path.name:<30} ({file_size:.1f} MB)")
    
    return model_metadata

# Save all production artifacts
final_metadata = save_production_artifacts(
    model, scaler, label_encoder, selected_features,
    anomaly_detector, benign_class_idx, CONFIG,
    comparison_results, ARTIFACTS_DIR
)

# =============================================================================
# 15. FINAL SUMMARY AND RECOMMENDATIONS
# =============================================================================

print("\n" + "="*60)
print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
print("="*60)

print(f"\n📊 FINAL RESULTS SUMMARY:")
print(f"{'='*40}")
print(f"Dataset Size:           {len(y_train) + len(y_val) + len(y_test):,} samples")
print(f"Number of Classes:      {len(label_encoder.classes_)}")
print(f"Features Selected:      {len(selected_features)} out of {len(feature_names)}")
print(f"Training Samples:       {len(y_train):,}")
print(f"Validation Samples:     {len(y_val):,}")
print(f"Test Samples:           {len(y_test):,}")

print(f"\n🎯 MODEL PERFORMANCE:")
print(f"{'='*30}")
print(f"CNN Test Accuracy:      {comparison_results['cnn_accuracy']:.4f}")
print(f"CNN F1-Score:          {comparison_results['cnn_f1_weighted']:.4f}")
if 'ids_accuracy' in comparison_results and comparison_results['ids_accuracy'] > 0:
    print(f"IDS Test Accuracy:      {comparison_results['ids_accuracy']:.4f}")
    print(f"IDS F1-Score:          {comparison_results['ids_f1_weighted']:.4f}")
print(f"Unknown Attacks Found:  {comparison_results['unknown_attacks']}")

print(f"\n🔧 NEXT STEPS FOR DEPLOYMENT:")
print(f"{'='*35}")
print("1. Update Flask backend with new artifact paths")
print("2. Test integration with the dashboard")
print("3. Validate feature extraction pipeline")
print("4. Set up monitoring for model performance")
print("5. Consider A/B testing with current system")

print(f"\n💡 RECOMMENDATIONS:")
print(f"{'='*25}")
print("• Monitor model performance in production")
print("• Retrain periodically with new attack data") 
print("• Consider ensemble methods for critical environments")
print("• Implement feedback loop for unknown attack validation")
print("• Set up alerts for high anomaly detection rates")

print(f"\n✅ Pipeline completed! All artifacts saved in: {ARTIFACTS_DIR}")