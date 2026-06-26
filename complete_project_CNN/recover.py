import json
import pickle
import logging
from pathlib import Path
import tensorflow as tf

from core.config import CONFIG, DATA_DIR, ARTIFACTS_DIR
from core.data_loader import load_cicids_data
from core.preprocessor import (
    preprocess_data, prepare_features_and_target, 
    remove_highly_correlated_features, select_top_features, 
    prepare_final_datasets
)
from core.model_builder import setup_anomaly_detector, AttentionLayer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_recovery():
    logger.info("Initializing Recovery Process...")
    
    # 1. Load Data
    logger.info("Loading raw Parquet files (this will take a minute)...")
    df = load_cicids_data(DATA_DIR)
    
    # 2. Run Deterministic Preprocessing
    logger.info("Running deterministic preprocessing to recover exact Scaler and LabelEncoder...")
    df_clean = preprocess_data(df)
    X_prep, y, preprocessor, feature_names = prepare_features_and_target(df_clean)
    X_filtered, dropped_cols = remove_highly_correlated_features(X_prep, threshold=CONFIG['CORRELATION_THRESHOLD'])
    
    # Needs to match exact random_state
    X_selected, selected_features = select_top_features(X_filtered, y, top_k=CONFIG['TOP_K_FEATURES'])
    
    (X_train_cnn, X_val_cnn, X_test_cnn, y_train, y_val, y_test,
     X_train_val, y_train_val, X_test, scaler, label_encoder) = prepare_final_datasets(X_selected, y, CONFIG)
    
    n_classes = len(label_encoder.classes_)
    
    # 3. Fit Anomaly Detector (This is what crashed)
    logger.info("Re-fitting IsolationForest anomaly detector on 2D data...")
    anomaly_detector, benign_class_idx = setup_anomaly_detector(X_train_val, y_train_val, label_encoder, CONFIG)
    
    # 4. Recover best_cnn_model.h5
    best_model_path = ARTIFACTS_DIR / "best_cnn_model.h5"
    if not best_model_path.exists():
        logger.error(f"Cannot find {best_model_path}! Recovery impossible.")
        return
        
    logger.info("Loading checkpoints from best_cnn_model.h5...")
    model = tf.keras.models.load_model(str(best_model_path), custom_objects={'AttentionLayer': AttentionLayer})
    
    # 5. Save everything properly!
    logger.info("Saving all correct artifacts...")
    model.save(ARTIFACTS_DIR / "final_cnn_ids_model.h5")
    with open(ARTIFACTS_DIR / "scaler.pkl", "wb") as f: pickle.dump(scaler, f)
    with open(ARTIFACTS_DIR / "label_encoder.pkl", "wb") as f: pickle.dump(label_encoder, f)
    with open(ARTIFACTS_DIR / "anomaly_detector.pkl", "wb") as f: pickle.dump(anomaly_detector, f)
    
    metadata = {
        "feature_info": {
            "num_features": len(selected_features),
            "selected_features": selected_features
        },
        "class_info": {
            "num_classes": n_classes,
            "class_names": list(label_encoder.classes_)
        },
        "data_info": {
            "benign_class_idx": int(benign_class_idx)
        }
    }
    with open(ARTIFACTS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
        
    logger.info("✓ RECOVERY SUCCESSFUL! All models and artifacts are fully saved.")

if __name__ == "__main__":
    run_recovery()
