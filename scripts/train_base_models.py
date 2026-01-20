"""Train base models and write source submissions."""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from utils import (
    TASKS,
    load_training_data,
    load_test_data,
    compute_murcko_scaffold,
    load_features,
    align_test_features,
    add_clean_smiles,
    get_rf_params,
    format_submission
)


def train_source_models(data_dir: Path,
                       features_dir: Path,
                       models_dir: Path,
                       source_submissions_dir: Path,
                       n_folds: int = 5,
                       random_state: int = 42):
    """
    Train all source models and generate predictions.

    Args:
        data_dir: Path to data directory
        features_dir: Path to features directory
        models_dir: Path to save models
        source_submissions_dir: Path to save source submissions
        n_folds: Number of CV folds
        random_state: Random seed
    """
    print("Base model training")
    print("Loading data...")
    train_data = load_training_data(data_dir)

    # Load test data
    print("Loading test data...")
    test_df = load_test_data(data_dir)

    # Load precomputed features
    print("Loading precomputed features...")
    train_features, test_features_full, fp_cols, rdkit_cols = load_features(features_dir)
    print(f"Features: train {train_features.shape}, test {test_features_full.shape}")

    # Align test features with test data
    test_df, test_features = align_test_features(test_df, test_features_full)
    print(f"Test features aligned: {test_features.shape}")

    # Prepare test feature matrix once
    X_test = test_features[fp_cols + rdkit_cols].fillna(0).values

    print(f"Feature counts: fp={len(fp_cols)}, desc={len(rdkit_cols)}")

    # Initialize storage for predictions
    source_predictions = {
        'source1': {},  # XGBoost balanced
        'source2': {},  # RandomForest for rare tasks
        'source3': {}   # Simple XGBoost baseline
    }

    # Train per task
    for task, info in TASKS.items():
        # Load task data
        task_df = add_clean_smiles(train_data[task].copy())

        # Merge with features
        task_features = task_df.merge(
            train_features[['clean_smiles'] + fp_cols + rdkit_cols],
            on='clean_smiles',
            how='left'
        )

        # Extract features and labels
        X_all = task_features[fp_cols + rdkit_cols].fillna(0).values
        y_all = task_features['label'].values

        # Compute scaffolds for grouping
        task_features['scaffold'] = task_features['clean_smiles'].apply(
            lambda x: compute_murcko_scaffold(x) if pd.notna(x) else None
        )
        scaffolds = task_features['scaffold'].fillna('none').values

        print(f"Task {task}: n={len(task_df)}, pos={y_all.mean():.4f}")

        # Cross-validation with scaffold splits
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

        # Storage for test predictions
        test_preds_source1 = []
        test_preds_source2 = []
        test_preds_source3 = []

        # Train models across folds
        for fold, (train_idx, _) in enumerate(cv.split(X_all, y_all, groups=scaffolds)):
            print(f"  Fold {fold + 1}/{n_folds}")

            X_train = X_all[train_idx]
            y_train = y_all[train_idx]

            # Source 1: XGBoost balanced
            model1 = XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=len(y_train[y_train == 0]) / max(len(y_train[y_train == 1]), 1),
                random_state=random_state,
                n_jobs=-1,
                verbosity=0
            )
            model1.fit(X_train, y_train)
            test_preds_source1.append(model1.predict_proba(X_test)[:, 1])

            # Source 2: RandomForest (task-specific optimization)
            model2 = RandomForestClassifier(**get_rf_params(task, random_state))
            model2.fit(X_train, y_train)
            test_preds_source2.append(model2.predict_proba(X_test)[:, 1])

            # Source 3: Simple XGBoost baseline
            model3 = XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=random_state,
                n_jobs=-1,
                verbosity=0
            )
            model3.fit(X_train, y_train)
            test_preds_source3.append(model3.predict_proba(X_test)[:, 1])

        # Average test predictions across folds
        test_pred1 = np.mean(test_preds_source1, axis=0)
        test_pred2 = np.mean(test_preds_source2, axis=0)
        test_pred3 = np.mean(test_preds_source3, axis=0)

        # Store predictions
        source_predictions['source1'][task] = test_pred1
        source_predictions['source2'][task] = test_pred2
        source_predictions['source3'][task] = test_pred3

        # Train final models on all data for saving
        print("  Saving base models...")
        final_model1 = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=len(y_all[y_all == 0]) / max(len(y_all[y_all == 1]), 1),
            random_state=random_state,
            n_jobs=-1,
            verbosity=0
        )
        final_model1.fit(X_all, y_all)
        joblib.dump(final_model1, models_dir / f'base_source1_{task}.joblib')

        # Task-specific RandomForest params (same as CV)
        final_model2 = RandomForestClassifier(**get_rf_params(task, random_state))
        final_model2.fit(X_all, y_all)
        joblib.dump(final_model2, models_dir / f'base_source2_{task}.joblib')

        final_model3 = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0
        )
        final_model3.fit(X_all, y_all)
        joblib.dump(final_model3, models_dir / f'base_source3_{task}.joblib')

        print(f"  Saved models to {models_dir}")

    # Create source submissions
    print("Writing source submissions...")

    for source_name, task_preds in source_predictions.items():
        output_path = source_submissions_dir / f'{source_name}.csv'
        format_submission(task_preds, test_df, output_path)

    print("Base model training complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train base models for EUOS25 stacking')
    parser.add_argument('--data-dir', type=str, default='data',
                       help='Path to data directory')
    parser.add_argument('--features-dir', type=str, default='features',
                       help='Path to features directory')
    parser.add_argument('--models-dir', type=str, default='models/base',
                       help='Path to save models')
    parser.add_argument('--source-submissions-dir', type=str, default='source_submissions',
                       help='Path to save source submissions')
    parser.add_argument('--n-folds', type=int, default=5,
                       help='Number of CV folds')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random seed')

    args = parser.parse_args()

    # Convert to Path objects
    data_dir = Path(args.data_dir)
    features_dir = Path(args.features_dir)
    models_dir = Path(args.models_dir)
    source_submissions_dir = Path(args.source_submissions_dir)

    # Create directories
    models_dir.mkdir(parents=True, exist_ok=True)
    source_submissions_dir.mkdir(parents=True, exist_ok=True)

    # Train models
    train_source_models(
        data_dir=data_dir,
        features_dir=features_dir,
        models_dir=models_dir,
        source_submissions_dir=source_submissions_dir,
        n_folds=args.n_folds,
        random_state=args.random_state
    )
