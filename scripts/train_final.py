"""Train final models on train + leaderboard data and write submission."""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

from utils import (
    TASKS,
    load_training_data,
    load_leaderboard_data,
    load_test_data,
    merge_train_leaderboard,
    format_submission,
    load_features,
    align_test_features,
    add_clean_smiles,
    get_rf_params
)


def train_final_models(data_dir: Path,
                      features_dir: Path,
                      models_dir: Path,
                      output_dir: Path,
                      random_state: int = 42):
    """
    Train final models on all available data and generate submission.

    Args:
        data_dir: Path to data directory
        features_dir: Path to features directory
        models_dir: Path to save final models
        output_dir: Path to save final submission
        random_state: Random seed
    """
    print("Final training (train + leaderboard)")
    print("Loading data...")
    train_data = load_training_data(data_dir)

    # Load leaderboard data
    print("Loading leaderboard labels...")
    lb_data = load_leaderboard_data(data_dir)

    # Merge training and leaderboard data
    print("Merging training + leaderboard...")
    merged_data = merge_train_leaderboard(train_data, lb_data)

    # Load test data
    print("Loading test data...")
    test_df = load_test_data(data_dir)

    # Load precomputed features
    print("Loading precomputed features...")
    train_features, test_features_full, fp_cols, rdkit_cols = load_features(
        features_dir,
        combine_train_test=True
    )
    print(f"Features: train {train_features.shape}, test {test_features_full.shape}")

    # Align test features with test data
    test_df, test_features = align_test_features(test_df, test_features_full)
    print(f"Test features aligned: {test_features.shape}")

    # Prepare test feature matrix once
    X_test = test_features[fp_cols + rdkit_cols].fillna(0).values

    print(f"Feature counts: fp={len(fp_cols)}, desc={len(rdkit_cols)}")

    # Storage for final predictions
    final_predictions = {
        'source1': {},  # XGBoost balanced
        'source2': {},  # RandomForest for rare tasks
        'source3': {}   # Simple XGBoost baseline
    }

    # Train final models per task
    for task, info in TASKS.items():
        # Load merged task data
        task_df = add_clean_smiles(merged_data[task].copy())

        # Merge with features
        task_features = task_df.merge(
            train_features[['clean_smiles'] + fp_cols + rdkit_cols],
            on='clean_smiles',
            how='left'
        )

        # Extract features and labels
        X_all = task_features[fp_cols + rdkit_cols].fillna(0).values
        y_all = task_features['label'].values

        print(f"Task {task}: n={len(task_df)}, pos={y_all.mean():.4f}")

        # Train Source 1: XGBoost balanced
        model1 = XGBClassifier(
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
        model1.fit(X_all, y_all)
        final_predictions['source1'][task] = model1.predict_proba(X_test)[:, 1]
        joblib.dump(model1, models_dir / f'final_source1_{task}.joblib')
        # Train Source 2: RandomForest
        model2 = RandomForestClassifier(**get_rf_params(task, random_state))
        model2.fit(X_all, y_all)
        final_predictions['source2'][task] = model2.predict_proba(X_test)[:, 1]
        joblib.dump(model2, models_dir / f'final_source2_{task}.joblib')
        # Train Source 3: Simple XGBoost
        model3 = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0
        )
        model3.fit(X_all, y_all)
        final_predictions['source3'][task] = model3.predict_proba(X_test)[:, 1]
        joblib.dump(model3, models_dir / f'final_source3_{task}.joblib')
    # Load stacking models
    print("Stacking final predictions...")

    stacked_predictions = {}

    for task, info in TASKS.items():
        # Load stacking model
        stacker_path = models_dir / f'../base/stacker_{task}.joblib'

        if not stacker_path.exists():
            raise FileNotFoundError(
                f"Missing stacker model: {stacker_path}. Run scripts/stack_submissions.py first."
            )

        stacker = joblib.load(stacker_path)
        # Stack predictions from source models
        X_stack = np.column_stack([
            final_predictions['source1'][task],
            final_predictions['source2'][task],
            final_predictions['source3'][task]
        ])

        stacked_pred = stacker.predict_proba(X_stack)[:, 1]

        stacked_predictions[task] = stacked_pred

    # Create final submission
    print("Writing final submission...")

    format_submission(
        predictions=stacked_predictions,
        test_df=test_df,
        output_path=output_dir / 'submission_final.csv'
    )

    print(f"Saved: {output_dir / 'submission_final.csv'}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train final models on all data for EUOS25')
    parser.add_argument('--data-dir', type=str, default='data',
                       help='Path to data directory')
    parser.add_argument('--features-dir', type=str, default='features',
                       help='Path to features directory')
    parser.add_argument('--models-dir', type=str, default='models/final',
                       help='Path to save final models')
    parser.add_argument('--output-dir', type=str, default='output',
                       help='Path to save final submission')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random seed')

    args = parser.parse_args()

    # Convert to Path objects
    data_dir = Path(args.data_dir)
    features_dir = Path(args.features_dir)
    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir)

    # Create directories
    models_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Train final models
    train_final_models(
        data_dir=data_dir,
        features_dir=features_dir,
        models_dir=models_dir,
        output_dir=output_dir,
        random_state=args.random_state
    )
