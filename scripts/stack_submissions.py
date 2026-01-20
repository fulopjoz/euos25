"""Stack source submissions with a logistic regression meta-learner."""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression

from utils import (
    TASKS,
    load_leaderboard_data,
    load_test_data,
    add_clean_smiles,
    format_submission
)


def stack_submissions(source_submissions_dir: Path,
                     data_dir: Path,
                     models_dir: Path,
                     output_dir: Path,
                     source_names: list = None,
                     random_state: int = 42):
    """
    Stack source submissions using logistic regression.

    Args:
        source_submissions_dir: Path to source submission files
        data_dir: Path to data directory
        models_dir: Path to save stacking models
        output_dir: Path to save stacked submission
        source_names: List of source submission file names (without .csv)
        random_state: Random seed
    """
    print("Stacking submissions")

    if source_names is None:
        source_names = ['source1', 'source2', 'source3']

    # Load leaderboard ground truth
    print("Loading leaderboard labels...")
    lb_df = load_leaderboard_data(data_dir)

    # Load test data
    print("Loading test data...")
    test_df = load_test_data(data_dir)

    # Add canonical SMILES for alignment
    test_df = add_clean_smiles(test_df)
    lb_df = add_clean_smiles(lb_df)

    # Load source submissions
    print(f"Loading {len(source_names)} source submissions...")
    source_submissions = {}

    for source_name in source_names:
        submission_path = source_submissions_dir / f'{source_name}.csv'
        if not submission_path.exists():
            print(f"Warning: {submission_path} not found, skipping...")
            continue

        df = pd.read_csv(submission_path)

        # Verify submission length matches test data
        if len(df) != len(test_df):
            print(f"Warning: {source_name} has {len(df)} rows, expected {len(test_df)}")
            print(f"  This submission may be from before alignment fix. Skipping...")
            print(f"  Please regenerate by running: python scripts/train_base_models.py")
            continue

        df['clean_smiles'] = test_df['clean_smiles'].values
        source_submissions[source_name] = df
        print(f"  Loaded {source_name}: {df.shape}")

    if len(source_submissions) == 0:
        raise ValueError("No source submissions found!")

    # Prepare stacking data
    print("Preparing stacking data...")

    # Merge all sources with leaderboard ground truth
    stacking_data = lb_df[['clean_smiles']].copy()

    for source_name, source_df in source_submissions.items():
        # Merge each source - the task columns from source_df will keep their original names
        # since there are no conflicts with stacking_data (which only has clean_smiles initially)
        merged = stacking_data.merge(
            source_df,
            on='clean_smiles',
            how='left'
        )
        for task, info in TASKS.items():
            task_name = info['name']
            # The merged DataFrame has the task columns with their original names
            if task_name in merged.columns:
                stacking_data[f'{task}_{source_name}'] = merged[task_name]

    # Add ground truth labels
    for task, info in TASKS.items():
        stacking_data[f'{task}_true'] = lb_df[info['name']]

    # Train stacking models per task
    print("Training stacking models...")

    stacked_predictions = {}

    for task, info in TASKS.items():
        # Extract features (predictions from source models)
        feature_cols = [f'{task}_{source_name}' for source_name in source_submissions.keys()]
        X_stack = stacking_data[feature_cols].fillna(0.5).values
        y_stack = stacking_data[f'{task}_true'].values

        # Remove samples with missing labels
        valid_mask = ~np.isnan(y_stack)
        X_stack = X_stack[valid_mask]
        y_stack = y_stack[valid_mask]

        print(f"Task {task}: n={len(y_stack)}, pos={y_stack.mean():.4f}")

        if len(np.unique(y_stack)) < 2:
            print("  Warning: only one class present, using simple average")
            # Just average the predictions
            test_features = []
            for source_name, source_df in source_submissions.items():
                test_features.append(source_df[info['name']].values)
            stacked_pred = np.mean(test_features, axis=0)
        else:
            # Train logistic regression
            stacker = LogisticRegression(
                penalty='l2',
                C=1.0,
                solver='lbfgs',
                max_iter=2000,
                class_weight='balanced',
                random_state=random_state
            )
            stacker.fit(X_stack, y_stack)

            # Save stacking model
            model_path = models_dir / f'stacker_{task}.joblib'
            joblib.dump(stacker, model_path)
            print(f"  Saved {model_path}")

            # Generate predictions on test set
            test_features = []
            for source_name, source_df in source_submissions.items():
                test_features.append(source_df[info['name']].values)
            X_test = np.column_stack(test_features)

            stacked_pred = stacker.predict_proba(X_test)[:, 1]

        stacked_predictions[task] = stacked_pred

    # Create stacked submission
    print("Writing stacked submission...")

    output_path = output_dir / 'submission_stacked.csv'
    format_submission(stacked_predictions, test_df, output_path)
    print("Stacking complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stack submissions for EUOS25')
    parser.add_argument('--source-submissions-dir', type=str, default='source_submissions',
                       help='Path to source submission files')
    parser.add_argument('--data-dir', type=str, default='data',
                       help='Path to data directory')
    parser.add_argument('--models-dir', type=str, default='models/base',
                       help='Path to save stacking models')
    parser.add_argument('--output-dir', type=str, default='output',
                       help='Path to save stacked submission')
    parser.add_argument('--source-names', type=str, nargs='+', default=None,
                       help='List of source names (default: source1 source2 source3)')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random seed')

    args = parser.parse_args()

    # Convert to Path objects
    source_submissions_dir = Path(args.source_submissions_dir)
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir)

    # Create directories
    models_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Stack submissions
    stack_submissions(
        source_submissions_dir=source_submissions_dir,
        data_dir=data_dir,
        models_dir=models_dir,
        output_dir=output_dir,
        source_names=args.source_names,
        random_state=args.random_state
    )
