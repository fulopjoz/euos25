"""Shared utilities for data loading and formatting."""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


# Task definitions
TASKS = {
    'trans_340': {
        'name': 'Transmittance(340)',
        'train_file': 'euos25_challenge_train_transmittance340.csv'
    },
    'trans_450': {
        'name': 'Transmittance(450)',
        'train_file': 'euos25_challenge_train_transmittance450.csv'
    },
    'fluo_340': {
        'name': 'Fluorescence(340/450)',
        'train_file': 'euos25_challenge_train_fluorescence340_450.csv'
    },
    'fluo_480': {
        'name': 'Fluorescence(>480)',
        'train_file': 'euos25_challenge_train_fluorescence480.csv'
    }
}

# Expected fingerprint sizes for best-performing setup (skfp)
EXPECTED_ECFP_SIZE = 2048
EXPECTED_PUBCHEM_SIZE = 881
EXPECTED_PHYSCHEM_SIZE = 2048
EXPECTED_FP_SIZE = EXPECTED_ECFP_SIZE + EXPECTED_PUBCHEM_SIZE + EXPECTED_PHYSCHEM_SIZE

FP_PREFIXES = ('fp_', 'ecfp_', 'pubchem_', 'physchem_', 'maccs_')


def load_training_data(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """
    Load all training data files.

    Args:
        data_dir: Path to data directory

    Returns:
        Dictionary mapping task names to DataFrames
    """
    train_data = {}

    for task, info in TASKS.items():
        file_path = data_dir / info['train_file']
        df = pd.read_csv(file_path)

        # Rename label column to 'label' for consistency
        # Find the column that contains the target (exclude ID columns and SMILES)
        label_col = [c for c in df.columns if c not in ['N', 'ID', 'SMILES']]
        if label_col:
            df = df.rename(columns={label_col[0]: 'label'})

        train_data[task] = df
        print(f"Loaded {task}: {len(df)} molecules")

    return train_data


def load_leaderboard_data(data_dir: Path) -> pd.DataFrame:
    """
    Load leaderboard ground truth data.

    Args:
        data_dir: Path to data directory

    Returns:
        DataFrame with leaderboard ground truth labels
    """
    lb_path = data_dir / 'euos_challenge_2025_leaderboard.csv'
    lb_df = pd.read_csv(lb_path)
    print(f"Loaded leaderboard data: {len(lb_df)} molecules")
    return lb_df


def load_test_data(data_dir: Path) -> pd.DataFrame:
    """
    Load test data.

    Args:
        data_dir: Path to data directory

    Returns:
        DataFrame with test SMILES
    """
    test_path = data_dir / 'euos25_challenge_test.csv'
    test_df = pd.read_csv(test_path)
    print(f"Loaded test data: {len(test_df)} molecules")
    return test_df


def standardize_smiles(smiles: str) -> Optional[str]:
    """
    Standardize SMILES string using RDKit.

    Args:
        smiles: Input SMILES string

    Returns:
        Canonical SMILES or None if invalid
    """
    try:
        from rdkit import Chem
        from rdkit.Chem.SaltRemover import SaltRemover

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Remove salts
        remover = SaltRemover()
        mol = remover.StripMol(mol)

        # Return canonical SMILES
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except:
        return None


def compute_murcko_scaffold(smiles: str) -> Optional[str]:
    """
    Compute Murcko scaffold from SMILES.

    Args:
        smiles: Input SMILES string

    Returns:
        Scaffold SMILES or None if computation fails
    """
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold)
    except:
        return None


def merge_train_leaderboard(train_data: Dict[str, pd.DataFrame],
                            lb_data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Merge training and leaderboard data for final model training.

    Args:
        train_data: Dictionary of training DataFrames per task
        lb_data: Leaderboard DataFrame with ground truth labels

    Returns:
        Dictionary of merged DataFrames per task
    """
    merged_data = {}

    for task, info in TASKS.items():
        train_df = train_data[task].copy()

        # Extract relevant columns from leaderboard data
        lb_subset = lb_data[['SMILES', info['name']]].copy()
        lb_subset.columns = ['SMILES', 'label']

        # Remove any NaN labels
        lb_subset = lb_subset.dropna(subset=['label'])

        # Concatenate
        merged_df = pd.concat([train_df, lb_subset], ignore_index=True)
        merged_df = merged_df.drop_duplicates(subset=['SMILES'])

        merged_data[task] = merged_df
        print(f"Merged {task}: {len(train_df)} train + {len(lb_subset)} LB = {len(merged_df)} total")

    return merged_data


def format_submission(predictions: Dict[str, np.ndarray],
                     test_df: pd.DataFrame,
                     output_path: Path) -> None:
    """
    Format predictions as submission CSV.

    Args:
        predictions: Dictionary mapping task names to prediction arrays
        test_df: Test DataFrame (for ordering)
        output_path: Path to save submission CSV
    """
    # Create submission DataFrame
    submission = pd.DataFrame({
        'Transmittance(340)': predictions['trans_340'],
        'Transmittance(450)': predictions['trans_450'],
        'Fluorescence(340/450)': predictions['fluo_340'],
        'Fluorescence(>480)': predictions['fluo_480']
    })

    # Verify shape
    assert len(submission) == len(test_df), f"Submission has {len(submission)} rows, expected {len(test_df)}"

    # Save without index
    submission.to_csv(output_path, index=False)
    print(f"Saved submission to {output_path}")
    print(f"Shape: {submission.shape}")


def add_clean_smiles(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with canonical clean_smiles for alignment."""
    df = df.copy()
    df['clean_smiles'] = df['SMILES'].apply(standardize_smiles)
    return df


def get_feature_columns(feature_df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Split feature columns into fingerprint and descriptor lists."""
    fp_cols = [c for c in feature_df.columns if c.startswith(FP_PREFIXES)]
    desc_cols = [c for c in feature_df.columns if c not in fp_cols and c != 'clean_smiles']
    return fp_cols, desc_cols


def load_features(features_dir: Path,
                  combine_train_test: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Load train/test feature files and enforce identical schema.

    Args:
        features_dir: Path to features directory
        combine_train_test: If True, return train_features with test rows merged in

    Returns:
        (train_features, test_features_full, fp_cols, desc_cols)
    """
    train_path = features_dir / 'train_rdkit_features_v2.csv'
    test_path = features_dir / 'test_rdkit_features_v2.csv'

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing feature files at {train_path} or {test_path}. "
            "Regenerate via: python scripts/generate_rdkit_features.py"
        )

    train_features = pd.read_csv(train_path)
    test_features_full = pd.read_csv(test_path)

    train_cols = list(train_features.columns)
    test_cols = list(test_features_full.columns)

    if train_cols != test_cols:
        if set(train_cols) == set(test_cols):
            test_features_full = test_features_full[train_cols]
            print("Reordered test feature columns to match train schema.")
        else:
            missing_in_test = [c for c in train_cols if c not in test_cols]
            missing_in_train = [c for c in test_cols if c not in train_cols]
            raise ValueError(
                "Feature schema mismatch between train and test. "
                f"Missing in test: {len(missing_in_test)}; "
                f"missing in train: {len(missing_in_train)}. "
                "Regenerate via: python scripts/generate_rdkit_features.py"
            )

    fp_cols, desc_cols = get_feature_columns(train_features)
    if len(fp_cols) != EXPECTED_FP_SIZE:
        raise ValueError(
            f"Fingerprint size mismatch: expected {EXPECTED_FP_SIZE} bits, got {len(fp_cols)}. "
            "Regenerate via: python scripts/generate_rdkit_features.py"
        )

    if combine_train_test:
        combined = pd.concat([train_features, test_features_full], ignore_index=True)
        train_features = combined.drop_duplicates(subset=['clean_smiles'])

    return train_features, test_features_full, fp_cols, desc_cols


def align_test_features(test_df: pd.DataFrame,
                        test_features_full: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Add clean_smiles to test_df and align features by canonical SMILES.

    Returns:
        (test_df_with_clean_smiles, aligned_test_features)
    """
    test_df = add_clean_smiles(test_df)
    test_features = test_df[['clean_smiles']].merge(
        test_features_full,
        on='clean_smiles',
        how='left'
    )
    return test_df, test_features


def get_rf_params(task: str, random_state: int) -> Dict[str, object]:
    """Task-specific RandomForest hyperparameters."""
    if task == 'trans_450':
        params = {
            'n_estimators': 500,
            'max_depth': 10,
            'min_samples_leaf': 10
        }
    elif task == 'fluo_480':
        params = {
            'n_estimators': 200,
            'max_depth': 15,
            'min_samples_leaf': 5
        }
    else:
        params = {
            'n_estimators': 200,
            'max_depth': 10,
            'min_samples_split': 10,
            'min_samples_leaf': 4
        }

    params.update({
        'class_weight': 'balanced',
        'random_state': random_state,
        'n_jobs': -1
    })
    return params
