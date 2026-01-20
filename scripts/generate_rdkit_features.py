"""Generate ECFP4 + PubChem + PhysChem features for train/test sets."""

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from rdkit import Chem

from utils import load_training_data, load_test_data, standardize_smiles

FP_RADIUS = 2
ECFP_SIZE = 2048
PUBCHEM_SIZE = 881
PHYSCHEM_SIZE = 2048


def _collect_train_smiles(data_dir: Path) -> pd.Series:
    train_data = load_training_data(data_dir)
    smiles_frames = [df[['SMILES']] for df in train_data.values()]
    all_smiles = pd.concat(smiles_frames, ignore_index=True)
    return all_smiles['SMILES']


def _standardize_smiles(smiles: pd.Series, label: str) -> List[str]:
    clean = smiles.apply(standardize_smiles)
    total = len(clean)
    clean = clean.dropna()
    clean = clean.drop_duplicates()
    print(f"{label}: {total} raw, {len(clean)} unique clean_smiles")
    return clean.tolist()


def _load_skfp():
    try:
        from skfp.fingerprints import (
            ECFPFingerprint,
            PubChemFingerprint,
            PhysiochemicalPropertiesFingerprint,
        )
        return ECFPFingerprint, PubChemFingerprint, PhysiochemicalPropertiesFingerprint
    except ImportError:
        try:
            from skfp.fingerprints import (
                ECFPFingerprint,
                PubChemFingerprint,
                PhysicochemicalPropertiesFingerprint as PhysiochemicalPropertiesFingerprint,
            )
            return ECFPFingerprint, PubChemFingerprint, PhysiochemicalPropertiesFingerprint
        except ImportError as exc:
            try:
                from scikit_fingerprints.fingerprints import (
                    ECFPFingerprint,
                    PubChemFingerprint,
                    PhysiochemicalPropertiesFingerprint,
                )
                return ECFPFingerprint, PubChemFingerprint, PhysiochemicalPropertiesFingerprint
            except ImportError:
                try:
                    from scikit_fingerprints.fingerprints import (
                        ECFPFingerprint,
                        PubChemFingerprint,
                        PhysicochemicalPropertiesFingerprint as PhysiochemicalPropertiesFingerprint,
                    )
                    return ECFPFingerprint, PubChemFingerprint, PhysiochemicalPropertiesFingerprint
                except ImportError as exc2:
                    raise ImportError(
                        "scikit-fingerprints is required to generate features. "
                        "Install with: pip install scikit-fingerprints"
                    ) from exc2


def _init_ecfp(ecfp_cls):
    for kwargs in (
        {'fp_size': ECFP_SIZE, 'radius': FP_RADIUS, 'n_jobs': -1},
        {'n_bits': ECFP_SIZE, 'radius': FP_RADIUS, 'count': False},
    ):
        try:
            return ecfp_cls(**kwargs)
        except TypeError:
            continue
    return ecfp_cls()


def _init_pubchem(pubchem_cls):
    try:
        return pubchem_cls(n_jobs=-1)
    except TypeError:
        return pubchem_cls()


def _init_physchem(physchem_cls):
    for kwargs in (
        {'fp_size': PHYSCHEM_SIZE, 'n_jobs': -1},
        {'n_bits': PHYSCHEM_SIZE, 'count': False},
        {'n_jobs': -1},
    ):
        try:
            return physchem_cls(**kwargs)
        except TypeError:
            continue
    return physchem_cls()


def _to_numpy(matrix: np.ndarray) -> np.ndarray:
    if hasattr(matrix, 'toarray'):
        matrix = matrix.toarray()
    return np.asarray(matrix)


def _compute_features(clean_smiles: List[str]) -> pd.DataFrame:
    ecfp_cls, pubchem_cls, physchem_cls = _load_skfp()
    ecfp = _init_ecfp(ecfp_cls)
    pubchem = _init_pubchem(pubchem_cls)
    physchem = _init_physchem(physchem_cls)

    mols = [Chem.MolFromSmiles(smi) for smi in clean_smiles]
    valid_idx = [i for i, mol in enumerate(mols) if mol is not None]
    valid_mols = [mol for mol in mols if mol is not None]

    total = len(clean_smiles)
    print(f"  Valid molecules: {len(valid_mols)}/{total}")

    if len(valid_mols) == 0:
        columns = (
            ['clean_smiles'] +
            [f'ecfp_{i}' for i in range(ECFP_SIZE)] +
            [f'pubchem_{i}' for i in range(PUBCHEM_SIZE)] +
            [f'physchem_{i}' for i in range(PHYSCHEM_SIZE)]
        )
        return pd.DataFrame([], columns=columns)

    X_ecfp_valid = _to_numpy(ecfp.transform(valid_mols))
    X_pubchem_valid = _to_numpy(pubchem.transform(valid_mols))
    X_physchem_valid = _to_numpy(physchem.transform(valid_mols))

    if X_ecfp_valid.shape[1] != ECFP_SIZE:
        raise ValueError(f"ECFP size mismatch: expected {ECFP_SIZE}, got {X_ecfp_valid.shape[1]}")
    if X_pubchem_valid.shape[1] != PUBCHEM_SIZE:
        raise ValueError(f"PubChem size mismatch: expected {PUBCHEM_SIZE}, got {X_pubchem_valid.shape[1]}")
    if X_physchem_valid.shape[1] != PHYSCHEM_SIZE:
        raise ValueError(f"PhysChem size mismatch: expected {PHYSCHEM_SIZE}, got {X_physchem_valid.shape[1]}")

    X_ecfp = np.zeros((total, ECFP_SIZE), dtype=np.float32)
    X_pubchem = np.zeros((total, PUBCHEM_SIZE), dtype=np.float32)
    X_physchem = np.zeros((total, PHYSCHEM_SIZE), dtype=np.float32)

    X_ecfp[valid_idx] = X_ecfp_valid
    X_pubchem[valid_idx] = X_pubchem_valid
    X_physchem[valid_idx] = X_physchem_valid

    X = np.hstack([X_ecfp, X_pubchem, X_physchem])
    columns = (
        [f'ecfp_{i}' for i in range(ECFP_SIZE)] +
        [f'pubchem_{i}' for i in range(PUBCHEM_SIZE)] +
        [f'physchem_{i}' for i in range(PHYSCHEM_SIZE)]
    )

    df = pd.DataFrame(X, columns=columns)
    df.insert(0, 'clean_smiles', clean_smiles)
    return df


def generate_features(data_dir: Path, features_dir: Path) -> None:
    features_dir.mkdir(parents=True, exist_ok=True)

    print("Generating skfp features (ECFP4 + PubChem + PhysChem)")
    print(f"ECFP4: radius={FP_RADIUS}, nBits={ECFP_SIZE}")
    print(f"PubChem: {PUBCHEM_SIZE} bits")
    print(f"PhysChem: {PHYSCHEM_SIZE} bits")

    # Train features (all unique molecules across tasks)
    print("Collecting training SMILES...")
    train_smiles = _collect_train_smiles(data_dir)
    train_clean = _standardize_smiles(train_smiles, "Train")
    print("Computing train features...")
    train_df = _compute_features(train_clean)
    train_path = features_dir / 'train_rdkit_features_v2.csv'
    train_df.to_csv(train_path, index=False)
    print(f"Wrote {train_path} ({train_df.shape})")

    # Test features
    print("Collecting test SMILES...")
    test_df = load_test_data(data_dir)
    test_clean = _standardize_smiles(test_df['SMILES'], "Test")
    print("Computing test features...")
    test_features = _compute_features(test_clean)
    test_path = features_dir / 'test_rdkit_features_v2.csv'
    test_features.to_csv(test_path, index=False)
    print(f"Wrote {test_path} ({test_features.shape})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate skfp features for EUOS25')
    parser.add_argument('--data-dir', type=str, default='data',
                        help='Path to data directory')
    parser.add_argument('--features-dir', type=str, default='features',
                        help='Path to output features directory')

    args = parser.parse_args()

    generate_features(
        data_dir=Path(args.data_dir),
        features_dir=Path(args.features_dir)
    )
