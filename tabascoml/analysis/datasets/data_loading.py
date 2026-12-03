"""Functions for loading TABASCO-ML dataset files.

All paths are derived from the configuration file, so that the same code
works across different environments.
"""

from __future__ import annotations

import pathlib
from typing import Dict, List, Tuple

import pandas as pd
from rdkit.Chem import PandasTools


def load_final_data(
    datasets_dir: pathlib.Path, dataset_name: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and test CSVs for a dataset.

    Args:
        datasets_dir (pathlib.Path): Root directory containing dataset subdirectories.
        dataset_name (str): Name of the dataset (e.g., 'StrAcTable', 'PDBBind').

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: Tuple of (training_df, test_df).
    """
    base = datasets_dir / dataset_name
    train_df = pd.read_csv(base / "final_data" / "training.csv", dtype=str)
    test_df = pd.read_csv(base / "final_data" / "test.csv", dtype=str)
    return train_df, test_df


def load_test_csv(
    datasets_dir: pathlib.Path, dataset_name: str
) -> pd.DataFrame:
    """Load only the test CSV for a dataset.

    Args:
        datasets_dir (pathlib.Path): Root directory containing dataset subdirectories.
        dataset_name (str): Name of the dataset.

    Returns:
        pd.DataFrame: Test DataFrame.
    """
    _, test_df = load_final_data(datasets_dir, dataset_name)
    return test_df


def load_raw_sanofi_sdf(
    sanofi_path: pathlib.Path, set_name: str, activity_col: str
) -> pd.DataFrame:
    """Load a raw Sanofi SDF file and set the pActivity column.

    Args:
        sanofi_path (pathlib.Path): Path to the Sanofi datasets directory.
        set_name (str): Dataset name (e.g., 'FXa', 'Renin').
        activity_col (str): Column name for the activity (e.g., 'pKi', 'pIC50').

    Returns:
        pd.DataFrame: DataFrame with 'pActivity' set from the activity column.
    """
    df = PandasTools.LoadSDF(
        sanofi_path / set_name / "data.sdf",
        smilesName="usmiles",
    )
    df["pActivity"] = df[activity_col]
    return df


def load_raw_roche_csv(
    roche_path: pathlib.Path,
) -> pd.DataFrame:
    """Load the raw Roche PDE10A CSV file.

    Args:
        roche_path (pathlib.Path): Path to the Roche datasets directory.

    Returns:
        pd.DataFrame: DataFrame with 'pActivity' set from 'pic50'.
    """
    df = pd.read_csv(roche_path / "pde10a" / "data.csv")
    df["pActivity"] = df["pic50"]
    return df


def load_stractable_intermediates(
    datasets_dir: pathlib.Path, min_index: int = 41
) -> Dict[str, pd.DataFrame]:
    """Load StrAcTable intermediate checkpoint files.

    Args:
        datasets_dir (pathlib.Path): Root directory containing dataset subdirectories.
        min_index (int): Only load checkpoints with index >= this value.

    Returns:
        Dict[str, pd.DataFrame]: Dictionary mapping checkpoint name to DataFrame.
    """
    intermediates_dir = datasets_dir / "StrAcTable" / "intermediates"
    result: Dict[str, pd.DataFrame] = {}
    for file in intermediates_dir.iterdir():
        checkpoint = file.parts[-1]
        idx = int(checkpoint[:2])
        if idx >= min_index:
            df = pd.read_csv(file, dtype="str", sep=";")
            if "pActivity_censoring" not in df.columns:
                df["pActivity_censoring"] = 0
            result[checkpoint] = df
    return result
