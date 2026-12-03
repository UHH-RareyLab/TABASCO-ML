from typing import List, Iterable
import hashlib
from rdkit import Chem
from tabascoml.parallel_utils.execute_function import execute_chunked_data
from tabascoml.parallel_utils.utils import (
    DataframeChunkProcessing,
    DataFrameCollectionFunction,
    ChunkDataframe,
    ClusterConfig,
)
import pandas as pd
import numpy as np
import pathlib
from tempfile import TemporaryDirectory
import subprocess


def single_rdkit_usmiles(smiles: str) -> str | None:
    """Convert a SMILES string to its RDKit canonical form.

    Args:
        smiles (str): A SMILES string, or a NA/empty value.

    Returns:
        str | None: The canonical RDKit SMILES, or None if the input is invalid/NA.
    """
    # edge case for special handling
    if pd.isna(smiles):
        return None
    if smiles == "polymer":
        return smiles
    try:
        return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
    except Exception:
        return None


def hash_strings(strings_list: Iterable[str]) -> List[str | None]:
    """Generate SHA-256 hashes for a list of strings.

    Args:
        strings_list (Iterable[str]): Iterable of strings to hash.

    Returns:
        List[str | None]: List of hex-digest strings, or None for NA inputs.
    """
    return [
        hashlib.sha256(string.encode()).hexdigest() if not pd.isna(string) else None
        for string in strings_list
    ]


def hash_smiles(smiles_list: Iterable[str]) -> List[str | None]:
    """Generate hash values for a list of SMILES strings.

    This is useful, as we sometimes need a unique representation
    of a molecule that can be used as a file name, which both
    smiles and InChi are not well suited for.

    Args:
        smiles_list (Iterable[str]): List of SMILES strings to hash.

    Returns:
        List[str | None]: List of hex-digest strings, or None for invalid SMILES.
    """
    return hash_strings([single_rdkit_usmiles(smiles) for smiles in smiles_list])


def rdkit_usmiles(smiles_list: Iterable[str]) -> List[str | None]:
    """Convert a list of SMILES strings to their RDKit canonical forms.

    Args:
        smiles_list (Iterable[str]): Iterable of SMILES strings.

    Returns:
        List[str | None]: List of canonical RDKit SMILES, or None for invalid inputs.
    """
    return [single_rdkit_usmiles(m) for m in smiles_list]


def unicon_usmiles_chunk(
    df: pd.DataFrame,
    chunk_id: int,
    tmp_dir: pathlib.Path,
    unicon_path: pathlib.Path,
    unicon_smi_directory: pathlib.Path,
) -> pd.DataFrame:
    """Process a chunk of SMILES through Unicon for standardization.

    This function is designed to be used as a chunk processing function
    with execute_chunked_data. It standardizes SMILES using the Unicon
    tool, caching results to avoid reprocessing.

    Args:
        df (pd.DataFrame): DataFrame with a 'smiles' column to process.
        chunk_id (int): Index of this chunk (unused, required by interface).
        tmp_dir (pathlib.Path): Temporary directory for intermediate files.
        unicon_path (pathlib.Path): Path to the Unicon executable.
        unicon_smi_directory (pathlib.Path): Directory for caching Unicon results.

    Returns:
        pd.DataFrame: DataFrame with standardized SMILES in the 'smiles' column.
    """
    df["hash"] = hash_strings(df["smiles"])
    with TemporaryDirectory(dir=tmp_dir) as d:
        for idx, row in df.iterrows():
            # NOTE: special cases that I do not process
            # in some functionality
            if row["smiles"] == "empty":
                df.at[idx, "smiles"] = np.nan
            elif row["smiles"] == "polymer":
                continue
            elif pd.isna(row["smiles"]) or pd.isna(row["hash"]):
                df.at[idx, "smiles"] = np.nan
            else:
                hash = row["hash"]
                base_path = pathlib.Path(unicon_smi_directory, hash[:3])
                base_path.mkdir(exist_ok=True)
                in_file = pathlib.Path(base_path, f"{hash}_in.smi")
                out_file = pathlib.Path(base_path, f"{hash}_out.smi")
                if not out_file.exists():
                    with open(in_file, "w") as f:
                        f.write(row["smiles"])
                    subprocess.run(
                        [
                            str(unicon_path),
                            "-i",
                            str(in_file),
                            "-o",
                            str(out_file),
                            "--outFormat",
                            "SMILES",
                            "-t",
                            "single",
                            "-p",
                            "single",
                        ],
                        capture_output=True,
                    )
                    if not out_file.exists():
                        df.at[idx, "smiles"] = np.nan
                        continue
                with open(out_file) as f:
                    naomi_smiles = f.readlines()
                    if len(naomi_smiles) == 0:
                        naomi_smiles = np.nan
                    else:
                        naomi_smiles = naomi_smiles[0].strip()
                df.at[idx, "smiles"] = naomi_smiles
    return df


def unicon_usmiles(
    smiles_list: Iterable[str],
    use_cluster: bool,
    config: ClusterConfig,
    unicon_path: pathlib.Path,
    unicon_smiles_path: pathlib.Path,
) -> List[str | None]:
    """Standardize a list of SMILES using Unicon.

    This function processes SMILES through Unicon to standardize tautomers
    and protonation states, then returns the standardized SMILES. Results
    are cached to avoid reprocessing identical molecules.

    Args:
        smiles_list (Iterable[str]): Iterable of SMILES strings to standardize.
        use_cluster (bool): If True, offload processing to SGE cluster.
        config (ClusterConfig): Cluster configuration for job submission.
        unicon_path (pathlib.Path): Path to the Unicon executable.
        unicon_smiles_path (pathlib.Path): Directory for caching Unicon results.

    Returns:
        List[str | None]: List of standardized SMILES, or None for failed conversions.
    """
    df = pd.DataFrame({"smiles": smiles_list})
    df = execute_chunked_data(
        DataframeChunkProcessing(unicon_usmiles_chunk),
        df,
        200,
        use_cluster,
        config,
        unicon_path,
        unicon_smiles_path,
        chunking_function=ChunkDataframe(),
        collection_function=DataFrameCollectionFunction(),
    )
    return list(df["smiles"])
