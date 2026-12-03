import pandas as pd
from tabascoml.parallel_utils.utils import (
    ClusterConfig,
    ChunkingFunction,
    DataFrameCollectionFunction,
    DataframeChunkProcessing,
)
from tabascoml.parallel_utils.execute_function import execute_chunked_data
import pathlib
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import DataStructs
from abc import abstractmethod, ABC
from rdkit.Chem.Scaffolds.MurckoScaffold import GetScaffoldForMol, MakeScaffoldGeneric
import logging

logger = logging.getLogger()


class ColumnBasedChunkingFunction(ChunkingFunction, ABC):
    """Abstract base class for chunking DataFrames by a specific column.

    Subclasses define which column to group by and inherit the chunking
    logic that groups rows by that column and writes chunks to CSV files.
    """

    @classmethod
    @abstractmethod
    def cluster_column(cls):
        """Return the name of the column to group by.

        Returns:
            str: Column name for grouping.
        """
        pass

    @classmethod
    def __call__(
        cls, data: pd.DataFrame, chunk_size: int, tmp_dir: pathlib.Path
    ) -> int:
        """Chunk a DataFrame by grouping rows by the cluster column.

        Args:
            data (pd.DataFrame): DataFrame to chunk.
            chunk_size (int): Number of groups per chunk.
            tmp_dir (pathlib.Path): Directory for saving chunk CSV files.

        Returns:
            int: Number of generated chunks.
        """
        if len(data) == 0:
            return 0

        this_chunk = []
        chunk_idx = 0
        for _, group in data.groupby([cls.cluster_column()], dropna=False):
            this_chunk.append(group)
            if len(this_chunk) == chunk_size:
                chunk = pd.concat(this_chunk)
                chunk.to_csv(
                    pathlib.Path(tmp_dir, f"chunk_{chunk_idx}.csv"), index=False
                )
                this_chunk = []
                chunk_idx += 1
        if len(this_chunk) != 0:
            chunk = pd.concat(this_chunk)
            chunk.to_csv(pathlib.Path(tmp_dir, f"chunk_{chunk_idx}.csv"), index=False)
            chunk_idx += 1

        return chunk_idx


class VariantTargetChunkingFunction(ColumnBasedChunkingFunction):
    """Chunk data by variant target for parallel processing."""

    @classmethod
    def cluster_column(cls):
        """Return the variant target column name.

        Returns:
            str: Column name for variant target grouping.
        """
        return "variant_target_id"


class ClusterBasedChunkingFunction(ColumnBasedChunkingFunction):
    """Chunk data by target cluster for parallel processing."""

    @classmethod
    def cluster_column(cls):
        """Return the target cluster column name.

        Returns:
            str: Column name for target cluster grouping.
        """
        return "target_cluster"


def annotate_similarity(
    dataframe: pd.DataFrame, chunk_id: int, tmp_dir: pathlib.Path
) -> pd.DataFrame:
    """Annotate a DataFrame with ligand similarity information.

    For each ligand in the DataFrame, computes the Tanimoto similarity
    to all native ligands in the same target, identifying the most similar
    structure. Also tracks similarity to pre-2020 structures separately.

    Args:
        dataframe (pd.DataFrame): DataFrame containing ligand data for a single target.
        chunk_id (int): Chunk index (unused, required by interface).
        tmp_dir (pathlib.Path): Temporary directory (unused, required by interface).

    Returns:
        pd.DataFrame: DataFrame with added similarity columns.

    Raises:
        ValueError: If the DataFrame contains multiple targets.
    """
    dataframe = dataframe.astype(
        {
            "pre_structure": np.uint8,
            "pre_activity": np.uint8,
            "has_test_quality": np.uint8,
        }
    )
    dataframe = dataframe.astype(
        {"pre_structure": bool, "pre_activity": bool, "has_test_quality": np.uint8}
    )
    if not len(set(dataframe["variant_target_id"])) == 1:
        raise ValueError("Only pass a single target!")
    native_ligands = {
        (row["pdb"], row["name"]): row["usmiles"]
        for _, row in dataframe.iterrows()
        if not pd.isna(row["pdb"])
    }
    native_ligands_test_quality = {
        (row["pdb"], row["name"]): row["usmiles"]
        for _, row in dataframe.iterrows()
        if (not pd.isna(row["pdb"]) and (row["has_test_quality"]))
    }
    if len(native_ligands) == 0:
        # we cant get any data, if we have no native ligands.
        # however, a prior step might have mapped data, that we
        # can keep.
        return dataframe[~pd.isna(dataframe["pdb"])]
    native_pre_ligands = {
        (row["pdb"], row["name"]): row["usmiles"]
        for _, row in dataframe.iterrows()
        if ((not pd.isna(row["pdb"])) and (row["pre_structure"]))
    }

    fp_gen = AllChem.GetMorganGenerator(radius=2)
    native_ligands = {
        key: fp_gen.GetSparseFingerprint(Chem.MolFromSmiles(value))
        for key, value in native_ligands.items()
    }
    native_ligands_test_quality = {
        key: fp_gen.GetSparseFingerprint(Chem.MolFromSmiles(value))
        for key, value in native_ligands_test_quality.items()
    }
    native_pre_ligands = {
        key: fp_gen.GetSparseFingerprint(Chem.MolFromSmiles(value))
        for key, value in native_pre_ligands.items()
    }

    dataframe["max_structure_similarity"] = np.nan
    dataframe["max_pre_structure_similarity"] = np.nan
    dataframe["most_similar_structure"] = ""
    dataframe["most_similar_pre_structure"] = ""

    keeps = []
    for idx, row in dataframe.iterrows():
        fp = fp_gen.GetSparseFingerprint(Chem.MolFromSmiles(row["usmiles"]))
        # for test cases only match to test quality cases
        if not row["pre_activity"]:
            native_similarities = {
                key: DataStructs.TanimotoSimilarity(value, fp)
                for key, value in native_ligands_test_quality.items()
            }
        else:
            native_similarities = {
                key: DataStructs.TanimotoSimilarity(value, fp)
                for key, value in native_ligands.items()
            }
        if len(native_similarities) == 0:
            max_structure_similarity = 0
            max_pre_structure_similarity = 0
            row["most_similar_structure"] = np.nan
            row["most_similar_pre_structure"] = np.nan
        else:
            max_structure_similarity = max(native_similarities.values())
            # find best matching, if multiple, make an arbitrary choice
            # since we are in the not train structure scenario, we
            # will prefer new structures (since among identical ones
            # that has to be the better one after deduplication)
            tied_keys = [
                key
                for key, value in native_similarities.items()
                if value == max_structure_similarity
            ]
            best_structure = min(
                tied_keys,
                key=lambda k: (
                    dataframe.loc[
                        (dataframe["pdb"] == k[0]) & (dataframe["name"] == k[1]),
                        "pre_structure",
                    ].values[0]
                ),
            )
            native_pre_similarities = {
                key: DataStructs.TanimotoSimilarity(value, fp)
                for key, value in native_pre_ligands.items()
            }
            if len(native_pre_similarities) > 0:
                max_pre_structure_similarity = max(native_pre_similarities.values())
                best_pre_structure = sorted(
                    [
                        key
                        for key, value in native_pre_similarities.items()
                        if value == max_pre_structure_similarity
                    ]
                )[0]
                row["most_similar_pre_structure"] = (
                    f"{best_pre_structure[0]}|{best_pre_structure[1]}"
                )
            else:
                max_pre_structure_similarity = np.nan
            row["most_similar_structure"] = f"{best_structure[0]}|{best_structure[1]}"
        row["max_structure_similarity"] = max_structure_similarity
        row["max_pre_structure_similarity"] = max_pre_structure_similarity
        row = row.to_frame().T
        keeps.append(row)
    if len(keeps) == 0:
        return pd.DataFrame(dict())
    dataframe = pd.concat(keeps)

    dataframe = dataframe.astype(
        {
            "pre_structure": np.uint8,
            "pre_activity": np.uint8,
            "has_test_quality": np.uint8,
        }
    )
    return dataframe.reset_index(drop=True)


def annotate_in_target_similarity(
    dataframe: pd.DataFrame, use_cluster: bool, cluster_config: ClusterConfig
) -> pd.DataFrame:
    """Annotate a DataFrame with in-target similarity information.

    Groups ligands by variant target and computes the Tanimoto similarity
    between each ligand and all native ligands in the same target.

    Args:
        dataframe (pd.DataFrame): DataFrame containing ligand data.
        use_cluster (bool): Whether to use cluster execution.
        cluster_config (ClusterConfig): Cluster configuration for job submission.

    Returns:
        pd.DataFrame: DataFrame with added similarity columns.
    """
    logger.debug(len(dataframe))
    collected = execute_chunked_data(
        DataframeChunkProcessing(annotate_similarity),
        dataframe,
        1,
        use_cluster=use_cluster,
        config=cluster_config,
        chunking_function=VariantTargetChunkingFunction(),
        collection_function=DataFrameCollectionFunction(),
    )
    logger.debug(len(collected))
    return collected


def annotate_in_cluster_similarities(
    dataframe: pd.DataFrame, chunk_id: int, tmp_dir: pathlib.Path
) -> pd.DataFrame:
    """Annotate a DataFrame with training set similarity information.

    For each test ligand, computes the maximum Tanimoto similarity to
    training ligands using full molecule fingerprints, scaffold fingerprints,
    and generic scaffold fingerprints.

    Args:
        dataframe (pd.DataFrame): DataFrame containing ligand data.
        chunk_id (int): Chunk index (unused, required by interface).
        tmp_dir (pathlib.Path): Temporary directory (unused, required by interface).

    Returns:
        pd.DataFrame: DataFrame with added similarity columns.
    """
    logger.debug(f"Processing {chunk_id} in {tmp_dir}.")
    dataframe = dataframe.reset_index(drop=True)
    dataframe = dataframe.astype(
        {
            "pre_activity": np.uint8,
        }
    )
    dataframe["training_similarity"] = np.nan
    dataframe["training_scaffold_similarity"] = np.nan
    dataframe["training_generic_scaffold_similarity"] = np.nan

    train_molecules = set(dataframe[dataframe["pre_activity"] == 1]["usmiles"])
    # no training molecules in the cluster, so this is a new cluster
    logger.debug(f"train molecules {len(train_molecules)}")
    if len(train_molecules) == 0:
        return dataframe
    train_molecules = [Chem.MolFromSmiles(m) for m in train_molecules]
    train_scaffolds = [GetScaffoldForMol(m) for m in train_molecules]
    train_generic_scaffolds = [MakeScaffoldGeneric(m) for m in train_scaffolds]

    fp_gen = AllChem.GetMorganGenerator(radius=2)
    train_molecules = [fp_gen.GetSparseFingerprint(m) for m in train_molecules]
    train_scaffolds = [fp_gen.GetSparseFingerprint(m) for m in train_scaffolds]
    train_generic_scaffolds = [
        fp_gen.GetSparseFingerprint(m) for m in train_generic_scaffolds
    ]

    logger.debug("created reference fingerprints")

    logger.debug(f"total molecules {len(dataframe)}")
    for idx, row in dataframe.iterrows():
        if int(idx) % 100 == 0:
            logger.debug(f"iterating: {idx}")
        if row["pre_activity"] == 1:
            continue
        mol = Chem.MolFromSmiles(row["usmiles"])
        scaffold = GetScaffoldForMol(mol)
        generic_scaffold = MakeScaffoldGeneric(scaffold)

        dataframe.at[idx, "training_similarity"] = max(
            [
                DataStructs.TanimotoSimilarity(fp_gen.GetSparseFingerprint(mol), fp)
                for fp in train_molecules
            ]
        )
        dataframe.at[idx, "training_scaffold_similarity"] = max(
            [
                DataStructs.TanimotoSimilarity(
                    fp_gen.GetSparseFingerprint(scaffold), fp
                )
                for fp in train_scaffolds
            ]
        )
        dataframe.at[idx, "training_generic_scaffold_similarity"] = max(
            [
                DataStructs.TanimotoSimilarity(
                    fp_gen.GetSparseFingerprint(generic_scaffold), fp
                )
                for fp in train_generic_scaffolds
            ]
        )
    return dataframe
