"""Ligand similarity of external test sets to the TABASCO-ML training data.

These functions compute, for external test compounds, the maximum ECFP4
Tanimoto similarity to the TABASCO-ML training compounds of the same
target. They reuse the exact functionality that annotates the
`training_similarity` column in the TABASCO-ML pipeline
(`tabascoml.benchmark.similarity.annotate_in_cluster_similarities`):
sparse Morgan (radius 2, i.e. ECFP4) fingerprints, Tanimoto similarity,
max over the reference set.

Execution follows the pipeline's chunking scheme
(`tabascoml.parallel_utils.execute_function.execute_chunked_data`): one
chunk per (external set, reference level) task, each chunk being the
combined reference (pre_activity=1) and query (pre_activity=0) rows.
With a local config the chunks run sequentially in-process; with a
cluster config they are submitted as one SGE array job.

Because the computation is expensive, the results are cached in
`<datasets_dir>/<set>/similarity_cache/<level>.csv`. The cache is
invalidated per (set, level) when the reference compound set (fingerprint
of the reference SMILES) or the set's own rows (identified by their
`hash` column) change; only missing rows are recomputed.
"""

from __future__ import annotations

import hashlib
import logging
import pathlib
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from tabascoml.benchmark.similarity import annotate_in_cluster_similarities
from tabascoml.parallel_utils.execute_function import execute_chunked_data
from tabascoml.parallel_utils.utils import (
    ChunkingFunction,
    ClusterConfig,
    DataframeChunkProcessing,
    DataFrameCollectionFunction,
)

logger = logging.getLogger(__name__)

LEVEL_TARGET_CLUSTER = "target_cluster"
LEVEL_VARIANT_TARGET = "variant_target_id"


def _reference_train_rows(
    train_df: pd.DataFrame, mapped_target: str, level: str
) -> pd.DataFrame:
    """Select the training rows that form the similarity reference set.

    Args:
        train_df (pd.DataFrame): TABASCO-ML training DataFrame with
            'usmiles', 'variant_target_id', and 'target_cluster' columns.
        mapped_target (str): ChEMBL ID / variant_target_id the external
            set is mapped to.
        level (str): Reference level. Either "variant_target_id" (reference
            = training rows of exactly that variant target) or
            "target_cluster" (reference = all training rows in the target
            cluster that contains the mapped target).

    Returns:
        pd.DataFrame: The reference rows (a subset of train_df).

    Raises:
        ValueError: If the level is unknown or the mapped target does not
            resolve to any training data.
    """
    if level == LEVEL_VARIANT_TARGET:
        reference = train_df[train_df["variant_target_id"] == mapped_target]
    elif level == LEVEL_TARGET_CLUSTER:
        clusters = set(
            train_df.loc[
                train_df["variant_target_id"] == mapped_target, "target_cluster"
            ].dropna()
        )
        if not clusters:
            raise ValueError(
                f"Mapped target {mapped_target} has no target_cluster "
                f"in the training data!"
            )
        reference = train_df[train_df["target_cluster"].isin(clusters)]
    else:
        raise ValueError(f"Unknown reference level: {level}")

    reference = reference[reference["usmiles"].notna()]
    if reference.empty:
        logger.warning(
            f"No training reference compounds for {mapped_target} ({level})."
        )
    return reference


def _reference_hash(reference: pd.DataFrame) -> str:
    """Deterministic fingerprint of a reference compound set.

    Args:
        reference (pd.DataFrame): Reference rows with a 'usmiles' column.

    Returns:
        str: SHA-256 hex digest over the sorted reference SMILES.
    """
    smiles = "\n".join(sorted(reference["usmiles"].astype(str)))
    return hashlib.sha256(smiles.encode()).hexdigest()


def _similarity_column_name(level: str) -> str:
    """Return the similarity column name for a reference level."""
    return (
        "training_similarity"
        if level == LEVEL_TARGET_CLUSTER
        else "training_variant_similarity"
    )


class TaskListChunkingFunction(ChunkingFunction):
    """Write one chunk CSV per provided combined (reference + query) frame."""

    @staticmethod
    def __call__(
        data: List[pd.DataFrame], chunk_size: int, tmp_dir: pathlib.Path
    ) -> int:
        """Write each frame in data as one chunk CSV.

        Args:
            data (List[pd.DataFrame]): One combined reference + query
                DataFrame per task.
            chunk_size (int): Unused (kept for interface compatibility).
            tmp_dir (pathlib.Path): Directory to save the chunk files to.

        Returns:
            int: The number of generated chunks.
        """
        if not data:
            return 0
        for idx, frame in enumerate(data):
            frame.to_csv(pathlib.Path(tmp_dir, f"chunk_{idx}.csv"), index=False)
        return len(data)


def _load_cache(cache_path: pathlib.Path, reference_hash: str) -> pd.DataFrame | None:
    """Load a similarity cache file if it is valid for the current reference.

    Args:
        cache_path (pathlib.Path): Path of the cache CSV.
        reference_hash (str): Fingerprint of the current reference set.

    Returns:
        pd.DataFrame | None: The cache (columns 'hash', 'usmiles',
        'similarity', 'reference_hash'), or None if the cache is absent,
        unreadable, or computed for a different reference set.
    """
    if not cache_path.exists():
        return None
    try:
        cache = pd.read_csv(cache_path, dtype=str)
    except Exception:
        logger.warning(f"Could not read similarity cache {cache_path}; recomputing.")
        return None
    required = {"hash", "usmiles", "similarity", "reference_hash"}
    if not required.issubset(cache.columns) or cache.empty:
        return None
    if not (cache["reference_hash"] == reference_hash).all():
        return None
    if cache["hash"].duplicated().any():
        return None
    return cache


def _save_cache(cache_path: pathlib.Path, cache: pd.DataFrame) -> None:
    """Write the similarity cache for a (set, level) combination."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache.to_csv(cache_path, index=False)


def annotate_external_sets_training_similarity(
    train_df: pd.DataFrame,
    external_dfs: Dict[str, pd.DataFrame],
    mapped_targets: Dict[str, str],
    cache_dir: pathlib.Path,
    levels: Tuple[str, ...] = (LEVEL_TARGET_CLUSTER, LEVEL_VARIANT_TARGET),
    use_cluster: bool = False,
    execution_config: ClusterConfig = None,
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Annotate external test sets with their similarity to the training data.

    For every external compound, the maximum ECFP4 Tanimoto similarity to
    the training compounds of the same variant target (level
    "variant_target_id") or of the same target cluster (level
    "target_cluster") is computed, using the same functionality as the
    `training_similarity` annotation of the TABASCO-ML pipeline. Tasks
    are executed through `execute_chunked_data` (sequentially in-process
    for local configs, as one SGE array job for cluster configs);
    results are cached under
    `<cache_dir>/<set>/similarity_cache/<level>.csv`.

    Args:
        train_df (pd.DataFrame): TABASCO-ML training DataFrame.
        external_dfs (Dict[str, pd.DataFrame]): Mapping from external set
            name to its test DataFrame (needs 'usmiles' and 'hash'
            columns).
        mapped_targets (Dict[str, str]): Mapping from external set name to
            the variant_target_id (ChEMBL ID) it is mapped to.
        cache_dir (pathlib.Path): Root directory for the per-set caches.
        levels (Tuple[str, ...]): Reference levels to compute.
        use_cluster (bool): If True, submit the chunked computation to
            the SGE cluster instead of running it sequentially.
        execution_config (ClusterConfig): Cluster or local execution
            configuration for `execute_chunked_data` (e.g. the
            'similarity' section of cluster_configurations, or a
            LocalUseConfig).

    Returns:
        Nested mapping result[name][level] = copy of the external
        DataFrame with the similarity column added
        ('training_similarity' for "target_cluster",
        'training_variant_similarity' for "variant_target_id"). Rows
        without a valid reference, hash, or SMILES have NaN similarity.
    """
    # Per (set, level): determine the reference set, the cached values,
    # and which external rows still need to be computed.
    tasks: List[dict] = []
    cached_values: Dict[Tuple[str, str], Dict[str, float]] = {}
    for name, external_df in external_dfs.items():
        if name not in mapped_targets:
            raise ValueError(f"External set {name} has no mapped target!")
        for level in levels:
            reference = _reference_train_rows(
                train_df, mapped_targets[name], level
            )
            reference_hash = _reference_hash(reference) if not reference.empty else ""
            cache_path = cache_dir / name / "similarity_cache" / f"{level}.csv"
            cache = _load_cache(cache_path, reference_hash)
            values_by_hash: Dict[str, float] = {}
            if cache is not None:
                values_by_hash = dict(
                    zip(
                        cache["hash"],
                        pd.to_numeric(cache["similarity"], errors="coerce"),
                    )
                )
            cached_values[(name, level)] = values_by_hash

            valid = external_df["usmiles"].notna() & external_df["hash"].notna()
            missing = external_df[
                valid & ~external_df["hash"].isin(set(values_by_hash))
            ]
            if len(missing) and not reference.empty:
                tasks.append(
                    {
                        "name": name,
                        "level": level,
                        "reference": reference,
                        "missing": missing,
                        "cache_path": cache_path,
                        "reference_hash": reference_hash,
                        "new_values": None,
                    }
                )
            elif len(missing):
                logger.warning(
                    f"No training reference for {name} ({level}); "
                    f"leaving {len(missing)} rows without similarity."
                )

    # Compute the missing rows: one chunk per task, through the pipeline's
    # chunking scheme (sequential locally, SGE array job on the cluster).
    #
    # Each combined chunk mirrors the pipeline's own chunk layout: the
    # training reference compounds carry pre_activity=1 (they form the
    # similarity reference and are skipped by the worker), and the external
    # test compounds carry pre_activity=0 (they are the queries the worker
    # annotates with 'training_similarity'). The flag is set explicitly
    # here (rather than copied from the source CSVs) and read back below to
    # pick the annotated external rows out of the processed chunk.
    if tasks:
        combined_frames = [
            pd.concat(
                [
                    task["reference"][["usmiles"]].assign(pre_activity=1),
                    task["missing"][["usmiles"]].assign(pre_activity=0),
                ],
                ignore_index=True,
            )
            for task in tasks
        ]
        collected = execute_chunked_data(
            DataframeChunkProcessing(annotate_in_cluster_similarities),
            combined_frames,
            1,
            use_cluster,
            execution_config,
            chunking_function=TaskListChunkingFunction(),
            collection_function=DataFrameCollectionFunction(),
        )
        # The worker preserves the row count of each chunk, so the
        # collected results can be split back into per-task chunks.
        offset = 0
        for task in tasks:
            n_rows = len(task["reference"]) + len(task["missing"])
            chunk = collected.iloc[offset : offset + n_rows]
            offset += n_rows
            external_part = chunk[
                chunk["pre_activity"].astype(int) == 0
            ].reset_index(drop=True)
            task["new_values"] = pd.to_numeric(
                external_part["training_similarity"], errors="coerce"
            ).to_list()

    # Merge cached and newly computed values, and update the caches.
    for task in tasks:
        task_name, task_level = task["name"], task["level"]
        values_by_hash = cached_values[(task_name, task_level)]
        for row_hash, value in zip(task["missing"]["hash"], task["new_values"]):
            values_by_hash[row_hash] = value
        all_hashes = external_dfs[task_name]["hash"]
        cache = pd.DataFrame(
            {
                "hash": all_hashes,
                "usmiles": external_dfs[task_name]["usmiles"],
                "similarity": all_hashes.map(values_by_hash),
                "reference_hash": task["reference_hash"],
            }
        )
        _save_cache(task["cache_path"], cache)

    # Assemble the annotated dataframes.
    annotated: Dict[str, Dict[str, pd.DataFrame]] = {}
    for name, external_df in external_dfs.items():
        annotated[name] = {}
        for level in levels:
            result = external_df.copy()
            result[_similarity_column_name(level)] = external_df["hash"].map(
                cached_values[(name, level)]
            )
            annotated[name][level] = result
    return annotated
