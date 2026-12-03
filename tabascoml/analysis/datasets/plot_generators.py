"""Plot generation functions for TABASCO-ML dataset analysis.

Each function takes DataFrames and a target directory, generates the plot,
and saves it as a PDF.
"""

from __future__ import annotations

import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, PandasTools

from tabascoml.analysis.datasets.distribution import (
    data_distribution_violins,
    mw_bias_plot,
    plot_multidataset_composition,
    plot_multidataset_composition_overview,
    plot_multidataset_composition_separate,
    similarity_distribution_violin,
    target_dot_histograms,
    targetwise_hist,
)


def plot_similarity_distribution(
    test_df: pd.DataFrame, output_dir: pathlib.Path
) -> None:
    """Plot the similarity distribution between train and test sets.

    Args:
        test_df (pd.DataFrame): Test set DataFrame with similarity columns.
        output_dir (pathlib.Path): Directory to save the PDF.
    """
    plot = similarity_distribution_violin(test_df)
    plot.save(output_dir / "similarity_distribution_train-test.pdf")


def plot_ligand_similarity(
    datasets: Dict[str, pd.DataFrame],
    output_dir: pathlib.Path,
    output_name: str,
    title: str,
    column: str = "training_similarity",
) -> None:
    """Plot ligand similarity distributions as violins and print a summary.

    Creates a split-violin plot (the label-distribution concept of
    `data_distribution_violins`, test side only) of a similarity column
    across datasets, saves it as PDF, and prints a per-dataset summary:
    percentage of compounds below 0.35 and 0.7 similarity, plus the
    25/50/75 percentiles of the distribution.

    Args:
        datasets (Dict[str, pd.DataFrame]): Mapping from dataset label to
            DataFrame containing the similarity column.
        output_dir (pathlib.Path): Directory to save the PDF.
        output_name (str): File name for the PDF.
        title (str): Short description of the reference level
            (e.g. "same target cluster").
        column (str): Name of the similarity column to plot.
    """
    plot = data_distribution_violins(
        {name: (None, df) for name, df in datasets.items()},
        column,
        distribution_lower_limit=np.nan,
        distribution_upper_limit=np.nan,
        title=f"Ligand Similarity to TABASCO-ML Training ({title})",
        title_suffix="",
    )
    plot.save(output_dir / output_name)

    print(f"Ligand similarity to TABASCO-ML training data ({title}):")
    for name, df in datasets.items():
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(values) == 0:
            print(f"  {name}: no similarity values")
            continue
        n_total = len(df)
        n_label = str(len(values)) if len(values) == n_total else (
            f"{len(values)} (of {n_total})"
        )
        below_035 = (values < 0.35).mean() * 100
        below_07 = (values < 0.7).mean() * 100
        p25, p50, p75 = values.quantile([0.25, 0.5, 0.75])
        print(
            f"  {name}: N={n_label} | <0.35: {below_035:.1f}% | "
            f"<0.7: {below_07:.1f}% | p25: {p25:.3f} | p50: {p50:.3f} | "
            f"p75: {p75:.3f}"
        )


def plot_activity_distribution(
    datasets: Dict[str, Tuple[Optional[pd.DataFrame], pd.DataFrame]],
    output_dir: pathlib.Path,
    bounded: bool = True,
) -> None:
    """Plot pActivity distributions as violin plots.

    Args:
        datasets (Dict[str, Tuple[Optional[pd.DataFrame], pd.DataFrame]]):
            Mapping from label to (train_df, test_df) pairs.
        output_dir (pathlib.Path): Directory to save the PDF.
        bounded (bool): If True, apply distribution limits.
    """
    kwargs: dict = {}
    if not bounded:
        kwargs = {
            "distribution_lower_limit": np.nan,
            "distribution_upper_limit": np.nan,
        }
    plot = data_distribution_violins(datasets, "pActivity", **kwargs)
    suffix = "" if bounded else "_unbounded"
    plot.save(output_dir / f"distribution_train-test{suffix}.pdf")


def plot_type_composition(
    datasets: Dict[str, pd.DataFrame], output_dir: pathlib.Path
) -> None:
    """Plot activity type composition across datasets.

    Args:
        datasets (Dict[str, pd.DataFrame]): Mapping from dataset label to DataFrame.
        output_dir (pathlib.Path): Directory to save the PDFs.
    """
    plot = plot_multidataset_composition(datasets)
    plot.save(output_dir / "TypeDistribution_bars.pdf")

    plot_1, plot_2 = plot_multidataset_composition_separate(datasets)
    plot_1.save(output_dir / "TypeDistribution_bars_left.pdf")
    plot_2.save(output_dir / "TypeDistribution_bars_right.pdf")


def plot_type_composition_overview(
    datasets: Dict[str, pd.DataFrame], output_dir: pathlib.Path
) -> None:
    """Plot an overview of activity type composition.

    Args:
        datasets (Dict[str, pd.DataFrame]): Mapping from dataset label to DataFrame.
        output_dir (pathlib.Path): Directory to save the PDF.
    """
    plot = plot_multidataset_composition_overview(datasets)
    plot.save(output_dir / "TypeDistributionCrystal_bars.pdf")


def plot_mw_bias(
    train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: pathlib.Path
) -> None:
    """Plot molecular weight vs. activity scatter plots.

    Args:
        train_df (pd.DataFrame): Training set DataFrame.
        test_df (pd.DataFrame): Test set DataFrame.
        output_dir (pathlib.Path): Directory to save the PDFs.
    """
    plot = mw_bias_plot(train_df)
    plot.save(output_dir / "mw_scatter_train.pdf")
    plot = mw_bias_plot(test_df)
    plot.save(output_dir / "mw_scatter_test.pdf")


def plot_target_wise(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: pathlib.Path,
    variant: bool = False,
) -> None:
    """Plot per-target activity histograms and violin plots.

    Args:
        train_df (pd.DataFrame): Training set DataFrame.
        test_df (pd.DataFrame): Test set DataFrame.
        output_dir (pathlib.Path): Directory to save the PDFs.
        variant (bool): If True, use variant target IDs.
    """
    suffix = "variant_" if variant else ""
    plot = targetwise_hist(train_df, test_df, variant=variant)
    plot.savefig(output_dir / f"{suffix}hist_target_wise.pdf")
    plot = target_dot_histograms(train_df, test_df, variant=variant)
    plot.save(output_dir / f"{suffix}violins_target_wise.pdf")


def plot_pair_distributions(
    datasets_dir: pathlib.Path,
    stractable_name: str,
    output_dir: pathlib.Path,
    thresholds: List[float] | None = None,
) -> None:
    """Plot pair data distributions at different activity thresholds.

    Args:
        datasets_dir (pathlib.Path): Root directory containing dataset subdirectories.
        stractable_name (str): Name of the main dataset directory.
        output_dir (pathlib.Path): Directory to save the PDFs.
        thresholds (List[float] | None): Activity thresholds to plot.
            Defaults to [0.5, 1.0, 1.5, 2.0, 3.0, 4.0].
    """
    if thresholds is None:
        thresholds = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]

    pairs_dir = datasets_dir / stractable_name / "pair_data"
    for thresh in thresholds:
        train_pairs = pd.read_csv(
            pairs_dir / f"pre_pairs_{thresh}.csv", dtype=str
        )
        train_pairs["target.chembl_id"] = train_pairs["target.chembl_id.1"]
        train_pairs["variant_target_id"] = train_pairs["variant_target_id.1"]
        test_pairs = pd.read_csv(
            pairs_dir / f"post_pairs_{thresh}.csv", dtype=str
        )
        test_pairs["target.chembl_id"] = test_pairs["target.chembl_id.1"]
        test_pairs["variant_target_id"] = test_pairs["variant_target_id.1"]

        plot = targetwise_hist(train_pairs, test_pairs)
        plot.savefig(output_dir / f"target_hist_pairs_at_{thresh}.pdf")
        plot = targetwise_hist(train_pairs, test_pairs, variant=True)
        plot.savefig(output_dir / f"variant_target_hist_pairs_at_{thresh}.pdf")
        plot = target_dot_histograms(train_pairs, test_pairs)
        plot.save(output_dir / f"target_violins_pairs_at_{thresh}.pdf")
        plot = target_dot_histograms(train_pairs, test_pairs, variant=True)
        plot.save(output_dir / f"variant_target_violins_at_{thresh}.pdf")


def plot_external_raw_distributions(
    sanofi_raw: Dict[str, pd.DataFrame],
    roche_raw: Optional[pd.DataFrame],
    output_dir: pathlib.Path,
) -> None:
    """Plot raw external dataset activity distributions.

    Args:
        sanofi_raw (Dict[str, pd.DataFrame]): Mapping from Sanofi dataset label to raw DataFrame.
        roche_raw (pd.DataFrame | None): Roche PDE10A raw DataFrame, or None.
        output_dir (pathlib.Path): Directory to save the PDFs.
    """
    plot_dict = {
        "FXa": (None, sanofi_raw["FXa"]),
        "Renin": (None, sanofi_raw["Renin"]),
        "MMP38": (None, sanofi_raw["MMP38"]),
        "PPAR\u03b4": (None, sanofi_raw["PPARd"]),
    }
    plot = data_distribution_violins(
        plot_dict,
        "pActivity",
        distribution_lower_limit=np.nan,
        distribution_upper_limit=np.nan,
    )
    plot.save(output_dir / "sanofi_external_raw.pdf")

    if roche_raw is not None:
        plot_dict["PDE10a"] = (None, roche_raw)
        plot = data_distribution_violins(
            plot_dict,
            "pActivity",
            distribution_lower_limit=np.nan,
            distribution_upper_limit=np.nan,
        )
        plot.save(output_dir / "external_raw.pdf")


def _count_targets_with_variant_activities(df: pd.DataFrame) -> int:
    """Count distinct base targets with activities on variant targets.

    A row counts when its 'variant_target_id' is set and differs from the
    base 'target.chembl_id' (ChEMBL repeats the base target ID in
    'variant_target_id' when no variant is involved, so equality means
    'base target only').

    Args:
        df (pd.DataFrame): DataFrame with 'target.chembl_id' and
            'variant_target_id' columns.

    Returns:
        int: Number of distinct base targets with at least one activity
        associated with a variant target (not only the base target).
    """
    t = df[df["target.chembl_id"].notna()]
    has_variant = t["variant_target_id"].notna() & (
        t["variant_target_id"] != t["target.chembl_id"]
    )
    return int(t.loc[has_variant, "target.chembl_id"].nunique())


def print_dataset_stats(
    s_train: pd.DataFrame,
    s_test: pd.DataFrame,
    s_simple_test: pd.DataFrame,
    p_train: pd.DataFrame,
    p_test: pd.DataFrame,
) -> None:
    """Print summary statistics about the datasets to stdout.

    Args:
        s_train (pd.DataFrame): TABASCO-ML training set.
        s_test (pd.DataFrame): TABASCO-ML test set.
        s_simple_test (pd.DataFrame): TABASCO-ML simple test set.
        p_train (pd.DataFrame): PDBBind training set.
        p_test (pd.DataFrame): PDBBind test set (CASF2016).
    """
    print(f"Length of S-test: {len(s_test)}")
    print(f"Length of S-train: {len(s_train)}")
    print(f"Length of S-simple_test: {len(s_simple_test)}")
    print(f"Length of P-test: {len(p_test)}")
    print(f"Length of P-train: {len(p_train)}")

    print(f"Targets in train: {len(set(s_train['target.chembl_id']))}")
    print(
        f"Variant Targets in train: "
        f"{len(set(s_train[~pd.isna(s_train['target.chembl_id'])]['variant_target_id']))}"
    )
    print(
        f"Target Clusters in train: "
        f"{len(set(s_train[~pd.isna(s_train['target.chembl_id'])]['target_cluster']))}"
    )
    print(f"Targets in test: {len(set(s_test['target.chembl_id']))}")

    common_targets = set(s_test["target.chembl_id"]).intersection(
        set(s_train["target.chembl_id"])
    )
    print(f"Common Targets Train/Test: {len(common_targets)}")

    for label, df in [
        ("train", s_train),
        ("test", s_test),
        ("combined", pd.concat([s_train, s_test], ignore_index=True)),
    ]:
        print(
            f"Targets with variant target activities in {label}: "
            f"{_count_targets_with_variant_activities(df)} "
            f"(of {df['target.chembl_id'].nunique()} targets)"
        )
