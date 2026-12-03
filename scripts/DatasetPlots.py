"""Generate dataset composition and distribution plots for TABASCO-ML.

This script reads processed benchmark datasets and generates various
plots showing data distributions, composition, and quality metrics.

Usage:
    cd scripts
    uv run python DatasetPlots.py
    uv run python DatasetPlots.py --output-dir /custom/path
    uv run python DatasetPlots.py --config /path/to/MyConfig.yaml
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from plotnine.exceptions import PlotnineWarning
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, PandasTools

warnings.filterwarnings("ignore", category=PlotnineWarning)

from tabascoml.analysis.datasets.data_loading import (
    load_final_data,
    load_raw_roche_csv,
    load_raw_sanofi_sdf,
    load_stractable_intermediates,
    load_test_csv,
)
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
from tabascoml.analysis.datasets.plot_generators import (
    plot_activity_distribution,
    plot_external_raw_distributions,
    plot_ligand_similarity,
    plot_mw_bias,
    plot_pair_distributions,
    plot_similarity_distribution,
    plot_target_wise,
    plot_type_composition,
    plot_type_composition_overview,
    print_dataset_stats,
)
from tabascoml.analysis.datasets.similarity_analysis import (
    annotate_external_sets_training_similarity,
)
from tabascoml.parallel_utils.utils import (
    ClusterBaseConfig,
    ClusterConfig,
    LocalUseBaseConfig,
    LocalUseConfig,
)

# ChEMBL target (variant_target_id) that each external test set is mapped
# to, for the ligand-similarity analysis against the TABASCO-ML training
# data
EXTERNAL_SIMILARITY_TARGETS = {
    "FXa": "CHEMBL244",
    "Renin": "CHEMBL286",
    "PPARd": "CHEMBL3979",
    "MMP38": "CHEMBL4588",
    "PDE10A": "CHEMBL4409",
}

# Display labels, consistent with the other external-set plots.
EXTERNAL_SIMILARITY_LABELS = {
    "FXa": "FXa",
    "Renin": "Renin",
    "PPARd": "PPAR\u03b4",
    "MMP38": "MMP38",
    "PDE10A": "PDE10a",
}


def load_configuration(config_path: str = "BenchmarkBaseConfig.yaml") -> dict:
    """Load the benchmark configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def make_df_only_single_type(df: pd.DataFrame, field: str) -> pd.DataFrame:
    """Filter DataFrame to rows with a specific activity type.

    Keeps only rows where the given activity field is non-null and
    copies it to the 'pActivity' column.

    Args:
        df: Source DataFrame.
        field: Activity column name (e.g., 'pIC50', 'pKi', 'pKd').

    Returns:
        Filtered DataFrame with 'pActivity' set to the field values.
    """
    df = df[~pd.isna(df[field])]
    df = df.copy()
    df["pActivity"] = df[field]
    return df


def get_morgan_fp(smiles: str, nBits: int = 2048):
    """Generate a Morgan fingerprint from a SMILES string.

    Args:
        smiles: SMILES string.
        nBits: Fingerprint length (unused, kept for compatibility).

    Returns:
        Sparse Morgan fingerprint (radius 2).
    """
    mol = Chem.MolFromSmiles(smiles)
    gen = AllChem.GetMorganGenerator(radius=2)
    return gen.GetSparseFingerprint(mol)


def run_main_plots(
    datasets_dir: pathlib.Path,
    stractable_name: str,
    output_dir: pathlib.Path,
) -> None:
    """Generate the main distribution and composition plots.

    Args:
        datasets_dir: Root directory containing dataset subdirectories.
        stractable_name: Name of the main TABASCO-ML dataset directory.
        output_dir: Directory to save generated PDFs.
    """
    s_train_df, s_test_df = load_final_data(datasets_dir, stractable_name)
    p_train_df, p_test_df = load_final_data(datasets_dir, "PDBBind")

    # Load simple test if available
    simple_test_path = datasets_dir / stractable_name / "final_data" / "simple_test.csv"
    if simple_test_path.exists():
        s_simple_test_df = pd.read_csv(simple_test_path, dtype=str)
    else:
        s_simple_test_df = None

    # Similarity distribution
    plot_similarity_distribution(s_test_df, output_dir)

    # Activity distributions
    main_datasets: Dict[str, Tuple[Optional[pd.DataFrame], pd.DataFrame]] = {
        "PDBB": (p_train_df, p_test_df),
        "TABASCO-ML": (s_train_df, s_test_df),
    }
    if s_simple_test_df is not None:
        main_datasets["Simple Test"] = (None, s_simple_test_df)

    plot_activity_distribution(main_datasets, output_dir, bounded=True)
    plot_activity_distribution(main_datasets, output_dir, bounded=False)

    # Type composition
    composition_datasets: Dict[str, pd.DataFrame] = {
        "TABASCO-ML - train": s_train_df,
        "TABASCO-ML - test": s_test_df,
        "PDBBind - train": p_train_df,
        "CASF2016": p_test_df,
    }
    if s_simple_test_df is not None:
        composition_datasets["TABASCO-ML - simple test"] = s_simple_test_df

    plot_type_composition(composition_datasets, output_dir)
    plot_type_composition_overview(composition_datasets, output_dir)

    # MW bias and target-wise plots
    plot_mw_bias(s_train_df, s_test_df, output_dir)
    plot_target_wise(s_train_df, s_test_df, output_dir, variant=False)
    plot_target_wise(s_train_df, s_test_df, output_dir, variant=True)

    # Activity type-specific distributions
    s_train_df_ic50 = make_df_only_single_type(s_train_df, "pIC50")
    s_test_df_ic50 = make_df_only_single_type(s_test_df, "pIC50")
    s_train_df_ki = make_df_only_single_type(s_train_df, "pKi")
    s_test_df_ki = make_df_only_single_type(s_test_df, "pKi")
    s_train_df_kd = make_df_only_single_type(s_train_df, "pKd")
    s_test_df_kd = make_df_only_single_type(s_test_df, "pKd")

    type_datasets = {
        "ST-total": (s_train_df, s_test_df),
        "ST-IC50": (s_test_df_ic50, s_test_df_ic50),
        "ST-Ki": (s_test_df_ki, s_test_df_ki),
        "ST-Kd": (s_test_df_kd, s_test_df_kd),
    }
    plot = data_distribution_violins(type_datasets, "pActivity")
    plot.save(output_dir / "distribution_types_train-test.pdf")
    plot = data_distribution_violins(
        type_datasets,
        "pActivity",
        distribution_lower_limit=np.nan,
        distribution_upper_limit=np.nan,
    )
    plot.save(output_dir / "distribution_types_train-test_unbounded.pdf")

    # Sanity check plots from intermediates
    sanity_datasets = load_stractable_intermediates(datasets_dir, min_index=41)
    if sanity_datasets:
        plot = plot_multidataset_composition_overview(sanity_datasets)
        plot.save(output_dir / "TypeDistributionCrystal_bars_sanity.pdf")

    # Print stats
    if s_simple_test_df is not None:
        print_dataset_stats(
            s_train_df, s_test_df, s_simple_test_df, p_train_df, p_test_df
        )


def run_external_plots(
    datasets_dir: pathlib.Path,
    sanofi_path: pathlib.Path,
    roche_path: pathlib.Path,
    stractable_name: str,
    output_dir: pathlib.Path,
) -> None:
    """Generate plots for external (Sanofi/Roche) datasets.

    Args:
        datasets_dir: Root directory containing dataset subdirectories.
        sanofi_path: Path to the Sanofi datasets directory.
        roche_path: Path to the Roche datasets directory.
        stractable_name: Name of the main TABASCO-ML dataset directory.
        output_dir: Directory to save generated PDFs.
    """
    # Load raw external data
    fxa_raw_df = load_raw_sanofi_sdf(sanofi_path, "FXa", "pKi")
    renin_raw_df = load_raw_sanofi_sdf(sanofi_path, "Renin", "pIC50")
    ppard_raw_df = load_raw_sanofi_sdf(sanofi_path, "PPARd", "pEC50")
    mmp38_raw_df = load_raw_sanofi_sdf(sanofi_path, "MMP38", "pIC50")
    pde10a_raw_df = load_raw_roche_csv(roche_path)

    sanofi_raw = {
        "FXa": fxa_raw_df,
        "Renin": renin_raw_df,
        "PPARd": ppard_raw_df,
        "MMP38": mmp38_raw_df,
    }
    plot_external_raw_distributions(sanofi_raw, pde10a_raw_df, output_dir)

    # Load processed external test data
    fxa_after_df = load_test_csv(datasets_dir, "FXa")
    renin_after_df = load_test_csv(datasets_dir, "Renin")
    mmp38_after_df = load_test_csv(datasets_dir, "MMP38")
    ppard_after_df = load_test_csv(datasets_dir, "PPARd")
    pde10a_after_df = load_test_csv(datasets_dir, "PDE10A")

    # Combined external after processing
    s_train_df, s_test_df = load_final_data(datasets_dir, stractable_name)
    p_train_df, p_test_df = load_final_data(datasets_dir, "PDBBind")

    external_after = {
        "FXa": (None, fxa_after_df),
        "Renin": (None, renin_after_df),
        "MMP38": (None, mmp38_after_df),
        "PPAR\u03b4": (None, ppard_after_df),
        "PDE10a": (None, pde10a_after_df),
    }
    plot = data_distribution_violins(
        external_after,
        "pActivity",
        distribution_lower_limit=np.nan,
        distribution_upper_limit=np.nan,
    )
    plot.save(output_dir / "external_after.pdf")

    # Full combined distribution
    full_datasets = {
        "TABASCO-ML": (s_train_df, s_test_df),
        "PDBBind": (p_train_df, p_test_df),
        **external_after,
    }
    plot = data_distribution_violins(full_datasets, "pActivity")
    plot.save(output_dir / "distribution_train-test-external.pdf")
    plot = data_distribution_violins(
        full_datasets,
        "pActivity",
        distribution_lower_limit=np.nan,
        distribution_upper_limit=np.nan,
    )
    plot.save(output_dir / "distribution_train-test-external-r.pdf")

    # Without PDBBind
    without_pdbbind = {k: v for k, v in full_datasets.items() if k != "PDBBind"}
    plot = data_distribution_violins(
        without_pdbbind,
        "pActivity",
        distribution_lower_limit=np.nan,
        distribution_upper_limit=np.nan,
    )
    plot.save(output_dir / "distribution_train-test-external-nopdbbind-r.pdf")

    # Print duplication stats
    for name, df in [
        ("fxa", fxa_raw_df),
        ("renin", renin_raw_df),
        ("ppard", ppard_raw_df),
        ("mmp38", mmp38_raw_df),
        ("pde10a", pde10a_raw_df),
    ]:
        duplicates = df["pActivity"].value_counts()
        duplicates = duplicates[duplicates > 1]
        print(f"{name} duplicates: {len(duplicates)}")


def run_pair_plots(
    datasets_dir: pathlib.Path,
    stractable_name: str,
    output_dir: pathlib.Path,
) -> None:
    """Generate pair data distribution plots.

    Args:
        datasets_dir: Root directory containing dataset subdirectories.
        stractable_name: Name of the main TABASCO-ML dataset directory.
        output_dir: Directory to save generated PDFs.
    """
    plot_pair_distributions(datasets_dir, stractable_name, output_dir)


def run_similarity_plots(
    datasets_dir: pathlib.Path,
    stractable_name: str,
    output_dir: pathlib.Path,
    use_cluster: bool = False,
    cluster_configurations: Dict[str, Dict] = None,
) -> None:
    """Generate ligand-similarity-to-training plots and summaries.

    The main TABASCO-ML test set uses its already-annotated
    'training_similarity' column (max ECFP4 Tanimoto to training compounds
    of the same target cluster). For the external test sets, the same
    functionality is applied against the TABASCO-ML training data (the
    external sets contribute no reference compounds themselves) at two
    reference levels:

    - "target_cluster": training compounds of the same target cluster as
      the mapped target (same reference definition as
      'training_similarity').
    - "variant_target_id": training compounds of exactly the mapped
      variant target.

    The computation runs through the pipeline's chunking scheme
    (execute_chunked_data): sequentially in-process by default, or as one
    SGE array job when use_cluster is set (using the 'similarity' section
    of the cluster configurations). Results are cached per (set, level)
    under <datasets_dir>/<set>/similarity_cache/.

    For each level, a violin plot is saved and a summary (share of
    compounds below 0.35 and 0.7 similarity, plus the 25/50/75
    percentiles) is printed to the command line.

    Args:
        datasets_dir: Root directory containing dataset subdirectories.
        stractable_name: Name of the main TABASCO-ML dataset directory.
        output_dir: Directory to save generated PDFs.
        use_cluster: If True, submit the similarity computation to SGE.
        cluster_configurations: The 'cluster_configurations' section of
            the benchmark configuration.
    """
    # The tabascoml.benchmark imports enable DEBUG logging on the root
    # logger (the similarity worker logs a progress line per 100 rows);
    # keep the command line readable.
    logging.getLogger().setLevel(logging.WARNING)

    if use_cluster:
        base_options = cluster_configurations["base_cluster_options"]
        logdir = pathlib.Path(cluster_configurations["similarity"]["logdir"])
        logdir.mkdir(parents=True, exist_ok=True)
        execution_config = ClusterConfig(
            base_config=ClusterBaseConfig(**base_options),
            **cluster_configurations["similarity"],
        )
    else:
        execution_config = LocalUseConfig(
            base_config=LocalUseBaseConfig(
                temporary_directory_base=pathlib.Path(
                    cluster_configurations["base_cluster_options"][
                        "temporary_directory_base"
                    ]
                )
            )
        )

    s_train_df, s_test_df = load_final_data(datasets_dir, stractable_name)
    external_dfs = {
        name: load_test_csv(datasets_dir, name) for name in EXTERNAL_SIMILARITY_TARGETS
    }
    annotated = annotate_external_sets_training_similarity(
        s_train_df,
        external_dfs,
        EXTERNAL_SIMILARITY_TARGETS,
        cache_dir=datasets_dir,
        use_cluster=use_cluster,
        execution_config=execution_config,
    )

    cluster_datasets: Dict[str, pd.DataFrame] = {"TABASCO-ML": s_test_df}
    variant_datasets: Dict[str, pd.DataFrame] = {}
    for name in EXTERNAL_SIMILARITY_TARGETS:
        label = EXTERNAL_SIMILARITY_LABELS[name]
        cluster_datasets[label] = annotated[name]["target_cluster"]
        variant_datasets[label] = annotated[name]["variant_target_id"]

    plot_ligand_similarity(
        cluster_datasets,
        output_dir,
        "ligand_similarity_to_training_target_cluster.pdf",
        title="same target cluster",
        column="training_similarity",
    )
    plot_ligand_similarity(
        variant_datasets,
        output_dir,
        "ligand_similarity_to_training_variant_target.pdf",
        title="same variant target",
        column="training_variant_similarity",
    )


def main() -> None:
    """Entry point for the dataset plots script."""
    parser = argparse.ArgumentParser(
        description="Generate dataset composition and distribution plots for TABASCO-ML.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  uv run python DatasetPlots.py\n"
            "  uv run python DatasetPlots.py --output-dir /custom/path\n"
            "  uv run python DatasetPlots.py --config /path/to/MyConfig.yaml\n"
            "  uv run python DatasetPlots.py --plots main,external,pairs,similarity\n"
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default="BenchmarkBaseConfig.yaml",
        help="Path to the YAML configuration file. "
        "Defaults to BenchmarkBaseConfig.yaml in the current directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save generated PDF plots. "
        "Defaults to a 'plots' subdirectory of the datasets directory.",
    )
    parser.add_argument(
        "--plots",
        type=str,
        default="main,external,pairs,similarity",
        help="Comma-separated list of plot groups to generate. "
        "Options: main, external, pairs, similarity. Default: all four.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="StrAcTable",
        help="Name of the main TABASCO-ML dataset directory. Default: StrAcTable.",
    )
    parser.add_argument(
        "--cluster",
        action="store_true",
        default=False,
        help="Run the external ligand-similarity computations (similarity "
        "plot group) as one SGE array job instead of sequentially "
        "in-process. Uses the 'similarity' section of the cluster "
        "configurations. All other plot groups are unaffected.",
    )
    args = parser.parse_args()

    # Load configuration
    configuration = load_configuration(args.config)
    datasets_dir = pathlib.Path(configuration["datasets_directory"])

    # Resolve output directory
    if args.output_dir:
        output_dir = pathlib.Path(args.output_dir)
    else:
        output_dir = datasets_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse plot groups
    plot_groups = [g.strip() for g in args.plots.split(",")]

    # Resolve paths from config
    sanofi_path = pathlib.Path(
        configuration["general_configuration"]["sanofi_datasets_path"]
    )
    roche_path = pathlib.Path(
        configuration["general_configuration"]["roche_datasets_path"]
    )
    stractable_name = args.dataset_name

    if "main" in plot_groups:
        print("Generating main distribution plots...")
        run_main_plots(datasets_dir, stractable_name, output_dir)

    if "external" in plot_groups:
        print("Generating external dataset plots...")
        run_external_plots(
            datasets_dir, sanofi_path, roche_path, stractable_name, output_dir
        )

    if "pairs" in plot_groups:
        print("Generating pair distribution plots...")
        run_pair_plots(datasets_dir, stractable_name, output_dir)

    if "similarity" in plot_groups:
        print("Generating ligand similarity plots...")
        run_similarity_plots(
            datasets_dir,
            stractable_name,
            output_dir,
            use_cluster=args.cluster,
            cluster_configurations=configuration["cluster_configurations"],
        )

    print(f"All plots saved to {output_dir}")


if __name__ == "__main__":
    main()
