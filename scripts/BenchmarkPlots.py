"""Generate benchmark progression plots.

This script creates bar plots showing how data counts change across
pipeline checkpoints. It generates split/unsplit and normal/flipped
variants for each checkpoint range and filter type.

Usage:
    cd scripts
    uv run python BenchmarkPlots.py all
    uv run python BenchmarkPlots.py StrAcTable --no-cluster
"""

import argparse
from tabascoml.benchmark.tabasco_pipeline import TABASCOPipeline
import yaml
import pathlib
from tabascoml.parallel_utils.utils import (
    ClusterBaseConfig,
    ClusterConfig,
    EXECUTE_LOCALLY,
    ChunkDataframe,
    ProofOfWorkCollectionFunction,
    ProcessingFunction,
)
from tabascoml.parallel_utils.execute_function import execute_chunked_data
import pandas as pd
from tabascoml.benchmark.dataset_pipeline import DatasetPipeline
import logging
import traceback

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def load_configuration(file_path: str = "BenchmarkBaseConfig.yaml"):
    """Load configuration from a YAML file.

    Args:
        file_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.
    """
    with open(file_path) as f:
        return yaml.safe_load(f)


def create_pipeline(configuration: dict, dataset_name: str) -> TABASCOPipeline:
    """Create a TABASCOPipeline instance from configuration.

    Args:
        configuration: Parsed configuration dictionary.
        dataset_name: Name of the dataset.

    Returns:
        Configured TABASCOPipeline instance.
    """
    benchmark_configuration = configuration["general_configuration"]
    benchmark_configuration.update(configuration["basic_benchmark_configuration"])
    return TABASCOPipeline(
        benchmark_configuration,
        pathlib.Path(configuration["datasets_directory"], dataset_name),
        False,
        configuration["cluster_configurations"],
    )


def create_all_plots(pipeline: TABASCOPipeline, start: int, stop: int):
    """Create bar plots for all filter types over a checkpoint range.

    Args:
        pipeline: Pipeline instance with create_bar_plot method.
        start: Starting checkpoint index.
        stop: Ending checkpoint index.
    """
    plot_types = [
        "target_usmiles",
        "target_usmiles_with_numerical_activity",
        "pdbs",
        "activities",
        "rows",
    ]

    for plot_type in plot_types:
        pipeline.create_bar_plot(int(start), int(stop), plot_type, split=True)


def generate_index_pairs(dataset_name: str) -> pd.DataFrame:
    """Generate start/end checkpoint index pairs for a dataset.

    Args:
        dataset_name: Name of the dataset.

    Returns:
        DataFrame with 'start_index' and 'end_index' columns.

    Raises:
        ValueError: If the dataset name is not recognized.
    """
    if dataset_name == "StrAcTable":
        return pd.DataFrame(
            {
                "start_index": [1, 1, 27, 32, 4, 4, 5, 33, 32],
                "end_index": [26, 50, 50, 50, 26, 50, 26, 38, 38],
            }
        )
    if dataset_name == "PDBBind":
        return pd.DataFrame({"start_index": [1], "end_index": [9]})
    if dataset_name in [
        "Renin",
        "FXa",
        "MMP38",
        "PPARd",
    ]:
        return pd.DataFrame({"start_index": [1], "end_index": [10]})
    if dataset_name == "PDE10A":
        return pd.DataFrame({"start_index": [1], "end_index": [12]})
    raise ValueError(f"Invalid dataset {dataset_name}")


class MakeProgressionPlots(ProcessingFunction):
    """Generate bar plots for each checkpoint range in a chunk."""

    def __init__(self, pipeline: DatasetPipeline):
        """Initialize with the pipeline to use for plotting.

        Args:
            pipeline: Pipeline instance with create_bar_plot method.
        """
        self.pipeline = pipeline

    def __call__(self, chunk_id: int, tmp_dir: pathlib.Path):
        """Process a chunk of plot specifications.

        For each row, creates four bar plot variants (split/unsplit,
        normal/flipped).

        Args:
            chunk_id: Index of the chunk.
            tmp_dir: Temporary directory with the chunk CSV.
        """
        import pandas as pd

        chunk_path = pathlib.Path(tmp_dir, f"chunk_{chunk_id}.csv")
        chunk_result_path = pathlib.Path(tmp_dir, f"processed_{chunk_id}.csv")
        data = pd.read_csv(chunk_path, index_col=False)

        results = []
        for _, row in data.iterrows():
            self.pipeline.create_bar_plot(
                row["start_index"], row["end_index"], row["plot_type"], split=True
            )
            self.pipeline.create_bar_plot(
                row["start_index"], row["end_index"], row["plot_type"], split=False
            )
            self.pipeline.create_bar_plot(
                row["start_index"],
                row["end_index"],
                row["plot_type"],
                split=True,
                flipped=True,
            )
            self.pipeline.create_bar_plot(
                row["start_index"],
                row["end_index"],
                row["plot_type"],
                split=False,
                flipped=True,
            )
            results.append(True)
        if all(results):
            with open(chunk_result_path, "w") as f:
                f.write("\n")

        logger.info("Finished calculations and wrote output file.")


def main(cluster_config: ClusterConfig, use_cluster: bool, dataset_name: str):
    """Generate benchmark progression plots for a dataset.

    Creates bar plots for various checkpoint ranges and filter types,
    optionally distributed across cluster jobs.

    Args:
        cluster_config: Cluster or local execution configuration.
        use_cluster: Whether to use cluster execution.
        dataset_name: Name of the dataset to plot.
    """
    configuration = load_configuration()
    pipeline = create_pipeline(configuration, dataset_name)
    dfs = []
    for plot_type in [
        "activities",
        "target_usmiles",
        "target_usmiles_with_numerical_activity",
        "pdbs",
        "activities",
        "rows",
    ]:
        if dataset_name == "PDBBind" and plot_type != "rows":
            continue
        if dataset_name == "StrAcTable":
            pass
        index_pairs_df = generate_index_pairs(dataset_name)
        index_pairs_df["plot_type"] = plot_type
        dfs.append(index_pairs_df)
    df = pd.concat(dfs)

    execute_chunked_data(
        MakeProgressionPlots(pipeline),
        df,
        1,
        use_cluster,
        cluster_config,
        chunking_function=ChunkDataframe(),
        collection_function=ProofOfWorkCollectionFunction(),
    )

    if dataset_name == "StrAcTable":
        # combined progression plot with zoom insets: full 1-50 on the
        # left, 5-26 and 32-50 zoomed on the right (replaces the LaTeX
        # inlay of the three separate plots)
        pipeline.create_zoom_progression_plot(1, 50, (5, 26), (32, 50), "rows")
        pipeline.create_zoom_progression_plot(1, 50, (5, 26), (32, 50), "pdbs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate benchmark progression plots for TABASCO-ML datasets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--no-cluster",
        action="store_true",
        default=False,
        help="Run plotting locally instead of submitting to the SGE cluster.",
    )
    parser.add_argument(
        "dataset_name",
        action="store",
        help="Dataset to generate plots for. Use 'all' for all datasets, "
        "or specify one of: StrAcTable, PDBBind, FXa, Renin, PPARd, MMP38, PDE10A.",
    )
    args = parser.parse_args()

    configuration = load_configuration()
    if not args.no_cluster:
        cluster_config = ClusterConfig(
            base_config=ClusterBaseConfig(
                **configuration["cluster_configurations"]["base_cluster_options"]
            ),
            **configuration["cluster_configurations"]["plot_config"],
        )
    else:
        cluster_config = EXECUTE_LOCALLY
    if args.dataset_name == "all":
        for dataset in [
            "StrAcTable",
            "PDBBind",
            "Renin",
            "FXa",
            "MMP38",
            "PPARd",
            "PDE10A",
        ]:
            try:
                main(cluster_config, not args.no_cluster, dataset)
            except Exception:
                logger.error(traceback.format_exc())
                continue
    else:
        main(cluster_config, not args.no_cluster, args.dataset_name)
