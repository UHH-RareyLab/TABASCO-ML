"""Build TABASCO-ML benchmark datasets.

This script orchestrates the dataset construction pipelines for the
TABASCO-ML benchmark. It supports building all datasets or a single
dataset, with optional checkpoint-based resumption and local execution
(no cluster).

Usage:
    cd scripts
    uv run python BenchmarkCreator.py complete
    uv run python BenchmarkCreator.py single StrAcTable
    uv run python BenchmarkCreator.py single FXa --checkpoint 01_RawData
    uv run python BenchmarkCreator.py single PDBBind --no-cluster -vv

Available datasets:
    StrAcTable  - Main TABASCO-ML benchmark dataset from ChEMBL/PDB
    PDBBind     - Independent benchmark dataset from PDBBind
    FXa         - Sanofi Factor Xa lead-optimization dataset
    Renin       - Sanofi Renin lead-optimization dataset
    PPARd       - Sanofi PPAR-delta lead-optimization dataset
    MMP38       - Sanofi MMP-38 lead-optimization dataset
    PDE10A      - Roche PDE10A lead-optimization dataset

Checkpoints are named by step index and label, e.g. '01_StrAcTable',
'04_usmiles', '09_JamdaDock'. List files in <dataset>/intermediates/
to see available checkpoints.
"""

import os

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import yaml
import argparse
from tabascoml.benchmark import TABASCOPipeline
from tabascoml.benchmark.pdbbind_pipeline import PDBBindPipeline
from tabascoml.benchmark.sanofi_pipeline import SanofiPipeline
from tabascoml.benchmark.roche_pipeline import RochePipeline
import pathlib
import logging

logger = logging.getLogger()


def create_single_dataset(args):
    """Create a single benchmark dataset.

    Reads configuration, instantiates the appropriate pipeline for the
    requested dataset, and runs it. Supports checkpoint-based resumption.

    Args:
        args: Parsed argparse namespace with dataset_name, checkpoint,
              no_cluster, and verbose attributes.
    """
    if args.verbose == 0:
        logging.basicConfig(level=logging.ERROR)
    elif args.verbose == 1:
        logging.basicConfig(level=logging.WARNING)
    elif args.verbose == 2:
        logging.basicConfig(level=logging.INFO)
    elif args.verbose >= 3:
        logging.basicConfig(level=logging.DEBUG)
    else:
        raise ValueError(f"Invalid logging level {args.verbose}")

    with open("BenchmarkBaseConfig.yaml") as f:
        configuration = yaml.safe_load(f)

    benchmark_configuration = configuration["general_configuration"]
    benchmark_configuration.update(configuration["basic_benchmark_configuration"])
    if args.dataset_name in configuration:
        benchmark_configuration.update(configuration[args.dataset_name])

    logger.debug(args.dataset_name)
    if "StrAcTable" in args.dataset_name:
        pipeline = TABASCOPipeline(
            benchmark_configuration,
            pathlib.Path(configuration["datasets_directory"], args.dataset_name),
            not args.no_cluster,
            configuration["cluster_configurations"],
        )
    elif "PDBBind" in args.dataset_name:
        pipeline = PDBBindPipeline(
            benchmark_configuration,
            pathlib.Path(configuration["datasets_directory"], args.dataset_name),
            not args.no_cluster,
            configuration["cluster_configurations"],
        )
    elif "FXa" in args.dataset_name:
        pipeline = SanofiPipeline(
            benchmark_configuration,
            pathlib.Path(configuration["datasets_directory"], args.dataset_name),
            not args.no_cluster,
            configuration["cluster_configurations"],
            "CHEMBL244",
            "FXa",
        )
    elif "Renin" in args.dataset_name:
        pipeline = SanofiPipeline(
            benchmark_configuration,
            pathlib.Path(configuration["datasets_directory"], args.dataset_name),
            not args.no_cluster,
            configuration["cluster_configurations"],
            "CHEMBL286",
            "Renin",
        )
    elif "MMP38" in args.dataset_name:
        pipeline = SanofiPipeline(
            benchmark_configuration,
            pathlib.Path(configuration["datasets_directory"], args.dataset_name),
            not args.no_cluster,
            configuration["cluster_configurations"],
            "CHEMBL4588",
            "MMP38",
        )
    elif "PPARd" in args.dataset_name:
        pipeline = SanofiPipeline(
            benchmark_configuration,
            pathlib.Path(configuration["datasets_directory"], args.dataset_name),
            not args.no_cluster,
            configuration["cluster_configurations"],
            "CHEMBL3979",
            "PPARd",
        )
    elif "PDE10A" in args.dataset_name:
        pipeline = RochePipeline(
            benchmark_configuration,
            pathlib.Path(configuration["datasets_directory"], args.dataset_name),
            not args.no_cluster,
            configuration["cluster_configurations"],
        )
    else:
        raise ValueError(f"Unknown dataset: {args.dataset_name}")

    pipeline(checkpoint=args.checkpoint)


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    parser = argparse.ArgumentParser(
        description="Build TABASCO-ML benchmark datasets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--no-cluster",
        action="store_true",
        default=False,
        help="Run calculations locally instead of submitting to the SGE cluster. "
        "Use this for testing or when cluster access is unavailable.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase logging verbosity. Can be specified up to 3 times: "
        "0 (default) = ERROR only, 1 = WARNING, 2 = INFO, 3 = DEBUG.",
    )

    sub_parsers = parser.add_subparsers(
        dest="command",
        help="Subcommand to run. Use 'complete' to build all datasets, "
        "or 'single <name>' to build one dataset.",
    )

    complete_parser = sub_parsers.add_parser(
        "complete",
        help="Build all benchmark datasets sequentially.",
    )

    individual_parser = sub_parsers.add_parser(
        "single",
        help="Build a single benchmark dataset by name.",
    )
    individual_parser.set_defaults(func=create_single_dataset)
    individual_parser.add_argument(
        "dataset_name",
        action="store",
        help="Name of the dataset to build. "
        "Available: StrAcTable, PDBBind, FXa, Renin, PPARd, MMP38, PDE10A.",
    )
    individual_parser.add_argument(
        "--checkpoint",
        action="store",
        default=None,
        help="Resume from a named checkpoint (e.g., '04_usmiles', "
        "'09_JamdaDock'). Checkpoints are named by step index and label. "
        "List files in <dataset>/intermediates/ to see available checkpoints.",
    )

    args = parser.parse_args()
    args.func(args)
