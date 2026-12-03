"""Prepare TABASCO-ML benchmark data for publication.

This script reads the processed benchmark datasets and writes cleaned
versions suitable for publication. It removes internal bookkeeping columns
and keeps only the scientifically relevant data.

The output is written to two export directories: the main TABASCO-ML
data under the output directory and the external datasets under a
separate external directory:

    export/
    ├── TABASCO-ML/
    │   ├── final_data/
    │   │   ├── training.csv
    │   │   ├── test.csv
    │   │   └── simple_test.csv
    │   ├── pair_data/
    │   │   ├── pre_pairs_1.0.csv
    │   │   └── post_pairs_1.0.csv
    │   └── poses_data/
    │       └── <two_letters>/<pdb>/
    │           ├── protein.pdb
    │           └── <pocket>/
    │               ├── native_ligand.sdf
    │               ├── preprocessed_ligand.sdf
    │               └── <hash>/            # JAMDA results for the entry
    external/
    ├── FXa_data.csv
    ├── FXa/
    │   └── poses_data/
    │       └── <two_letters>/<pdb>/
    │           ├── protein.pdb
    │           └── <pocket>/
    │               ├── native_ligand.sdf
    │               ├── preprocessed_ligand.sdf
    │               └── <hash>/
    ├── Renin_data.csv
    ├── Renin/
    │   └── poses_data/
    ├── PPARd_data.csv
    └── MMP38_data.csv

Only the pose data directly associated with the benchmark entries is
exported: the protein PDB file, the reference ligands (native_ligand.sdf
and preprocessed_ligand.sdf) and the JAMDA results directory of each
entry's hash. Other poses docked into the same pockets and the other
intermediate preprocessing files are not copied.

If a required file or directory is missing, the run stops with an error
message and a non-zero exit code instead of continuing with incomplete
data.

Pose files are copied by default. With --hardlink they are hardlinked
instead (the docking directory and the export directories must be on the
same filesystem); the export then uses no additional space for the file
content.

PDBBind is not exported.

Usage:
    cd scripts

    # Export all TABASCO-ML data and external datasets
    uv run python PublishData.py /path/to/datasets /path/to/export \\
        /path/to/external \\\n        --docking-path /path/to/jamda_results \\
        --sdf-directory /path/to/sdfs

    # Export only external datasets
    uv run python PublishData.py --external-only /path/to/datasets \\
        /path/to/export /path/to/external
"""


import argparse
import os
import pathlib
import shutil
import sys
import pandas as pd
import logging
from rdkit import Chem

logger = logging.getLogger()


class ExportError(RuntimeError):
    """Raised when a required file or column for the export is missing.

    The publication export fails hard on any missing input instead of
    silently continuing with incomplete data.
    """

# Columns to keep for publication. These are the scientifically relevant
# fields that describe the protein-ligand complexes and their activities.
PUBLICATION_COLUMNS = [
    # Ligand identification
    "usmiles",
    "hash",
    # Protein structure
    "pdb",
    "name",
    "redock",
    # target
    "target.chembl_id",
    "variant_target_id",
    # Activity data
    # (only present in the pair data; the contracted final data has its
    # single-point info removed, so this only affects the pair export)
    "activity.standard_type",
    "pActivity",
    "pActivity_censoring",
    "pActivity_std",
    "pIC50",
    "pKi",
    "pKd",
    "pEC50",
    "pK",
    "active",
    "very active",
    "slightly active",
    # Dataset metadata
    "assay.chembl_id",
    # Quality flags
    "has_test_quality",
    "pre_activity",
    "pre_structure",
    # Contradiction / label-quality annotations
    "had_contradiction",
    "from_low_quality",
    # Similarity annotations
    "target_cluster",
    "training_similarity",
    "training_scaffold_similarity",
    "training_generic_scaffold_similarity",
]

# Sanofi/Roche external dataset column subsets
EXTERNAL_BASE_COLUMNS = [
    "usmiles",
    "pdb",
    "name",
    "hash",
    "ID_NEW",
    "pActivity",
    "pActivity_censoring",
]
EXTERNAL_CONDITIONAL_COLUMNS = ["pKi", "pEC50", "pIC50"]

# Datasets that are part of the main TABASCO-ML benchmark (not PDBBind)
TABASCO_DATASETS = ["StrAcTable"]

# External datasets
EXTERNAL_DATASETS = ["FXa", "Renin", "PPARd", "MMP38"]


# SDF suffix for external dataset reference files
SDF_SUFFIX = "_Final_Public_Analogs_v4.sdf"


def get_ids_from_sdf(sdf_path: pathlib.Path) -> set[str]:
    """Read ID_NEW tags from an SDF file.

    Args:
        sdf_path: Path to the SDF file.

    Returns:
        Set of ID_NEW values for all molecules in the file.
    """
    ids: set[str] = set()
    with Chem.SDMolSupplier(str(sdf_path)) as suppl:
        for mol in suppl:
            if mol is None:
                continue
            tag = mol.GetProp("ID_NEW")
            ids.add(tag)
    return ids


def select_publication_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Select only the publication-relevant columns from a DataFrame.

    Args:
        df: DataFrame with all columns from the pipeline output.

    Returns:
        DataFrame with only the publication-relevant columns.
    """
    available = [c for c in PUBLICATION_COLUMNS if c in df.columns]
    available += [f"{c}.1" for c in PUBLICATION_COLUMNS if f"{c}.1" in df.columns]
    available += [f"{c}.2" for c in PUBLICATION_COLUMNS if f"{c}.2" in df.columns]
    return df[available].reset_index(drop=True)


def export_tabasco_final_data(
    dataset_dir: pathlib.Path, output_dir: pathlib.Path
) -> None:
    """Export final_data CSVs for a TABASCO-ML dataset.

    Args:
        dataset_dir: Path to the dataset directory containing final_data/.
        output_dir: Path to the final_data/ output directory.

    Raises:
        ExportError: If final_data/ is missing or contains no CSVs.
    """
    final_data_dir = dataset_dir / "final_data"
    if not final_data_dir.is_dir():
        raise ExportError(f"final_data/ not found in {dataset_dir}")
    csv_files = sorted(final_data_dir.glob("*.csv"))
    if not csv_files:
        raise ExportError(f"No CSV files found in {final_data_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    for csv_file in csv_files:
        logger.info(f"Processing {csv_file.name} from {dataset_dir.name}")
        df = pd.read_csv(csv_file, dtype=str)
        df_clean = select_publication_columns(df)
        output_path = output_dir / csv_file.name
        df_clean.to_csv(output_path, index=False)
        logger.info(f"  Wrote {len(df_clean)} rows to {output_path}")


def export_tabasco_pair_data(
    dataset_dir: pathlib.Path, output_dir: pathlib.Path
) -> None:
    """Export pair_data CSVs for a TABASCO-ML dataset.

    Args:
        dataset_dir: Path to the dataset directory containing pair_data/.
        output_dir: Path to the pair_data/ output directory.

    Raises:
        ExportError: If pair_data/ is missing or contains no CSVs.
    """
    pair_data_dir = dataset_dir / "pair_data"
    if not pair_data_dir.is_dir():
        raise ExportError(f"pair_data/ not found in {dataset_dir}")
    csv_files = sorted(pair_data_dir.glob("*.csv"))
    if not csv_files:
        raise ExportError(f"No CSV files found in {pair_data_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    for csv_file in csv_files:
        logger.info(f"Processing pair {csv_file.name} from {dataset_dir.name}")
        df = pd.read_csv(csv_file, dtype=str)
        # For pair data, keep columns that end with .1 or .2 (paired columns)
        # and filter to publication-relevant base columns
        pair_cols = []
        for base_col in PUBLICATION_COLUMNS:
            for suffix in [".1", ".2"]:
                full_col = base_col + suffix
                if full_col in df.columns:
                    pair_cols.append(full_col)
        df_clean = df[pair_cols].reset_index(drop=True)
        output_path = output_dir / csv_file.name
        df_clean.to_csv(output_path, index=False)
        logger.info(f"  Wrote {len(df_clean)} rows to {output_path}")


def collect_pose_entries(
    dataset_dir: pathlib.Path,
) -> tuple[set[tuple[str, str, str]], set[tuple[str, str, str, str]]]:
    """Collect pose references from a dataset's final_data CSVs.

    Reads all CSVs in final_data/ and extracts the unique
    (two_letters, pdb, pocket) and (two_letters, pdb, pocket, hash)
    combinations that correspond to benchmark entries. The two-letter
    prefix and capitalization follow the same convention as the
    pipeline's docking directory layout (uppercase PDB/pocket names).

    Args:
        dataset_dir: Path to the dataset directory containing final_data/.

    Returns:
        Tuple of (pockets, entries), where pockets holds the unique
        (two_letters, pdb, pocket) triples and entries the unique
        (two_letters, pdb, pocket, hash) quadruples.

    Raises:
        ExportError: If final_data/ is missing, a CSV lacks the required
            columns, or a row has missing pdb/name/hash values.
    """
    final_data_dir = dataset_dir / "final_data"
    if not final_data_dir.is_dir():
        raise ExportError(f"final_data/ not found in {dataset_dir}")
    csv_files = sorted(final_data_dir.glob("*.csv"))
    if not csv_files:
        raise ExportError(f"No CSV files found in {final_data_dir}")
    pockets: set[tuple[str, str, str]] = set()
    entries: set[tuple[str, str, str, str]] = set()
    for csv_file in csv_files:
        df = pd.read_csv(csv_file, dtype=str)
        missing = [c for c in ("pdb", "name", "hash") if c not in df.columns]
        if missing:
            raise ExportError(f"{csv_file.name} is missing columns {missing}")
        for index, pdb, name, hash_value in df[["pdb", "name", "hash"]].itertuples():
            if pd.isna(pdb) or pd.isna(name) or pd.isna(hash_value):
                raise ExportError(
                    f"{csv_file.name} row {index} has missing pdb/name/hash "
                    f"({pdb!r}, {name!r}, {hash_value!r})"
                )
            pdb = str(pdb).upper()
            name = str(name).upper()
            pockets.add((pdb[:2], pdb, name))
            entries.add((pdb[:2], pdb, name, str(hash_value)))
    return pockets, entries


def _require_same_filesystem(
    src_root: pathlib.Path, dst_dir: pathlib.Path
) -> None:
    """Ensure source and destination are on the same filesystem.

    Args:
        src_root: Existing source root directory.
        dst_dir: Destination directory (possibly not created yet).

    Raises:
        ExportError: If the two paths are on different filesystems.
    """
    def _dev(p: pathlib.Path) -> int:
        while not p.exists():
            p = p.parent
        return os.stat(p).st_dev

    src_dev, dst_dev = _dev(src_root), _dev(dst_dir)
    if src_dev != dst_dev:
        raise ExportError(
            "Hardlink mode requires source and destination on the same "
            f"filesystem, but {src_root} (dev {src_dev}) and {dst_dir} "
            f"(dev {dst_dev}) differ"
        )


def _hardlink_file(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Create the hardlink dst -> src, idempotently.

    If dst already links to the same inode, nothing is done. If dst
    exists with a different inode, it is replaced by the link.

    Args:
        src: Existing source file.
        dst: Destination path for the hardlink.

    Raises:
        ExportError: If the link cannot be created.
    """
    if dst.exists() or dst.is_symlink():
        if dst.samefile(src):
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError as e:
        raise ExportError(f"Could not create hardlink {dst} -> {src}: {e}") from e


def _hardlink_copy(srcname: str, dstname: str) -> None:
    """copy_function for shutil.copytree: link files instead of copying.

    Idempotent: an existing destination that already points to the same
    inode is skipped, any other existing file is replaced by the link,
    so re-running the export on an existing export directory works.
    """
    src, dst = pathlib.Path(srcname), pathlib.Path(dstname)
    if dst.exists():
        if dst.samefile(src):
            return
        dst.unlink()
    os.link(srcname, dstname)


def export_entry_poses(
    pockets: set[tuple[str, str, str]],
    entries: set[tuple[str, str, str, str]],
    docking_base_path: pathlib.Path,
    output_dir: pathlib.Path,
    hardlink: bool = False,
) -> None:
    """Copy (or hardlink) the docking data directly associated with entries.

    For the given (two_letters, pdb, pocket[, hash]) combinations, the
    following are exported from the docking directory:
    - the protein PDB file        <two_letters>/<pdb>/protein.pdb
    - the reference ligands       <two_letters>/<pdb>/<pocket>/native_ligand.sdf
                                  <two_letters>/<pdb>/<pocket>/preprocessed_ligand.sdf
    - the JAMDA results directory <two_letters>/<pdb>/<pocket>/<hash>/

    Only the hash directories of the given entries are exported. Other
    poses docked into the same pockets (e.g., external ligands) and the
    other intermediate preprocessing files (jrf, ncf, siena results, ...)
    are not copied.

    Args:
        pockets: Unique (two_letters, pdb, pocket) triples.
        entries: Unique (two_letters, pdb, pocket, hash) quadruples.
        docking_base_path: Root directory of JAMDA docking results.
        output_dir: Path to the poses_data/ output directory.
        hardlink: If True, create hardlinks instead of copying files.
            Requires source and destination on the same filesystem and
            uses no additional space for the file content.

    Raises:
        ExportError: If the docking path, a protein PDB file, a reference
            ligand, or an entry's JAMDA results directory is missing, or
            if hardlink mode is used across filesystems.
    """
    if not docking_base_path.is_dir():
        raise ExportError(f"Docking path does not exist: {docking_base_path}")
    if not entries:
        raise ExportError("No pose entries found in the dataset")

    output_dir.mkdir(parents=True, exist_ok=True)
    if hardlink:
        _require_same_filesystem(docking_base_path, output_dir)

    # copyfile skips per-file metadata (chmod/utime/xattr), which saves
    # round-trips on NFS. In hardlink mode no content is transferred.
    copy_function = _hardlink_copy if hardlink else shutil.copyfile
    single_copy = _hardlink_file if hardlink else shutil.copyfile
    copied = 0

    # Protein PDB files (one per PDB)
    for two_letters, pdb in sorted({(t, p) for t, p, _ in pockets}):
        src = docking_base_path / two_letters / pdb / "protein.pdb"
        if not src.is_file():
            raise ExportError(f"Protein PDB not found: {src}")
        dst_dir = output_dir / two_letters / pdb
        dst_dir.mkdir(parents=True, exist_ok=True)
        single_copy(src, dst_dir / "protein.pdb")
        copied += 1

    # Reference ligands (one per pocket)
    for two_letters, pdb, pocket in sorted(pockets):
        dst_dir = output_dir / two_letters / pdb / pocket
        dst_dir.mkdir(parents=True, exist_ok=True)
        for ligand_name in ("native_ligand.sdf", "preprocessed_ligand.sdf"):
            src = docking_base_path / two_letters / pdb / pocket / ligand_name
            if not src.is_file():
                raise ExportError(f"Reference ligand not found: {src}")
            single_copy(src, dst_dir / ligand_name)
            copied += 1

    # JAMDA results directories (one per entry hash)
    for two_letters, pdb, pocket, hash_value in sorted(entries):
        src_dir = docking_base_path / two_letters / pdb / pocket / hash_value
        if not src_dir.is_dir():
            raise ExportError(f"Docking results not found: {src_dir}")
        dst_dir = output_dir / two_letters / pdb / pocket / hash_value
        shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True,
                        copy_function=copy_function)
        copied += 1

    logger.info(f"  Copied {copied} files/directories to {output_dir}")


def export_tabasco_poses(
    dataset_dir: pathlib.Path,
    docking_base_path: pathlib.Path,
    output_dir: pathlib.Path,
    hardlink: bool = False,
) -> None:
    """Export the docking data directly associated with the benchmark entries.

    Reads all CSVs in the dataset's final_data/ and copies, for every
    entry, the protein PDB file, the reference ligands and the JAMDA
    results directory of the entry's hash. Other poses docked into the
    same pockets (e.g., external ligands) are not exported.

    Args:
        dataset_dir: Path to the dataset directory containing final_data/.
        docking_base_path: Root directory of JAMDA docking results.
        output_dir: Path to the poses_data/ output directory.
        hardlink: If True, create hardlinks instead of copying files
            (requires the same filesystem; no extra space for content).

    Raises:
        ExportError: If a required file or directory is missing, or if
            hardlink mode is used across filesystems.
    """
    pockets, entries = collect_pose_entries(dataset_dir)
    export_entry_poses(
        pockets, entries, docking_base_path, output_dir, hardlink=hardlink
    )


def export_external_dataset(
    datasets_dir: pathlib.Path,
    dataset_name: str,
    output_dir: pathlib.Path,
    docking_base_path: pathlib.Path | None = None,
    sdf_dir: pathlib.Path | None = None,
    hardlink: bool = False,
) -> None:
    """Export a single external dataset's test CSV and docking poses.

    Reads the test data, keeps only essential columns, shuffles
    (non-deterministic) and deduplicates the rows, and writes the result
    to the target directory. If a docking path is provided, also copies
    the docking data directly associated with every entry (same
    per-entry format as the TABASCO pose export). If an SDF directory is
    provided, validates that all ID_NEW values in the CSV exist as tags
    in the corresponding SDF file before anything is written.

    Args:
        datasets_dir: Source directory containing dataset subdirectories.
        dataset_name: Name of the dataset (e.g., FXa, Renin, PPARd, MMP38).
        output_dir: Destination directory for the processed CSV.
        docking_base_path: Optional root directory of JAMDA docking results.
        sdf_dir: Optional directory containing reference SDF files.
        hardlink: If True, create hardlinks instead of copying pose files
            (requires the same filesystem; no extra space for content).

    Raises:
        ExportError: If the input file, a required column, an ID_NEW
            value, or a required pose file is missing.
    """
    input_file = datasets_dir / dataset_name / "final_data" / "test.csv"
    output_file = output_dir / f"{dataset_name}_data.csv"

    if not input_file.is_file():
        raise ExportError(f"Input file does not exist: {input_file}")

    logger.info(f"Reading data from: {input_file}")
    df = pd.read_csv(input_file, dtype=str)

    # Determine which columns to keep
    columns_to_keep = EXTERNAL_BASE_COLUMNS[:]
    for col in EXTERNAL_CONDITIONAL_COLUMNS:
        if col in df.columns and not df[col].isna().all():
            columns_to_keep.append(col)

    missing_cols = [col for col in columns_to_keep if col not in df.columns]
    if missing_cols:
        raise ExportError(f"{input_file.name} is missing columns {missing_cols}")
    df_export = df[columns_to_keep].copy()

    # Validate against SDF if provided
    if sdf_dir is not None:
        if not sdf_dir.is_dir():
            raise ExportError(f"SDF directory does not exist: {sdf_dir}")
        sdf_file = sdf_dir / f"{dataset_name}{SDF_SUFFIX}"
        if not sdf_file.is_file():
            raise ExportError(f"SDF file not found: {sdf_file}")
        logger.info(f"Validating IDs against {sdf_file.name}...")
        sdf_ids = get_ids_from_sdf(sdf_file)
        nan_ids = int(df_export["ID_NEW"].isna().sum())
        if nan_ids:
            raise ExportError(
                f"{input_file.name} has {nan_ids} rows without ID_NEW"
            )
        csv_ids = set(df_export["ID_NEW"].unique())
        missing = csv_ids - sdf_ids
        if missing:
            shown = sorted(missing)[:10]
            raise ExportError(
                f"{len(missing)} ID_NEW values in {input_file.name} not found "
                f"in {sdf_file.name}: {shown}"
                + (f" ... and {len(missing) - 10} more" if len(missing) > 10 else "")
            )
        logger.info(f"  All {len(csv_ids)} IDs found in SDF")

    # Shuffle (non-deterministic) and deduplicate
    df_export = df_export.sample(frac=1)  # no random_state -> non-deterministic
    df_export = df_export.drop_duplicates()
    df_export = df_export.reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving processed data to: {output_file}")
    df_export.to_csv(output_file, index=False)
    logger.info(f"  Wrote {len(df_export)} rows")

    # Export poses if docking path is provided
    if docking_base_path is not None:
        export_external_poses(
            df, docking_base_path, output_dir / dataset_name / "poses_data",
            hardlink=hardlink,
        )


def collect_external_entries(
    df: pd.DataFrame,
) -> set[tuple[str, str, str, str]]:
    """Collect unique pose references from an external dataset's data.

    Args:
        df: DataFrame with 'pdb', 'name', and 'hash' columns.

    Returns:
        Set of (two_letters, pdb, pocket, hash) quadruples.

    Raises:
        ExportError: If a required column or a row with missing
            pdb/name/hash values is found.
    """
    missing_cols = [c for c in ("pdb", "name", "hash") if c not in df.columns]
    if missing_cols:
        raise ExportError(f"External data is missing columns {missing_cols}")
    entries: set[tuple[str, str, str, str]] = set()
    for index, pdb, name, hash_value in df[["pdb", "name", "hash"]].itertuples():
        if pd.isna(pdb) or pd.isna(name) or pd.isna(hash_value):
            raise ExportError(
                f"External data row {index} has missing pdb/name/hash "
                f"({pdb!r}, {name!r}, {hash_value!r})"
            )
        pdb = str(pdb).upper()
        name = str(name).upper()
        entries.add((pdb[:2], pdb, name, str(hash_value)))
    return entries


def export_external_poses(
    df: pd.DataFrame,
    docking_base_path: pathlib.Path,
    output_dir: pathlib.Path,
    hardlink: bool = False,
) -> None:
    """Copy the docking data directly associated with an external dataset.

    Uses the same per-entry format as the TABASCO pose export: for every
    hash referenced by the dataset's data, the protein PDB file, the
    reference ligands and the JAMDA results directory of the hash are
    copied. Other poses docked into the same pockets (e.g., native
    ligands or other compounds) are not copied.

    Args:
        df: DataFrame with 'pdb', 'name', and 'hash' columns.
        docking_base_path: Root directory of JAMDA docking results.
        output_dir: Path to the poses_data/ output directory.
        hardlink: If True, create hardlinks instead of copying files
            (requires the same filesystem; no extra space for content).

    Raises:
        ExportError: If a required file or directory is missing.
    """
    entries = collect_external_entries(df)
    pockets = {(t, p, k) for t, p, k, _ in entries}
    export_entry_poses(
        pockets, entries, docking_base_path, output_dir, hardlink=hardlink
    )


def main() -> None:
    """Entry point for the publication data preparation script."""
    parser = argparse.ArgumentParser(
        description="Prepare TABASCO-ML benchmark data for publication. "
        "Reads processed benchmark datasets and writes cleaned versions "
        "suitable for publication, removing internal bookkeeping columns.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Export all TABASCO-ML data and external datasets\n"
            "  uv run python PublishData.py /path/to/datasets /path/to/export "
            "/path/to/external --docking-path /path/to/jamda_results\n"
            "\n"
            "  # Export only external datasets\n"
            "  uv run python PublishData.py --external-only /path/to/datasets "
            "/path/to/export /path/to/external\n"
        ),
    )
    parser.add_argument(
        "--external-only",
        action="store_true",
        default=False,
        help="Only export external datasets (FXa, Renin, PPARd, MMP38), "
        "including their docking poses. Skips the main TABASCO-ML dataset.",
    )
    parser.add_argument(
        "--docking-path",
        type=str,
        default=None,
        help="Path to the JAMDA docking results directory. "
        "Required to export docking poses. If omitted, poses are skipped.",
    )
    parser.add_argument(
        "--no-copy",
        action="store_true",
        default=False,
        help="Skip copying docking poses. "
        "Useful when poses are already present in the export directory.",
    )
    parser.add_argument(
        "--hardlink",
        action="store_true",
        default=False,
        help="Create hardlinks instead of copying the pose files. The "
        "docking directory and the export directories must be on the "
        "same filesystem; the export then uses no additional space for "
        "the file content. Default is copying.",
    )
    parser.add_argument(
        "--sdf-directory",
        type=str,
        default=None,
        help="Path to the directory containing "
        "<dataset_name>_Final_Public_Analogs_v4.sdf files. "
        "If provided, validates that all ID_NEW values in the exported CSVs "
        "exist as tags in the corresponding SDF files.",
    )
    parser.add_argument(
        "datasets_directory",
        type=str,
        help="Path to the directory containing dataset subdirectories "
        "(e.g., /path/to/datasets/ containing StrAcTable/, PDBBind/, etc.).",
    )
    parser.add_argument(
        "output_directory",
        type=str,
        help="Path to the root export directory for the main TABASCO-ML "
        "dataset (not used with --external-only). The output will be "
        "organized as:\n"
        "  <output>/TABASCO-ML/final_data/\n"
        "  <output>/TABASCO-ML/pair_data/\n"
        "  <output>/TABASCO-ML/poses_data/\n"
        "PDBBind is not exported.",
    )
    parser.add_argument(
        "external_directory",
        type=str,
        help="Path to the export directory for the external datasets "
        "(FXa, Renin, PPARd, MMP38). The output will be organized as:\n"
        "  <external>/<name>_data.csv\n"
        "  <external>/<name>/poses_data/",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase logging verbosity. "
        "0 (default) = ERROR, 1 = WARNING, 2 = INFO, 3 = DEBUG.",
    )
    args = parser.parse_args()

    if args.verbose == 0:
        logging.basicConfig(level=logging.ERROR)
    elif args.verbose == 1:
        logging.basicConfig(level=logging.WARNING)
    elif args.verbose == 2:
        logging.basicConfig(level=logging.INFO)
    elif args.verbose >= 3:
        logging.basicConfig(level=logging.DEBUG)

    datasets_dir = pathlib.Path(args.datasets_directory)
    output_dir = pathlib.Path(args.output_directory)
    external_dir = pathlib.Path(args.external_directory)

    if not datasets_dir.is_dir():
        logger.error(f"Datasets directory does not exist: {datasets_dir}")
        sys.exit(1)

    try:
        if not args.external_only:
            output_dir.mkdir(parents=True, exist_ok=True)
            # Export main TABASCO-ML datasets
            tabasco_output = output_dir / "TABASCO-ML"
            export_poses = bool(args.docking_path) and not args.no_copy
            for dataset_name in TABASCO_DATASETS:
                dataset_dir = datasets_dir / dataset_name
                if not dataset_dir.is_dir():
                    raise ExportError(f"Dataset directory does not exist: {dataset_dir}")
                logger.info(f"Processing TABASCO-ML dataset: {dataset_name}")

                export_tabasco_final_data(dataset_dir, tabasco_output / "final_data")
                export_tabasco_pair_data(dataset_dir, tabasco_output / "pair_data")

                if export_poses:
                    logger.info("Exporting docking poses...")
                    export_tabasco_poses(
                        dataset_dir,
                        pathlib.Path(args.docking_path),
                        tabasco_output / "poses_data",
                        hardlink=args.hardlink,
                    )
            if not export_poses:
                logger.info("Skipping pose export")

        # Export external datasets
        external_docking_path = (
            pathlib.Path(args.docking_path) if (args.docking_path and not args.no_copy) else None
        )
        external_sdf_dir = (
            pathlib.Path(args.sdf_directory) if args.sdf_directory else None
        )
        for dataset_name in EXTERNAL_DATASETS:
            logger.info(f"Processing external dataset: {dataset_name}")
            export_external_dataset(
                datasets_dir, dataset_name, external_dir, external_docking_path,
                external_sdf_dir,
                hardlink=args.hardlink,
            )
    except ExportError as e:
        logger.error(f"EXPORT FAILED: {e}")
        print(f"EXPORT FAILED: {e}")
        sys.exit(1)

    if args.external_only:
        logger.info(f"Publication data written to {external_dir}")
    else:
        logger.info(f"Publication data written to {output_dir} and {external_dir}")

    print("EXPORT COMPLETE: all required files were found and exported.")


if __name__ == "__main__":
    main()
