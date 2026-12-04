# TABASCO-ML

**TABASCO-ML** is a large-scale benchmark dataset for machine-learning scoring
functions for binding affinity prediction. It provides protein-ligand complexes with
experimentally measured binding affinities, curated through an automated
pipeline that applies rigorous quality filters and a time-based train/test split.

This repository contains the code used to construct the TABASCO-ML benchmark
datasets and to reproduce the analyses presented in the accompanying publication.

## Citation

If you use this benchmark or create any variations using this code, please cite
our preprint:

> Harren, T., et al. *TABASCO-ML: Affinity Prediction Benchmark Dataset for
> Machine-Learning Scoring Functions*. ([https://doi.org/10.26434/chemrxiv.15013332/v1](https://doi.org/10.26434/chemrxiv.15013332/v1)).

## Data sources and references

The benchmark draws on several established data sources:

- **StrAcTable** — the underlying protein-ligand complex dataset, constructed
  by automatically matching ChEMBL bioactivity data to PDB structures
  ([Gutermuth et al., J. Chem. Inf. Model. 2026](https://doi.org/10.1021/acs.jcim.6c00150)).
- **Sanofi datasets** (FXa, Renin, PPARδ, MMP-38) — industry lead-optimization datasets
  ([Bailey et al., eLife 2023](https://doi.org/10.7554/eLife.89679.2)).
- **Roche PDE10A dataset** — industrial binding affinity prediction dataset
  ([Tosstorff et al., J. Comput.-Aided Mol. Des. 2022](https://doi.org/10.1007/s10822-022-00478-x)).

## Repository layout

```
TABASCO-ML/
├── scripts/              # Command-line entry points and configuration
├── tabascoml/            # Python package
│   ├── benchmark/        # Dataset construction pipelines
│   ├── analysis/         # Analysis and plotting utilities
│   ├── hiqbind/          # HiQ-Bind ligand support
│   ├── parallel_utils/   # Chunking and SGE cluster execution
│   ├── serialize/        # Serialization utilities
│   └── utils/            # Shared utilities (SMILES hashing, etc.)
├── pyproject.toml        # Project metadata and dependencies
└── uv.lock               # Pinned dependency versions
```

## Installation

### Requirements

- **Python ≥ 3.13**
- **[uv](https://docs.astral.sh/uv/)** for dependency management (optional, but recommended)
- Access to a compute cluster with **Sun Grid Engine (SGE)** (optional; local
  execution is supported via `--no-cluster`)

### Setup

```bash
git clone <repository-url>
cd TABASCO-ML
uv sync          # creates .venv with all dependencies
```

If uv is not used, the installation can be done via

```bash
pip install -e .
```

However, certain dependencies, provided via GitHub in the
`pyproject.toml` file, might need to be installed manually.

## External tools

The pipeline requires five external tools. All must be available before
running the pipeline and their paths configured in
`scripts/BenchmarkBaseConfig.yaml` under `general_configuration.tools`.
The software tools are part of the NAOMI ChemBio Suite and are available
for academic use at the [ZBH Software Server](https://software.zbh.uni-hamburg.de/).

### Siena (v1.4.0)

**Purpose:** Protein binding site search and alignment

**Config keys:**
- `tools.siena.executable_path` — path to the `siena` binary.
- `tools.siena.database_path` — path to the Siena database file (`database.db`).

### JAMDA (v1.2.0)

**Purpose:** Ligand docking. Used in three stages: preprocessing (pocket
extraction), initialization (grid setup), and docking (scoring/pose generation).

**Config keys:**
- `tools.jamda.preprocessor_path` — path to `JamdaPreprocessor`.
- `tools.jamda.docker_path` — path to the `JAMDA` binary.
- `tools.jamda.tar_path` — path to the JAMDA tarball (used to extract a clean
  copy per cluster job).
- `tools.jamda.unzipped_folder_name` — folder name after extraction (e.g.
  `JAMDA_1.2.0`).

### LigandExtractor

**Purpose:** Extracts co-crystallized ligands from PDB files.

**Config keys:**
- `tools.ligand_extractor.executable_path` — path to the `ligand_extractor`
  binary.

### Unicon (v1.5.0)

**Purpose:** SMILES standardization — normalizes tautomers and protonation
states before RDKit canonicalization.

**Config keys:**
- `tools.unicon.executable_path` — path to the `unicon` binary.
- `tools.unicon.smiles_path` — directory used as a cache for Unicon results
  (created automatically if it does not exist).

### Ligand matching dictionary

**Purpose:** YAML file mapping ligand identifiers to their corresponding
protein structures.

**Config keys:**
- `tools.ligand_matching_file` — path to the ligand matching dictionary YAML
  file.

## Data sources

The pipeline reads from several data sources. Each must be prepared locally and
its path configured in `scripts/BenchmarkBaseConfig.yaml`.

### ChEMBL database

**Purpose:** Source of bioactivity data for the TABASCO-ML pipeline.

**Config key:** `general_configuration.chembl_db_config`

**Preparation:** Set up a PostgreSQL database containing ChEMBL data. The config
file is a `.ini` file with a section `[ActivitySourceDatabasePG]` containing
`user`, `password`, `host`, and `dbname` keys. The pipeline connects via
`postgresql+psycopg`.

### PDB mirror

**Purpose:** Source of protein structures. The pipeline reads structures from
this local mirror.

**Config key:** `general_configuration.pdb_mirror`

**Preparation:** Mirror the RCSB PDB archive to a local directory. The pipeline
expects compressed PDB entry files under `<pdb_mirror>/pdb/pdbXXXX.ent.gz`,
where `XXXX` is the lowercased PDB ID. For example, PDB entry 6K41 is expected
at `<pdb_mirror>/pdb/pdb6k41.ent.gz`. The pipeline decompresses files on demand.

### StrAcTable data

**Purpose:** Pre-processed ChEMBL activity data matched to PDB structures,
used by both the TABASCO-ML pipeline and the Sanofi pipeline (for structure
mapping).

The data is described in

> Gutermuth et al., J. Chem. Inf. Model. (2026) 66 (10): 5824-5837
> [DOI: 10.1021/acs.jcim.6c00150](https://doi.org/10.1021/acs.jcim.6c00150)

**Config key:** `general_configuration.stractable_data_path`

**Preparation:** This directory must contain:
- `StrAcTable_filtered.csv` — filtered StrAcTable activity data.
- `StrAcTableT_filtered.csv` — target-specific filtered data.

### PDBBind

**Purpose:** Standard benchmark dataset for comparisons. The data is
available from the [PDBBind Website](https://www.pdbbind-plus.org.cn/).

**Config key:** `general_configuration.pdbbind_path`

**Preparation:** Download PDBBind (2020) and place the following subdirectories under
the configured path:
- `refined_2020/` — refined PDBBind complexes.
- `general_2020/` — general PDBBind complexes.
- `casf_2016/coreset/` — CASF 2016 coreset for testing.

### Sanofi datasets

**Purpose:** Industry lead-optimization datasets (FXa, Renin, PPARδ,
MMP-38). The final processed data is made available along with the dataset.
The raw pipeline input data is not available right now.

The data was previously described in

> Bailey et al., 2023, eLife 12:RP89679
> [DOI: 10.7554/eLife.89679.2](https://doi.org/10.7554/eLife.89679.2)

### Roche datasets

**Purpose:** Industry lead-optimization dataset (PDE10A).

The data was previously described and is available via

> Tosstorff et al., J. Comput.-Aided Mol. Des. 2022, 36 (10): 753-765
> [DOI: 10.1007/s10822-022-00478-x](https://doi.org/10.1007/s10822-022-00478-x)

**Config key:** `general_configuration.roche_datasets_path`

**Preparation:** Place the PDE10A data under
`<roche_datasets_path>/pde10a/` with:
- `data.csv` — activity data.
- `structures/` — directory containing protein and ligand structure files.

### Output directories

- **`datasets_directory`** (top-level key) — root directory where processed
  datasets are saved. Each dataset gets a subdirectory (e.g.,
  `datasets_directory/StrAcTable/final_data/`).
- **`general_configuration.docking_base_path`** — directory where JAMDA docking
  results are stored. The pipeline creates a subdirectory structure
  `<docking_base_path>/<two_letters>/<pdb_id>/<pocket_name>/`.

## Configuration

The pipeline reads its configuration from `scripts/BenchmarkBaseConfig.yaml`.
This file is not tracked in git (it contains environment-specific paths).

### Setting up the configuration

1. Copy the template configuration:
   ```bash
   cp scripts/BenchmarkBaseConfig.template.yaml scripts/BenchmarkBaseConfig.yaml
   ```
2. Fill in all paths under `general_configuration` to point to your data
   sources and tools (see sections above for what each path requires).
3. Update `cluster_configurations.base_cluster_options` to match your SGE
   setup.
4. Scripts read the configuration relative to the current working directory,
   so they must be run from the `scripts/` directory.

### Key configuration sections

- **`datasets_directory`**: Root directory where processed datasets are saved.
- **`general_configuration`**: Paths to source data (ChEMBL, PDB mirror, PDBBind,
  StrAcTable, external datasets) and external tool paths.
- **`cluster_configurations`**: SGE job settings (queues, parallelism, log
  directories) for each processing step.
- **`basic_benchmark_configuration`**: Filtering thresholds (resolution, heavy
  atoms, activity types, docking similarity, etc.) and the time split year.

## Cluster setup (SGE)

The pipeline submits jobs to a Sun Grid Engine cluster by default. The
`cluster_configurations` section defines:

- **`base_cluster_options`**: Temporary directory, email, bashrc path, default
  queues, and parallelism.
- **Per-step configurations**: Each processing step (Siena, JAMDA preprocessing,
  docking, etc.) has its own job name, queue, parallelism, and log directory.

To run locally (no cluster), pass `--no-cluster` to the scripts.

## Running the scripts

All scripts must be run from the `scripts/` directory, because the configuration
file is resolved relative to the working directory.

### Building datasets

```bash
cd scripts

# Build all datasets
uv run python BenchmarkCreator.py complete

# Build a single dataset
uv run python BenchmarkCreator.py single StrAcTable

# Run locally (no cluster)
uv run python BenchmarkCreator.py single PDBBind --no-cluster

# Resume from a checkpoint (e.g., after step 04_usmiles)
uv run python BenchmarkCreator.py single StrAcTable --checkpoint 04_usmiles

# Increase verbosity (0=ERROR, 1=WARNING, 2=INFO, 3=DEBUG)
uv run python BenchmarkCreator.py single Renin -vv
```

Available datasets: `StrAcTable`, `PDBBind`, `FXa`, `Renin`, `PPARd`, `MMP38`,
`PDE10A`.

(`StrAcTable` here refers to the TABASCO-ML dataset)

Checkpoints are named by their step index and label (e.g., `01_StrAcTable`,
`04_usmiles`, `21_JamdaDock`). List the files in
`<dataset>/intermediates/` to see available checkpoints.

### Creating plots

```bash
# Benchmark result plots (progression bar charts)
uv run python BenchmarkPlots.py all
uv run python BenchmarkPlots.py StrAcTable --no-cluster

# Dataset composition and distribution plots
uv run python DatasetPlots.py
uv run python DatasetPlots.py --output-dir /custom/path --plots main,external
```

### Publishing data

The data is filtered prior to publication to remove internal bookkeeping columns
and non-public information. PDBBind is not exported. The main TABASCO-ML data
and the external datasets are written to separate directories.

```bash
# Export all TABASCO-ML data and external datasets with poses
uv run python PublishData.py /path/to/datasets /path/to/export /path/to/external \
    --docking-path /path/to/jamda_results \
    --sdf-directory /path/to/sdfs

# Export only external datasets (FXa, Renin, PPARd, MMP38)
uv run python PublishData.py --external-only /path/to/datasets \
    /path/to/export /path/to/external
```

The exports are organized as:

```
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
│       └── <two_letters>/<pdb>/<pocket>/<hash>/unicon_ligand_1.csv
external/
├── FXa_data.csv
├── FXa/
│   └── poses_data/
│       └── <two_letters>/<pdb>/<pocket>/<hash>/unicon_ligand_1.csv
├── Renin_data.csv
├── Renin/
│   └── poses_data/
├── PPARd_data.csv
└── MMP38_data.csv
```

## Data output layout

Each processed dataset is saved in a subdirectory of `datasets_directory`:

```
datasets_directory/
├── StrAcTable/
│   ├── final_data/
│   │   ├── training.csv
│   │   ├── test.csv
│   │   └── simple_test.csv
│   ├── pair_data/
│   │   ├── pre_pairs_1.0.csv
│   │   ├── post_pairs_1.0.csv
│   │   └── ...
│   └── intermediates/          # Checkpoint files for resumption
├── PDBBind/
├── FXa/
└── ...
```

- **`final_data/`**: Training, test, and simple-test CSVs with all columns.
- **`pair_data/`**: Paired compound data for different activity thresholds.
- **`intermediates/`**: Checkpoint files (semicolon-delimited CSVs) for
  resuming interrupted runs. Use `--checkpoint <name>` to resume.

## License

This repository is provided under the BSD 3-Clause (BSD New) License. For
more information, see the LICENSE file.

