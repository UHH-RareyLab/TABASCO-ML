from pathlib import Path
from typing import Any, Dict, List
from tabascoml.benchmark.dataset_pipeline import DatasetPipeline
import pathlib
import pandas as pd
import numpy as np
from rdkit import Chem
import logging
from tabascoml.utils import hash_smiles
import shutil
import subprocess

logger = logging.getLogger(__name__)


class PDBBindPipeline(DatasetPipeline):
    """Pipeline for processing PDBBind data.

    This class extends DatasetPipeline to handle PDBBind datasets.
    It reads and processes PDBBind data, creates initial labels,
    calculates activity labels, and annotates datasets.
    """

    def __init__(
        self,
        configuration: Dict[str, Any],
        output_directory: Path,
        use_cluster: bool,
        cluster_configurations: Dict[str, Dict[str, str] | Dict[str, int]],
        use_general: bool = True,
    ) -> None:
        """Initialize the PDBBindPipeline instance.

        Args:
            configuration: Configuration dictionary containing dataset-specific parameters.
            output_directory: Directory where results will be saved.
            use_cluster: Whether to use cluster resources for processing.
            cluster_configurations: Cluster configuration details.
            use_general: Whether to include the general set. Defaults to True.
        """
        super().__init__(
            configuration, output_directory, use_cluster, cluster_configurations
        )
        self.pdbbind_path = pathlib.Path(configuration["pdbbind_path"])
        self.use_general = use_general

    def create_data(self, checkpoint: str | None = None) -> None:
        """Create the dataset by processing PDBBind data.

        This method orchestrates the various steps involved in creating
        the PDBBind dataset. It reads the data, creates initial labels,
        filters molecules, validates redocking, and calculates activity labels.

        Args:
            checkpoint: Optional checkpoint to resume from.
        """
        checkpoint = self.read_pdbbind_data(checkpoint)
        checkpoint = self.create_initial_labels(checkpoint)
        checkpoint = self.read_molecules(checkpoint)
        if checkpoint is None:
            self.current["redock"] = 1
        checkpoint = self.usmiles(checkpoint)
        checkpoint = self.filter_heavy_atoms(checkpoint)
        checkpoint = self.redocking_validation(checkpoint)
        checkpoint = self.calculate_labels(checkpoint)
        logger.info(len(self.current))
        logger.info(len(self.current[self.current["core"] == 1]))
        logger.info(len(self.current[self.current["core"] == "1"]))

    def annotate_sets(self) -> None:
        """Annotate dataset subsets.

        Uses the CASF 2016 coreset as the test set and all other complexes
        as the training set.
        """
        self.current = self.current.astype({"core": np.uint8})
        self.current = self.current.astype({"core": bool})
        training_index = ~self.current["core"]
        test_index = self.current["core"]

        self.current["training_data"] = training_index
        self.current["test_data"] = test_index
        self.current = self.current.astype(
            {"training_data": np.uint8, "test_data": np.uint8, "core": np.uint8}
        )

    @DatasetPipeline.tracked_function("BaseData")
    def read_pdbbind_data(self):
        """Read PDBBind data from index files.

        Reads PDBBind data from the refined and general sets,
        creating a DataFrame containing PDB IDs and activities.
        Also marks whether each entry is part of the core set.

        Returns:
            None: Updates self.current with the loaded dataframe.
        """
        refined_path = pathlib.Path(self.pdbbind_path, "refined_2020")
        refined_index_path = pathlib.Path(
            refined_path, "index", "INDEX_refined_set.2020"
        )

        refined_data = pd.read_csv(
            refined_index_path,
            sep=r"\s+",
            skiprows=list(range(6)),
            usecols=[0, 3],
            header=None,
            names=["pdb", "activity"],
        )
        refined_data["refined"] = [1 for _ in refined_data.iterrows()]

        if self.use_general:
            general_path = pathlib.Path(self.pdbbind_path, "general_2020")
            general_index_path = pathlib.Path(
                general_path, "index", "INDEX_general_PL.2020"
            )

            general_data = pd.read_csv(
                general_index_path,
                sep=r"\s+",
                skiprows=list(range(6)),
                usecols=[0, 3],
                header=None,
                names=["pdb", "activity"],
            )
            general_data["refined"] = [0 for _ in general_data.iterrows()]
            general_data = general_data[~general_data["pdb"].isin(refined_data["pdb"])]
            pdbbind_data = pd.concat([refined_data, general_data])
        else:
            pdbbind_data = refined_data

        core_path = pathlib.Path(self.pdbbind_path, "casf_2016", "coreset")
        core_pdbs = [p.parts[-1] for p in core_path.iterdir()]
        pdbbind_data["core"] = [
            1 if row["pdb"] in core_pdbs else 0 for _, row in pdbbind_data.iterrows()
        ]
        # for plotting reasons
        pdbbind_data["pre_activity"] = 1.0
        pdbbind_data.loc[pdbbind_data["core"] == 1, "pre_activity"] = 0.0
        self.current = pdbbind_data

    @DatasetPipeline.tracked_function("InitialLabels")
    def create_initial_labels(self):
        """Create initial labels for PDBBind data.

        Processes the activity data, separates it into
        components (relation, type, value, units), converts values to nM,
        and adds necessary columns like 'name' and 'usmiles'.

        Returns:
            None: Updates self.current with labeled dataframe.
        """
        pdbbind_data = self.current
        logger.info(f"Total data {len(pdbbind_data)}")
        pdbbind_data["activity.standard_relation"] = [
            self.get_relation(row) for _, row in pdbbind_data.iterrows()
        ]
        # separate the activity field
        pdbbind_data["activity.standard_type"] = [
            self.get_type(row) for _, row in pdbbind_data.iterrows()
        ]
        pdbbind_data["activity.standard_value"] = [
            self.get_value(row) for _, row in pdbbind_data.iterrows()
        ]
        pdbbind_data["activity.standard_units"] = [
            self.get_unit(row) for _, row in pdbbind_data.iterrows()
        ]
        # transform entirely to nM
        pdbbind_data = pdbbind_data.astype({"activity.standard_value": np.float64})
        pdbbind_data["activity.standard_value"] = [
            self.make_activity_nanomolar(row) for _, row in pdbbind_data.iterrows()
        ]
        pdbbind_data["activity.standard_units"] = [
            "nM" for _ in range(len(pdbbind_data))
        ]

        pdbbind_data["name"] = ["PDBBIND_LIGAND" for _ in pdbbind_data.iterrows()]
        pdbbind_data["pdb"] = pdbbind_data["pdb"].str.upper()
        pdbbind_data = pdbbind_data.dropna(subset=["pdb", "name"], how="any", axis=0)
        self.current = pdbbind_data
        logger.info(f"After pdb, name dropna {len(pdbbind_data)}")

    @DatasetPipeline.tracked_function("Ligands")
    def read_molecules(self):
        """Read ligand molecules from PDBBind SDF files.

        Extracts SMILES strings from PDBBind ligand SDF files
        and adds them to the current dataframe.

        Returns:
            None: Updates self.current with SMILES data.
        """
        refined_path = pathlib.Path(self.pdbbind_path, "refined_2020")
        general_path = pathlib.Path(self.pdbbind_path, "general_2020")

        pdbbind_data = self.current
        pdbbind_data["usmiles"] = self.get_pdbbind_smiles(
            pdbbind_data, refined_path, general_path
        )
        pdbbind_data = pdbbind_data.dropna(subset=["usmiles"], how="any", axis=0)
        logger.info(f"After getting smiles drop {len(pdbbind_data)}")
        pdbbind_data = pdbbind_data.reset_index(drop=True)

        self.current = pdbbind_data

    @staticmethod
    def get_relation(row: pd.Series) -> str:
        """Extract the relation from an activity string.

        Args:
            row (pd.Series): Row containing the 'activity' field.

        Returns:
            str: The extracted relation ('=', '<', '>', etc.).

        Raises:
            ValueError: If the activity string cannot be parsed.
        """
        field = row["activity"]
        if "~" in field:
            return "~"
        if "<=" in field:
            return "<="
        if ">=" in field:
            return ">="
        if "=" in field:
            return "="
        if "<" in field:
            return "<"
        if ">" in field:
            return ">"
        raise ValueError(field)

    @staticmethod
    def get_type(row: pd.Series) -> str:
        """Extract the type from an activity string.

        Args:
            row (pd.Series): Row containing 'activity' and 'activity.standard_relation'.

        Returns:
            str: The extracted type.
        """
        sep = row["activity.standard_relation"]
        return row["activity"].split(sep)[0]

    @staticmethod
    def get_value(row: pd.Series) -> float:
        """Extract the value from an activity string.

        Args:
            row (pd.Series): Row containing 'activity' and 'activity.standard_relation'.

        Returns:
            float: The extracted value.
        """
        sep = row["activity.standard_relation"]
        return row["activity"].split(sep)[1][:-2]

    @staticmethod
    def get_unit(row: pd.Series) -> str:
        """Extract the unit from an activity string.

        Args:
            row (pd.Series): Row containing 'activity' and 'activity.standard_relation'.

        Returns:
            str: The extracted unit.
        """
        sep = row["activity.standard_relation"]
        return row["activity"].split(sep)[1][-2:]

    @staticmethod
    def make_activity_nanomolar(row: pd.Series) -> float:
        """Convert activity to nanomolar (nM).

        Args:
            row (pd.Series): Row containing 'activity.standard_value' and 'activity.standard_units'.

        Returns:
            float: The activity value in nM.

        Raises:
            ValueError: If the unit is not recognized.
        """
        unit = row["activity.standard_units"]
        value = row["activity.standard_value"]
        value = float(value)
        if unit == "nM":
            return value
        if unit == "uM":
            return value * 1e3
        if unit == "mM":
            return value * 1e6
        if unit == "pM":
            logger.warning(f"Atypical unit pM resulting in {value * 1e-3} nM")
            return value * 1e-3
        if unit == "fM":
            logger.warning(f"Atypical unit fM resulting in {value * 1e-6} nM")
            return value * 1e-6
        else:
            raise ValueError(f"invalid unit {unit}")

    def get_pdbbind_smiles(
        self, data: pd.DataFrame, rpath: pathlib.Path, gpath: pathlib.Path
    ) -> List[str]:
        """Extract SMILES strings from PDBBind ligand SDF files.

        Args:
            data (pd.DataFrame): DataFrame containing PDB IDs and refined/general flags.
            rpath (pathlib.Path): Path to the refined set directory.
            gpath (pathlib.Path): Path to the general set directory.

        Returns:
            List[str]: List of SMILES strings for each ligand.
        """
        data = data.astype({"refined": np.uint8, "core": np.uint8})
        smiles = []
        for _, row in data.iterrows():
            pdb = row["pdb"]
            refined = row["refined"]
            if refined == 1:
                pdb_path = pathlib.Path(rpath, pdb.lower())
            elif refined == 0:
                pdb_path = pathlib.Path(gpath, pdb.lower())
            else:
                raise ValueError(refined)

            ligand_path = pathlib.Path(pdb_path, f"{pdb.lower()}_ligand.sdf")
            ligand_preprocessed_path = pathlib.Path(
                pdb_path, f"{pdb.lower()}_naomi_ligand.sdf"
            )
            # logger.debug(row["pdb"])
            if (
                not ligand_preprocessed_path.exists()
            ) or ligand_preprocessed_path.stat().st_size == 0:
                res = subprocess.run(
                    [
                        str(self.unicon_path),
                        "-i",
                        str(ligand_path),
                        "-o",
                        str(ligand_preprocessed_path),
                        "-t",
                        "single",
                        "-p",
                        "single",
                        "--inFormat",
                        "SDF",
                        "--outFormat",
                        "SDF",
                    ],
                    capture_output=True,
                )
                if ligand_preprocessed_path.stat().st_size == 0:
                    res = subprocess.run(
                        [
                            str(self.unicon_path),
                            "-i",
                            str(ligand_path).removesuffix(".sdf") + ".mol2",
                            "-o",
                            str(ligand_preprocessed_path),
                            "-t",
                            "single",
                            "-p",
                            "single",
                            "--inFormat",
                            "MOL2",
                            "--outFormat",
                            "SDF",
                        ],
                        capture_output=True,
                    )
            try:
                with Chem.SDMolSupplier(str(ligand_preprocessed_path)) as suppl:
                    for mol in suppl:
                        smiles.append(Chem.MolToSmiles(mol))
                        break
            except Exception:
                logger.error(row["pdb"])
                if row["core"] == 1:
                    raise RuntimeError("This should not be the case!")
                smiles.append(None)
        return smiles

    def filter_heavy_atoms(self, checkpoint: None | str = None):
        if checkpoint is None:
            self.current["heavy_atoms"] = [
                Chem.MolFromSmiles(row["usmiles"]).GetNumHeavyAtoms()
                for _, row in self.current.iterrows()
            ]
        checkpoint = super().filter_heavy_atoms(checkpoint)
        return checkpoint

    def redocking_validation(self, checkpoint: str | None) -> str | None:
        """Perform redocking validation on the dataset.

        This method executes a series of steps to validate docking results,
        including ligand extraction, structure fixing, and docking execution.

        Args:
            checkpoint: Checkpoint identifier for state restoration

        Returns:
            Optional[str]: Updated checkpoint or None if the most
                current checkpoint has been reached.
        """
        if checkpoint is None:
            self.setup_docking_directories()
        # apply unicon to the ligand, which will be docked
        checkpoint = self.unicon(checkpoint)
        # run jamda preprocessing (additive removal + protoss)
        checkpoint = self.jamda_preprocess(checkpoint)
        # initialize jamda structure file
        checkpoint = self.jamda_initialize(checkpoint)
        # execute docking
        if checkpoint is None:
            self.current["redock"] = 1
        checkpoint = self.jamda_dock(checkpoint)
        return checkpoint

    def setup_docking_directories(self) -> None:
        """Sets up directory structure for docking results.

        This method creates a hierarchical directory structure for storing docking
        results. The directories are organized by PDB ID and ligand information to
        ensure organized storage of docking outputs.

        Steps performed:
        1. Verifies existence of base docking path
        2. Computes molecule hashes from SMILES strings
        3. Creates directory structure for each (PDB, ligand) pair

        Raises:
            FileNotFoundError: If the configured docking_base_path doesn't exist
            FileExistsError: If there are permission issues creating directories
        """
        self.current["pdb_id"] = self.current["pdb"]
        self.current["pdb"] = [
            f"{row["pdb"]}_PDBBIND" for _, row in self.current.iterrows()
        ]
        if not self.docking_path.exists():
            raise FileNotFoundError(f"Docking path {self.docking_path} does not exist!")
        self.current["hash"] = hash_smiles(
            [row["usmiles"] for _, row in self.current.iterrows()]
        )
        for _, row in self.current.iterrows():
            two_letters = row["pdb"].upper()[:2]
            pdb = row["pdb"].upper()
            pdb_id = row["pdb_id"]
            pocket = row["name"].upper()
            mol_name = row["hash"]
            pathlib.Path(self.docking_path, two_letters, pdb, pocket, mol_name).mkdir(
                exist_ok=True, parents=True
            )
            target_path = pathlib.Path(
                self.docking_path, two_letters, pdb, f"protein.pdb"
            )
            ligand_target_path = pathlib.Path(
                self.docking_path, two_letters, pdb, pocket, "native_ligand.sdf"
            )
            try:
                pdb_path = pathlib.Path(
                    self.pdbbind_path,
                    "refined_2020",
                    pdb_id.lower(),
                    f"{pdb_id.lower()}_protein.pdb",
                )
                shutil.copyfile(pdb_path, target_path)
                sdf_path = pathlib.Path(
                    self.pdbbind_path,
                    "refined_2020",
                    pdb_id.lower(),
                    f"{pdb_id.lower()}_naomi_ligand.sdf",
                )
                shutil.copyfile(sdf_path, ligand_target_path)
            except FileNotFoundError:
                pdb_path = pathlib.Path(
                    self.pdbbind_path,
                    "general_2020",
                    pdb_id.lower(),
                    f"{pdb_id.lower()}_protein.pdb",
                )
                shutil.copyfile(pdb_path, target_path)
                sdf_path = pathlib.Path(
                    self.pdbbind_path,
                    "general_2020",
                    pdb_id.lower(),
                    f"{pdb_id.lower()}_naomi_ligand.sdf",
                )
                shutil.copyfile(sdf_path, ligand_target_path)
