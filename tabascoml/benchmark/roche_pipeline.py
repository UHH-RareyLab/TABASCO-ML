import logging
from tabascoml.benchmark.external_pipeline import ExternalPipeline
from tabascoml.benchmark.dataset_pipeline import DatasetPipeline
import pandas as pd
from tabascoml.benchmark.tool_functions import get_row_info
import shutil
import pathlib
from tabascoml.utils.utils import hash_smiles
import numpy as np

logger = logging.getLogger()


class RochePipeline(ExternalPipeline):
    """A pipeline for preparing the Roche (PDE10A) external dataset."""

    set_name = "PDE10A"

    @DatasetPipeline.tracked_function("RawData")
    def load_raw_data(self) -> None:
        """Load the initial raw data from CSV file.

        Reads the PDE10A activity data, extracts SMILES, and computes
        the Month column for time-based tracking.

        Returns:
            None: Updates self.current with the loaded dataframe.
        """
        self.current = (
            pd.read_csv(
                pathlib.Path(
                    self.configuration["roche_datasets_path"], "pde10a", "data.csv"
                ),
                dtype=str,
            )
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
        )
        self.current["pdb"] = self.current["docking_folder"].str.upper()
        self.current["name"] = "PDE_LIGAND"
        self.current["redock"] = 0
        self.current["usmiles"] = self.current["SMILES"]

        self.current["date"] = pd.to_datetime(self.current["pic50_date"])
        min_date = self.current["date"].min()

        self.current["Month"] = (
            (self.current["date"].dt.year - min_date.year) * 12
            + self.current["date"].dt.month
            - min_date.month
        )

    @DatasetPipeline.tracked_function("MapPDB")
    def map_pdb_structures(self) -> None:
        """Map ligands to PDB structures for Roche dataset.

        Since PDB structures are already mapped in the source data,
        this method copies protein and ligand structure files to the
        docking directory.

        Returns:
            None: Updates self.current with mapped structure information.
        """
        structures_ref_path = pathlib.Path(
            self.configuration["roche_datasets_path"], "pde10a", "structures"
        )
        for _, row in self.current.iterrows():
            two_letter, pdb, name, smiles = get_row_info(row)
            protein_base_path = pathlib.Path(self.docking_path, two_letter, pdb)
            pocket_base_path = pathlib.Path(protein_base_path, name)
            pocket_base_path.mkdir(exist_ok=True, parents=True)
            pdb_target_path = pathlib.Path(protein_base_path, "protein.pdb")
            shutil.copyfile(
                pathlib.Path(
                    structures_ref_path,
                    row["docking_folder"],
                    f"{row["docking_folder"]}_protein.pdb",
                ),
                pdb_target_path,
            )
            reference_ligand_target_path = pathlib.Path(
                pocket_base_path, "native_ligand.sdf"
            )
            shutil.copyfile(
                pathlib.Path(
                    structures_ref_path,
                    row["docking_folder"],
                    f"{row["docking_folder"]}_ligand.sdf",
                ),
                reference_ligand_target_path,
            )
        self.current["hash"] = hash_smiles(self.current["usmiles"])

    def apply_custom_censoring(self) -> None:
        """Apply custom censoring to the Roche dataset.

        Marks activity values of 5.0 as censored (upper bounds),
        since these represent detection limits in the assay.

        Returns:
            None: Updates self.current with censoring annotations.
        """
        self.current["pActivity_censoring"] = 0.0
        self.current = self.current.astype({"pActivity": np.float32})
        self.current.loc[self.current["pActivity"] == 5.0, "pActivity_censoring"] = -1.0
        self.current.loc[self.current["pActivity"] == 5.0, "pActivity_relation"] = "<="
        self.current = self.current.reset_index(drop=True)

    def filter_docking(self, checkpoint: str | None) -> str | None:
        """Run docking calculations for the Roche dataset.

        Since this data uses different PDB files than other pipelines,
        these have to be preprocessed and initialized before docking.

        Args:
            checkpoint (str | None): Current checkpointing step.

        Returns:
            str | None: Current checkpointing step.
        """
        checkpoint = self.unicon(checkpoint)
        checkpoint = self.jamda_preprocess(checkpoint)
        checkpoint = self.jamda_initialize(checkpoint)
        checkpoint = self.jamda_dock(checkpoint)
        return checkpoint

    @DatasetPipeline.tracked_function("Deduplicate")
    def deduplicate(self) -> None:
        """Check for duplicate SMILES in the Roche dataset.

        Raises an error if duplicates are found, as the Roche dataset
        should not contain duplicate ligands.

        Raises:
            RuntimeError: If duplicate SMILES are found.
        """
        if any(self.current.duplicated(subset=["usmiles"])):
            raise RuntimeError("This should not happen!")
        pass
