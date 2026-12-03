from tabascoml.benchmark.dataset_pipeline import DatasetPipeline
from abc import abstractmethod
import pathlib
import pandas as pd
import numpy as np
from tabascoml.benchmark.labels import (
    make_relation_p_relation,
    calculate_activity_classes,
)


class ExternalPipeline(DatasetPipeline):
    """A base pipeline for external dataset processing.

    This class provides a foundation for processing external datasets
    for scoring benchmarking. It implements the core workflow for
    loading, filtering, and annotating data, while leaving specific
    implementation details to subclasses.
    """

    def create_data(self, checkpoint: str | None = None) -> None:
        """Creates and processes the initial dataset.

        This method orchestrates the entire data processing workflow for external datasets.
        It executes a series of steps including loading raw data, standardizing SMILES,
        filtering ligands, mapping PDB structures, performing docking, and calculating labels.

        The method follows a checkpointed workflow that allows resuming processing from
        specific points in case of interruptions.

        Args:
            checkpoint (str | None, optional): Optional checkpoint identifier for resuming
                processing from a specific state. If provided, the pipeline attempts to
                restore state from this checkpoint and continues processing from that point.
                Defaults to None.

        Note:
            This method orchestrates the following steps in order:
            1. Load raw data using load_raw_data()
            2. Standardize SMILES using usmiles()
            3. Filter ligands using filter_ligands()
            4. Map PDB structures using map_pdb_structures()
            5. Filter docking results using filter_docking()
            6. Calculate labels using calculate_labels()
            7. Save final data and create pair dataframes

            If checkpoint is None, the method will execute all steps and save the final data.
            If checkpoint is provided, it will attempt to restore from that checkpoint.
        """
        checkpoint = self.load_raw_data(checkpoint)
        checkpoint = self.usmiles(checkpoint)
        checkpoint = self.filter_ligands(checkpoint)
        checkpoint = self.map_pdb_structures(checkpoint)
        checkpoint = self.filter_docking(checkpoint)
        checkpoint = self.calculate_labels(checkpoint)
        checkpoint = self.deduplicate(checkpoint)
        if checkpoint is None:
            self.current["pre_activity"] = 0.0
            self.current["assay.chembl_id"] = "external"
            self.save_data()
            for threshold in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]:
                self.create_pair_dataframes(threshold, self.current, None)

    @abstractmethod
    def deduplicate(self) -> None:
        """Remove duplicate ligands from the dataset.

        Subclasses must implement this method to handle dataset-specific
        deduplication logic.

        Returns:
            None: Updates self.current with deduplicated data.
        """
        pass

    @abstractmethod
    def load_raw_data(self) -> None:
        """Load raw data for the pipeline.

        This abstract method should be implemented by subclasses to load
        the initial dataset from source files. The loaded data should be
        stored in self.current.

        Returns:
            None: Updates self.current with the loaded dataframe.
        """
        pass

    @abstractmethod
    def map_pdb_structures(self) -> None:
        """Map ligands to PDB structures for docking.

        This abstract method should be implemented by subclasses to map
        ligand data to appropriate PDB structures for docking calculations.

        Returns:
            None: Updates self.current with mapped structure information.
        """
        pass

    def create_pair_dataframes(
        self, threshold: float, df: pd.DataFrame | None, subpath: str | None
    ) -> None:
        """Creates pair dataframes for training and test sets.

        This method generates pair dataframes based on activity differences
        between compounds. It creates pairs of compounds that differ in
        activity by at least the specified threshold.

        Args:
            threshold (float): Minimum activity difference threshold for
                creating pairs.
            df (pd.DataFrame | None): Input dataframe to process. If None,
                uses self.current.
            subpath (str | None): Subdirectory path for saving results.
                If None, uses default path.

        Returns:
            None: Saves pair dataframes to CSV files.
        """
        if df is None:
            df = self.current

        df = df.astype({"pre_activity": np.float32, "pActivity": np.float32})

        pre_pairs = []
        post_pairs = []
        for pre_activity, time_group in df.groupby("pre_activity"):
            for row_1, row_2 in self._get_pairs_for_target_group(
                time_group, threshold=threshold
            ):
                frame_1 = row_1.to_frame().T
                frame_1 = frame_1.rename(
                    columns={c: f"{c}.1" for c in frame_1.columns}
                ).reset_index(drop=True)
                frame_2 = row_2.to_frame().T
                frame_2 = frame_2.rename(
                    columns={c: f"{c}.2" for c in frame_2.columns}
                ).reset_index(drop=True)
                if pre_activity == 1.0:
                    pre_pairs.append(
                        pd.concat(
                            [frame_1, frame_2],
                            axis=1,
                        ).reset_index(drop=True)
                    )
                elif pre_activity == 0.0:
                    post_pairs.append(
                        pd.concat(
                            [frame_1, frame_2],
                            axis=1,
                        ).reset_index(drop=True)
                    )
                else:
                    raise ValueError(
                        f"Pre activity had unexpected value {pre_activity}"
                    )

        if len(pre_pairs) > 0:
            pre_pairs = pd.concat(pre_pairs, axis=0).reset_index(drop=True)
        else:
            pre_pairs = pd.DataFrame(
                columns=[f"{c}.1" for c in self.current.columns]
                + [f"{c}.2" for c in self.current.columns]
            )
        if len(post_pairs) > 0:
            post_pairs = pd.concat(post_pairs, axis=0).reset_index(drop=True)
        else:
            post_pairs = pd.DataFrame(
                columns=[f"{c}.1" for c in self.current.columns]
                + [f"{c}.2" for c in self.current.columns]
            )

        if subpath is None:
            pairs_dir = pathlib.Path(self.output_directory, "pair_data")
        else:
            pairs_dir = pathlib.Path(
                *self.output_directory.parts[:-1],
                f"{self.output_directory.parts[-1]}_{subpath}",
                "pair_data",
            )
        pairs_dir.mkdir(exist_ok=True, parents=True)

        pre_pairs.to_csv(pathlib.Path(pairs_dir, f"pre_pairs_{threshold:.1f}.csv"))
        post_pairs.to_csv(pathlib.Path(pairs_dir, f"post_pairs_{threshold:.1f}.csv"))

    @DatasetPipeline.tracked_function("Duplicates")
    def check_duplicates(self) -> None:
        """Check for duplicate SMILES in the dataset.

        Raises an exception if any duplicate SMILES are found, logging
        the duplicated entries and their activities.

        Raises:
            ValueError: If duplicate SMILES are found.
        """
        if "usmiles" not in self.current.columns:
            return

        # Check for duplicated usmiles
        duplicates = self.current[
            self.current.duplicated(subset=["usmiles"], keep=False)
        ]
        if len(duplicates) > 0:
            # Log the duplicated entries and their activities
            duplicate_groups = duplicates.groupby("usmiles")
            for usmiles, group in duplicate_groups:
                print(f"Found duplicate usmiles: {usmiles}")
                print(f"Activities: {group['pKi'].tolist()}")
                print(f"IDs: {group['ID_NEW'].tolist()}")

            # Raise exception for duplicates
            raise ValueError(
                f"Found duplicated usmiles entries in dataset: {len(duplicates)} duplicates found"
            )
        return None

    def annotate_sets(self) -> None:
        """Annotate the training and test split to the data.

        Returns:
            None: Updates self.current with training_data and test_data columns.
        """
        self.current["training_data"] = 0
        self.current.loc[self.current["pre_activity"] == 1.0, "training_data"] = 1
        self.current["test_data"] = 0
        self.current.loc[self.current["pre_activity"] == 0.0, "test_data"] = 1

    @abstractmethod
    def apply_custom_censoring(self) -> None:
        """Apply dataset-specific censoring logic.

        Subclasses must implement this method to handle censoring of
        activity values (e.g., detection limits).

        Returns:
            None: Updates self.current with censoring annotations.
        """
        pass

    @DatasetPipeline.tracked_function("Labels")
    def calculate_labels(self) -> None:
        """Calculate activity labels for external datasets.

        Calculates activity labels based on the configuration
        and activity field specified in the pipeline configuration.
        Processes the activity data and applies appropriate label mappings.

        Returns:
            None: Updates self.current with calculated labels.
        """
        self.current["pActivity"] = np.nan
        if not "pIC50" in self.current.columns:
            self.current["pIC50"] = np.nan
        if not "pKi" in self.current.columns:
            self.current["pKi"] = np.nan
        if not "pKd" in self.current.columns:
            self.current["pKd"] = np.nan
        if not "pK" in self.current.columns:
            self.current["pK"] = np.nan
        if "pic50" in self.current.columns:
            self.current["pIC50"] = self.current["pic50"]
        self.current = self.current.astype(
            {
                "pIC50": np.float32,
                "pActivity": np.float32,
                "pKi": np.float32,
                "pKd": np.float32,
                "pK": np.float32,
            }
        )
        if "pEC50" in self.current.columns:
            self.current = self.current.astype(
                {
                    "pEC50": np.float32,
                }
            )

        mapped_activity_field = self.configuration["mapped_activity_field"][
            self.set_name
        ]
        self.current[mapped_activity_field] = self.current[mapped_activity_field]
        self.current["pActivity"] = self.current[mapped_activity_field]
        self.current["activity.standard_relation"] = "="
        self.current["activity.standard_type"] = mapped_activity_field.lstrip("p")
        self.current["pActivity_relation"] = [
            make_relation_p_relation(row["activity.standard_relation"])
            for _, row in self.current.iterrows()
        ]
        self.current = calculate_activity_classes(self.current)
        self.apply_custom_censoring()

    def annotate_sets(self) -> None:
        """Annotate dataset subsets.

        Calls the parent class's annotate_sets method to
        process dataset subsets based on pre_activity flag.

        Returns:
            None: Updates self.current with training_data and test_data columns.
        """
        self.current = self.current.astype({"pre_activity": np.float32})
        self.current = self.current.astype({"pre_activity": np.uint8})
        self.current = self.current.astype({"pre_activity": bool})
        training_index = self.current["pre_activity"]
        test_index = ~self.current["pre_activity"]

        self.current["training_data"] = training_index
        self.current["test_data"] = test_index
        self.current = self.current.astype(
            {
                "training_data": np.uint8,
                "test_data": np.uint8,
            }
        )
