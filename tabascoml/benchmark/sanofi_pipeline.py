from typing import Dict
from tabascoml.benchmark.external_pipeline import ExternalPipeline
from tabascoml.benchmark.dataset_pipeline import DatasetPipeline
from rdkit.Chem import PandasTools
import pathlib
from abc import abstractmethod
import pandas as pd
import numpy as np
from tabascoml.utils.utils import (
    hash_smiles,
    rdkit_usmiles,
    unicon_usmiles,
)
from tabascoml.benchmark.tool_functions import get_row_info
from rdkit import Chem
from tabascoml.benchmark.tabasco_pipeline import TABASCOPipeline
from rdkit.Chem import AllChem, DataStructs
from typing import Any, List, Dict, Tuple
from tabascoml.benchmark.dataset_pipeline import DatasetPipeline
from tabascoml.benchmark.external_pipeline import ExternalPipeline
from tabascoml.benchmark.labels import (
    make_relation_p_relation,
    calculate_activity_classes,
)
import logging

logger = logging.getLogger(__name__)


class SanofiPipeline(ExternalPipeline):
    """A pipeline for processing Sanofi-specific datasets for docking benchmarking.

    This pipeline extends ExternalPipeline to implement specialized data processing
    for Sanofi datasets, including structure mapping, quality filtering, and
    activity label calculation. It is designed to work with specific target
    configurations and handles the unique requirements of the data format provided
    Sanofi.
    """

    def __init__(
        self,
        configuration: Dict[str, Any],
        output_directory: pathlib.Path,
        use_cluster: bool,
        cluster_configurations: Dict[str, Dict[str, str] | Dict[str, int]],
        target: str,
        name: str,
    ) -> None:
        """Initialize the SanofiPipeline with configuration parameters.

        Args:
            configuration (Dict[str, Any]): Dictionary containing all parameters
                used in the pipeline, including tool paths and configurations.
            output_directory (pathlib.Path): Path where processed datasets will be saved.
            use_cluster (bool): If True, calculations will be offloaded to an SGE cluster.
            cluster_configurations (Dict[str, Union[Dict[str, str], Dict[str, int]]]):
                Configuration object for cluster operations.
            target (str): Target identifier for the current pipeline run.
            name (str): Name of the dataset set being processed.

        Raises:
            FileNotFoundError: If the specified output directory does not exist.
        """
        self.target = target
        self.set_name = name
        super().__init__(
            configuration, output_directory, use_cluster, cluster_configurations
        )

    @DatasetPipeline.tracked_function("RawData")
    def load_raw_data(self) -> None:
        """Load the initial raw data from SDF file.

        Reads the SDF file containing ligand structures and activity data
        for the Sanofi dataset. SMILES are extracted and stored in the
        'usmiles' column. The 'Month' property is optional; if it is
        missing, the pipeline (in particular the deduplication step)
        handles the data without it.

        Returns:
            None: Updates self.current with the loaded dataframe.
        """
        self.current = PandasTools.LoadSDF(
            pathlib.Path(
                self.configuration["sanofi_datasets_path"], self.set_name, "data.sdf"
            ),
            smilesName="usmiles",
            # molColName="mol",
            includeFingerprints=True,
        )

    @DatasetPipeline.tracked_function("MapPDB")
    def map_pdb_structures(self) -> None:
        """Map ligands to PDB structures for Sanofi dataset.

        Maps ligands in the Sanofi dataset to appropriate PDB structures
        by loading StrAcTable data, filtering based on target and quality
        criteria, and mapping ligands to the most similar native ligands.

        Returns:
            None: Updates self.current with mapped structure information.
        """
        # 1. get the associated variant_target_id from config file
        # 2. load stractable (normal + target) (as done in StrAcTable pipeline)
        stractable = pd.read_csv(
            pathlib.Path(
                self.configuration["stractable_data_path"], "StrAcTable_filtered.csv"
            ),
            dtype=str,
        )
        stractable_t = pd.read_csv(
            pathlib.Path(
                self.configuration["stractable_data_path"], "StrAcTableT_filtered.csv"
            ),
            dtype=str,
        )
        stractable_t = (
            stractable_t.drop(
                [c for c in stractable_t.columns if "Unnamed" in c], axis=1
            )
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
        )
        stractable_t = stractable_t[~stractable_t["pdb"].isin(set(stractable["pdb"]))]
        stractable = stractable[stractable["target.chembl_id"] == self.target]
        stractable_t = stractable_t[stractable_t["target.chembl_id"] == self.target]
        stractable_info = pd.concat([stractable, stractable_t])

        # 3. annotate variant target - this is already done in the base class
        stractable_info["variant_target_id"] = [
            (
                f"{row["target.chembl_id"]}_{row["chembl_varseq.variant_id"]}"
                if not pd.isna(row["chembl_varseq.variant_id"])
                else row["target.chembl_id"]
            )
            for _, row in stractable_info.iterrows()
        ]
        # 4. limit to desired variant_target_id
        stractable_info = stractable_info[
            stractable_info["variant_target_id"] == self.target
        ]
        stractable_info = stractable_info[stractable_info["N_mutations"] == "0"]

        # 5. check that redocking results exist (filter)
        # Filter out entries that don't have redocking results
        stractable_info = self._standardize_smiles_column_other_df(
            stractable_info, "usmiles"
        )
        stractable_info["hash"] = hash_smiles(stractable_info["usmiles"])
        stractable_info["has_docking_results"] = True
        for idx, row in stractable_info.iterrows():
            two_letters, pdb, pocket, hash_value = get_row_info(row)
            docking_csv_path = pathlib.Path(
                self.docking_path,
                two_letters,
                pdb,
                pocket,
                hash_value,
                "unicon_ligand_1.csv",
            )
            if not docking_csv_path.exists():
                stractable.at[idx, "has_docking_results"] = False
        stractable_info = stractable_info[stractable_info["has_docking_results"]]

        # 6. limit structure quality
        stractable_info = stractable_info[
            stractable_info["skip_reason"] == "NotSkipped"
        ]
        stractable_info = self._apply_filter_to_other_df(
            stractable_info, ["protein_quality", "resolution"], "resolution"
        )
        stractable_info = self._apply_filter_to_other_df(
            stractable_info, ["protein_quality", "dpi"], "DPI"
        )
        stractable_info = self._apply_filter_to_other_df(
            stractable_info, ["protein_quality", "rFactor"], "rFactor"
        )
        stractable_info = self._apply_filter_to_other_df(
            stractable_info, ["protein_quality", "rFree"], "rFree"
        )
        stractable_info = self._apply_filter_to_other_df(
            stractable_info, ["protein_quality", "EDIAm"], "EDIAm"
        )
        stractable_info = self._apply_filter_to_other_df(
            stractable_info, ["ligand_properties", "heavy_atoms"], "heavy_atoms"
        )
        elements = self.configuration["ligand_properties"]["elements"]["valid_values"][
            "training"
        ]
        for idx, row in stractable_info.iterrows():
            mol = Chem.MolFromSmiles(row["usmiles"])
            elements = set([a.GetSymbol() for a in mol.GetAtoms()])
            if any([e not in elements for e in elements]):
                stractable_info.at[idx, "element_valid"] = False
        stractable_info = stractable_info.astype({"has_test_quality": np.uint8})
        stractable_info = stractable_info.astype({"has_test_quality": bool})
        stractable_info = stractable_info[stractable_info["has_test_quality"]]
        stractable_info = stractable_info.astype({"has_test_quality": np.uint8})

        # 7. choose best pocket per pdb-name combo (as in TABASCO pipeline)
        # This mimics the approach from TABASCOPipeline
        stractable_info["siena_hits"] = 0
        stractable_info["siena_results"] = False
        for idx, row in stractable_info.iterrows():
            two_letters, pdb, pocket, _ = get_row_info(row)

            pocket_path = pathlib.Path(self.docking_path, two_letters, pdb, pocket)
            siena_results_path = pathlib.Path(
                pocket_path, "siena_results", "resultStatistic.csv"
            )

            if not siena_results_path.exists():
                continue

            df = pd.read_csv(siena_results_path, sep=";", dtype=str)
            hits = len(df)
            stractable_info.at[idx, "siena_hits"] = hits
            stractable_info.at[idx, "siena_results"] = True

        stractable_info = stractable_info[stractable_info["siena_results"]]
        stractable_info.drop(columns=["siena_results"], inplace=True)
        stractable_info.reset_index(drop=True, inplace=True)
        stractable_info = stractable_info.astype(
            {"EDIAm": np.float32, "siena_hits": int}
        )
        chosen_rows = []
        for _, group in stractable_info.groupby(["pdb", "usmiles"]):
            # Keep only the binding sites with the maximal number of siena hits
            # and best EDIAm scores (simplified approach)
            if len(group) > 1:
                group = group[group["siena_hits"] == max(group["siena_hits"])]
                group = group[group["EDIAm"] == max(group["EDIAm"])]
            chosen_rows.append(group)

        stractable_info = pd.concat(chosen_rows).reset_index(drop=True)

        # 8. deduplicate pdbs
        # Deduplicate based on target, variant, usmiles, mutations
        stractable_info = TABASCOPipeline._remove_activity_info(stractable_info)
        chosen_rows = []
        stractable_info = stractable_info.astype(
            {
                "resolution": float,
                "EDIAm": float,
                "blast_match.match_quality_score": float,
            }
        )
        for (
            target,
            usmiles,
        ), group in stractable_info.groupby(
            [
                "target.chembl_id",
                "usmiles",
            ],
            dropna=False,
        ):
            # best sequence match between structure and target
            # If no target is associated, we cannot perform this. We
            # might end up removing non duplicate structures, but
            # as they were not associated with pharmaceutical
            # targets their training value is likely limited anyway.
            if not all(pd.isna(group["blast_match.match_quality_score"])):
                group = group[
                    group["blast_match.match_quality_score"]
                    == max(group["blast_match.match_quality_score"])
                ]
            # then EDIAm
            group = group[group["EDIAm"] == max(group["EDIAm"])]
            # then resolution
            group = group[group["resolution"] == min(group["resolution"])]
            # finally arbitrary choice
            group = group[group["pdb"] == min(group["pdb"])]
            chosen_rows.append(group)

        stractable_info = (
            pd.concat(chosen_rows)
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
        )

        # 9. map each ligand in own data to most similar native ligand
        native_ligands = {
            (row["pdb"], row["name"]): row["usmiles"]
            for _, row in stractable_info.iterrows()
            if not pd.isna(row["pdb"])
        }
        fp_gen = AllChem.GetMorganGenerator(radius=2)
        native_ligands = {
            key: fp_gen.GetSparseFingerprint(Chem.MolFromSmiles(value))
            for key, value in native_ligands.items()
        }

        self.current["most_similar_structure"] = ""
        for idx, row in self.current.iterrows():
            fp = fp_gen.GetSparseFingerprint(Chem.MolFromSmiles(row["usmiles"]))
            native_similarities = {
                key: DataStructs.TanimotoSimilarity(value, fp)
                for key, value in native_ligands.items()
            }
            max_structure_similarity = max(native_similarities.values())
            # find best matching, if multiple, make an arbitrary choice
            best_structure = sorted(
                [
                    key
                    for key, value in native_similarities.items()
                    if value == max_structure_similarity
                ]
            )[0]
            self.current.at[idx, "pdb"] = best_structure[0]
            self.current.at[idx, "name"] = best_structure[1]
        # NOTE: I mark the hashes, so the tfr identifier later on is recognizable
        self.current["hash"] = [
            f"{h}_ext" for h in hash_smiles(self.current["usmiles"])
        ]

        # Reset index after all operations
        self.current["redock"] = 0
        self.current = self.current.reset_index(drop=True)

    def apply_custom_censoring(self) -> None:
        """Apply custom censoring to the Sanofi dataset.

        Marks activity values of 4.0 and 5.0 as censored (upper bounds),
        since these represent detection limits in the assay.

        Returns:
            None: Updates self.current with censoring annotations.
        """
        self.current["pActivity_censoring"] = 0.0
        self.current = self.current.astype({"pActivity": np.float32})
        self.current.loc[self.current["pActivity"] == 4.0, "pActivity_censoring"] = -1.0
        self.current.loc[self.current["pActivity"] == 4.0, "pActivity_relation"] = "<="
        self.current.loc[self.current["pActivity"] == 5.0, "pActivity_censoring"] = -1.0
        self.current.loc[self.current["pActivity"] == 5.0, "pActivity_relation"] = "<="
        self.current = self.current.reset_index(drop=True)

    @DatasetPipeline.tracked_function("Deduplicate")
    def deduplicate(self) -> None:
        """Remove duplicated datapoints, keeping only a single activity value.

        If there are multiple measurements for the same compound:
        1. Prioritize uncensored datapoints
        2. Take the median activity value
        3. Use the minimum Month value for time tracking

        The raw data does not always provide a Month column (the newer
        Sanofi files omit it). When it is absent, the Month cast and the
        min-Month propagation are skipped and the column is simply not
        carried into the output.

        Returns:
            None: Updates self.current with deduplicated data.
        """
        mapped_activity_field = self.configuration["mapped_activity_field"][
            self.set_name
        ]
        has_month = "Month" in self.current.columns
        dtype = {
            "pActivity": np.float32,
            "pActivity_censoring": np.float32,
        }
        if has_month:
            dtype["Month"] = np.float32
        self.current = self.current.astype(dtype)
        keeps = []
        for smiles, group in self.current.groupby(["usmiles"]):
            if len(group) == 1:
                keeps.append(group)
                continue
            exact_group = group[group["pActivity_censoring"] == 0]
            if len(exact_group) == 1:
                keeps.append(exact_group)
                continue
            if len(exact_group) == 0:
                exact_group = group
            exact_group["pActivity"] = exact_group["pActivity"].median()
            if has_month:
                exact_group["Month"] = exact_group["Month"].min()
            exact_group = exact_group.iloc[0:1]
            exact_group[mapped_activity_field] = exact_group["pActivity"]
            keeps.append(exact_group)
        self.current = pd.concat(keeps).reset_index(drop=True)

    def _apply_filter_to_other_df(
        self, df: pd.DataFrame, filter_keys: List[str], filter_field: str
    ) -> pd.DataFrame:
        """Apply configuration-based filters to a DataFrame.

        Filters data based on validation criteria defined in the pipeline's
        configuration. Handles both training and test set filtering while
        maintaining proper quality flags.

        Args:
            df: DataFrame to filter.
            filter_keys: Path of keys to traverse in the configuration dictionary.
            filter_field: Name of the DataFrame column to filter.

        Returns:
            Filtered DataFrame.

        Raises:
            ValueError: If filter_keys is empty or filter_field doesn't exist.
            KeyError: If a configuration key is not found.
        """
        if len(filter_keys) == 0:
            raise ValueError("Can not filter with empty key list!")
        if not filter_field in df.columns:
            raise ValueError(
                f"Can not filter the column {filter_field} because it does not exist!"
            )
        if not "has_test_quality" in df.columns:
            df["has_test_quality"] = 1

        df = df.astype({"has_test_quality": np.uint8})
        df = df.astype({"has_test_quality": bool})

        filter_criteria = self.configuration
        try:
            for key in filter_keys:
                filter_criteria = filter_criteria[key]
        except KeyError as e:
            logger.error("Tried to access key in the config that is not present!")
            raise e

        if "valid_values" in filter_criteria:
            if "training" in filter_criteria["valid_values"]:
                accepted_values = set(filter_criteria["valid_values"]["training"])
                if "NaN" in accepted_values:
                    accepted_values.remove("NaN")
                    df = df[
                        df[filter_field].isin(accepted_values) | df[filter_field].isna()
                    ]
                else:
                    df = df[df[filter_field].isin(accepted_values)]
            if "test" in filter_criteria["valid_values"]:
                accepted_values = set(filter_criteria["valid_values"]["test"])
                if "NaN" in accepted_values:
                    accepted_values.remove("NaN")
                    df["has_test_quality"] &= (
                        df[filter_field].isin(accepted_values) | df[filter_field].isna()
                    )
                else:
                    df["has_test_quality"] &= df[filter_field].isin(accepted_values)

        if "lower_bound" in filter_criteria:
            df = df.astype({filter_field: np.float32})
            if "training" in filter_criteria["lower_bound"]:
                df = df[df[filter_field] >= filter_criteria["lower_bound"]["training"]]
            if "test" in filter_criteria["lower_bound"]:
                df["has_test_quality"] &= (
                    df[filter_field] >= filter_criteria["lower_bound"]["test"]
                )

        if "upper_bound" in filter_criteria:
            df = df.astype({filter_field: np.float32})
            if "training" in filter_criteria["upper_bound"]:
                df = df[df[filter_field] <= filter_criteria["upper_bound"]["training"]]
            if "test" in filter_criteria["upper_bound"]:
                df["has_test_quality"] &= (
                    df[filter_field] <= filter_criteria["upper_bound"]["test"]
                )

        df = df.astype({"has_test_quality": np.uint8})
        df = df.reset_index(drop=True)
        return df

    def _standardize_smiles_column_other_df(
        self, df: pd.DataFrame, column_name: str
    ) -> pd.DataFrame:
        """Standardize SMILES in a DataFrame column using Unicon and RDKit.

        Processes SMILES through Unicon for tautomer/protonation standardization,
        then through RDKit for canonicalization. Drops rows that cannot be processed.

        Args:
            df (pd.DataFrame): DataFrame containing the SMILES column.
            column_name (str): Name of the SMILES column to standardize.

        Returns:
            pd.DataFrame: DataFrame with standardized SMILES and heavy_atoms column.
        """
        if self.use_cluster:
            config = self.cluster_options["unicon"]
        else:
            config = self.cluster_options["local"]
        df = df.sort_values(by=column_name)
        df = df.reset_index(drop=True)
        df[column_name] = unicon_usmiles(
            df[column_name],
            self.use_cluster,
            config,
            self.unicon_path,
            self.unicon_smiles_path,
        )
        df = df.dropna(axis=0, subset=[column_name])
        df[column_name] = rdkit_usmiles(df[column_name])
        df = df.dropna(axis=0, subset=[column_name])
        df = df.drop_duplicates(ignore_index=True).reset_index(drop=True)
        df["heavy_atoms"] = [
            (
                r["heavy_atoms"]
                if not (
                    ("heavy_atoms" not in df.columns) or (pd.isna(r["heavy_atoms"]))
                )
                else Chem.MolFromSmiles(r["usmiles"]).GetNumHeavyAtoms()
            )
            for _, r in df.iterrows()
        ]
        return df
