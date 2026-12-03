from typing import Optional, Dict
from .dataset_pipeline import DatasetPipeline
import pandas as pd
from rdkit import Chem
from tabascoml.parallel_utils.execute_function import execute_chunked_data
from .tool_functions import ToolProcessingFunction, ToolCollectionFunction, run_siena
import pathlib
from .tool_functions import get_row_info
from .chembl import TargetChunkingFunction, collect_chembl
from .similarity import (
    annotate_in_target_similarity,
    annotate_in_cluster_similarities,
    ClusterBasedChunkingFunction,
)
from typing import List
import numpy as np
import logging
from tabascoml.utils import rdkit_usmiles
from tabascoml.hiqbind.fix_ligand import get_reference_smi

import yaml
from functools import cache
from tabascoml.parallel_utils.utils import (
    DataFrameCollectionFunction,
    DataframeChunkProcessing,
    ChunkDataframe,
)
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from tabascoml.benchmark.chembl import sql_query
import re
from typing import Generator, Tuple
from tabascoml.utils import unicon_usmiles, hash_smiles

logger = logging.getLogger(__name__)


class TABASCOPipeline(DatasetPipeline):
    """Pipeline for processing StrAcTable data into binding affinity benchmarks.

    This pipeline creates the TABASCO-ML dataset, applying quality
    filters, time-based annotations, activity calculations, and similarity
    analyses. It uses a checkpointing system for resumable processing.
    """

    def create_data(self, checkpoint: Optional[str] = None) -> None:
        """Create and process TABASCO-ML data through filtering steps.

        This method orchestrates the entire data processing pipeline for
        TABASCO-ML data. It loads the initial dataset and applies a sequence
        of filters and transformations to prepare it for downstream analysis.

        Args:
            checkpoint (str | None): Optional checkpoint identifier to resume from a specific
                processing step.

        Returns:
            None: Updates self.current with processed data.
        """
        logger.debug("starting data creation")
        checkpoint = self.load_stractable_data(checkpoint)
        self.annotate_time_info(checkpoint)
        checkpoint = self.remove_bad_matchings(checkpoint)
        checkpoint = self.filter_structure_quality(checkpoint)
        checkpoint = self.filter_ligands(checkpoint)
        checkpoint = self.redocking_validation(checkpoint)
        checkpoint = self.select_pockets(checkpoint)
        checkpoint = self.deduplicate_pdbs(checkpoint)
        checkpoint = self.filter_valid_target_types(checkpoint)
        checkpoint = self.filter_mutations(checkpoint)
        checkpoint = self.add_chembl_data(checkpoint)
        checkpoint = self.usmiles(checkpoint)
        self.annotate_time_info(checkpoint)
        checkpoint = self.map_to_variant_target(checkpoint)
        checkpoint = self.filter_ligands(checkpoint)
        checkpoint = self.map_to_pockets(checkpoint)
        checkpoint = self.filter_chembl_quality(checkpoint)
        checkpoint = self.filter_pains(checkpoint)
        checkpoint = self.test_quality_filter(checkpoint)
        checkpoint = self.calculate_labels(checkpoint)
        checkpoint = self.analyze_contradictions(checkpoint)
        checkpoint = self.filter_docking(checkpoint)
        for threshold in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]:
            self.create_pair_dataframes(checkpoint, threshold=threshold)
        checkpoint = self.contract_activity_values(checkpoint)
        checkpoint = self.calculate_target_clusters(checkpoint)
        checkpoint = self.calculate_similarity_info(checkpoint)
        if checkpoint is not None:
            raise RuntimeError(
                f"Did not run any calculations as checkpoint {checkpoint} was unreachable!"
            )
        self.current["pdb"] = self.current["pdb"].str.upper()
        self.current["name"] = self.current["name"].str.upper()

    def load_stractable_data(self, checkpoint: str | None = None) -> str | None:
        """Load StrAcTable data from source.

        Args:
            checkpoint (str | None, optional): The checkpoint identifier.
                If None, data is calculated. If a string, data is only
                restored at the corresponding checkpoint. Defaults to None.

        Returns:
            str | None: the current checkpointing state
        """
        checkpoint = self._load_stractable(checkpoint)
        checkpoint = self._remove_unmatched(checkpoint)
        checkpoint = self._load_stractable_t(checkpoint)
        checkpoint = self.usmiles(checkpoint)
        return checkpoint

    @DatasetPipeline.tracked_function("StrAcTable")
    def _load_stractable(self):
        """Load the standard filtered StrAcTable table.

        Reads the StrAcTable_filtered.csv file from the configured path,
        drops any unnamed columns, removes duplicates, and resets the index.

        Returns:
            None: Updates self.current with the loaded dataframe.
        """
        initial_df = pd.read_csv(
            pathlib.Path(
                self.configuration["stractable_data_path"], "StrAcTable_filtered.csv"
            ),
            dtype=str,
        )
        initial_df = (
            initial_df.drop([c for c in initial_df.columns if "Unnamed" in c], axis=1)
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
        )
        self.current = initial_df

    @DatasetPipeline.tracked_function("Unmatched")
    def _remove_unmatched(self):
        """Remove any datapoints not associated with a target.

        This removes any datapoints from the regular stractable
        data, for which no target was associated. For these pdb
        structures, we can then try to associate a target via
        the target mode.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        df = self.current
        df = df[~pd.isna(df["target.chembl_id"])]
        df = df.reset_index(drop=True)
        self.current = df

    @DatasetPipeline.tracked_function("StrAcTableT")
    def _load_stractable_t(self):
        """Loads the StrAcTable target-specific data.

        Loads the data from StrAcTableT, for any cases for
        which no data was associated based on StrAcTable.

        Returns:
            None: Updates self.current with combined dataframe.
        """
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
        additional_part = stractable_t[
            ~stractable_t["pdb"].isin(set(self.current["pdb"]))
        ]
        self.current = pd.concat([self.current, additional_part]).reset_index(drop=True)

    def annotate_time_info(self, checkpoint: Optional[str]) -> None:
        """Annotate time-based information for training/test splits.

        Adds columns indicating whether data points belong
        to pre- or post-training periods based on the configured year split.

        Args:
            checkpoint (str | None): Checkpoint identifier for state restoration.
        """
        if checkpoint is not None:
            return
        if (
            "pre_structure" in self.current.columns
            and "pre_activity" in self.current.columns
        ):
            annotated = self.current[~pd.isna(self.current["pre_structure"])]
            self.current = self.current[pd.isna(self.current["pre_structure"])]
        else:
            annotated = None
        self.current = self.current.astype(
            {
                # float, due to NaN values
                "chembl_document.year": np.float32,
            }
        )

        year = self.configuration["time_split_post"]

        self.current["pre_activity"] = self.current["chembl_document.year"] <= year
        self.current["pre_structure"] = pd.to_datetime(
            self.current["pdb.first_version"]
        ) < pd.to_datetime(f"01-01-{year + 1}")
        if annotated is not None:
            self.current = pd.concat([annotated, self.current])
        self.current = self.current.astype(
            {"pre_activity": np.uint8, "pre_structure": np.uint8}
        )
        self.current = self.current.reset_index(drop=True)

    @DatasetPipeline.tracked_function("Matchings")
    def remove_bad_matchings(self) -> None:
        """Remove low-quality ligand matchings and separate activity data.

        Filters out ligands with poor matching confidence
        and separates them into activity-containing and activity-free
        datasets. Activity information is removed from non-matching
        rows to prevent mistaken usage later.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        data = self.current
        self.current["has_activity"] = False
        # only keep high quality matchings
        acceptable_ligand_matching_index = data[
            "small_molecule_matching_confidence_level.comment"
        ].isin(self.configuration["matching_confidence"]["valid_values"])
        ligand_matched_data = data[acceptable_ligand_matching_index].copy()
        ligand_matched_data["has_activity"] = True
        # However, some of the remaining data still provides value,
        # due to the pockets we can access from the data
        non_matched_data = data[~acceptable_ligand_matching_index].copy()
        # We do not need to keep cases, where we also had a good matching
        non_matched_data = non_matched_data[
            ~non_matched_data.set_index(["pdb", "name"]).index.isin(
                ligand_matched_data.set_index(["pdb", "name"]).index
            )
        ]
        # However, we need to remove the activity info from these rows
        # to make sure we don't mistakenly use those later on
        non_matched_data = self._remove_activity_info(non_matched_data).drop_duplicates(
            ignore_index=True
        )

        self.current = pd.concat(
            [ligand_matched_data, non_matched_data], axis=0
        ).reset_index(drop=True)
        self.current = self.current.astype({"has_activity": np.uint8})

    def filter_structure_quality(self, checkpoint: Optional[str]) -> str | None:
        """Apply structure quality filters to the data.

        Applies a series of filters based on protein
        structure quality metrics. Updates the 'has_test_quality'
        flag and applies various resolution and quality checks.

        Args:
            checkpoint (str | None): Checkpoint identifier for state restoration.

        Returns:
            str | None: Current checkpointing state.
        """
        if checkpoint is None:
            if not "has_test_quality" in self.current.columns:
                self.current["has_test_quality"] = True
        checkpoint = self.filter_skip_reason(checkpoint)
        checkpoint = self.filter_resolution(checkpoint)
        checkpoint = self.filter_dpi(checkpoint)
        checkpoint = self.filter_rFactor(checkpoint)
        checkpoint = self.filter_rFree(checkpoint)
        checkpoint = self.filter_ediam(checkpoint)
        checkpoint = self.ligand_correct(checkpoint)
        return checkpoint

    @DatasetPipeline.tracked_function("SkipReason")
    def filter_skip_reason(self) -> None:
        """Filter out proteins that cannot be processed properly by naomi.

        Removes rows where the skip_reason is not 'NotSkipped'.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        self.current = self.current[
            self.current["skip_reason"] == "NotSkipped"
        ].reset_index(drop=True)

    @DatasetPipeline.tracked_function("resolution")
    def filter_resolution(self) -> None:
        """Filter proteins based on resolution quality.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        self._apply_filter(["protein_quality", "resolution"], "resolution")

    @DatasetPipeline.tracked_function("dpi")
    def filter_dpi(self) -> None:
        """Filter proteins based on DPI quality.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        self._apply_filter(["protein_quality", "dpi"], "DPI")

    @DatasetPipeline.tracked_function("rFactor")
    def filter_rFactor(self) -> None:
        """Filter proteins based on rFactor quality.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        self._apply_filter(["protein_quality", "rFactor"], "rFactor")

    @DatasetPipeline.tracked_function("rFree")
    def filter_rFree(self) -> None:
        """Filter proteins based on rFree quality.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        self._apply_filter(["protein_quality", "rFree"], "rFree")

    @DatasetPipeline.tracked_function("ediam")
    def filter_ediam(self) -> None:
        """Filter proteins based on EDIAm quality.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        self._apply_filter(["protein_quality", "EDIAm"], "EDIAm")

    @DatasetPipeline.tracked_function(tracking_name="TargetType")
    def filter_valid_target_types(self):
        """Filter target types to a set of desirable categories.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        valid_target_data = self.current[
            self.current["Target_Type"].isin(
                self.configuration["chembl_quality_parameters"]["valid_target_types"]
            )
        ]
        bad_target_data = self.current[
            ~self.current.index.isin(valid_target_data.index)
        ]
        bad_target_data = self._remove_activity_info(bad_target_data).drop_duplicates(
            ignore_index=True
        )
        bad_target_data = (
            self._remove_target_info(bad_target_data)
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
        )
        self.current = (
            pd.concat([valid_target_data, bad_target_data])
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
        )

    @DatasetPipeline.tracked_function("CorrectLigand")
    def ligand_correct(self) -> None:
        """Verify that ligands match between RCSB and StrAcTable sources.

        This method checks if the SMILES representation of ligands
        from RCSB matches the one in StrAcTable. This ensures that
        if the ligand extracted by the activity finder does not
        correspond to the one reported in the original structure
        experiment, we do not utilize this datapoint.
        NOTE: This checking is only performed for non-polymer
        ligands. Polymer ligands are very difficult to correctly
        handle (as reactions change the monomer). HiQBind for
        example had a heuristic for linear peptides, but glycosides
        would fail and are much harder to handle due to different
        potential sites of reaction. Also BIRD is unfortunately not
        a comprehensive resource. However, if a polymer is
        fully constructed from the pdb file and an activity is
        found that should be a relatively reasonable structure.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        with open(self.configuration["tools"]["ligand_matching_file"]) as f:
            matching_dict = yaml.safe_load(f)
        if matching_dict is None:
            matching_dict = dict()

        @cache
        def get_reference_smi_cached(pdb: str, name: str):
            if name in matching_dict:
                return matching_dict[name]
            smiles, _, manual = get_reference_smi(pdb, name)
            u_smiles = rdkit_usmiles([smiles])[0]
            if u_smiles is None:
                return None
            if not manual:
                matching_dict[name] = u_smiles
            return u_smiles

        self.current["rcsb_smiles"] = np.nan
        for idx, row in self.current.iterrows():
            identifier = "_".join(row["name"].upper().split("_")[::3])
            if len(identifier) > 3:
                # no checks performed here
                self.current.at[idx, "rcsb_smiles"] = "polymer"
            else:
                # regular ligand
                rcsb_usmiles = get_reference_smi_cached(row["pdb"], identifier)
                if rcsb_usmiles is None:
                    rcsb_usmiles = "empty"
                self.current.at[idx, "rcsb_smiles"] = rcsb_usmiles
        polymers = self.current[self.current["rcsb_smiles"] == "polymer"]
        self.current = self.current[
            self.current["rcsb_smiles"] != "polymer"
        ].reset_index(drop=True)
        self._standardize_smiles_column("rcsb_smiles")
        self.current = pd.concat([self.current, polymers], axis=0).reset_index(
            drop=True
        )
        self.current["ligand_correct"] = [
            r["usmiles"] == r["rcsb_smiles"] if r["rcsb_smiles"] != "polymer" else True
            for _, r in self.current.iterrows()
        ]
        self.current = self.current[self.current["ligand_correct"]]
        self.current = self.current.drop(columns=["ligand_correct", "rcsb_smiles"])
        with open(self.configuration["tools"]["ligand_matching_file"], "w") as f:
            yaml.safe_dump(matching_dict)
        self.current = self.current.reset_index(drop=True)

    def redocking_validation(self, checkpoint: Optional[str]) -> Optional[str]:
        """Perform redocking validation on the dataset.

        Executes a series of steps to validate docking results,
        including ligand extraction, structure fixing, and docking execution.

        Args:
            checkpoint (str | None): Checkpoint identifier for state restoration.

        Returns:
            str | None: Updated checkpoint or None if the most
                current checkpoint has been reached.
        """
        if checkpoint is None:
            self.setup_docking_directories()
        # extract the native ligand, to use it as reference
        checkpoint = self.extract_ligand(checkpoint)
        # apply unicon to the ligand, which will be docked
        checkpoint = self.unicon(checkpoint)
        # fix the structure according to HiQBind protocol
        checkpoint = self.binding_site_resolved(checkpoint)
        # run jamda preprocessing (additive removal + protoss)
        checkpoint = self.jamda_preprocess(checkpoint)
        # remove cases, where a removed ligand is close to the binder
        checkpoint = self.close_contact_filter(checkpoint)
        # initialize jamda structure file
        checkpoint = self.jamda_initialize(checkpoint)
        # execute docking
        if checkpoint is None:
            self.current["redock"] = 1
        checkpoint = self.jamda_dock(checkpoint)
        return checkpoint

    def select_pockets(self, checkpoint) -> str | None:
        """Select optimal binding pockets using Siena.

        Runs the Siena pocket detection tool and selects the
        best pockets based on the number of Siena hits and EDIAm scores.

        Args:
            checkpoint (str | None): Checkpoint identifier for state restoration.

        Returns:
            str | None: Current checkpointing state.
        """
        checkpoint = self.run_siena(checkpoint)
        checkpoint = self.choose_pocket_with_siena(checkpoint)
        return checkpoint

    @DatasetPipeline.tracked_function("Siena")
    def run_siena(self) -> None:
        """Run Siena pocket detection tool on the dataset.

        Executes Siena in parallel on the dataset
        and annotates results with the number of hits found for
        each entry.

        Returns:
            None: Updates self.current with Siena results.
        """
        self.current = self.current.reset_index(drop=True)
        limited_data = (
            self.current[["pdb", "name"]].drop_duplicates().reset_index(drop=True)
        )
        if self.use_cluster:
            config = self.cluster_options["siena"]
        else:
            config = self.cluster_options["local"]
        # run siena
        execute_chunked_data(
            ToolProcessingFunction(run_siena),
            limited_data,
            10,
            self.use_cluster,
            config,
            self.docking_path,
            self.siena_path,
            self.siena_db_path,
            collection_function=ToolCollectionFunction(),
        )
        # annotate the results
        self.current["siena_hits"] = 0
        self.current["siena_results"] = False
        for idx, row in self.current.iterrows():
            two_letters, pdb, pocket, _ = get_row_info(row)

            pocket_path = pathlib.Path(self.docking_path, two_letters, pdb, pocket)
            siena_results_path = pathlib.Path(
                pocket_path, "siena_results", "resultStatistic.csv"
            )

            if not siena_results_path.exists():
                continue

            df = pd.read_csv(siena_results_path, sep=";", dtype=str)
            hits = len(df)
            self.current.at[idx, "siena_hits"] = hits
            self.current.at[idx, "siena_results"] = True

        self.current = self.current[self.current["siena_results"]]
        self.current.drop(columns=["siena_results"], inplace=True)
        self.current.reset_index(drop=True, inplace=True)

    @DatasetPipeline.tracked_function("Pocket")
    def choose_pocket_with_siena(self) -> None:
        """Select optimal pockets based on Siena results and EDIAm scores.

        Chooses the best pocket for each (pdb, usmiles) group
        by selecting those with maximal Siena hits and best EDIAm scores.

        Returns:
            None: Updates self.current with selected pockets.
        """
        self.current = self.current.astype({"siena_hits": int})
        chosen_rows = []
        for _, group in self.current.groupby(["pdb", "usmiles"]):
            # keep only the binding sites with the maximal number
            # of siena hits
            group = group[group["siena_hits"] == max(group["siena_hits"])]
            # then keep best ediam cases
            group = group[group["EDIAm"] == max(group["EDIAm"])]
            # finally keep an arbitrary one
            group = group[group["name"] == min(group["name"])]
            # ensure, that only a single binding site was kept
            if len(set(group["name"])) != 1:
                raise IndexError("The group was not reduced to size 1!")

            chosen_rows.append(group)

        self.current = pd.concat(chosen_rows).reset_index(drop=True)

    @DatasetPipeline.tracked_function("DedupStructure")
    def deduplicate_pdbs(self) -> None:
        """Deduplicate PDB entries while preserving time-based information.

        Ensures that only one pdb structure of several equivalent
        structures (target, variant, usmiles, mutations) is kept, while also
        taking into consideration that test data might utilize a different
        structure than training data.

        Returns:
            None: Updates self.current with deduplicated dataframe.
        """
        chosen_rows = []
        self.current["chembl_varseq.variant_id"] = (
            pd.to_numeric(self.current["chembl_varseq.variant_id"], errors="coerce")
            .astype("Int64")
            .astype(str)
            .replace("<NA>", "")
        )

        self.current["N_mutations"] = self.current["N_mutations"].fillna(0).astype(str)
        self.current["pre_activity"] = (
            self.current["pre_activity"].fillna(0).astype(str)
        )
        self.current = self.current.astype(
            {
                "pre_structure": np.uint8,
                "pre_activity": np.uint8,
                "N_mutations": float,
                "resolution": float,
                "EDIAm": float,
                "blast_match.match_quality_score": float,
            }
        )
        self.current = self.current.astype(
            {"pre_structure": bool, "pre_activity": bool, "N_mutations": float}
        )
        self.current["has_pre_structure"] = False
        self.current["has_pre_activity"] = False

        # this I don't need and it can lead to problems
        self.current = (
            self.current.drop(
                columns=[
                    "chain.name",
                    "chains",
                    "chain",
                    "chembl_mol_hierarchy.molregno",
                    "chembl_mol_hierarchy.active_molregno",
                    "chembl_mol_hierarchy.parent_molregno",
                    "uniprot.accession",
                    # there seem to be identical ones
                    "chembl_sequence_id",
                    # this also ended up being very slightly problematic
                    "chembl_ligand.standard_inchi",
                    "chembl_ligand.standard_inchi_key",
                    "pdb_ligand.standard_inchi_key",
                    "pdb_ligand.standard_inchi",
                    "pdb_ligand.pdblid",
                ]
            )
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
        )
        for (
            target,
            variant,
            usmiles,
            muts,
        ), group in self.current.groupby(
            [
                "target.chembl_id",
                "chembl_varseq.variant_id",
                "usmiles",
                "N_mutations",
            ],
            dropna=False,
        ):
            if any(group["pre_structure"]):
                group["has_pre_structure"] = True
            if any(group["pre_activity"]):
                group["has_pre_activity"] = True

            if variant == "":
                group["variant_target_id"] = target
            else:
                group["variant_target_id"] = f"{target}_{variant}"

            for pre_activity in [True, False]:
                if pre_activity:
                    activity_group = group[group["pre_activity"]]
                else:
                    activity_group = group[~group["pre_activity"]]
                if pre_activity and len(activity_group) == 0:
                    # for training data, we can only use old structures
                    # this might mean, we have access to no structures anymore!
                    # in that case, we check if there was an activity free structure
                    # we want to include for pose prediction
                    activity_group = group[group["pre_structure"]].copy()
                    activity_group = self._remove_activity_info(
                        activity_group
                    ).drop_duplicates(ignore_index=True)
                elif not pre_activity and len(activity_group) == 0:
                    # these can still result in valid docking structures, even
                    # if we don't need them for pose predictions
                    activity_group = group.copy()
                    activity_group = self._remove_activity_info(
                        activity_group
                    ).drop_duplicates(ignore_index=True)

                # if there were not matchings of this kind, we just move on
                if len(activity_group) == 0:
                    continue

                # best sequence match between structure and target
                # If no target is associated, we cannot perform this. We
                # might end up removing non duplicate structures, but
                # as they were not associated with pharmaceutical
                # targets their training value is likely limited anyway.
                if not all(pd.isna(activity_group["blast_match.match_quality_score"])):
                    activity_group = activity_group[
                        activity_group["blast_match.match_quality_score"]
                        == max(activity_group["blast_match.match_quality_score"])
                    ]
                # then EDIAm
                activity_group = activity_group[
                    activity_group["EDIAm"] == max(activity_group["EDIAm"])
                ]
                # then resolution
                activity_group = activity_group[
                    activity_group["resolution"] == min(activity_group["resolution"])
                ]
                # finally arbitrary choice
                activity_group = activity_group[
                    activity_group["pdb"] == min(activity_group["pdb"])
                ]
                # we now are at a single pdb file, BUT might have multiple
                # matches associated with this file!
                if len(set(activity_group["sequence_type.type"])) > 1:
                    activity_group = activity_group[
                        activity_group["sequence_type.type"] == "atomseq"
                    ]
                # if the activity id is matched via a variant and a
                # component sequence, this does not really make sense,
                # so we will assume the component id is correct, as
                # the sequences must be identical
                if len(set(activity_group["chembl_target_sequence_source"])) > 1:
                    activity_group = activity_group[
                        activity_group["chembl_target_sequence_source"]
                        == "Component Sequence"
                    ]

                activity_group = activity_group.drop_duplicates(ignore_index=True)
                # NOTE: not the case for remove activity info cases
                if "activity.chembl_activity_id" in activity_group.columns:
                    for _, id_group in activity_group.groupby(
                        ["activity.chembl_activity_id"]
                    ):
                        assert len(id_group) == 1, id_group.to_string()
                assert len(set(activity_group["pdb"])) == 1
                chosen_rows.append(activity_group)

        self.current = (
            pd.concat(chosen_rows)
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
            .copy()
        )

        # there might be cases where we have equivalent dockings with and
        # without activity matches, so we remove the ones without.
        keeps = []
        for _, group in self.current.groupby(
            [
                "target.chembl_id",
                "chembl_varseq.variant_id",
                "usmiles",
                "N_mutations",
            ],
            dropna=False,
        ):
            if any(~pd.isna(group["activity.chembl_activity_id"])):
                group = group[~pd.isna(group["activity.chembl_activity_id"])]
            keeps.append(group)
        self.current = (
            pd.concat(keeps)
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
            .copy()
        )

        keeps = []
        for (pdb, pocket), group in self.current.groupby(
            ["pdb", "name"],
            dropna=False,
        ):
            if len(set(group["variant_target_id"])) == 1:
                keeps.append(group)
                continue

            group = group.dropna(subset=["variant_target_id"], axis=0)
            # ensure I use the best suited target
            group = group[
                group["blast_match.match_quality_score"]
                == max(group["blast_match.match_quality_score"])
            ]
            group = group[group["N_mutations"] == min(group["N_mutations"])]
            # NOTE: sometimes this can still result in multiple variant
            # targets, but that is most likely ok.
            keeps.append(group)

        self.current = pd.concat(keeps).reset_index(drop=True)

        self.current = self.current.astype(
            {
                "pre_structure": np.uint8,
                "pre_activity": np.uint8,
                "has_pre_structure": np.uint8,
                "has_pre_activity": np.uint8,
            }
        )

    @DatasetPipeline.tracked_function("mutations")
    def filter_mutations(self) -> None:
        """Remove structures with active site mutations.

        Any structure without active site mutations should only
        be used for pose prediction tasks, but never be associated
        with activities.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        self.current = self.current.astype({"N_mutations": float})
        mutated = self.current[self.current["N_mutations"] > 0]
        unmutated = self.current[self.current["N_mutations"] == 0]

        # don't duplicate structures for separated tasks
        mutated = mutated[~mutated["pdb"].isin(unmutated)]
        mutated = self._remove_activity_info(mutated)
        mutated = self._remove_target_info(mutated)

        self.current = (
            pd.concat([mutated, unmutated])
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
        )

    @DatasetPipeline.tracked_function("AddChembl")
    def add_chembl_data(self) -> None:
        """Add ChEMBL data to the dataset.

        Fetches additional ChEMBL data for each target
        and merges it with the current dataframe.

        Returns:
            None: Updates self.current with additional ChEMBL data.
        """
        self.current = self.current.reset_index(drop=True)
        self.current = self.current.astype({"has_test_quality": np.uint8})
        if self.use_cluster:
            config = self.cluster_options["chembl"]
        else:
            config = self.cluster_options["local"]
        additional_data = execute_chunked_data(
            DataframeChunkProcessing(collect_chembl),
            self.current,
            1,
            self.use_cluster,
            config,
            self.configuration["chembl_db_config"],
            collection_function=DataFrameCollectionFunction(),
            chunking_function=TargetChunkingFunction(),
        )
        additional_data = additional_data.astype({"additional_data": np.uint8})
        additional_data["redock"] = 0
        additional_data["has_test_quality"] = 1
        self.current["additional_data"] = 0
        self.current = pd.concat([self.current, additional_data]).reset_index(drop=True)
        self.current = self.current.astype({"additional_data": np.uint8})
        self.annotate_time_info(None)
        self.current = self.current.reset_index(drop=True)

    @DatasetPipeline.tracked_function("MapTarget")
    def map_to_variant_target(self) -> None:
        """Map entries to variant target identifiers.

        Performs the mapping of the previously
        collected additional chembl data to the correct
        variant target based on the target and assay
        variant, removing any data that has not fitting structure.

        Returns:
            None: Updates self.current with variant target mappings.
        """
        self.current["variant_target_id"] = [
            (
                f"{row['target.chembl_id']}_{int(float(row['chembl_varseq.variant_id']))}"
                if not (
                    pd.isna(row["chembl_varseq.variant_id"])
                    or (row["chembl_varseq.variant_id"] == "")
                )
                else row["target.chembl_id"]
            )
            for _, row in self.current.iterrows()
        ]

        keeps = []
        for _, group in self.current.groupby(["variant_target_id"], dropna=False):
            # if no pdb id is associated with this target, we cannot
            # utilize the data, therefore, we only keep the ones that have a pdb id match
            if any(~pd.isna(group["pdb"])):
                keeps.append(group)

        self.current = pd.concat(keeps).reset_index(drop=True)

    @DatasetPipeline.tracked_function("MapPocket")
    def map_to_pockets(self) -> None:
        """Map ligands to optimal pockets based on similarity.

        Map the additionally collected ligands to the most similar
        structures, while taking the time splits into consideration.

        Returns:
            None: Updates self.current with pocket mappings.
        """
        if self.use_cluster:
            config = self.cluster_options["similarity"]
        else:
            config = self.cluster_options["local"]

        no_target_part = self.current[pd.isna(self.current["variant_target_id"])]
        self.current = self.current[~pd.isna(self.current["variant_target_id"])]

        for idx, group in self.current.groupby(
            ["usmiles", "variant_target_id", "pre_activity"], dropna=False
        ):
            group = group[~pd.isna(group["activity.chembl_activity_id"])]
            group = group[~pd.isna(group["pdb"])]
            if len(group) == 0:
                continue
            assert (
                len(set(group["pdb"])) == 1
            ), f"Multiple pdbs for same docking, {set(group["pdb"])}, {group[["pdb", "redock"]]} {idx} "
            assert (
                len(set(group["redock"])) == 1
            ), f"Multiple redock annotaiton, {group["pdb"]}, {group["redock"]}"

        # prior to the initial mapping, all entries that have a pdb need to be
        # redocking entries
        self.current = self.current.astype(
            {"redock": np.uint8, "pre_activity": np.uint8, "pre_structure": np.uint8}
        )
        assert all(self.current[~pd.isna(self.current["pdb"])]["redock"] == 1)

        # these structures don't make any sense, since we have to use
        # old structures for old data.
        # however, they could still be reasonable matches for new data
        # through the similarity pathway
        mask_invalid_time = (
            (self.current["pre_activity"] == 1)
            & (self.current["pre_structure"] == 0)
            & (self.current["pdb"].notna())
        )
        keep_as_structures = self._remove_activity_info(
            self.current.loc[mask_invalid_time].copy()
        )
        self.current.loc[mask_invalid_time, ["pdb", "name", "redock"]] = [
            np.nan,
            np.nan,
            0,
        ]

        # also, we can have situations, where we had a new activity mapped to an old and
        # a new structure. The deduplication would have always removed the newer structure
        # if it was worse, so for these let's always keep the new structure.
        # however, that structure can still be reasonable for
        # similarity matches
        known_pdbs = self.current[self.current["pdb"].notna()]

        group_cols = ["usmiles", "variant_target_id", "pre_activity"]
        min_struct = known_pdbs.groupby(group_cols)["pre_structure"].transform("min")
        max_struct = known_pdbs.groupby(group_cols)["pre_structure"].transform("max")

        mask_redundant = (
            (min_struct == 0)
            & (max_struct == 1)
            & (known_pdbs["pre_activity"] == 0)
            & (known_pdbs["pre_structure"] == 1)
        )
        redundant_idx = known_pdbs[mask_redundant].index
        keep_as_structures_2 = self._remove_activity_info(
            self.current.loc[redundant_idx].copy()
        )
        self.current.loc[redundant_idx, ["pdb", "name", "redock"]] = [np.nan, np.nan, 0]

        self.current = (
            pd.concat([self.current, keep_as_structures, keep_as_structures_2])
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
        )

        group_cols = ["usmiles", "variant_target_id", "pre_activity", "pre_structure"]
        fill_cols = ["pdb", "name"]

        conflicting = self.current.groupby(group_cols)[fill_cols].nunique(dropna=True)
        conflicting_mask = (conflicting > 1).any(axis=1)
        if conflicting_mask.any():
            bad_groups = conflicting[conflicting_mask].index
            print("CONFLICTING GROUPS FOUND:")
            print(
                self.current[self.current.set_index(group_cols).index.isin(bad_groups)][
                    [
                        "usmiles",
                        "variant_target_id",
                        "pre_activity",
                        "pdb",
                        "name",
                        "redock",
                    ]
                ].sort_values(by="variant_target_id")
            )
        # Assert no conflicting known PDBs exist before mapping
        assert (
            (self.current.groupby(group_cols)[fill_cols].nunique(dropna=True) <= 1)
            .all()
            .all()
        ), "Conflicting non-NaN values found within a group before explicit mapping."

        known_structs = self.current.dropna(subset=["pdb"])

        # Dictionary mappings keyed by (usmiles, variant_target_id)
        # pre_activity == 1 MUST use pre_structure == 1
        old_structs = known_structs[
            known_structs["pre_structure"] == 1
        ].drop_duplicates(subset=["usmiles", "variant_target_id"])
        dict_old_pdb = old_structs.set_index(["usmiles", "variant_target_id"])[
            "pdb"
        ].to_dict()
        dict_old_name = old_structs.set_index(["usmiles", "variant_target_id"])[
            "name"
        ].to_dict()
        dict_old_pre = old_structs.set_index(["usmiles", "variant_target_id"])[
            "pre_structure"
        ].to_dict()

        # Rule B: pre_activity == 0 PREFERS pre_structure == 0
        # since, if both existed prior, the newer structure must have
        # been better to not be removed by the deduplication
        new_structs = known_structs.sort_values(
            "pre_structure", ascending=True
        ).drop_duplicates(subset=["usmiles", "variant_target_id"])
        dict_new_pdb = new_structs.set_index(["usmiles", "variant_target_id"])[
            "pdb"
        ].to_dict()
        dict_new_name = new_structs.set_index(["usmiles", "variant_target_id"])[
            "name"
        ].to_dict()
        dict_new_pre = new_structs.set_index(["usmiles", "variant_target_id"])[
            "pre_structure"
        ].to_dict()

        # Apply the rules to rows missing a PDB
        mask_needs_pdb = self.current["pdb"].isna()
        lookup_keys = pd.Series(
            list(zip(self.current["usmiles"], self.current["variant_target_id"])),
            index=self.current.index,
        )

        mask_old_act = mask_needs_pdb & (self.current["pre_activity"] == 1)
        self.current.loc[mask_old_act, "pdb"] = lookup_keys[mask_old_act].map(
            dict_old_pdb
        )
        self.current.loc[mask_old_act, "name"] = lookup_keys[mask_old_act].map(
            dict_old_name
        )
        self.current.loc[mask_old_act, "pre_structure"] = lookup_keys[mask_old_act].map(
            dict_old_pre
        )

        mask_new_act = mask_needs_pdb & (self.current["pre_activity"] == 0)
        self.current.loc[mask_new_act, "pdb"] = lookup_keys[mask_new_act].map(
            dict_new_pdb
        )
        self.current.loc[mask_new_act, "name"] = lookup_keys[mask_new_act].map(
            dict_new_name
        )
        self.current.loc[mask_new_act, "pre_structure"] = lookup_keys[mask_new_act].map(
            dict_new_pre
        )

        self.current["redock"] = self.current["redock"].fillna(0)
        self.current["redock"] = self.current.groupby(
            ["usmiles", "variant_target_id", "pdb", "name"], dropna=False
        )["redock"].transform("max")
        self.current["redock"] = self.current["redock"].fillna(0)
        assert max(self.current["redock"]) <= 1

        # 4. Assert exactly one unique value per group per column (treating NaN as a value)
        assert (
            (self.current.groupby(group_cols)[fill_cols].nunique(dropna=False) == 1)
            .all()
            .all()
        ), "Conflicting values found within a group after filling."

        # fill na values (we correct the later)
        self.current["pre_structure"] = self.current["pre_structure"].fillna(0)

        self.current = self.current.astype(
            {
                "pre_structure": np.uint8,
                "pre_activity": np.uint8,
                "redock": np.uint8,
            }
        )

        # now we annotate similarities for the remaining mappings
        self.current = annotate_in_target_similarity(
            self.current, self.use_cluster, config
        )
        assert not any(pd.isna(self.current["pre_structure"]))
        self.current = pd.concat([no_target_part, self.current])
        assert not any(pd.isna(self.current["pre_structure"]))
        self.current = self.current.reset_index(drop=True)
        logger.debug("annotated similarities")
        self.current = self.current.astype(
            {
                "pre_structure": np.uint8,
                "pre_activity": np.uint8,
                "max_pre_structure_similarity": float,
                "max_structure_similarity": float,
                "redock": np.uint8,
            }
        )
        self.current = self.current.astype(
            {
                "pre_structure": bool,
                "pre_activity": bool,
            }
        )

        mask_has_pdb = self.current["pdb"].notna()
        mask_needs_pdb = ~mask_has_pdb
        self.current.loc[mask_needs_pdb, "redock"] = 0

        # Extract thresholds
        t_train = self.configuration["docking_parameters"]["docking_similarity"][
            "lower_bound"
        ]["training"]
        t_test = self.configuration["docking_parameters"]["docking_similarity"][
            "lower_bound"
        ]["test"]

        # 2. Vectorized assignment for pre_activity == True
        mask_c1 = (
            mask_needs_pdb
            & self.current["pre_activity"]
            & (self.current["max_pre_structure_similarity"] >= t_train)
        )
        if mask_c1.any():
            split_pre = self.current.loc[
                mask_c1, "most_similar_pre_structure"
            ].str.split("|", n=1, expand=True)
            self.current.loc[mask_c1, "pdb"] = split_pre[0]
            self.current.loc[mask_c1, "name"] = split_pre[1]

        # 3. Vectorized assignment for pre_activity == False
        mask_c2 = (
            mask_needs_pdb
            & (~self.current["pre_activity"])
            & (self.current["max_structure_similarity"] >= t_test)
        )
        if mask_c2.any():
            split_struct = self.current.loc[
                mask_c2, "most_similar_structure"
            ].str.split("|", n=1, expand=True)
            self.current.loc[mask_c2, "pdb"] = split_struct[0]
            self.current.loc[mask_c2, "name"] = split_struct[1]

        pdb_to_pre_struct = dict()
        for pdb in set(self.current["pdb"].dropna()):
            redock_subset = self.current[
                (self.current["pdb"] == pdb) & (self.current["redock"] == 1)
            ]
            assert (
                len(redock_subset) > 0
            ), f"{pdb}, {self.current[self.current["pdb"] == pdb][["pdb", "name", "redock", "pre_structure", "pre_activity"]].drop_duplicates(ignore_index=True)}"
            pre_structure_flag = set(redock_subset["pre_structure"])
            assert len(pre_structure_flag) == 1
            pdb_to_pre_struct[pdb] = list(pre_structure_flag)[0]

        mask_mapped_pdb = mask_needs_pdb & self.current["pdb"].notna()
        self.current.loc[mask_mapped_pdb, "pre_structure"] = self.current.loc[
            mask_mapped_pdb, "pdb"
        ].map(pdb_to_pre_struct)
        assert not any(pd.isna(self.current["pre_structure"]))

        logger.debug("mapped similarities")
        self.current = self.current.dropna(subset=["pdb", "name"], how="any", axis=0)

        # remove any cases of new structures without activites
        # --> after mapping we have no use for these anymore.
        self.current = self.current[
            ~(
                ~self.current["pre_structure"]
                & pd.isna(self.current["activity.chembl_activity_id"])
            )
        ]

        # any cases without activity can now only have relevance for
        # the redocking task, so we don't really need their target info
        # etc. anymore
        remove_target_data = self._remove_target_info(
            self._remove_activity_info(
                self.current[pd.isna(self.current["activity.chembl_activity_id"])]
            )
        )
        self.current = self.current[
            ~pd.isna(self.current["activity.chembl_activity_id"])
        ]
        # NOTE: if a pdb is in the test set, but not the training set, it
        # is still valid to be part of the redock scenario
        remove_target_data = remove_target_data[
            ~remove_target_data["pdb"].isin(
                set(self.current[self.current["pre_activity"] == 1]["pdb"])
            )
        ]
        self.current = pd.concat([self.current, remove_target_data])

        # Groups by exact matches. If ANY row in the group has redock == 1,
        # taking the max() broadcasts 1 to all rows in that group.
        self.current["redock"] = self.current.groupby(["pdb", "name", "usmiles"])[
            "redock"
        ].transform("max")

        # any cases without activities that are not redock make no sense
        self.current = self.current[
            ~(
                self.current["activity.chembl_activity_id"].isna()
                & (self.current["redock"] == 0)
            )
        ]

        self.current = self.current.drop(
            columns=["most_similar_structure", "most_similar_pre_structure"],
        )
        self.current = self.current.astype(
            {
                "pre_structure": np.uint8,
                "pre_activity": np.uint8,
            }
        )
        self.current = self.current.reset_index(drop=True)
        assert not any(pd.isna(self.current["redock"]))
        for idx, group in self.current.groupby(
            ["usmiles", "variant_target_id", "pre_activity"], dropna=False
        ):
            group = group[~pd.isna(group["activity.chembl_activity_id"])]
            if len(group) == 0:
                continue
            assert (
                len(set(group["pdb"])) == 1
            ), f"Multiple pdbs for same docking, {set(group["pdb"])}, {group[["pdb", "redock"]]} {idx} "
            assert (
                len(set(group["redock"])) == 1
            ), f"Multiple redock annotaiton, {group["pdb"]}, {group["redock"]}"

    def filter_chembl_quality(self, checkpoint: str | None) -> str | None:
        """Filter the data according to ChEMBL activity quality criteria.

        Ensures that the matching of target and assay is confident,
        there are no annotated problems with the activity and the
        assay is of reasonable quality. Lastly a set of activity
        types is chosen.

        Args:
            checkpoint (str | None): Optional checkpoint,
                if calculations are supposed to only pick up
                at a certain checkpoint. Defaults to None.

        Returns:
            str | None: Current checkpointing state.
        """
        checkpoint = self.filter_chembl_assay_matching(checkpoint)
        checkpoint = self.filter_chembl_potential_duplicate(checkpoint)
        checkpoint = self.filter_chembl_activity_validity_comment(checkpoint)
        checkpoint = self.filter_chembl_assay_type(checkpoint)
        # checkpoint = self.filter_chembl_assay_category(checkpoint)
        checkpoint = self.filter_chembl_bioassay_ontology(checkpoint)
        checkpoint = self.filter_activity_label_types(checkpoint)
        return checkpoint

    @DatasetPipeline.tracked_function("AssayMatchQuality")
    def filter_chembl_assay_matching(self):
        """Filter assay to target matching quality.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        self.current = self.current.astype({"chembl_assay.confidence_score": float})
        self._filter_activity_property(
            ["chembl_quality_parameters", "chembl_matching_confidence"],
            "chembl_assay.confidence_score",
        )

    @DatasetPipeline.tracked_function("PotentialDuplicate")
    def filter_chembl_potential_duplicate(self):
        """Filter ChEMBL potential duplicate annotations.

        Returns:
            None: Updates self.current with filtered dataframe.
        """
        self.current = self.current.astype(
            {"chembl_activity.potential_duplicate": float}
        )
        self._filter_activity_property(
            ["chembl_quality_parameters", "potential_duplicate"],
            "chembl_activity.potential_duplicate",
        )

    @DatasetPipeline.tracked_function("ValidityComment")
    def filter_chembl_activity_validity_comment(self):
        """filters chembl validity comment field"""
        self._filter_activity_property(
            ["chembl_quality_parameters", "validity_comment"],
            "chembl_activity.data_validity_comment",
        )

    @DatasetPipeline.tracked_function("AssayType")
    def filter_chembl_assay_type(self):
        """filters chembl assay type"""
        self._filter_activity_property(
            ["chembl_quality_parameters", "assay_type"], "chembl_assay.assay_type"
        )

    @DatasetPipeline.tracked_function("AssayCategory")
    def filter_chembl_assay_category(self):
        """filters chembl assay cateogry"""
        self._filter_activity_property(
            ["chembl_quality_parameters", "assay_category"],
            "chembl_assay.assay_category",
        )

    @DatasetPipeline.tracked_function("AssayOntology")
    def filter_chembl_bioassay_ontology(self):
        """filters chembl assay ontology"""
        self._filter_activity_property(
            ["chembl_quality_parameters", "assay_ontology"],
            "chembl_bioassay_ontology.new_label",
        )

    @DatasetPipeline.tracked_function("ActivityLabel")
    def filter_activity_label_types(self):
        """filters to certain activity types"""
        self._filter_activity_property(
            ["chembl_quality_parameters", "activity_type"], "activity.standard_type"
        )

    def _filter_activity_property(self, filter_keys: List[str], filter_field: str):
        """filters any property related to activities"""
        self.current = self.current.astype(
            {"redock": np.uint8, "has_test_quality": np.uint8}
        )
        self.current = self.current.astype({"redock": bool, "has_test_quality": bool})
        if len(filter_keys) == 0:
            raise ValueError("Can not filter with empty key list!")
        if not filter_field in self.current.columns:
            raise ValueError(
                f"Can not filter the column {filter_field} because it does not exist!"
            )
        filter_criteria = self.configuration
        try:
            for key in filter_keys:
                filter_criteria = filter_criteria[key]
        except KeyError as e:
            logger.error("Tried to access key in the config that is not present!")
            raise e
        if "training" in filter_criteria["valid_values"]:
            accepted_values = set(filter_criteria["valid_values"]["training"])
            if "NaN" in accepted_values:
                accepted_values.remove("NaN")
                index = self.current[filter_field].isin(accepted_values) | pd.isna(
                    self.current[filter_field]
                )
            else:
                index = self.current[filter_field].isin(accepted_values)
        if "test" in filter_criteria["valid_values"]:
            accepted_values = set(filter_criteria["valid_values"]["test"])
            if "NaN" in accepted_values:
                accepted_values.remove("NaN")
                test_index = self.current[filter_field].isin(accepted_values) | pd.isna(
                    self.current[filter_field]
                )
            else:
                test_index = self.current[filter_field].isin(accepted_values)
            # first set the test property
            self.current["has_test_quality"] &= test_index

        # dont want to filter out any non-activity data points
        index |= pd.isna(self.current["activity.chembl_activity_id"])
        # these I dont want to delete, but instead remove the activities
        remove_activity_index = (~index) & self.current["redock"]
        # index = index & (~self.current["redock"])

        # then remove the activities
        removed_activity_df = self._remove_activity_info(
            self.current[remove_activity_index]
        )
        # these only make sense to keep if they are redockings
        removed_activity_df = removed_activity_df[removed_activity_df["redock"] == 1]
        remaining_df = self.current[index]
        self.current = pd.concat([remaining_df, removed_activity_df])

        self.current = (
            self.current.astype({"redock": np.uint8, "has_test_quality": np.uint8})
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
        )

    def annotate_sets(self) -> None:
        """annoates if a datapoint is training or test

        Annotation is performed based on the timesplit
        encoded in pre_activity. In addition to a test
        set, a "simple test" set of high quality datapoints
        from the training data is created. Test data has
        to be from after the split and have test quality.
        """
        self.current = self.current.astype(
            {
                "pre_structure": np.uint8,
                "pre_activity": np.uint8,
                "has_test_quality": np.uint8,
                "redock": np.uint8,
                "pActivity": np.float32,
                "pActivity_censoring": np.float32,
            }
        )
        self.current = self.current.astype(
            {
                "pre_structure": bool,
                "pre_activity": bool,
                "has_test_quality": bool,
                "redock": bool,
            }
        )
        training_index = (
            # full training points
            (
                # prior to cutoff
                self.current["pre_activity"]
                # old structures only
                & self.current["pre_structure"]
                # & (self.current["pre_structure"] | (~self.current["redock"]))
            )
            # structure prediction points
            | (
                # old structures only
                (
                    pd.isna(self.current["pActivity"])
                    & pd.isna(self.current["active"])
                    & pd.isna(self.current["slightly active"])
                    & pd.isna(self.current["very active"])
                )
                & self.current["pre_structure"]
            )
        )
        # as the simple test set choose a high quality random subset of
        # the initial training data
        simple_test_index = training_index & (
            self.current["pre_activity"]
            & self.current["has_test_quality"]
            & ~pd.isna(self.current["pActivity"])
            & (self.current["pActivity_censoring"] == 0.0)
        )
        simple_test_index_indices = simple_test_index[simple_test_index].index
        rng = np.random.default_rng(123)
        sampled_indices = rng.choice(
            simple_test_index_indices,
            size=self.configuration["simple_set_size"],
            replace=False,
        )
        simple_test_index = pd.Series(False, index=simple_test_index.index)
        simple_test_index.loc[sampled_indices] = True
        training_index = training_index & (~simple_test_index)
        test_index = (
            ~self.current["pre_activity"]
            & self.current["has_test_quality"]
            & ~pd.isna(self.current["pActivity"])
        )

        self.current["training_data"] = training_index
        self.current["test_data"] = test_index
        self.current["simple_test_data"] = simple_test_index
        self.current = self.current.astype(
            {
                "training_data": np.uint8,
                "test_data": np.uint8,
                "simple_test_data": np.uint8,
                "pre_activity": np.uint8,
                "pre_structure": np.uint8,
                "has_test_quality": np.uint8,
            }
        )

    def save_data(self) -> None:
        """Save processed data to output directory.

        This method saves the current dataframe to the specified
        output directory. It first calls the parent class's save_data()
        method and then saves additional data related to simple test cases.

        The method handles type conversions for proper serialization and ensures
        that only relevant columns are saved.

        Args:
            None

        Returns:
            None
        """
        super().save_data()
        self.current = self.current.astype(
            {
                "simple_test_data": np.uint8,
            }
        )
        self.current = self.current.astype(
            {
                "simple_test_data": bool,
            }
        )
        data_directory = pathlib.Path(self.output_directory, "final_data")
        simple_test_data = self.current[self.current["simple_test_data"]].reset_index(
            drop=True
        )
        simple_test_data.to_csv(pathlib.Path(data_directory, "simple_test.csv"))

    @staticmethod
    def _remove_activity_info(df: pd.DataFrame) -> pd.DataFrame:
        """Remove activity-related information from a dataframe.

        This function strips any columns related to activities from the
        dataframe. This is useful when the data should be used for docking
        or pose prediction but not associated with activity measurements.

        Args:
            df: The input dataframe containing activity information

        Returns:
            pd.DataFrame: Dataframe with all activity-related columns
                removed and duplicates dropped
        """
        remove_columns = [
            c
            for c in df.columns
            if (
                c.startswith("activity.")
                or c.startswith("assay.")
                or c.startswith("assay_")
                or c.startswith("chembl_document")
                or c.startswith("chembl_bioassay")
                or c.startswith("chembl_assay")
                or c.startswith("chembl_activity")
                # we only use parent mol usmiles from here on out
                or c.startswith("chembl_ligand")
                or c == "chembl_mol_hierarchy_molregno"
                or c.startswith("chembl_source")
                # or c == "pre_activity"
                or c.startswith("pActivity")
                or c.startswith("pIC50")
                or c.startswith("pK")
                or c in ["active", "very active", "slightly active"]
                or c
                in [
                    "small_molecule_matching_confidence_level.comment",
                    "small_molecule_matching_confidence_level.confidence_level",
                ]
            )
        ]
        df = df.drop(remove_columns, axis=1)
        df["pre_activity"] = 0
        return df.drop_duplicates(ignore_index=True).reset_index(drop=True)

    def _remove_target_info(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove all info that is relevant with a target only

        Used to remove any target information from datapoints, if they
        have use as pose_prediction datapoints, but should not be
        utilized for any kind of activity related procedures.

        Args:
            df: The input dataframe containing activity information

        Returns:
            pd.DataFrame: Dataframe with all activity-related columns
                removed and duplicates dropped
        """
        remove_columns = [
            c
            for c in df.columns
            if (
                c.startswith("target")
                or c.startswith("chembl")
                or c.startswith("Target")
                or c.startswith("Chembl")
                or c.startswith("blast")
                or c == "variant_target_id"
            )
        ]
        df = df.drop(remove_columns, axis=1)
        return df.drop_duplicates(ignore_index=True).reset_index(drop=True)

    @DatasetPipeline.tracked_function("PAINS")
    def filter_pains(self):
        """Applies pains filter to ligands"""
        self.current = self.current.reset_index(drop=True)
        self.current = self.current.astype({"redock": np.uint8})
        self.current = self.current.astype({"redock": bool})
        pains = []
        params_pains = FilterCatalogParams()
        params_pains.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
        catalog_pains = FilterCatalog(params_pains)
        for _, row in self.current.iterrows():
            mol = Chem.MolFromSmiles(row["usmiles"])
            pains.append(catalog_pains.HasMatch(mol))
        self.current["pains"] = pains
        self.current["filter"] = ~self.current["pains"]
        # do not remove if we have a crystal -> it is likely reasonable
        self.current["filter"] |= self.current["redock"]
        # do not remove if it is a high quality activity type
        self.current["filter"] |= self.current["activity.standard_type"].isin(
            ["Ki", "Kd", "IC50"]
        )
        self.current = self.current[self.current["filter"]]
        self.current = self.current.astype({"redock": np.uint8, "pains": np.uint8})
        self.current = self.current.reset_index(drop=True)

    @DatasetPipeline.tracked_function("TestQuality")
    def test_quality_filter(self):
        """filters the post data with test quality"""
        self.current = self.current.astype(
            {
                "has_test_quality": np.uint8,
                "pre_activity": np.uint8,
                "pre_structure": np.uint8,
                "redock": np.uint8,
            }
        )
        self.current = self.current.astype(
            {
                "has_test_quality": bool,
                "pre_activity": bool,
                "pre_structure": bool,
                "redock": bool,
            }
        )
        original = self.current.copy(deep=True)
        # either it is a training data point (with activity)
        # or it is a training data point (without activity)
        # or it has test quality
        self.current = self.current[
            self.current["has_test_quality"]
            | (pd.isna("activity.chembl_activity_id") & self.current["pre_structure"])
            | self.current["pre_activity"]
        ].copy()

        # the test dataset should have no overlap with the
        # training dataset, so let's ensure that!
        test_data_index = ~self.current["pre_activity"] & (
            ~pd.isna(self.current["activity.chembl_activity_id"])
        )
        test_data = self.current[test_data_index]
        training_data = self.current[~test_data_index]

        # target based
        test_data = test_data.merge(
            training_data[["variant_target_id", "usmiles"]].drop_duplicates(),
            on=["variant_target_id", "usmiles"],
            how="left",
            indicator=True,
        )
        test_data = test_data[test_data["_merge"] == "left_only"].drop(
            columns=["_merge"]
        )

        # structure based
        test_data = test_data.merge(
            training_data[["pdb", "name", "usmiles"]].drop_duplicates(),
            on=["pdb", "name", "usmiles"],
            how="left",
            indicator=True,
        )
        test_data = test_data[test_data["_merge"] == "left_only"].drop(
            columns=["_merge"]
        )
        self.current = pd.concat([training_data, test_data]).reset_index(drop=True)

        # we might have accidentally filtered out structures for which
        # we still had use
        current_pairs = pd.MultiIndex.from_frame(self.current[["pdb", "usmiles"]])
        original_pairs = pd.MultiIndex.from_frame(original[["pdb", "usmiles"]])

        keep_structures = original[
            (original["pre_structure"] & original["redock"])
            & (~original_pairs.isin(current_pairs))
        ]

        keep_structures = self._remove_activity_info(keep_structures).drop_duplicates(
            ignore_index=True
        )
        self.current = pd.concat([self.current, keep_structures])
        self.current = self.current.astype(
            {
                "has_test_quality": np.uint8,
                "pre_activity": np.uint8,
                "pre_structure": np.uint8,
                "redock": np.uint8,
            }
        ).reset_index(drop=True)

    @DatasetPipeline.tracked_function("uninformative")
    def remove_uninformative_datapoints(self):
        """removes datapoints that provide no information

        for any datapoint, for which we have the same target
        smiles combination with a = relationship, instead
        of a >/< relationship, we have no benefit from
        the latter and remove them.
        """
        no_activity_points = self.current[
            pd.isna(self.current["activity.chembl_activity_id"])
        ]
        self.current = self.current[
            ~pd.isna(self.current["activity.chembl_activity_id"])
        ]
        keeps = []
        for _, group in self.current.groupby(
            ["usmiles", "variant_target_id"], dropna=False
        ):
            # if there are any equal relations, we dont need
            # to bother with others
            if "=" in list(group["pActivity_relation"]):
                group = group[
                    (group["pActivity_relation"] == "=")
                    | (pd.isna(group["pActivity_relation"]))
                ]
            # if there is any non nan-values, we dont need to
            # bother with nans
            if any(~pd.isna(group["pActivity"])):
                group = group[~pd.isna(group["pActivity"])]
            keeps.append(group)
        self.current = pd.concat(keeps).reset_index(drop=True)
        self.current = pd.concat([self.current, no_activity_points]).reset_index(
            drop=True
        )

    @DatasetPipeline.tracked_function("StrongContradiction")
    def remove_strong_contradictions(self):
        """removes any data that strongly contradicts the other data

        Removes any datapoint, which has at least 1.5 log units
        activity difference to all other datapoints. (If all are
        = relations).
        In case of >/< relations, with non overlapping half intervals,
        removes the minority class
        """
        no_activity_points = self.current[pd.isna(self.current["pActivity"])]
        self.current = self.current[~pd.isna(self.current["pActivity"])]
        self.current = self.current.astype({"pActivity": float})
        keeps = []
        for _, group in self.current.groupby(
            ["usmiles", "variant_target_id"], dropna=False
        ):
            # data that is not associated with a target anymore
            if any(pd.isna(group["variant_target_id"])):
                keeps.append(group)
                continue
            # if there is only 1 datapoint, there can be no contradiction
            if len(group) == 1:
                keeps.append(group)
                continue

            if "=" in list(group["pActivity_relation"]):
                # find outliers
                filter = []
                for _, row in group.iterrows():
                    if pd.isna(row["activity.chembl_activity_id"]):
                        # no need to analyze
                        filter.append(True)
                    else:
                        differences = [
                            abs(row["pActivity"] - r["pActivity"])
                            for _, r in group.iterrows()
                            if (
                                (not pd.isna(r["activity.chembl_activity_id"]))
                                and (
                                    r["activity.chembl_activity_id"]
                                    != row["activity.chembl_activity_id"]
                                )
                            )
                        ]
                        # if many datapoints are no activity, they
                        # can lead to an empty iterable
                        if len(differences) == 0:
                            filter.append(True)
                        else:
                            min_difference = min(differences)
                            if min_difference >= 1.5:
                                filter.append(False)
                            else:
                                filter.append(True)

                group = group.copy()
                if not all(filter):
                    # contradicting data was removed from this group
                    group["had_contradiction"] = 1
                else:
                    group["had_contradiction"] = 0
                remove_group = group[[not f for f in filter]]
                group = group[filter]
                # keeps structures for pose prediction
                remove_group = self._remove_activity_info(remove_group)
                remove_group = remove_group[~remove_group["pdb"].isin(group["pdb"])]
                group = (
                    pd.concat([group, remove_group])
                    .drop_duplicates(ignore_index=True)
                    .reset_index(drop=True)
                )
                keeps.append(group)

            else:
                without_activity = self._remove_activity_info(group)
                # if we have only 1 relation, there are no problems
                if "<=" not in set(group["pActivity_relation"]):
                    continue
                if ">=" not in set(group["pActivity_relation"]):
                    continue
                # find non-overlapping interval cases
                highest_upper_bound = max(
                    group[group["pActivity_relation"] == "<="]["pActivity"]
                )
                lowest_lower_bound = min(
                    group[group["pActivity_relation"] == ">="]["pActivity"]
                )
                # the ranges have no overlap at all, therefore I want
                # to remove something, if one side is trivially small
                if highest_upper_bound < lowest_lower_bound:
                    upper_count = len(group[group["pActivity_relation"] == "<="])
                    lower_count = len(group[group["pActivity_relation"] == ">="])
                    had_removal = False
                    if upper_count == 1 and lower_count > 1:
                        # drop_lower variant
                        group = group[group["pActivity_relation"] == ">="]
                        had_removal = True
                    elif lower_count == 1 and upper_count > 1:
                        group = group[group["pActivity_relation"] == "<="]
                        had_removal = True
                    if had_removal:
                        # contradicting data was removed from this group
                        group = group.copy()
                        group["had_contradiction"] = 1
                        without_activity["had_contradiction"] = 1

                without_activity = without_activity[
                    ~without_activity["pdb"].isin(group["pdb"])
                ]
                group = (
                    pd.concat([group, without_activity])
                    .drop_duplicates(ignore_index=True)
                    .reset_index(drop=True)
                )
                keeps.append(group)

        self.current = (
            pd.concat(keeps).drop_duplicates(ignore_index=True).reset_index(drop=True)
        )
        self.current = pd.concat([self.current, no_activity_points]).reset_index(
            drop=True
        )

    def _get_pairs_for_target_group(
        self, group: pd.DataFrame, threshold: float = 1.0
    ) -> Generator[Tuple[pd.Series, pd.Series], None, None]:
        """calculates the pairs for a group dataframe of a variant target

        calculates all pairs of datapoints that can be found within
        a single assay for the target, that differ in activity
        by at least threshold

        Args:
            group (pd.DataFrame): a single variant_target data group
            threshold (float, optional): Minimum activity threshold
                for identifying a pair. Defaults to 1.0.

        Yields:
            Generator[Tuple[pd.Series, pd.Series], None, None]: The
                pairs for the target.
        """
        for _, assay_group in group.groupby(["assay.chembl_id"]):
            for _, row_1 in assay_group.iterrows():
                for _, row_2 in assay_group.iterrows():
                    # dont make pairs of identical compounds
                    if row_1["usmiles"] == row_2["usmiles"]:
                        continue
                    # only make pairs of identical types
                    if (
                        row_1["activity.standard_type"]
                        != row_2["activity.standard_type"]
                    ):
                        continue
                    difference = row_1["pActivity"] - row_2["pActivity"]
                    # difference is to small to make a pair, or negative,
                    # in which way I will use the opposite pair
                    if (
                        (difference < threshold)
                        or np.isnan(difference)
                        or difference < 0
                    ):
                        continue
                    if (
                        row_1["pActivity_relation"] != "="
                        or row_2["pActivity_relation"] != "="
                    ):
                        # cant make a statement, because both interval are open
                        # in the same direction
                        if row_1["pActivity_relation"] == row_2["pActivity_relation"]:
                            continue
                        # cant make a statement, because lower measurement is
                        # open upwards
                        if row_2["pActivity_relation"] == ">=":
                            continue
                    yield row_1, row_2

    @DatasetPipeline.tracked_function("PairContradiction")
    def remove_pair_contradictions(self) -> None:
        """Removes datapoints by taking majority voting over pairs

        For any data pair that is found in more than 1 assay at 1
        log unit difference, ensures that the ordering of these
        datapoints is the same. If it differs, the minority odering
        is removed from the data, but purging both datapoints.
        """
        no_activity_points = self.current[pd.isna(self.current["pActivity"])]
        self.current = self.current[~pd.isna(self.current["pActivity"])]
        self.current = self.current.astype({"pActivity": float})
        keeps = []
        for _, group in self.current.groupby(["variant_target_id"], dropna=False):
            pairs = dict()
            for row_1, row_2 in self._get_pairs_for_target_group(group, threshold=1.0):
                pair_key = (row_1["usmiles"], row_2["usmiles"])
                if pair_key in pairs:
                    pairs[pair_key].append(
                        (
                            row_1["assay.chembl_id"],
                            row_1["activity.standard_type"],
                        )
                    )
                else:
                    pairs[pair_key] = [
                        (
                            row_1["assay.chembl_id"],
                            row_1["activity.standard_type"],
                        )
                    ]

            def __remove_pair(
                pair_key: Tuple[str, str], pair_info: List[str], group: pd.DataFrame
            ) -> pd.DataFrame:
                without_activity = self._remove_activity_info(group)
                rows_before = len(group)
                for info in pair_info:
                    group = group[
                        ~(
                            (group["usmiles"] == pair_key[0])
                            & (group["assay.chembl_id"] == info[0])
                        )
                    ]
                    group = group[
                        ~(
                            (group["usmiles"] == pair_key[1])
                            & (group["assay.chembl_id"] == info[0])
                        )
                    ]
                if len(group) < rows_before:
                    # contradicting data was removed from the pair
                    # members of this group
                    pair_members = set(pair_key)
                    group = group.copy()
                    group.loc[
                        group["usmiles"].isin(pair_members), "had_contradiction"
                    ] = 1
                    without_activity.loc[
                        without_activity["usmiles"].isin(pair_members),
                        "had_contradiction",
                    ] = 1
                without_activity = without_activity[
                    ~without_activity["pdb"].isin(group["pdb"])
                ]
                group = (
                    pd.concat([without_activity, group])
                    .drop_duplicates(ignore_index=True)
                    .reset_index(drop=True)
                )
                return group

            for pair_key, pair_info in pairs.items():
                reverse_pair_key = (pair_key[1], pair_key[0])
                # was always ordered the same way
                if reverse_pair_key not in pairs:
                    continue
                reverse_pair_info = pairs[reverse_pair_key]
                # first pair is an outlier
                if len(pair_info) == 1 and len(reverse_pair_info) > 1:
                    group = __remove_pair(pair_key, pair_info, group)
                    continue
                elif len(reverse_pair_info) == 1 and len(pair_info) > 1:
                    # second pair is an outlier, but will be managed during its own iteration
                    continue
                first_activity_types = set([t[1] for t in pair_info])
                second_activity_types = set([t[1] for t in reverse_pair_info])
                if (
                    "Kd" in first_activity_types or "Ki" in first_activity_types
                ) and not (
                    "Kd" in second_activity_types or "Ki" in second_activity_types
                ):
                    # first category is the only with high quality data
                    # remove cases from second (will be done in its iteration)
                    continue
                elif (
                    not ("Kd" in first_activity_types or "Ki" in first_activity_types)
                ) and ("Kd" in second_activity_types or "Ki" in second_activity_types):
                    # second category is the only with high quality data
                    # remove cases from first
                    group = __remove_pair(pair_key, pair_info, group)
                elif ("IC50" in first_activity_types) and not (
                    "IC50" in second_activity_types
                ):
                    # first category is the only with high quality data
                    # remove cases from second (will be done in its iteration)
                    continue
                elif (not ("IC50" in first_activity_types)) and (
                    "IC50" in second_activity_types
                ):
                    # second category is the only with high quality data
                    # remove cases from first
                    group = __remove_pair(pair_key, pair_info, group)
                elif len(pair_info) > len(reverse_pair_info):
                    # first class is larger, so we keep it
                    # (remove second) during its own iteration
                    continue
                elif len(pair_info) < len(reverse_pair_info):
                    # second class is larger, so we keep it
                    group = __remove_pair(pair_key, pair_info, group)
                else:
                    # cant make a statement, so we remove everything
                    # (one now, one during its iteration)
                    group = __remove_pair(pair_key, pair_info, group)
            keeps.append(group)
        self.current = pd.concat(keeps).reset_index(drop=True)
        self.current = pd.concat([self.current, no_activity_points]).reset_index(
            drop=True
        )

    @DatasetPipeline.tracked_function("RangeContradictions")
    def remove_range_contradictions(self):
        """limits the activity range for a single datapoint to 1.5 log units

        For a single usmiles - variant target combination limit the
        activity range to 1.5 log units, by creating the interval
        that overlaps the most possible datapoints. Then remove any
        datapoints outside this interval
        """
        self.current = self.current.astype({"pActivity": float, "redock": np.uint8})
        no_activity_points = self.current[pd.isna(self.current["pActivity"])]
        self.current = self.current[~pd.isna(self.current["pActivity"])]

        keeps = []
        for idx, group in self.current.groupby(
            ["usmiles", "variant_target_id", "pre_activity"], dropna=False
        ):
            assert (
                len(set(group["pdb"])) == 1
            ), f"Multiple pdbs for same docking, {set(group["pdb"])}, {idx} "
            assert len(set(group["redock"])) == 1, "Multiple redock annotaiton"
            without_activity = self._remove_activity_info(group.copy())
            # no activity case
            if any(pd.isna(group["variant_target_id"])):
                keeps.append(group)
                continue
            # only one activity, nothing to do
            if len(group) == 1:
                keeps.append(group)
                continue

            # no large fluctuation of activities anymore
            activity_range = max(group["pActivity"]) - min(group["pActivity"])
            if activity_range <= 1.5:
                keeps.append(group)
                continue

            if "=" in set(group["pActivity_relation"]):
                if "Ki" in set(group["activity.standard_type"]) or "Kd" in set(
                    group["activity.standard_type"]
                ):
                    best_values = np.array(
                        group[group["activity.standard_type"].isin(["Ki", "Kd"])][
                            "pActivity"
                        ]
                    )
                elif "IC50" in set(group["activity.standard_type"]):
                    best_values = np.array(
                        group[group["activity.standard_type"] == "IC50"]["pActivity"]
                    )
                elif "EC50" in set(group["activity.standard_type"]):
                    best_values = np.array(
                        group[group["activity.standard_type"] == "EC50"]["pActivity"]
                    )
                else:
                    best_values = np.array(group["pActivity"])

                activity_range = max(best_values) - min(best_values)
                best_interval = (min(best_values), max(best_values))
                # find the largest number of points within 1.5 log units
                if activity_range >= 1.5:
                    best_values = np.sort(best_values)
                    max_count = -1

                    for idx, start_point in enumerate(best_values):
                        end_point = start_point + 1.5
                        count = np.searchsorted(
                            best_values, end_point, side="right"
                        ) - np.searchsorted(best_values, start_point, side="left")
                        if count > max_count:
                            max_count = count
                            best_interval = (start_point, best_values[idx + count - 1])
                    activity_range = best_interval[1] - best_interval[0]
                modifier = (1.5 - activity_range) / 2
                # define a valid range based on the given range
                lower_bound = best_interval[0] - modifier
                upper_bound = best_interval[1] + modifier

                rows_before = len(group)
                group = group[
                    (group["pActivity"] <= upper_bound)
                    & (group["pActivity"] >= lower_bound)
                ]
                had_removal = len(group) < rows_before
                # if I chose only a single datapoint, the data did
                # not fit into a reasonable range at all!
                # (however, if only one value was in the best_values
                # this was not a result of contradictions, but
                # quality selection)
                if len(group) <= 1 and len(best_values) > 1:
                    group = self._remove_activity_info(group)
                    had_removal = True
                if had_removal:
                    # contradicting data was removed from this group
                    group = group.copy()
                    group["had_contradiction"] = 1
                    without_activity["had_contradiction"] = 1
            else:
                # the intervals should not be non-overlapping anymore,
                # due to the previous selection and therefore
                # it does not really matter anymore
                pass

            without_activity = without_activity[
                ~without_activity["pdb"].isin(group["pdb"])
            ]
            group = (
                pd.concat([group, without_activity])
                .drop_duplicates(ignore_index=True)
                .reset_index(drop=True)
            )

            keeps.append(group)

        self.current = (
            pd.concat(keeps).drop_duplicates(ignore_index=True).reset_index(drop=True)
        )
        self.current = pd.concat([self.current, no_activity_points]).reset_index(
            drop=True
        )
        # ensure we only keep data, for which we can get at least
        # one label during model training
        self.current = self.current[
            (self.current["redock"] == 1)
            | (
                (~pd.isna(self.current["pActivity"]))
                | (~pd.isna(self.current["active"]))
                | (~pd.isna(self.current["slightly active"]))
                | (~pd.isna(self.current["very active"]))
            )
        ]

    def analyze_contradictions(self, checkpoint: str | None) -> str | None:
        """removes contradictions from the data

        Args:
            checkpoint (str | None): current checkpointing state

        Returns:
            str | None: checkpointing state
        """
        # steps:
        # in cases, where I have "=" datapoints, these are always
        # to be kept over ">=/<=" points. Also those other can
        # rarely be used for pairs, so we can just remove them
        checkpoint = self.remove_uninformative_datapoints(checkpoint)
        # then check for outliers:
        # in "=" relation cases: find any datapoints that are more
        # than 1 log unit from the others
        # in ">=/<=" cases, find cases, where the datapoints are
        # completely opposite
        checkpoint = self.remove_strong_contradictions(checkpoint)
        # then analyze single assay pairs: if there are any pairs that
        # are present in multiple assays, but have differences in
        # their ordering (> 1 log unit):
        # if there is only 1 outlier: remove the data
        # if there are multiple outliers:
        # If a higher quality activity type is only in one class:
        # go with that one
        # otherwise go with the majority class
        checkpoint = self.remove_pair_contradictions(checkpoint)
        # then start filtering down, so data is at most within a
        # 1.5 log unit range. To do this: choose better activity
        # types over worse ones, to define a 1.5 log unit interval
        # overlapping as much as possible of this data.
        # then remove the ones outside this interval
        checkpoint = self.remove_range_contradictions(checkpoint)
        return checkpoint

    def create_pair_dataframes(self, checkpoint: str | None, threshold: float = 1.0):
        """creates dataframe of pair data and saves them

        Args:
            checkpoint (str | None): Current checkpointing state
            threshold (float, optional): Threshold for identifying
                pairs. Defaults to 1.0.
        """
        if checkpoint is not None:
            return

        self.current = self.current.astype(
            {"pre_activity": np.uint8, "pActivity": float}
        )
        pre_pairs = []
        post_pairs = []
        for _, target_group in self.current.groupby("variant_target_id"):
            for pre_activity, time_group in target_group.groupby("pre_activity"):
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
                    if pre_activity == 1:
                        pre_pairs.append(
                            pd.concat(
                                [frame_1, frame_2],
                                axis=1,
                            ).reset_index(drop=True)
                        )
                    elif pre_activity == 0:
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

        # remove any training pairs from test
        if len(post_pairs) > 0:
            keeps = []
            for _, row in post_pairs.iterrows():
                target = row["variant_target_id.1"]
                smiles_1 = row["usmiles.1"]
                smiles_2 = row["usmiles.2"]
                if (
                    len(
                        pre_pairs[
                            (pre_pairs["usmiles.1"] == smiles_1)
                            & (pre_pairs["usmiles.2"] == smiles_2)
                            & (pre_pairs["variant_target_id.1"] == target)
                        ]
                    )
                    == 0
                ):
                    keeps.append(row.to_frame().T)
            post_pairs = pd.concat(keeps).reset_index(drop=True)

        pairs_dir = pathlib.Path(self.output_directory, "pair_data")
        pairs_dir.mkdir(exist_ok=True)

        pre_pairs.to_csv(pathlib.Path(pairs_dir, f"pre_pairs_{threshold:.1f}.csv"))
        post_pairs.to_csv(pathlib.Path(pairs_dir, f"post_pairs_{threshold:.1f}.csv"))

    def _remove_single_point_info(self, df: pd.DataFrame) -> pd.DataFrame:
        """Removes information that belongs to only a single point

        Removes any info that would only be associated with a
        single point (e.g. assay), after consolidation of
        datapoints

        Args:
            df (pd.DataFrame): DataFrame to remove info from

        Returns:
            pd.DataFrame: dataframe without single point info
        """
        remove_columns = [
            c
            for c in df.columns
            if (
                c.startswith("activity.")
                or c.startswith("assay.")
                or c.startswith("assay_")
                or c.startswith("chembl_document")
                or c.startswith("chembl_bioassay")
                or c.startswith("chembl_assay")
                or c.startswith("chembl_activity")
                # we only use parent mol usmiles from here on out
                or c.startswith("chembl_ligand")
                or c == "chembl_mol_hierarchy_molregno"
                or c.startswith("chembl_source")
                or c.endswith("_relation")
            )
        ]
        df = df.drop(remove_columns, axis=1)
        return df.drop_duplicates(ignore_index=True).reset_index(drop=True)

    def _make_test_labels_disjunkt(self, df: pd.DataFrame) -> pd.DataFrame:
        """ensures that test data contains no regression points from training

        Removes regression and classification labels from any datapoints
        in the test data that were already present in the training data.
        Those are only kept for pairs that were created in the test pairs.

        Args:
            df (pd.DataFrame): dataframe to filter data from

        Returns:
            pd.DataFrame: filtered dataframe
        """
        keeps = []
        for _, group in df.groupby(["usmiles", "variant_target_id"], dropna=False):
            if len(group) == 1:
                keeps.append(group)
            else:
                assert len(group) == 2
                keeps.append(group[group["pre_activity"] == 1])
                # I need this point for some pairs potentially, but
                # dont want to keep its label for the regression
                test_part = group[group["pre_activity"] == 0]
                for label in [
                    "pActivity",
                    "pIC50",
                    "pK",
                    "pKi",
                    "pKd",
                    "active",
                    "slightly active",
                    "very active",
                ]:
                    test_part[label] = np.nan
                keeps.append(test_part)
        return pd.concat(keeps).reset_index(drop=True)

    @DatasetPipeline.tracked_function("Contract")
    def contract_activity_values(self):
        """contracts activities for the same entity into a single row

        activities for the same entity (usmiles, variant_target_id) are
        contracted into a single datapoint. This is the mean/median
        (depending on pipeline config) of the provided activities,
        which also adds a standard deviation. In addition classification
        labels are majority voted.
        """
        assert not any(self.current["chembl_document.year"] == "2025")
        self.current = self.current.astype(
            {
                "pActivity": float,
                "pIC50": float,
                "pK": float,
                "pKi": float,
                "pKd": float,
                "active": float,
                "slightly active": float,
                "very active": float,
                "pre_activity": np.uint8,
                "pre_structure": np.uint8,
                "has_test_quality": np.uint8,
                "redock": np.uint8,
                # annotation flags (strings when restored from a checkpoint)
                "had_contradiction": np.uint8,
                "from_low_quality": np.uint8,
                "all_low_quality": np.uint8,
            }
        )
        no_activity_data = self.current[
            pd.isna(self.current["activity.chembl_activity_id"])
        ]
        self.current = self.current[
            ~pd.isna(self.current["activity.chembl_activity_id"])
        ]
        keeps = []
        for _, group in self.current.groupby(
            ["usmiles", "variant_target_id", "pre_activity"], dropna=False
        ):
            assert len(set(group["pdb"])) == 1
            assert len(set(group["name"])) == 1
            if any(group["redock"] == 1):
                group["redock"] = 1
            # if we can take high quality data, we should do it
            if any(group["has_test_quality"] == 1):
                group = group[group["has_test_quality"] == 1]
            # set classification task
            for classification_class in [
                "slightly active",
                "active",
                "very active",
            ]:
                ones = len(group[group[classification_class] == 1.0])
                zeros = len(group[group[classification_class] == 0.0])
                if ones > zeros:
                    group[classification_class] = 1.0
                elif zeros > ones:
                    group[classification_class] = 0.0
                else:
                    # could not put a class with majority
                    group[classification_class] = np.nan
            # set regression task
            for label in ["pIC50", "pK", "pKi", "pKd", "pActivity"]:
                # sometimes things broke with pd.Series that did
                # contain only nan
                value_array = np.array(list(group[label]))
                if self.configuration["activity_contraction"] == "median":
                    val = np.nanmedian(value_array)
                elif self.configuration["activity_contraction"] == "mean":
                    val = np.nanmean(value_array)
                else:
                    raise ValueError(
                        f"Invalid activity contraction {self.configuration['activity_contraction']}"
                    )
                std = np.nanstd(value_array)

                if "=" in set(group["pActivity_relation"]):
                    # define pIC50 and pK
                    group[f"{label}_censoring"] = 0
                else:
                    if all(
                        (group[f"pActivity_relation"] == ">=")
                        | (pd.isna(group[f"pActivity_relation"]))
                    ):
                        group[f"{label}_censoring"] = 1
                    elif all(
                        (group[f"pActivity_relation"] == "<=")
                        | (pd.isna(group[f"pActivity_relation"]))
                    ):
                        group[f"{label}_censoring"] = -1
                    else:
                        group[f"{label}_censoring"] = 0
                        highest_lower_bound = max(
                            group[group[f"pActivity_relation"] == ">="][label]
                        )
                        lowest_higher_bound = min(
                            group[group[f"pActivity_relation"] == "<="][label]
                        )
                        val = (highest_lower_bound + lowest_higher_bound) / 2

                group[label] = val
                group[f"{label}_std"] = std

            if any(~pd.isna(group["pActivity_relation"])):
                group = group[~pd.isna(group["pActivity_relation"])]
            # aggregate the annotation flags over all contracted
            # source rows of this group
            low_quality_raw = group["from_low_quality"]
            group["had_contradiction"] = group["had_contradiction"].any().astype(int)
            group["from_low_quality"] = low_quality_raw.any().astype(int)
            group["all_low_quality"] = low_quality_raw.all().astype(int)
            # only the first value (we edited all)
            group = group.iloc[0:1]
            assert len(group) == 1
            group = self._remove_single_point_info(group)
            assert len(group) == 1
            keeps.append(group)

        self.current = pd.concat(keeps, axis=0).reset_index(drop=True)
        subset_cols = ["usmiles", "pdb", "name"]
        assert not self.current.duplicated(
            subset=subset_cols
        ).any(), "Dataframe contains duplicates in the specified columns!"
        subset_cols = ["usmiles", "variant_target_id"]
        assert not self.current.duplicated(
            subset=subset_cols
        ).any(), "Dataframe contains duplicates in the specified columns!"
        # ensure we only keep data, for which we can get at least
        # one label during model training
        self.current = self.current[
            (self.current["redock"] == 1)
            | (
                (~pd.isna(self.current["pActivity"]))
                | (~pd.isna(self.current["active"]))
                | (~pd.isna(self.current["slightly active"]))
                | (~pd.isna(self.current["very active"]))
            )
        ]

        # self.current = pd.concat(keeps)
        # NOTE: this now already happens in test_quality
        # self.current = self._make_test_labels_disjunkt(self.current)
        no_activity_data = self._remove_single_point_info(no_activity_data)
        no_activity_data = self._remove_activity_info(no_activity_data)
        no_activity_data = self._remove_target_info(no_activity_data)

        # add no activity data with suitable constraints
        # NOTE: this will mean that a redock only datapoint is
        # not added to the training data, if we have an activity
        # for that exact <pdb - name - usmiles> in the test set
        columns_to_check = ["pdb", "name", "usmiles"]
        idx_no_activity = pd.MultiIndex.from_frame(no_activity_data[columns_to_check])
        idx_current = pd.MultiIndex.from_frame(self.current[columns_to_check])
        no_activity_data = no_activity_data[~idx_no_activity.isin(idx_current)]
        no_activity_data = no_activity_data[no_activity_data["redock"] == 1]
        no_activity_data = no_activity_data[no_activity_data["pre_structure"] == 1]
        no_activity_data = no_activity_data.dropna(
            subset=columns_to_check
        ).drop_duplicates(ignore_index=True, subset=columns_to_check, keep="first")

        self.current = (
            pd.concat([self.current, no_activity_data])
            .dropna(subset=columns_to_check)
            .drop_duplicates(ignore_index=True)
            .reset_index(drop=True)
        )
        subset_cols = ["usmiles", "pdb", "name"]
        assert not self.current.duplicated(
            subset=subset_cols
        ).any(), "Dataframe contains duplicates in the specified columns!"

        # ensure we only keep data, for which we can get at least
        # one label during model training
        self.current = self.current[
            (self.current["redock"] == 1)
            | (
                (~pd.isna(self.current["pActivity"]))
                | (~pd.isna(self.current["active"]))
                | (~pd.isna(self.current["slightly active"]))
                | (~pd.isna(self.current["very active"]))
            )
        ]

    @DatasetPipeline.tracked_function("TargetClusters")
    def calculate_target_clusters(self):
        """clusters targets

        targets are clustered, by combinig targets into clusters
        that have overlapping siena hits for their representatives.
        This indicates that the binding sites of these targets
        are quite similar and therefore the combined targets do
        not provide a strong out-of-distribution scenario for
        testing.
        """
        # 1. for each target create a set of associated pdbs
        # 2. these are the initial target clusters
        # 3. for each cluster collect all pdbs that were matched
        #    via siena
        # 4. join all clusters that have shared pdbs
        # 5. annotate the cluster to each activity data point
        # 6. add for any test datapoint, if it belongs to a new target

        no_target_data = self.current[pd.isna(self.current["variant_target_id"])].copy()
        self.current = self.current[~pd.isna(self.current["variant_target_id"])].copy()
        # get pdb matches per pdb
        matches_per_pdb = {pdb.upper(): [] for pdb in set(self.current["pdb"])}
        for _, row in self.current.iterrows():
            two_letters, pdb, pocket, _ = get_row_info(row)
            siena_results_path = pathlib.Path(
                self.docking_path,
                two_letters.upper(),
                pdb.upper(),
                pocket.upper(),
                "siena_results",
                "resultStatistic.csv",
            )
            matches = pd.read_csv(siena_results_path, sep=";", dtype=str)
            matches_per_pdb[pdb] += [m for m in matches["PDB code"]]

        # associate pdbs to targets
        clusters = {target: [] for target in set(self.current["target.chembl_id"])}
        for _, row in self.current.iterrows():
            two_letters, pdb, pocket, _ = get_row_info(row)
            clusters[row["target.chembl_id"]].append(pdb)
            clusters[row["target.chembl_id"]] += [l for l in matches_per_pdb[pdb]]
        clusters = {(target,): set(pdbs) for target, pdbs in clusters.items()}

        # merge clusters
        merged = True
        while merged:
            merged = False
            for target, pdbs in clusters.items():
                for other_target, other_pdbs in clusters.items():
                    if target == other_target:
                        continue
                    if len(pdbs.intersection(other_pdbs)) > 0:
                        merged = True
                        break
                if merged:
                    break
            if merged:
                new_target = target + other_target
                new_pdbs = pdbs.union(other_pdbs)
                clusters.pop(target)
                clusters.pop(other_target)
                clusters[new_target] = new_pdbs

        clusters_target_map = {
            idx: set(list(targets)) for idx, targets in enumerate(list(clusters.keys()))
        }
        target_clusters_map = {
            t: idx for idx, targets in clusters_target_map.items() for t in targets
        }

        self.current["target_cluster"] = [
            target_clusters_map.get(row["target.chembl_id"], np.nan)
            for _, row in self.current.iterrows()
        ]
        self.current = self.current.reset_index(drop=True)
        self.current = pd.concat([self.current, no_target_data]).reset_index(drop=True)

    @DatasetPipeline.tracked_function("Similarity")
    def calculate_similarity_info(self):
        """calculates the similarity of test data to training data

        for each test datapoints annotate various similarity
        metrics to training datapoint for the same target cluster
        """
        # for each target cluster:
        #   for each test datapoint:
        #       calculate molecular similarity to training data
        #           as: ECFP Tanimoto
        #           as: Scaffold ECFP Tanimoto
        #           as: carbonized scaffold ECFP Tanimoto
        #       annotate max similarity
        # restore the numeric target_cluster ordering: checkpoints are
        # read back as strings, which would make the cluster-based
        # chunking below sort the clusters lexicographically instead of
        # numerically and change the resulting row order
        self.current["target_cluster"] = self.current["target_cluster"].astype(float)
        if self.use_cluster:
            config = self.cluster_options["similarity"]
        else:
            config = self.cluster_options["local"]
        no_activity_data = self.current[pd.isna(self.current["variant_target_id"])].copy()
        self.current = self.current[~pd.isna(self.current["variant_target_id"])].copy()
        self.current = execute_chunked_data(
            DataframeChunkProcessing(annotate_in_cluster_similarities),
            self.current,
            1,
            self.use_cluster,
            config,
            collection_function=DataFrameCollectionFunction(),
            chunking_function=ClusterBasedChunkingFunction(),
        )
        self.current = self.current.reset_index(drop=True)
        self.current = pd.concat([self.current, no_activity_data]).reset_index(drop=True)
