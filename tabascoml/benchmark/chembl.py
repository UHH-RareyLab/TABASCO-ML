from typing import Dict, Any
import pandas as pd
from configparser import ConfigParser
import sqlalchemy
from sqlalchemy import create_engine
import pathlib
from tabascoml.parallel_utils.utils import ChunkingFunction
import numpy as np
from tabascoml.utils import rdkit_usmiles


class TargetChunkingFunction(ChunkingFunction):
    """Chunk data by target for parallel processing."""

    @staticmethod
    def __call__(data: pd.DataFrame, chunk_size: int, tmp_dir: pathlib.Path) -> int:
        """Chunk DataFrame by target ChEMBL ID.

        Args:
            data (pd.DataFrame): Input DataFrame.
            chunk_size (int): Number of targets per chunk.
            tmp_dir (pathlib.Path): Directory for saving chunks.

        Returns:
            int: Number of chunks created.
        """
        if len(data) == 0:
            return 0

        this_chunk = []
        chunk_idx = 0
        for _, group in data.groupby(["target.chembl_id"], dropna=False):
            this_chunk.append(group)
            if len(this_chunk) == chunk_size:
                chunk = pd.concat(this_chunk)
                chunk.to_csv(
                    pathlib.Path(tmp_dir, f"chunk_{chunk_idx}.csv"), index=False
                )
                this_chunk = []
                chunk_idx += 1
        if len(this_chunk) != 0:
            chunk = pd.concat(this_chunk)
            chunk.to_csv(pathlib.Path(tmp_dir, f"chunk_{chunk_idx}.csv"), index=False)
            chunk_idx += 1

        return chunk_idx


def updated_column_prefixes(config_file: str, section: str) -> str:
    """Generate column prefix mappings for SQL query.

    Args:
        config_file (str): Path to database configuration file.
        section (str): Configuration section name.

    Returns:
        str: Column prefix mapping string for SQL query.
    """
    query_string = ""
    column_prefixes = {
        "activities": "chembl_activity",
        "assays": "chembl_assay",
        "target_dictionary": "target",
        "molecule_dictionary": "molecule",
        "compound_properties": "",
        "docs": "chembl_document",
        "molecule_hierarchy": "chembl_mol_hierarchy",
        "bioassay_ontology": "chembl_bioassay_ontology",
    }
    for table, prefix in column_prefixes.items():
        names = sql_query(
            config_file,
            section,
            "SELECT * FROM information_schema.columns "
            f"WHERE table_name='{table}' "
            "AND table_schema='public'",
        )
        names = set(names["column_name"])

        for name in names:
            query_string += f"{table}.{name} AS {prefix}_{name}, "
    query_string += (
        "compound_structures.canonical_smiles AS chembl_molecule_canonical_smiles, "
    )
    query_string = query_string[:-2] + " "
    return query_string


def join_statement(target: str) -> str:
    """Generate SQL JOIN statement for target.

    Args:
        target (str): Target ChEMBL ID.

    Returns:
        str: SQL JOIN statement string.
    """
    # use the parent molecule
    join_string = (
        "FROM activities "
        "INNER JOIN molecule_dictionary "
        "ON activities.molregno = molecule_dictionary.molregno "
        "INNER JOIN assays "
        "ON activities.assay_id = assays.assay_id "
        "INNER JOIN target_dictionary "
        "ON assays.tid = target_dictionary.tid "
        "LEFT JOIN compound_properties "
        "ON molecule_dictionary.molregno = compound_properties.molregno "
        "LEFT JOIN docs "
        "ON activities.doc_id = docs.doc_id "
        "INNER JOIN molecule_hierarchy "
        "ON molecule_dictionary.molregno = molecule_hierarchy.molregno "
        "INNER JOIN compound_structures "
        "ON molecule_hierarchy.parent_molregno = compound_structures.molregno "
        "INNER JOIN bioassay_ontology "
        "ON assays.bao_format = bioassay_ontology.bao_id "
        f"WHERE target_dictionary.chembl_id = '{target}' "
    )
    return join_string


def setup_additional_data_query(target: str, config_file: str, section: str) -> str:
    """Set up SQL query for additional ChEMBL data.

    Args:
        target (str): Target ChEMBL ID.
        config_file (str): Path to database configuration file.
        section (str): Configuration section name.

    Returns:
        str: Complete SQL SELECT query string.
    """
    query_string = "SELECT "
    query_string += updated_column_prefixes(config_file, section)
    query_string += join_statement(target)
    return query_string


def sql_query(config_file: str, section: str, query: str) -> pd.DataFrame:
    """Execute SQL query and return results as DataFrame.

    Args:
        config_file (str): Path to configuration file.
        section (str): Configuration section name.
        query (str): SQL query string.

    Returns:
        pd.DataFrame: Query results.
    """
    parser = ConfigParser()
    parser.read(config_file)
    config = {p[0]: p[1] for p in parser.items(section)}

    url = sqlalchemy.URL.create(
        "postgresql+psycopg",
        username=config["user"],
        password=config["password"],
        host=config["host"],
        database=config["dbname"],
    )
    engine = create_engine(url)
    with engine.connect() as conn:
        return pd.read_sql(query, con=conn)


def rename_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Rename ChEMBL query result columns to a standardized format.

    Strips table prefixes from column names and applies special renaming
    rules for commonly used fields. Also standardizes SMILES using RDKit
    and drops rows with invalid SMILES.

    Args:
        df (pd.DataFrame): DataFrame with ChEMBL query results.

    Returns:
        pd.DataFrame: DataFrame with renamed columns and standardized SMILES.
    """
    rename_dict = dict()
    for col in df.columns:
        for key in [
            "chembl_activity_",
            "chembl_assay_",
            "target_",
            "chembl_document_",
            "chembl_mol_hierarchy_",
            "chembl_bioassay_ontology_",
        ]:
            if col.startswith(key):
                rename_dict[col] = f"{key.removesuffix("_")}.{col.removeprefix(key)}"
        if col.startswith("_"):
            rename_dict[col] = col.removeprefix("_")
    rename_dict["chembl_activity_activity_id"] = "activity.chembl_activity_id"
    rename_dict["chembl_activity_pchembl_value"] = "activity.pchembl_value"
    rename_dict["chembl_activity_standard_flag"] = "activity.standard_flag"
    rename_dict["chembl_activity_standard_relation"] = "activity.standard_relation"
    rename_dict["chembl_activity_standard_type"] = "activity.standard_type"
    rename_dict["chembl_activity_standard_units"] = "activity.standard_units"
    rename_dict["chembl_activity_standard_value"] = "activity.standard_value"
    rename_dict["chembl_assay_assay_category"] = "assay.assay_category"
    rename_dict["chembl_assay_chembl_id"] = "assay.chembl_id"
    rename_dict["chembl_assay_tax_id"] = "assay.tax_id"
    rename_dict["chembl_assay_tid"] = "assay.tid"
    rename_dict["chembl_assay_doi"] = "assay.doi"
    rename_dict["chembl_assay_pmid"] = "assay.pmid"
    rename_dict["chembl_assay_variant_id"] = "chembl_varseq.variant_id"
    rename_dict["chembl_molecule_canonical_smiles"] = "usmiles"
    df = df.rename(columns=rename_dict)
    df["usmiles"] = rdkit_usmiles(df["usmiles"])
    df = df.dropna(subset=["usmiles"], axis=0)
    return df


def collect_chembl(
    dataframe: pd.DataFrame, chunk_id: int, tmp_dir: pathlib.Path, db_config_file: str
) -> pd.DataFrame:
    """Collect additional ChEMBL data for targets in DataFrame.

    Args:
        dataframe (pd.DataFrame): Input DataFrame containing target information.
        chunk_id (int): Chunk index (unused, required by interface).
        tmp_dir (pathlib.Path): Temporary directory (unused, required by interface).
        db_config_file (str): Path to database configuration file.

    Returns:
        pd.DataFrame: Combined DataFrame with additional ChEMBL data.
    """
    results = []
    for target, data in dataframe.groupby(["target.chembl_id"], dropna=False):
        target = target[0]
        if pd.isna(target):
            results.append(pd.DataFrame(index=[], columns=dataframe.columns))
            continue
        # collect additional data for the target
        query = setup_additional_data_query(
            target, db_config_file, "ActivitySourceDatabasePG"
        )
        additionals = sql_query(db_config_file, "ActivitySourceDatabasePG", query)
        additionals = rename_fields(additionals)

        # remove activity ids contained in the current data
        additionals = additionals[
            ~additionals["activity.chembl_activity_id"].isin(
                data["activity.chembl_activity_id"]
            )
        ]
        additionals = additionals.drop(
            [c for c in additionals.columns if c not in dataframe.columns], axis=1
        )
        additionals["additional_data"] = True
        additionals = additionals.drop_duplicates(ignore_index=True).reset_index(
            drop=True
        )
        results.append(additionals)

    results = pd.concat(results).reset_index(drop=True)
    if len(results) > 0:
        results = results.astype({"additional_data": np.uint8})
    return results
