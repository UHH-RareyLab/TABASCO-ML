from typing import Tuple, Dict
import re
import pandas as pd
import numpy as np
from tabascoml.benchmark.chembl import sql_query


def classify_datapoint(
    value: float, relation: str, threshold: float, bottom_class: bool = False
) -> float:
    """Classify a datapoint based on its activity value and relation.

    A datapoint is classified as positive (1.0) if the activity
    is larger than the threshold and the relation is >= or =.
    A datapoint is classified as negative (0.0) if the activity
    is lower than the threshold and the relation is <, <= or =.
    Otherwise returns nan.

    Args:
        value (float): Numerical activity measurement (in -log units).
        relation (str): Relation of the activity measurement (e.g. ">=", "=").
        threshold (float): Threshold to use for the class.
        bottom_class (bool): If True, this is the lowest activity class.
            Defaults to False.

    Returns:
        float: The classification label (1.0, 0.0, or nan).
    """
    # nan value cannot be used for any statement
    if np.isnan(value):
        return np.nan
    # clear cut classification classes
    if value >= threshold and relation in [">=", "="]:
        return 1.0
    if value <= threshold and relation in ["<=", "="]:
        return 0.0
    return np.nan


def make_relation_p_relation(relation: str) -> str:
    """Flip a relation for pActivity values.

    This flips the sign, as e.g. IC50 > 1nM means pIC50 < 9.
    In addition > and < are moved into >= and <= and ~ into =, as these
    are the only three categories that are reasonably useful for models.

    Args:
        relation (str): The relation to transform.

    Returns:
        str: The flipped relation.

    Raises:
        ValueError: If an invalid relation was passed.
    """
    if relation in ["=", "~"]:
        # measurements are not exact anyway
        return "="
    if relation in ["<", "<=", "<<"]:
        # activity concentration less than means the
        # pActivity is greater
        return ">="
    if relation in [">", ">=", ">>"]:
        return "<="
    if pd.isna(relation):
        return relation
    raise ValueError(f"Invalid activity relation {relation}")


def calculate_activity_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate activity classification labels for each datapoint.

    Activity classes:
        - very active: less than 100nM (pActivity >= 7)
        - active: less than 10mM (pActivity >= 5)
        - slightly active: less than 100uM (pActivity >= 4)

    1 means the compound is active with regard to this class,
    0 that it is not active.

    The ChEMBL activity comment is also considered:
        - If annotated as inactive, all classes are set to 0.
        - If annotated as active, active and slightly active are set to 1.
        - Contradictory information is set to nan.

    Args:
        df (pd.DataFrame): DataFrame to calculate classes on.

    Returns:
        pd.DataFrame: DataFrame with annotated activity classes.
    """
    # < 100 nM (>7) very active
    df["very active"] = [
        classify_datapoint(
            row["pActivity"], row["pActivity_relation"], 7, bottom_class=False
        )
        for _, row in df.iterrows()
    ]
    # 10 myM (>5) as active
    df["active"] = [
        classify_datapoint(
            row["pActivity"], row["pActivity_relation"], 5, bottom_class=False
        )
        for _, row in df.iterrows()
    ]
    # 100myM (>4)
    df["slightly active"] = [
        classify_datapoint(
            row["pActivity"], row["pActivity_relation"], 4, bottom_class=True
        )
        for _, row in df.iterrows()
    ]
    if "chembl_activity.activity_comment" in df.columns:
        for idx, row in df.iterrows():
            comment = row["chembl_activity.activity_comment"]
            if pd.isna(comment):
                continue
            if comment in ["active", "Active", "ACTIVE"]:
                df.at[idx, "active"] = 1
                df.at[idx, "slightly active"] = 1
            if comment in ["inactive", "Inactive", "INACTIVE"]:
                df.at[idx, "very active"] = 0
                df.at[idx, "active"] = 0
                df.at[idx, "slightly active"] = 0
    return df


def calculate_standard_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate standardized activity labels for each datapoint.

    For all datapoints, calculates pActivity, pIC50, pKi, pKd labels
    and annotates the proper relation. Also calculates classification labels.

    Args:
        df (pd.DataFrame): DataFrame to label.

    Returns:
        pd.DataFrame: Labeled DataFrame.
    """
    # 1st subset:
    # anything IC50, EC50, Ki, Kd
    # ensure unit is nM
    # calculate pActivity (log(val) + 9)
    df = df[df["activity.standard_units"] == "nM"]
    df["pActivity"] = -np.log10(df["activity.standard_value"]) + 9
    df["pIC50"] = [
        row["pActivity"] if row["activity.standard_type"] == "IC50" else np.nan
        for _, row in df.iterrows()
    ]
    df["pKi"] = [
        row["pActivity"] if row["activity.standard_type"] == "Ki" else np.nan
        for _, row in df.iterrows()
    ]
    df["pKd"] = [
        row["pActivity"] if row["activity.standard_type"] == "Kd" else np.nan
        for _, row in df.iterrows()
    ]
    df["pK"] = [
        (row["pActivity"] if row["activity.standard_type"] in ["Kd", "Ki"] else np.nan)
        for _, row in df.iterrows()
    ]
    df["pActivity_relation"] = [
        make_relation_p_relation(row["activity.standard_relation"])
        for _, row in df.iterrows()
    ]
    df = calculate_activity_classes(df)
    return df


def extract_concentration_from_assay_description(
    description: str,
) -> Tuple[float, str] | None:
    """Extract an assay concentration from its description.

    Parses the assay description for a pattern like
    "at xx.xx n/m/uM" (or variations thereof). If a single
    match is found, this is the concentration we annotate
    for the assay.

    Args:
        description (str): Assay description text.

    Returns:
        Tuple[float, str] | None: Tuple of (concentration, unit), or None if no match found.
    """
    # TODO: move out
    expression = r"at ([0-9]+|[0-9]+\.[0-9]+) (nM|uM|M|mM)"
    matches = re.findall(expression, description)
    # if there is not exactly 1 match it means:
    # there was no match -> we have no info
    # there were multiple matches and we don' know what
    # to use
    if len(matches) != 1:
        return None
    match = matches[0]
    # due to the capture groups, the match already only
    # contains the value and unit as a tuple
    return (float(match[0]), match[1])


def pActivity_from_percentage(
    row: pd.Series,
    concentrations: Dict[str, Tuple[float, str]],
    relation: bool = False,
) -> float | str:
    """Calculate a pActivity value from a percentage-based activity type.

    Converts percentage-based activity types (Inhibition, Activity)
    into IC50 values with >/< relations. Inhibition is interpreted
    as % Inhibition at the given concentration, while Activity is
    seen as residual activity at the given concentration.

    Args:
        row (pd.Series): DataFrame row to process.
        concentrations (Dict[str, Tuple[float, str]]): Dictionary mapping assay IDs to (concentration, unit).
        relation (bool): If True, calculate relations; if False, calculate
            activity values. Defaults to False.

    Returns:
        float | str: Calculated pActivity value or relation string.
    """
    # TODO: move out
    concentration, unit = concentrations[row["assay.chembl_id"]]
    if row["activity.standard_value"] < 0 or row["activity.standard_value"] > 100:
        return np.nan
    inhibition = row["activity.standard_value"]
    # Activity is generally a residual activity, so the inverse of
    # the inhibition. This also means that the symbols need
    # to be flipped
    relation_symbol = row["activity.standard_relation"]
    if row["activity.standard_type"] == "Activity":
        inhibition = 100.0 - row["activity.standard_value"]
        if relation in ["<", "<="]:
            relation_symbol = ">="
        elif relation in [">", ">="]:
            relation_symbol = "<="

    if inhibition < 50:
        if relation_symbol in ["<", "<=", "=", "~"]:
            # XC50 is >/>= conc -> pActivity <=
            if relation:
                return "<="
        else:
            return np.nan
    elif inhibition > 50:
        if relation_symbol in [">", ">=", "=", "~"]:
            if relation:
                return ">="
        else:
            return np.nan
    elif inhibition == 50:
        if relation_symbol in ["=", "~"]:
            if relation:
                return "="
        elif relation_symbol in [">", ">="]:
            if relation:
                return ">="
        elif relation_symbol in ["<", "<="]:
            if relation:
                return "<="
        else:
            return np.nan
    else:
        return np.nan

    # should never happen
    if relation:
        return np.nan

    if unit == "nM":
        return -np.log10(concentration) + 9
    if unit == "uM":
        return -np.log10(concentration) + 6
    if unit == "mM":
        return -np.log10(concentration) + 3
    if unit == "M":
        return -np.log10(concentration)
    return np.nan


def calculate_standard_labels_from_percent_labels(
    df: pd.DataFrame, concentrations: dict
) -> pd.DataFrame:
    """Calculate standard labels for percentage-based activity types.

    Args:
        df (pd.DataFrame): DataFrame to annotate.
        concentrations (dict): Dictionary mapping assay IDs to (concentration, unit).

    Returns:
        pd.DataFrame: Annotated DataFrame.
    """
    # TODO: move out
    # I can get the following cases:
    # value below 50
    # relation <, <=, = , ~ --> IC/EC50 >= conc
    # value over or equal 50
    # relation >, >=, =, ~ --> IC/EC50 <= conc
    df["pActivity"] = [
        pActivity_from_percentage(row, concentrations, relation=False)
        for _, row in df.iterrows()
    ]
    df["pActivity_relation"] = [
        pActivity_from_percentage(row, concentrations, relation=True)
        for _, row in df.iterrows()
    ]
    df["pIC50"] = [
        (
            row["pActivity"]
            if row["activity.standard_type"] in ["Inhibition", "Activity"]
            else np.nan
        )
        for _, row in df.iterrows()
    ]
    return df


def calculate_labels_for_percent_data(
    df: pd.DataFrame, db_configuration: str
) -> pd.DataFrame:
    """Calculate labels for non-pChEMBL compliant data labels.

    Processes percentage-based activity types (Inhibition, Activity)
    by querying ChEMBL for assay concentrations and converting them
    to standard IC50/EC50 labels.

    Args:
        df (pd.DataFrame): DataFrame to annotate.
        db_configuration (str): Path to configuration to access the ChEMBL database.

    Returns:
        pd.DataFrame: DataFrame with annotated labels.
    """
    # 2nd subset
    # anything Activity or Inhibition
    # ensure unit is %
    # calculate pActivity labels
    df = df[df["activity.standard_units"] == "%"]
    if len(df) == 0:
        return df
    # query chembl to get assay descriptions
    assay_infos = sql_query(
        db_configuration,
        "ActivitySourceDatabasePG",
        "SELECT * FROM assays",
    )
    assay_infos = assay_infos[assay_infos["chembl_id"].isin(set(df["assay.chembl_id"]))]
    concentration_dictionary = {
        row["chembl_id"]: extract_concentration_from_assay_description(
            row["description"]
        )
        for _, row in assay_infos.iterrows()
    }
    concentration_dictionary = {
        key: value
        for key, value in concentration_dictionary.items()
        if value is not None
    }
    concentration_aware_data = df[
        df["assay.chembl_id"].isin(concentration_dictionary.keys())
    ]
    concentration_aware_data = calculate_standard_labels_from_percent_labels(
        concentration_aware_data, concentration_dictionary
    )
    concentration_aware_data = calculate_activity_classes(concentration_aware_data)
    no_concentration_data = df[
        ~df["assay.chembl_id"].isin(concentration_dictionary.keys())
    ]
    no_concentration_data["pActivity"] = np.nan
    no_concentration_data["pActivity_relation"] = np.nan
    no_concentration_data = calculate_activity_classes(no_concentration_data)
    # split into two df:
    # if I got a concentration:
    # change it into standard IC50/EC50 labels (Inhibition/Activity)
    # else:
    # remove standard activity information

    data = pd.concat(
        [
            concentration_aware_data,
            no_concentration_data,
        ]
    ).reset_index(drop=True)
    return data


def annotate_default_censoring(data: pd.DataFrame) -> pd.DataFrame:
    """Create censoring fields based on single datapoint relations.

    While TABASCOPipeline calculates new censoring information
    in the activity contraction flow, other datasets do not necessarily
    do this. This function annotates censoring info for all base
    datapoints (even if it might be nan).

    Args:
        data (pd.DataFrame): DataFrame to annotate.

    Returns:
        pd.DataFrame: Annotated DataFrame with censoring fields.
    """
    symbol_map = {">=": 1, ">": 1, "<=": -1, "<": -1, "=": 0, "~": 0, "nan": np.nan}
    for label in ["pActivity", "pIC50", "pK", "pKi", "pKd"]:
        data[f"{label}_censoring"] = [
            (
                symbol_map[r[f"pActivity_relation"]]
                if not (pd.isna(r[label]) or pd.isna(r["pActivity_relation"]))
                else np.nan
            )
            for _, r in data.iterrows()
        ]
        data[f"{label}_std"] = np.nan

    return data
