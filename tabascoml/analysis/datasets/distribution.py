import pandas as pd
from tabascoml.analysis.plotting_utils import suite_ggplot as ggplot
from scipy.stats import gaussian_kde

from plotnine import (
    aes,
    geom_violin,
    geom_boxplot,
    theme_classic,
    theme,
    guides,
    stage,
    position_nudge,
    element_text,
    labs,
    scale_y_continuous,
    after_stat,
    after_scale,
    geom_bar,
    geom_text,
    geom_point,
    geom_histogram,
    scale_fill_hue,
    facet_wrap,
    element_blank,
    guide_legend,
    geom_segment,
    scale_color_manual,
    scale_x_continuous,
    scale_x_log10,
    scale_y_log10,
    position_dodge,
    geom_jitter,
    position_jitterdodge,
    geom_vline,
    geom_rect,
    position_jitter,
    geom_area,
    geom_polygon,
    geom_hline,
    annotate,
)
from typing import Dict, Tuple
import numpy as np

# import plotly.express as px
from rdkit import Chem
import rdkit.Chem.Descriptors as desc
import matplotlib.pyplot as plt
import textwrap
from mizani.transforms import trans


def data_distribution_violins(
    dataframes: Dict[str, Tuple[pd.DataFrame, pd.DataFrame | None]],
    column: str,
    distribution_upper_limit: float = 12.0,
    distribution_lower_limit: float = 4.0,
    title: str = "Activities",
    title_suffix: str = " in Train and Test Sets",
):
    """Create violin plots comparing value distributions across datasets.

    Generates split violin plots showing train vs test distributions
    for a given column across multiple datasets.

    Args:
        dataframes (Dict[str, Tuple[pd.DataFrame, pd.DataFrame | None]]):
            Dict mapping dataset names to (train, test) DataFrame tuples.
        column (str): Column name to plot.
        distribution_upper_limit (float): Upper y-axis limit.
        distribution_lower_limit (float): Lower y-axis limit.
        title (str): Title for the y-axis label.
        title_suffix (str): Suffix appended to the plot title.

    Returns:
        plotnine.ggplot: plotnine ggplot object.
    """
    train_view, test_view = None, None
    plot_dfs = dict()

    # Store the exact order of the datasets from the dictionary keys
    dataset_order = list(dataframes.keys())

    for name, (train_dataframe, test_dataframe) in dataframes.items():
        if train_dataframe is not None:
            train_dataframe["dataset"] = name
            if f"{column}_censoring" in train_dataframe.columns:
                train_view = train_dataframe[[column, "dataset", f"{column}_censoring"]]
                train_view = train_view.astype({f"{column}_censoring": np.float32})
                train_view = train_view[train_view[f"{column}_censoring"] == 0.0]
                train_view = train_view[[column, "dataset"]]
            else:
                train_view = train_dataframe[[column, "dataset"]]
            train_view = train_view.astype({column: np.float32}).dropna(
                axis=0, how="any"
            )
        if test_dataframe is not None:
            test_dataframe["dataset"] = name
            if f"{column}_censoring" in test_dataframe.columns:
                test_view = test_dataframe[[column, "dataset", f"{column}_censoring"]]
                test_view = test_view.astype({f"{column}_censoring": np.float32})
                test_view = test_view[test_view[f"{column}_censoring"] == 0.0]
                test_view = test_view[[column, "dataset"]]
            else:
                test_view = test_dataframe[[column, "dataset"]]
            test_view = test_view.astype({column: np.float32}).dropna(axis=0, how="any")

        plot_dfs[name] = (train_view, test_view)

    if train_view is not None:
        train_view = pd.concat(d[0] for d in plot_dfs.values() if d[0] is not None)
        train_view["set"] = "train"
    test_view = pd.concat(d[1] for d in plot_dfs.values() if d[1] is not None)
    test_view["set"] = "test"

    if train_view is not None:
        view = pd.concat([train_view, test_view])
    else:
        view = test_view

    # FIX: Make the ordering deterministic based on the input dictionary keys
    view["dataset"] = pd.Categorical(
        view["dataset"], categories=dataset_order, ordered=True
    )

    if np.isnan(distribution_lower_limit):
        distribution_lower_limit = view[column].min()
    if np.isnan(distribution_upper_limit):
        distribution_upper_limit = view[column].max()

    plot = (
        ggplot(view, aes(x="dataset", y=column, fill="set"))
        # NOTE: for pdf export we separate the violin border an fill
        # this is due to some svg edge case stuff
        + geom_violin(
            aes(stage("dataset", after_scale="x-0.1")),
            data=view[view["set"] == "train"],
            style="left",
            color="none",  # Forces the border off
            alpha=0.7,
            scale="area",
            width=1,
        )
        + geom_violin(
            aes(stage("dataset", after_scale="x-0.1")),
            data=view[view["set"] == "train"],
            style="left",
            fill="none",  # Forces the fill off, leaving only the outline
            color="black",  # Crisp black outline
            scale="area",
            width=1,
        )
        + geom_boxplot(
            # aes(stage("dataset", after_scale="x-0.1")),
            data=view[view["set"] == "train"],
            width=0.05,
            position=position_nudge(-0.1),
            alpha=1.0,
            color="black",
        )
        + geom_violin(
            aes(stage("dataset", after_scale="x+0.1")),
            data=view[view["set"] == "test"],
            style="right",
            color="none",
            alpha=0.7,
            scale="area",
            width=1,
        )
        # 2. The Border Layer (Opaque black, hollow fill)
        + geom_violin(
            aes(stage("dataset", after_scale="x+0.1")),
            data=view[view["set"] == "test"],
            style="right",
            fill="none",
            color="black",
            scale="area",
            width=1,
        )
        + geom_boxplot(
            # aes(stage("dataset", after_scale="x+0.1")),
            data=view[view["set"] == "test"],
            width=0.05,
            position=position_nudge(0.1),
            alpha=1.0,
            color="black",
        )
        + scale_y_continuous(
            limits=(distribution_lower_limit, distribution_upper_limit)
        )
        + theme_classic()
        + theme(text=element_text(size=24))
        + theme(
            figure_size=(2.5 + 2.5 * len(dataframes), 8),
            panel_grid_major_y=element_line(color="#e0e0e0", linetype="dashed"),
        )
        + labs(
            title=f"Distribution of {title}{title_suffix}",
            x="Dataset",
            y=column,
        )
    )
    return plot


"""
def data_proportion_sunburst(data: pd.DataFrame):
    data = data.astype({"pActivity_censoring": np.float32})
    data = data.astype(
        {
            "pActivity": np.float32,
            "pKi": np.float32,
            "pKd": np.float32,
            "pIC50": np.float32,
        }
    )

    has_reg = ~pd.isna(data["pActivity"])
    has_class = ~(
        pd.isna(data["active"])
        & pd.isna(data["slightly active"])
        & pd.isna(data["very active"])
    )
    has_exact = data["pActivity_censoring"] == 0

    # 1. LEVEL 1
    data["label_1"] = np.select(
        [has_reg, has_class],
        ["regression data", "classification only"],
        default="pose only",
    )

    # 2. LEVEL 2 - Strictly gated: Only splits if Level 1 is regression data
    data["label_2"] = np.select(
        [has_reg & has_exact, has_reg & ~has_exact],
        ["exact label", "censored label"],
        default=None,
    )

    # 3. LEVEL 3 - Strictly gated: Only splits if Level 1 is regression data
    data["label_3"] = np.select(
        [
            has_reg & ~pd.isna(data["pIC50"]),
            has_reg & ~pd.isna(data["pKi"]),
            has_reg & ~pd.isna(data["pKd"]),
            has_reg,  # Fallback: regression data but none of the specific metrics
        ],
        ["IC50", "Ki", "Kd", "other"],
        default=None,
    )

    # Grouping (dropna=False is critical so we keep the `None` branches)
    grouped = (
        data.groupby(["label_1", "label_2", "label_3"], dropna=False)
        .size()
        .reset_index(name="count")
    )

    # Linebreaks function
    def customwrap(s, width=12):
        if pd.isna(s) or s == "":
            return None
        return "<br>".join(textwrap.wrap(str(s), width=width))

    grouped["label_1"] = grouped["label_1"].apply(customwrap)
    grouped["label_2"] = grouped["label_2"].apply(customwrap)
    grouped["label_3"] = grouped["label_3"].apply(customwrap)

    # Build the base figure
    fig = px.sunburst(grouped, path=["label_1", "label_2", "label_3"], values="count")

    # The Magic: Path-Based Alpha Coloring
    colors = []
    # Ensure trace and IDs exist before looping
    if fig.data and hasattr(fig.data[0], "ids") and fig.data[0].ids is not None:
        for sector_id in fig.data[0].ids:
            if sector_id == "(?)":
                colors.append("rgba(255, 255, 255, 1.0)")
                continue

            clean_id = sector_id.replace("<br>", " ")
            parts = clean_id.split("/")
            root = parts[0]

            # --- A. Determine the Base RGB based on the Level 1 Root ---
            if "regression" in root:
                r, g, b = 248, 118, 109  # Plotnine Red
            elif "classification" in root:
                r, g, b = 77, 175, 74  # Brewer Green
            elif "pose" in root:
                r, g, b = 0, 191, 196  # Plotnine Blue
            else:
                r, g, b = 150, 150, 150  # Fallback Grey

            # --- B. Determine the Alpha based on Depth & Label ---
            alpha = 1.0

            if len(parts) == 1:
                # Level 1
                alpha = 1.0
            elif len(parts) == 2:
                # Level 2
                label_2 = parts[1]
                if "exact" in label_2:
                    alpha = 0.8
                elif "censored" in label_2:
                    alpha = 0.55
                else:
                    alpha = 0.7
            elif len(parts) >= 3:
                # Level 3
                label_3 = parts[2]
                if "IC50" in label_3:
                    alpha = 0.45
                elif "Ki" in label_3:
                    alpha = 0.35
                elif "Kd" in label_3:
                    alpha = 0.25
                else:
                    alpha = 0.15

            colors.append(f"rgba({r}, {g}, {b}, {alpha})")

        # Inject computed colors into the traces
        fig.update_traces(
            marker=dict(colors=colors, line=dict(color="white", width=1.5))
        )

    # Apply publication theme
    fig.update_layout(
        template="simple_white",
        margin=dict(t=10, l=10, r=10, b=10),
        font=dict(family="sans-serif", size=14, color="black"),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    return fig
"""


def get_mws(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing molecular weight values from SMILES.

    Computes molecular weight from SMILES for rows where 'mw' is NaN.

    Args:
        df (pd.DataFrame): DataFrame with 'mw' and 'usmiles' columns.

    Returns:
        pd.DataFrame: DataFrame with filled molecular weight values.
    """
    for idx, row in df.iterrows():
        if pd.isna(row["mw"]):
            mol = Chem.MolFromSmiles(row["usmiles"])
            df.at[idx, "mw"] = desc.MolWt(mol)
    return df


def mw_bias_plot(data: pd.DataFrame):
    """Create a scatter plot of molecular weight vs activity.

    Colors points by activity type (pIC50, pKi, pKd) and filters
    to exact (uncensored) labels only.

    Args:
        data (pd.DataFrame): DataFrame with activity and molecular weight data.

    Returns:
        plotnine.ggplot: plotnine ggplot object.
    """
    data = data.astype(
        {
            "mw": np.float32,
            "pActivity": np.float32,
            "pIC50": np.float32,
            "pKi": np.float32,
            "pKd": np.float32,
            "pActivity_censoring": np.float32,
        }
    )
    data = get_mws(data)
    data = data[data["pActivity_censoring"] == 0.0]
    data["type"] = "pIC50"
    data["type"][~pd.isna(data["pKi"])] = "pKi"
    data["type"][~pd.isna(data["pKd"])] = "pKd"

    plot = ggplot(data, aes("mw", "pActivity")) + geom_point(
        aes(fill="type", color="type")
    )
    return plot


def targetwise_hist(train_data: pd.DataFrame, test_data: pd.DataFrame, variant=False):
    """Create a histogram of datapoints per target with an inset zoom.

    Groups data by target (or variant target) and plots the distribution
    of datapoint counts, with an inset showing counts up to 200.

    Args:
        train_data (pd.DataFrame): Training set DataFrame.
        test_data (pd.DataFrame): Test set DataFrame.
        variant (bool): If True, group by variant target instead of target.

    Returns:
        matplotlib.figure.Figure: Matplotlib Figure object.
    """
    train_data["set"] = "train"
    test_data["set"] = "test"
    data = pd.concat([train_data, test_data])

    if variant:
        cumulative_data = (
            data.groupby(["set", "variant_target_id"]).size().reset_index(name="count")
        )
    else:
        cumulative_data = (
            data.groupby(["set", "target.chembl_id"]).size().reset_index(name="count")
        )

    main_plot = ggplot(cumulative_data, aes(x="count", fill="set")) + geom_histogram(
        alpha=0.7, bins=100, position="identity"
    )
    fig = main_plot.draw()
    ax = fig.axes[0]
    inset_ax = fig.add_axes([0.40, 0.40, 0.4, 0.4])

    zoom_data = cumulative_data[cumulative_data["count"] <= 200]
    sets = cumulative_data["set"].unique()
    colors = scale_fill_hue().palette(len(sets))
    color_map = dict(zip(sets, colors))
    for label, group in zoom_data.groupby("set"):
        inset_ax.hist(
            group["count"], bins=100, alpha=0.7, label=label, color=color_map[label]
        )

    inset_ax.set_title("Only up to 200", fontsize=8)
    inset_ax.tick_params(labelsize=6)
    inset_ax.get_legend().remove() if inset_ax.get_legend() else None

    if variant:
        print("Variant Target Outliers")
        field = "variant_target_id"
    else:
        print("Target Outliers")
        field = "target.chembl_id"

    cumulative_data = cumulative_data.sort_values(
        by="count", ascending=False
    ).reset_index(drop=True)
    total_count = cumulative_data["count"].sum()
    for i in range(5):
        percentage = ((cumulative_data["count"][i]) / total_count) * 100
        print(
            f"Target {i}: {cumulative_data[field][i]} with {cumulative_data["count"][i]} as {percentage:.2f}%"
        )

    return fig


class piecewise_symlog_trans(trans):
    """Strictly linear up to linthresh, then logarithmic."""

    def __init__(self, linthresh=50):
        self.linthresh = linthresh
        self.name = f"symlog_{linthresh}"

    def transform(self, x):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        mask = np.abs(x) <= self.linthresh
        out[mask] = x[mask]

        out[~mask] = (
            np.sign(x[~mask])
            * self.linthresh
            * (1 + np.log10(np.abs(x[~mask]) / self.linthresh))
        )
        return out

    def inverse(self, x):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        mask = np.abs(x) <= self.linthresh
        out[mask] = x[mask]

        out[~mask] = (
            np.sign(x[~mask])
            * self.linthresh
            * (10 ** (np.abs(x[~mask]) / self.linthresh - 1))
        )
        return out


def target_dot_histograms(
    train_data: pd.DataFrame, test_data: pd.DataFrame, variant=False, linthresh=50
):
    """Create a dot histogram of datapoints per target.

    Plots each target as a dot, with train/test split shown as
    mirrored distributions. Uses a piecewise symmetric log scale
    on the y-axis.

    Args:
        train_data (pd.DataFrame): Training set DataFrame.
        test_data (pd.DataFrame): Test set DataFrame.
        variant (bool): If True, group by variant target instead of target.
        linthresh (int): Linear threshold for the symmetric log scale.

    Returns:
        plotnine.ggplot: plotnine ggplot object.
    """
    train_data["set"] = "train"
    test_data["set"] = "test"
    data = pd.concat([train_data, test_data])

    field = "variant_target_id" if variant else "target.chembl_id"
    df = data.groupby(["set", field]).size().reset_index(name="count")

    # 1. Point Placement
    df = df.sort_values(["set", "count"])
    df["rank"] = df.groupby(["set", "count"]).cumcount() + 1

    freq_df = df.groupby(["set", "count"]).size().reset_index(name="freq")
    max_train_freq = freq_df[freq_df["set"] == "train"]["freq"].max()
    max_test_freq = freq_df[freq_df["set"] == "test"]["freq"].max()

    max_train_freq = max_train_freq if pd.notna(max_train_freq) else 1
    max_test_freq = max_test_freq if pd.notna(max_test_freq) else 1

    def calc_x_pos(row):
        if row["set"] == "train":
            return -0.4 * (row["rank"] / max_train_freq)
        else:
            return 0.4 * (row["rank"] / max_test_freq)

    df["x_pos"] = df.apply(calc_x_pos, axis=1)

    # 2. Exact Silhouette Polygon
    poly_data = []
    for s in ["train", "test"]:
        subset = freq_df[freq_df["set"] == s].sort_values("count")

        if not subset.empty:
            y_vals = subset["count"].values
            max_f = max_train_freq if s == "train" else max_test_freq
            x_vals = (subset["freq"].values / max_f) * 0.4

            if s == "train":
                x_vals = -x_vals

            y_poly = np.concatenate([[0], y_vals, y_vals[::-1], [0]])
            x_poly = np.concatenate([[0], x_vals, np.zeros_like(x_vals), [0]])

            poly_df = pd.DataFrame(
                {
                    "y": y_poly,
                    "x": x_poly,
                    "set": s,
                }
            )
            poly_data.append(poly_df)

    poly_df_all = (
        pd.concat(poly_data) if poly_data else pd.DataFrame(columns=["x", "y", "set"])
    )

    # 3. Y-Axis Limits and Dynamic Breaks
    y_max = df["count"].max() if not df.empty else 100
    y_breaks_set = {0, 10, linthresh}

    max_power = int(np.ceil(np.log10(y_max))) if y_max > 0 else 1
    for i in range(max_power + 1):
        val = 10**i
        if val > linthresh:
            y_breaks_set.add(val)

    y_breaks = sorted(list(y_breaks_set))

    plot = (
        # Passing df and mapping here triggers your dynamic palette generation
        ggplot(df, aes(fill="set", color="set"))
        + geom_polygon(aes(x="x", y="y"), data=poly_df_all, alpha=0.1, color="none")
        + geom_point(aes(x="x_pos", y="count"), size=1.5, alpha=0.8)
        + geom_vline(xintercept=0, color="black", size=0.5)
        + geom_hline(
            yintercept=linthresh, linetype="dashed", color="#666666", alpha=0.7
        )
        + annotate(
            "text",
            x=-0.43,
            y=linthresh,
            label=f"Logarithmic\nabove {linthresh}",
            va="bottom",
            ha="left",
            size=18,
            color="#666666",
            fontstyle="italic",
        )
        + scale_y_continuous(
            trans=piecewise_symlog_trans(linthresh=linthresh),
            breaks=y_breaks,
            labels=lambda breaks: [str(int(b)) if pd.notna(b) else "" for b in breaks],
            limits=(0, y_max * 1.1),
            expand=(0, 0),
        )
        + scale_x_continuous(
            breaks=[-0.4, -0.2, 0, 0.2, 0.4],
            labels=[
                f"{max_train_freq}",
                f"{max_train_freq//2}",
                "0",
                f"{max_test_freq//2}",
                f"{max_test_freq}",
            ],
            limits=[-0.45, 0.45],
            name="Number of Targets (Train vs Test)",
        )
        # Override the global suite_theme sizing specifically for this large figure
        + theme(
            figure_size=(8, 8),
            axis_line_y=element_blank(),
            panel_grid_major_y=element_line(color="#e0e0e0", linetype="dashed"),
            # Double typography sizes overriding suite_theme defaults
            text=element_text(size=20),
            plot_title=element_text(size=28, face="bold"),
            axis_title=element_text(size=24, face="bold"),
            axis_text=element_text(size=20),
            legend_title=element_text(size=22, face="bold"),
            legend_text=element_text(size=20),
        )
        + labs(
            # title="Distribution of Datapoints per Target",
            y="Datapoints per Target",
        )
    )

    return plot


from plotnine import (
    ggplot,
    aes,
    geom_bar,
    coord_flip,
    scale_fill_manual,
    scale_y_continuous,
    labs,
    theme_minimal,
    theme,
    element_rect,
    element_line,
)


def plot_multidataset_composition(datasets: dict[str, pd.DataFrame]):
    """Create a faceted stacked bar chart of data quality composition.

    Shows overall data quality (macro) and subcategory breakdown (micro)
    as proportions across datasets.

    Args:
        datasets (dict[str, pd.DataFrame]): Dict mapping dataset names to DataFrames.

    Returns:
        plotnine.ggplot: plotnine ggplot object.
    """
    def format_n(n):
        if n >= 1_000_000:
            return f"{n/1_000_000:.1f}M"
        if n >= 1_000:
            return f"{n/1_000:.0f}K"
        return str(n)

    processed_dfs = []
    dataset_order = list(datasets.keys())[::-1]
    macro_label_map = {}

    for dataset_name, data in datasets.items():
        macro_label_map[dataset_name] = f"{dataset_name} (N={format_n(len(data))})"

        data = data.astype({"pActivity_censoring": np.float32})
        data = data.astype(
            {
                "pActivity": np.float32,
                "pKi": np.float32,
                "pKd": np.float32,
                "pIC50": np.float32,
            }
        )

        has_reg = ~pd.isna(data["pActivity"])
        has_class = ~(
            pd.isna(data["active"])
            & pd.isna(data["slightly active"])
            & pd.isna(data["very active"])
        )
        has_exact = data["pActivity_censoring"] == 0

        has_ic50 = ~pd.isna(data["pIC50"])
        has_ki = ~pd.isna(data["pKi"])
        has_kd = ~pd.isna(data["pKd"])

        # 1. Macro Quality
        macro_quality = np.select(
            [
                (~has_reg) & (~has_class),
                (~has_reg) & has_class,
                has_reg & (~has_exact),
                has_reg & has_exact,
            ],
            ["Pose Only", "Classification Only", "Censored Label", "Exact Label"],
            default="Unknown",
        )

        # 2. Detailed Subcategories
        conditions_detail = [
            (~has_reg) & (~has_class),
            (~has_reg) & has_class,
            has_reg & (~has_exact) & has_kd,
            has_reg & (~has_exact) & has_ki,
            has_reg & (~has_exact) & has_ic50,
            has_reg & (~has_exact),
            has_reg & has_exact & has_kd,
            has_reg & has_exact & has_ki,
            has_reg & has_exact & has_ic50,
            has_reg & has_exact,
        ]

        choices_detail = [
            "Pose Only",
            "Classification Only",
            "Censored Kd",
            "Censored Ki",
            "Censored IC50",
            "Censored EC50",
            "Exact Kd",
            "Exact Ki",
            "Exact IC50",
            "Exact EC50",
        ]

        detailed_type = np.select(conditions_detail, choices_detail, default="Unknown")

        df_macro = pd.DataFrame(
            {
                "Dataset": dataset_name,
                "Panel": "A. Overall Data Quality",
                "Category": macro_quality,
            }
        )

        df_detail = pd.DataFrame(
            {
                "Dataset": dataset_name,
                "Panel": "B. Subcategory Breakdown",
                "Category": detailed_type,
            }
        )

        processed_dfs.extend([df_macro, df_detail])

    master_df = pd.concat(processed_dfs, ignore_index=True)

    master_df["Dataset"] = master_df["Dataset"].map(macro_label_map)
    ordered_labels = [macro_label_map[d] for d in dataset_order if d in macro_label_map]

    master_df["Dataset"] = pd.Categorical(
        master_df["Dataset"], categories=ordered_labels, ordered=True
    )

    universal_order = [
        "Pose Only",
        "Classification Only",
        "Censored Label",
        "Exact Label",
        "Censored EC50",
        "Censored IC50",
        "Censored Ki",
        "Censored Kd",
        "Exact EC50",
        "Exact IC50",
        "Exact Ki",
        "Exact Kd",
    ]

    master_df["Category"] = pd.Categorical(
        master_df["Category"], categories=universal_order, ordered=True
    )

    universal_colors = {
        "Pose Only": "#2b2b2b",
        "Classification Only": "#8c8c8c",
        "Censored Label": "#d95f5f",
        "Exact Label": "#4a7bb0",
        "Censored EC50": "#f4cccc",
        "Censored IC50": "#e06666",
        "Censored Ki": "#cc0000",
        "Censored Kd": "#660000",
        "Exact EC50": "#cfe2f3",
        "Exact IC50": "#6fa8dc",
        "Exact Ki": "#0b5394",
        "Exact Kd": "#073763",
    }

    fig = (
        ggplot(master_df, aes(x="Dataset", fill="Category"))
        + geom_bar(position="fill", width=0.7)
        + facet_wrap("~ Panel", nrow=1)
        + coord_flip()
        + scale_fill_manual(values=universal_colors, drop=False)
        + scale_y_continuous(labels=lambda l: [f"{v*100:.0f}%" for v in l])
        + labs(
            title="Proportion of Label Types in the Datasets",
            x="",
            y="Proportion",
            fill="Data Quality & Type",
        )
        + guides(fill=guide_legend(ncol=1, reverse=True))
        + theme_minimal()
        + theme(
            panel_grid_major_y=element_blank(),
            panel_background=element_rect(fill="white", color="white"),
            figure_size=(12, 5),
            strip_text=element_text(size=13, face="bold", margin={"b": 10}),
            strip_background=element_blank(),
            plot_title=element_text(size=14, face="bold", margin={"b": 15}),
            axis_text_y=element_text(size=11, face="bold"),
            legend_title=element_text(size=11, face="bold"),
            legend_position="right",
            subplots_adjust={"wspace": 0.15},
        )
    )

    return fig


def plot_multidataset_composition_separate(
    datasets: dict[str, pd.DataFrame], exact_only: bool = False
):
    """Create separate stacked bar charts of data quality composition.

    Args:
        datasets (dict[str, pd.DataFrame]): Dict mapping dataset names to DataFrames.
        exact_only (bool): If True, the micro plot zooms in ONLY on exact regression data.

    Returns:
        Tuple[plotnine.ggplot, plotnine.ggplot | None]: (fig_macro, fig_micro).
    """
    processed_macro = []
    processed_micro = []

    macro_label_map = {}
    micro_label_map = {}

    def format_n(n):
        if n >= 1_000_000:
            return f"{n/1_000_000:.1f}M"
        if n >= 1_000:
            return f"{n/1_000:.0f}K"
        return str(n)

    dataset_order = list(datasets.keys())[::-1]

    for dataset_name, data in datasets.items():
        data = data.copy()
        data = data.astype({"pActivity_censoring": np.float32})
        data = data.astype(
            {
                "pActivity": np.float32,
                "pKi": np.float32,
                "pKd": np.float32,
                "pIC50": np.float32,
            }
        )

        has_reg = ~pd.isna(data["pActivity"])
        has_class = ~(
            pd.isna(data["active"])
            & pd.isna(data["slightly active"])
            & pd.isna(data["very active"])
        )
        has_exact = data["pActivity_censoring"] == 0

        has_ic50 = ~pd.isna(data["pIC50"])
        has_ki = ~pd.isna(data["pKi"])
        has_kd = ~pd.isna(data["pKd"])

        macro_n = len(data)
        macro_label_map[dataset_name] = f"{dataset_name} (N={format_n(macro_n)})"

        macro_quality = np.select(
            [
                (~has_reg) & (~has_class),
                (~has_reg) & has_class,
                has_reg & (~has_exact),
                has_reg & has_exact,
            ],
            ["Pose Only", "Classification Only", "Censored Label", "Exact Label"],
            default="Unknown",
        )
        processed_macro.append(
            pd.DataFrame({"Dataset": dataset_name, "Category": macro_quality})
        )

        micro_mask = (has_reg & has_exact) if exact_only else has_reg

        if micro_mask.sum() > 0:
            micro_n = micro_mask.sum()
            micro_label_map[dataset_name] = f"{dataset_name} (N={format_n(micro_n)})"

            cond_exact = has_exact[micro_mask]
            cond_kd = has_kd[micro_mask]
            cond_ki = has_ki[micro_mask]
            cond_ic50 = has_ic50[micro_mask]

            conditions_detail = [
                (~cond_exact) & cond_kd,
                (~cond_exact) & cond_ki,
                (~cond_exact) & cond_ic50,
                (~cond_exact),
                cond_exact & cond_kd,
                cond_exact & cond_ki,
                cond_exact & cond_ic50,
                cond_exact,
            ]

            choices_detail = [
                "Censored Kd",
                "Censored Ki",
                "Censored IC50",
                "Censored EC50",
                "Exact Kd",
                "Exact Ki",
                "Exact IC50",
                "Exact EC50",
            ]

            detailed_type = np.select(
                conditions_detail, choices_detail, default="Unknown"
            )
            processed_micro.append(
                pd.DataFrame({"Dataset": dataset_name, "Category": detailed_type})
            )

    master_macro = pd.concat(processed_macro, ignore_index=True)
    master_micro = (
        pd.concat(processed_micro, ignore_index=True)
        if processed_micro
        else pd.DataFrame()
    )

    macro_order = ["Pose Only", "Classification Only", "Censored Label", "Exact Label"]
    micro_order = [
        "Censored EC50",
        "Censored IC50",
        "Censored Ki",
        "Censored Kd",
        "Exact EC50",
        "Exact IC50",
        "Exact Ki",
        "Exact Kd",
    ]

    actual_macro_cats = master_macro["Category"].unique()
    present_macro_order = [c for c in macro_order if c in actual_macro_cats]

    master_macro["Category"] = pd.Categorical(
        master_macro["Category"], categories=present_macro_order, ordered=True
    )

    if not master_micro.empty:
        actual_micro_cats = master_micro["Category"].unique()
        present_micro_order = [c for c in micro_order if c in actual_micro_cats]

        master_micro["Category"] = pd.Categorical(
            master_micro["Category"], categories=present_micro_order, ordered=True
        )

    universal_colors = {
        "Pose Only": "#2b2b2b",
        "Classification Only": "#8c8c8c",
        "Censored Label": "#d95f5f",
        "Exact Label": "#4a7bb0",
        "Censored EC50": "#f4cccc",
        "Censored IC50": "#e06666",
        "Censored Ki": "#cc0000",
        "Censored Kd": "#660000",
        "Exact EC50": "#cfe2f3",
        "Exact IC50": "#6fa8dc",
        "Exact Ki": "#0b5394",
        "Exact Kd": "#073763",
    }

    micro_title = (
        "Quality Breakdown (Exact Labels Only)"
        if exact_only
        else "Quality Breakdown (Regression Only)"
    )
    micro_x_label = (
        "Proportion of Exact Data" if exact_only else "Proportion of Regression Data"
    )

    master_macro["Dataset"] = master_macro["Dataset"].map(macro_label_map)
    ordered_macro_labels = [
        macro_label_map[d] for d in dataset_order if d in macro_label_map
    ]
    master_macro["Dataset"] = pd.Categorical(
        master_macro["Dataset"], categories=ordered_macro_labels, ordered=True
    )

    fig_macro = (
        ggplot(master_macro, aes(x="Dataset", fill="Category"))
        + geom_bar(position="fill", width=0.7)
        + coord_flip()
        + guides(fill=guide_legend(ncol=1, reverse=True))
        + scale_fill_manual(values=universal_colors, drop=False)
        + scale_y_continuous(labels=lambda l: [f"{v*100:.0f}%" for v in l])
        + labs(
            title="Overall Data Quality Proportions",
            x="",
            y="Proportion of Total Data",
            fill="Quality",
        )
        + theme_minimal()
        + theme(
            panel_grid_major_y=element_blank(),
            panel_background=element_rect(fill="white", color="white"),
            figure_size=(10, 4),
            plot_title=element_text(size=14, face="bold", margin={"b": 15}),
            axis_text_y=element_text(size=11, face="bold"),
            legend_title=element_text(size=11, face="bold"),
            legend_position="right",
        )
    )

    fig_micro = None
    if not master_micro.empty:
        master_micro["Dataset"] = master_micro["Dataset"].map(micro_label_map)
        ordered_micro_labels = [
            micro_label_map[d] for d in dataset_order if d in micro_label_map
        ]
        master_micro["Dataset"] = pd.Categorical(
            master_micro["Dataset"], categories=ordered_micro_labels, ordered=True
        )

        fig_micro = (
            ggplot(master_micro, aes(x="Dataset", fill="Category"))
            + geom_bar(position="fill", width=0.7)
            + coord_flip()
            + guides(fill=guide_legend(ncol=1, reverse=True))
            + scale_fill_manual(values=universal_colors, drop=False)
            + scale_y_continuous(labels=lambda l: [f"{v*100:.0f}%" for v in l])
            + labs(
                title=micro_title,
                x="",
                y=micro_x_label,
                fill="Label",
            )
            + theme_minimal()
            + theme(
                panel_grid_major_y=element_blank(),
                panel_background=element_rect(fill="white", color="white"),
                figure_size=(10, 4),
                plot_title=element_text(size=14, face="bold", margin={"b": 15}),
                axis_text_y=element_text(size=11, face="bold"),
                legend_title=element_text(size=11, face="bold"),
                legend_position="right",
            )
        )

    return fig_macro, fig_micro


def plot_multidataset_composition_overview(datasets: dict[str, pd.DataFrame]):
    """Generate a stacked bar chart showing data quality proportions.

    Split by redocking status (crystal vs docked).

    Args:
        datasets (dict[str, pd.DataFrame]): Dict mapping dataset names to DataFrames.

    Returns:
        plotnine.ggplot: plotnine ggplot object.
    """
    processed_macro = []
    macro_label_map = {}

    def format_n(n):
        if n >= 1_000_000:
            return f"{n/1_000_000:.1f}M"
        if n >= 1_000:
            return f"{n/1_000:.0f}K"
        return str(n)

    dataset_order = list(datasets.keys())[::-1]

    for dataset_name, data in datasets.items():
        data = data.copy()

        data = data.astype(
            {
                "pActivity_censoring": np.float32,
                "pActivity": np.float32,
            }
        )

        has_reg = ~pd.isna(data["pActivity"])
        has_class = ~(
            pd.isna(data["active"])
            & pd.isna(data["slightly active"])
            & pd.isna(data["very active"])
        )
        has_exact = data["pActivity_censoring"] == 0.0

        macro_n = len(data)
        macro_label_map[dataset_name] = f"{dataset_name} (N={format_n(macro_n)})"

        base_quality = np.select(
            [
                (~has_reg) & (~has_class),
                (~has_reg) & has_class,
                has_reg & (~has_exact),
                has_reg & has_exact,
            ],
            ["Pose Only", "Classification Only", "Censored Label", "Exact Label"],
            default="Unknown",
        )

        dock_status = np.where(
            (data["redock"] == "True") | (data["redock"] == "1"), "crystal", "docked"
        )
        combined_category = [f"{q} - {s}" for q, s in zip(base_quality, dock_status)]

        processed_macro.append(
            pd.DataFrame({"Dataset": dataset_name, "Category": combined_category})
        )

    master_macro = pd.concat(processed_macro, ignore_index=True)

    base_order = ["Pose Only", "Classification Only", "Censored Label", "Exact Label"]
    macro_order = []
    for cat in base_order:
        macro_order.extend([f"{cat} - crystal", f"{cat} - docked"])

    actual_macro_cats = master_macro["Category"].unique()
    present_macro_order = [c for c in macro_order if c in actual_macro_cats]

    master_macro["Category"] = pd.Categorical(
        master_macro["Category"], categories=present_macro_order, ordered=True
    )

    universal_colors = {
        "Pose Only - crystal": "#2b2b2b",
        "Pose Only - docked": "#666666",
        "Classification Only - crystal": "#8c8c8c",
        "Classification Only - docked": "#cccccc",
        "Censored Label - crystal": "#d95f5f",
        "Censored Label - docked": "#eeb4b4",
        "Exact Label - crystal": "#4a7bb0",
        "Exact Label - docked": "#9dbbd9",
    }

    master_macro["Dataset"] = master_macro["Dataset"].map(macro_label_map)
    ordered_macro_labels = [
        macro_label_map[d] for d in dataset_order if d in macro_label_map
    ]
    master_macro["Dataset"] = pd.Categorical(
        master_macro["Dataset"], categories=ordered_macro_labels, ordered=True
    )

    fig = (
        ggplot(master_macro, aes(x="Dataset", fill="Category"))
        + geom_bar(position="fill", width=0.7)
        + coord_flip()
        + guides(fill=guide_legend(ncol=1, reverse=True))
        + scale_fill_manual(values=universal_colors, drop=False)
        + scale_y_continuous(labels=lambda l: [f"{v*100:.0f}%" for v in l])
        + labs(
            title="Overall Data Quality Proportions (Crystal vs Docked)",
            x="",
            y="Proportion of Total Data",
            fill="Quality",
        )
        + theme_minimal()
        + theme(
            panel_grid_major_y=element_blank(),
            panel_background=element_rect(fill="white", color="white"),
            figure_size=(10, 4),
            plot_title=element_text(size=14, face="bold", margin={"b": 15}),
            axis_text_y=element_text(size=11, face="bold"),
            legend_title=element_text(size=11, face="bold"),
            legend_position="right",
        )
    )

    return fig


def similarity_distribution_violin(df: pd.DataFrame, dataset_name: str = "Testset"):
    """Create violin plots comparing training set similarity distributions.

    Plots full molecule fingerprint similarity vs generic scaffold similarity
    as split violins.

    Args:
        df (pd.DataFrame): DataFrame with 'training_similarity' and
            'training_generic_scaffold_similarity' columns.
        dataset_name (str): Label for the x-axis.

    Returns:
        plotnine.ggplot: plotnine ggplot object.

    Raises:
        ValueError: If required columns are missing.
    """
    col_left = "training_similarity"
    col_right = "training_generic_scaffold_similarity"

    if col_left not in df.columns or col_right not in df.columns:
        raise ValueError(
            f"Dataframe must contain both '{col_left}' and '{col_right}' columns."
        )

    view = df[[col_left, col_right]].copy()

    # Convert string values to floats, coercing bad/empty values to NaN
    view[col_left] = pd.to_numeric(view[col_left], errors="coerce")
    view[col_right] = pd.to_numeric(view[col_right], errors="coerce")

    # Melt the dataframe to combine the two similarity columns for plotting
    view = view.melt(
        value_vars=[col_left, col_right], var_name="metric", value_name="similarity"
    )

    # Drop the NaNs
    view = view.dropna(subset=["similarity"])
    view["dataset"] = dataset_name

    plot = (
        ggplot(view, aes(x="dataset", y="similarity", fill="metric"))
        # 1. Left Violin: training_similarity (Fill + Border)
        + geom_violin(
            aes(stage("dataset", after_scale="x-0.1")),
            data=view[view["metric"] == col_left],
            style="left",
            color="none",
            alpha=0.7,
            scale="area",
            width=1,
        )
        + geom_violin(
            aes(stage("dataset", after_scale="x-0.1")),
            data=view[view["metric"] == col_left],
            style="left",
            fill="none",
            color="black",
            scale="area",
            width=1,
        )
        + geom_boxplot(
            data=view[view["metric"] == col_left],
            width=0.05,
            position=position_nudge(-0.1),
            alpha=1.0,
            color="black",
        )
        # 2. Right Violin: training_generic_scaffold_similarity (Fill + Border)
        + geom_violin(
            aes(stage("dataset", after_scale="x+0.1")),
            data=view[view["metric"] == col_right],
            style="right",
            color="none",
            alpha=0.7,
            scale="area",
            width=1,
        )
        + geom_violin(
            aes(stage("dataset", after_scale="x+0.1")),
            data=view[view["metric"] == col_right],
            style="right",
            fill="none",
            color="black",
            scale="area",
            width=1,
        )
        + geom_boxplot(
            data=view[view["metric"] == col_right],
            width=0.05,
            position=position_nudge(0.1),
            alpha=1.0,
            color="black",
        )
        # Set specific fill colors for consistency
        + scale_fill_manual(values={col_left: "#1f77b4", col_right: "#ff7f0e"})
        + theme_classic()
        + theme(text=element_text(size=24))
        + theme(
            figure_size=(5, 8),
            panel_grid_major_y=element_line(color="#e0e0e0", linetype="dashed"),
        )
        + labs(
            title="Training Set Similarity Distributions",
            x="",
            y="Similarity",
            fill="Similarity Metric",
        )
    )
    return plot
