from __future__ import annotations
from abc import ABC, abstractmethod
import pathlib
import logging
from typing import List, Dict, Any, Optional, Union, Tuple
import pandas as pd
import numpy as np
from tabascoml.parallel_utils.execute_function import execute_chunked_data
from tabascoml.parallel_utils.utils import (
    ClusterConfig,
    ClusterBaseConfig,
    LocalUseBaseConfig,
    LocalUseConfig,
)
from tabascoml.benchmark.tool_functions import (
    ToolProcessingFunction,
    ToolCollectionFunction,
    PDBChunkingFunction,
    execute_ligand_extractor,
    execute_unicon,
    check_binding_site_resolved,
    jamda_preprocess,
    jamda_initialize,
    jamda_dock,
    close_contact,
    copy_pdb_file,
)
from tabascoml.utils import hash_smiles, rdkit_usmiles
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from tabascoml.analysis.plotting_utils import (
    suite_ggplot as ggplot,
    generate_dynamic_palette,
)
from plotnine import (
    aes,
    geom_bar,
    theme,
    element_text,
    facet_wrap,
    element_rect,
    labs,
    scale_x_discrete,
    element_line,
    coord_flip,
)
from tabascoml.utils import unicon_usmiles
from tabascoml.benchmark.labels import (
    calculate_labels_for_percent_data,
    calculate_standard_labels,
    annotate_default_censoring,
)
import copy
from rdkit import Chem

logger = logging.getLogger(__name__)


class DatasetPipeline(ABC):
    """Abstract base class for dataset processing pipelines.

    This class provides the foundation for all dataset processing pipelines
    in the TABASCO-ML benchmark. It implements common functionality for
    loading, filtering, and processing protein-ligand data, including:

    - Configuration management and cluster setup
    - SMILES standardization (Unicon + RDKit)
    - Ligand filtering and quality checks
    - PDB structure mapping
    - Docking calculations (JAMDA)
    - Activity label calculation
    - Data serialization and checkpointing
    - Progress plotting

    Subclasses implement dataset-specific logic for:
    - Raw data loading
    - PDB structure mapping
    - Custom filtering criteria
    """

    def __init__(
        self,
        configuration: Dict[str, Any],
        output_directory: pathlib.Path,
        use_cluster: bool,
        cluster_configurations: Dict[str, Union[Dict[str, str], Dict[str, int]]],
    ) -> None:
        """Initializes a dataset processing pipeline.

        Args:
            configuration (Dict[str, Any]): Dictionary containing all parameters
                used in the pipeline, including tool paths and configurations.
            output_directory (pathlib.Path): Path where processed datasets will be saved.
            use_cluster (bool): If True, calculations will be offloaded to an SGE cluster.
            cluster_configuration (ClusterConfig): Configuration object for cluster operations.

        Raises:
            FileNotFoundError: If the specified output directory does not exist.
            KeyError: If required configuration keys are missing.
        """
        self.configuration = configuration
        self.use_cluster = use_cluster
        self.__resolve_cluster_configurations(cluster_configurations)

        self.docking_path = pathlib.Path(self.configuration["docking_base_path"])
        self.pdbfile_directory = pathlib.Path(self.configuration["pdb_mirror"])

        self.ligand_extractor_path = pathlib.Path(
            self.configuration["tools"]["ligand_extractor"]["executable_path"]
        )
        self.unicon_path = pathlib.Path(
            self.configuration["tools"]["unicon"]["executable_path"]
        )
        self.unicon_smiles_path = pathlib.Path(
            self.configuration["tools"]["unicon"]["smiles_path"]
        )
        self.jamda_preprocess_path = pathlib.Path(
            self.configuration["tools"]["jamda"]["preprocessor_path"]
        )
        self.jamda_dock_path = pathlib.Path(
            self.configuration["tools"]["jamda"]["docker_path"]
        )
        self.jamda_tar_path = pathlib.Path(
            self.configuration["tools"]["jamda"]["tar_path"]
        )
        self.jamda_folder_name = self.configuration["tools"]["jamda"][
            "unzipped_folder_name"
        ]
        self.siena_path = pathlib.Path(
            self.configuration["tools"]["siena"]["executable_path"]
        )
        self.siena_db_path = pathlib.Path(
            self.configuration["tools"]["siena"]["database_path"]
        )
        self.ligand_matching_file = pathlib.Path(
            self.configuration["tools"]["ligand_matching_file"]
        )

        if not pathlib.Path(*output_directory.parts[:-1]).exists():
            raise FileNotFoundError(
                f"{output_directory} is in a non-existent directory!"
            )
        output_directory.mkdir(exist_ok=True)

        self.output_directory = output_directory
        self.checkpoint_number = 0

        pathlib.Path(self.output_directory, "intermediates").mkdir(exist_ok=True)

        self._current: None | pd.DataFrame = None

    @property
    def current(self) -> pd.DataFrame:
        """The current state of the internal data.

        Returns:
            The current internal data state.

        Raises:
            AttributeError: If current was accessed before being properly set.
        """
        if self._current is None:
            raise AttributeError("current was accessed, before being properly set.")
        return self._current

    @current.setter
    def current(self, value: pd.DataFrame):
        """Set the current internal data state.

        Args:
            value: DataFrame to be set as the current internal data state.

        Raises:
            ValueError: If data that is not a DataFrame was passed.
        """
        if not isinstance(value, pd.DataFrame):
            raise ValueError(
                f"Can only set current to be a dataframe! Passed {value} of type {type(value)}"
            )
        self._current = value

    def __resolve_cluster_configurations(
        self, configs: Dict[str, Union[Dict[str, str], Dict[str, int]]]
    ) -> None:
        """Configure cluster settings based on provided configurations.

        Sets up cluster or local execution options depending on whether
        cluster usage is enabled and the provided configuration.

        Args:
            configs (Dict[str, Union[Dict[str, str], Dict[str, int]]]):
                Dictionary of cluster configuration options keyed by processing step name.
        """
        base_configuration_dictionary = configs["base_cluster_options"]
        self.cluster_options = dict()
        for key, value in configs.items():
            if key == "base_cluster_options":
                continue
            if self.use_cluster:
                pathlib.Path(value["logdir"]).mkdir(exist_ok=True)
                # Convert value to appropriate types before passing to ClusterConfig
                typed_value = {}
                for k, v in value.items():
                    if k in {"temporary_directory_base", "bashrc_path"}:
                        typed_value[k] = pathlib.Path(v)  # Ensure Path objects
                    elif (k == "parallelism") or (k == "default_parallelism"):
                        try:
                            typed_value[k] = int(v)
                        except ValueError:
                            raise TypeError(f"Expected integer for {k}, got '{v}'")
                    else:
                        typed_value[k] = v  # Keep as string

                self.cluster_options[key] = ClusterConfig(
                    base_config=ClusterBaseConfig(**base_configuration_dictionary),
                    **typed_value,
                )
            else:
                # Filter and convert temporary_directory_base to Path for LocalUseConfig
                filtered_dict = {}
                for k, v in base_configuration_dictionary.items():
                    if k == "temporary_directory_base":
                        filtered_dict[k] = pathlib.Path(v)
                    elif k == "default_parallelism":
                        try:
                            filtered_dict[k] = int(v)
                        except ValueError:
                            raise TypeError(f"Expected integer for {k}, got '{v}'")
                    else:
                        # For other fields, keep as is since LocalUseBaseConfig only has temporary_directory_base
                        pass

                # For local use, we still need a dictionary structure to maintain compatibility
                local_dict = copy.deepcopy(filtered_dict)
                try:
                    local_dict.pop("default_parallelism")
                except KeyError:
                    pass
                self.cluster_options["local"] = LocalUseConfig(
                    base_config=LocalUseBaseConfig(**local_dict)
                )

    def _get_cluster_option(self, key: str):
        """Get the appropriate cluster configuration for a processing step.

        Args:
            key: Configuration key (e.g., 'ExtLig', 'unicon').

        Returns:
            The cluster configuration, or local config if cluster is disabled.
        """
        if self.use_cluster and key in self.cluster_options:
            return self.cluster_options[key]
        else:
            # For local use or when key doesn't exist, use the default local config
            return self._get_local_config()

    def _get_local_config(self) -> Optional[LocalUseConfig]:
        """Get the local execution configuration.

        Returns:
            LocalUseConfig | None: Local config object if it exists, None otherwise.
        """
        return self.cluster_options.get("local")

    @staticmethod
    def tracked_function(tracking_name: str):
        """Decorator for checkpointing pipeline functions.

        A function decorated with this decorator will be called
        using a checkpoint. If the checkpoint is None, the function
        will be executed on the current pipeline state and the
        result will be checkpointed. If the checkpoint is a string,
        the function will be skipped if it does not belong to the
        checkpoint, or otherwise its state will be restored.

        Args:
            tracking_name: Name of the checkpoint associated
                with a given function.

        Returns:
            Decorated function that supports checkpointing.
        """

        def decorate(function):

            def decorated_function(self: DatasetPipeline, checkpoint: str | None):
                full_tracking_name = f"{self.checkpoint_number + 1:02}_{tracking_name}"
                logger.debug(
                    f"checking checkpointing with name {full_tracking_name} "
                    f"and checkpoint {checkpoint}"
                )
                if checkpoint is None:
                    logger.info(f"Entering calculation of: {full_tracking_name}")
                    function(self)
                    self.__save_checkpoint(full_tracking_name)
                    return None
                elif full_tracking_name == checkpoint:
                    logger.info(f"Restoring state of: {full_tracking_name}")
                    self.current = self.__restore_checkpoint(full_tracking_name)
                    logger.debug(f"Restored checkpoint of : {full_tracking_name}.")
                    return None
                else:
                    self.checkpoint_number += 1
                    self._current = None
                logger.info(f"Skipping calculation of {full_tracking_name}")
                return checkpoint

            return decorated_function

        return decorate

    def create_bar_plot(
        self,
        start_point: int,
        end_point: int,
        filter_type: str,
        split: bool = False,
        flipped: bool = False,
    ) -> None:
        """Create a bar plot of the number of unique entities per checkpoint.

        Args:
            start_point (int): Starting checkpoint index for plotting.
            end_point (int): Ending checkpoint index for plotting.
            filter_type (str): Type of data to plot (e.g., 'pdbs', 'targets', 'rows').
            split (bool): If True, split train and test data.
            flipped (bool): If True, generate a horizontal bar chart.
        """
        files = [
            f.parts[-1]
            for f in pathlib.Path(self.output_directory, "intermediates").iterdir()
        ]

        values = []
        names = []
        splits = []

        logger.debug(f"{filter_type}: {start_point} - {end_point}")

        def reduce_df(df: pd.DataFrame, filter_type: str):
            if filter_type == "target_usmiles":
                new_df = (
                    df[["target.chembl_id", "usmiles"]]
                    .dropna(subset=["target.chembl_id"], axis=0)
                    .drop_duplicates(ignore_index=True)
                )
            elif filter_type == "targets":
                new_df = (
                    df[["target.chembl_id"]]
                    .dropna(subset=["target.chembl_id"], axis=0)
                    .drop_duplicates(ignore_index=True)
                )
            elif filter_type == "pdbs":
                new_df = df[["pdb"]].drop_duplicates(ignore_index=True)
            elif filter_type == "target_usmiles_with_numerical_activity":
                if "pActivity" in df.columns:
                    new_df = df[~pd.isna(df["pActivity"])]
                else:
                    new_df = df[~pd.isna(df["activity.chembl_activity_id"])]
                new_df = (
                    new_df[["target.chembl_id", "usmiles"]]
                    .dropna(subset=["target.chembl_id"], axis=0)
                    .drop_duplicates(ignore_index=True)
                )
            elif filter_type == "rows":
                new_df = df
            elif filter_type == "activities":
                if "activity.chembl_activity_id" in df.columns:
                    new_df = df[(~pd.isna(df["activity.chembl_activity_id"]))]
                    new_df = df[["activity.chembl_activity_id"]].drop_duplicates(
                        ignore_index=True
                    )
                else:
                    new_df = df[
                        (~pd.isna(df["pActivity"]))
                        | (~pd.isna(df["active"]))
                        | (~pd.isna(df["slightly active"]))
                    ]
            else:
                raise ValueError(f"Invalid plot type! {filter_type}")
            return new_df

        for idx in range(start_point, end_point + 1):
            str_name = f"{idx:02}_"
            file_name = [f for f in files if f.startswith(str_name)]
            assert len(file_name) == 1
            file_name = file_name[0]
            str_name = file_name[:-4]
            df = pd.read_csv(
                pathlib.Path(self.output_directory, "intermediates", file_name),
                dtype=str,
                sep=";",
            )

            if split and (filter_type == "pdbs") and ("pre_structure" in df.columns):
                train_df = reduce_df(df[(df["pre_structure"] == "1")], filter_type)
                test_df = reduce_df(df[df["pre_structure"] == "0"], filter_type)
                values.extend([len(train_df), len(test_df)])
                names.extend([str_name, str_name])
                splits.extend(["train", "test"])
                del train_df, test_df
            elif split and (filter_type != "pdbs") and ("pre_activity" in df.columns):
                train_df = reduce_df(
                    df[
                        (df["pre_activity"] == "1")
                        | (
                            (df["pre_structure"] == "1")
                            & ~(
                                (df["pre_activity"] == "0")
                                | (pd.isna(df["pre_activity"]))
                            )
                        )
                    ],
                    filter_type,
                )
                if "chembl_document.year" in df.columns:
                    test_df = reduce_df(
                        df[
                            (df["pre_activity"] == "0")
                            & (~pd.isna(df["chembl_document.year"]))
                        ],
                        filter_type,
                    )
                else:
                    test_df = reduce_df(df[df["pre_activity"] == "0"], filter_type)
                values.extend([len(train_df), len(test_df)])
                names.extend([str_name, str_name])
                splits.extend(["train", "test"])
                del train_df, test_df
            else:
                new_df = reduce_df(df, filter_type)
                values.append(len(new_df))
                names.append(str_name)  # FIX: Moved inside the else block
                if split:
                    splits.append("complete")
                del new_df
            del df

        logger.debug(f"{len(values)}, {len(names)}")
        if split:
            logger.debug(f"{len(values)}, {len(names)}, {len(splits)}")

        # --- Build DataFrame ---
        if split:
            info_frame = pd.DataFrame(
                {"names": names, "values": values, "split": splits}
            )
        else:
            info_frame = pd.DataFrame({"names": names, "values": values})
            info_frame["split"] = "all"

        # --- Dynamic Dimension & Sorting Calculation ---
        total_bars_rendered = len(info_frame["names"].unique())
        ordered_names = list(info_frame["names"].unique())

        if flipped:
            # ggplot's y-axis draws the first category at the bottom.
            # We reverse the order here so checkpoint 01 is at the TOP of the plot.
            ordered_names.reverse()

        info_frame["names"] = pd.Categorical(
            info_frame["names"], categories=ordered_names, ordered=True
        )

        if flipped:
            # Fix width to fit A4 (~7 inches), scale height to fit bars without squishing text
            dynamic_width = 7.0
            dynamic_height = max(4.0, (total_bars_rendered * 0.15) + 1.5)
        else:
            # Fix height, stretch width for presentation slides
            dynamic_width = max(5.0, (total_bars_rendered * 0.25) + 2.0)
            dynamic_height = 6.0

        # --- Generate Plot ---
        if flipped:
            plot = (
                ggplot(info_frame, aes(x="names", y="values", fill="split"))
                + geom_bar(stat="identity")
                + coord_flip()  # FIX: Explicitly rotate the coordinate system
                + labs(x="Checkpoint Name", y="Count")
                + theme(
                    figure_size=(dynamic_width, dynamic_height),
                )
            )
        else:
            plot = (
                ggplot(info_frame, aes(x="names", y="values", fill="split"))
                + geom_bar(stat="identity")
                + labs(x="Checkpoint Name", y="Count")
                + theme(
                    axis_text_x=element_text(rotation=45, ha="right"),
                    figure_size=(dynamic_width, dynamic_height),
                )
            )

        # --- Save Plot ---
        plots_path = pathlib.Path(self.output_directory, "plots")
        split_str = "split" if split else "nosplit"
        flip_str = "-flipped" if flipped else ""

        if not plots_path.exists():
            plots_path.mkdir(parents=True, exist_ok=True)

        plot.save(
            pathlib.Path(
                plots_path,
                f"{start_point:02}-{end_point:02}-{filter_type}-{split_str}{flip_str}.pdf",
            ),
            limitsize=False,
            transparent=True,
        )

    def create_zoom_progression_plot(
        self,
        start_point: int,
        end_point: int,
        zoom_top: Tuple[int, int],
        zoom_bottom: Tuple[int, int],
        filter_type: str,
    ) -> None:
        """Create a combined progression plot with two zoom panels.

        Renders a single figure with the full checkpoint progression
        (start_point to end_point) on the left and two zooms on the
        right (zoom_top above zoom_bottom). All panels are drawn as
        horizontal stacked bars in the same style as the regular
        flipped progression plots (first checkpoint on top,
        train/test stacked). The zoom panels use their own count
        scales, so details that are small in the full plot remain
        visible; their checkpoint ticks align with the corresponding
        ticks of the full plot, and each is framed with a dashed
        border (around the panel including its tick labels), the two
        frames sharing aligned left/right borders. The zoom panels
        carry no axis titles, and a single shared legend is placed
        above the top zoom frame, aligned with the right edge.

        Args:
            start_point (int): First checkpoint index of the full plot.
            end_point (int): Last checkpoint index of the full plot.
            zoom_top (Tuple[int, int]): (start, end) checkpoint indices of
                the upper zoom panel.
            zoom_bottom (Tuple[int, int]): (start, end) checkpoint indices of
                the lower zoom panel.
            filter_type (str): Type of data to plot (e.g., 'rows', 'pdbs').
        """

        values = []
        names = []
        splits = []

        logger.debug(f"zoom {filter_type}: {start_point} - {end_point}")

        for idx in range(start_point, end_point + 1):
            str_name = f"{idx:02}_"
            files = [
                f.parts[-1]
                for f in pathlib.Path(self.output_directory, "intermediates").iterdir()
                if f.parts[-1].startswith(str_name)
            ]
            assert len(files) == 1, f"expected one {str_name} checkpoint file"
            file_name = files[0]
            str_name = file_name[:-4]
            df = pd.read_csv(
                pathlib.Path(self.output_directory, "intermediates", file_name),
                dtype=str,
                sep=";",
            )
            if filter_type == "pdbs":
                if "pre_structure" in df.columns:
                    train_df = df[df["pre_structure"] == "1"][["pdb"]].drop_duplicates(
                        ignore_index=True
                    )
                    test_df = df[df["pre_structure"] == "0"][["pdb"]].drop_duplicates(
                        ignore_index=True
                    )
                    values.extend([len(train_df), len(test_df)])
                    names.extend([str_name, str_name])
                    splits.extend(["train", "test"])
                else:
                    # data is not split into train/test at this checkpoint
                    new_df = df[["pdb"]].drop_duplicates(ignore_index=True)
                    values.append(len(new_df))
                    names.append(str_name)
                    splits.append("complete")
            elif filter_type == "rows":
                if "pre_activity" in df.columns:
                    train_df = df[
                        (df["pre_activity"] == "1")
                        | (
                            (df["pre_structure"] == "1")
                            & ~(
                                (df["pre_activity"] == "0")
                                | (pd.isna(df["pre_activity"]))
                            )
                        )
                    ]
                    if "chembl_document.year" in df.columns:
                        test_df = df[
                            (df["pre_activity"] == "0")
                            & (~pd.isna(df["chembl_document.year"]))
                        ]
                    else:
                        test_df = df[df["pre_activity"] == "0"]
                    values.extend([len(train_df), len(test_df)])
                    names.extend([str_name, str_name])
                    splits.extend(["train", "test"])
                else:
                    # data is not split into train/test at this checkpoint
                    values.append(len(df))
                    names.append(str_name)
                    splits.append("complete")
            else:
                raise ValueError(f"Invalid plot type! {filter_type}")
            del df

        info_frame = pd.DataFrame(
            {"names": names, "values": values, "split": splits}
        )
        # category order reversed so the flipped panels draw the first
        # checkpoint at the top
        ordered_names = list(info_frame["names"].unique())
        split_levels = list(info_frame["split"].unique())

        def make_panel(name_list: list, with_titles: bool):
            """Build one flipped stacked-bar panel (regular plot style)."""
            frame = info_frame[info_frame["names"].isin(set(name_list))].copy()
            frame["names"] = pd.Categorical(
                frame["names"], categories=name_list[::-1], ordered=True
            )
            # the split levels present in this panel, in the same
            # alphabetical order as the regular progression plots
            present = sorted(lv for lv in split_levels if lv in set(frame["split"]))
            frame["split"] = pd.Categorical(
                frame["split"], categories=present, ordered=True
            )
            plot = (
                ggplot(frame, aes(x="names", y="values", fill="split"))
                + geom_bar(stat="identity")
                + coord_flip()
                + theme(legend_position="none")
            )
            if with_titles:
                # axis titles only on the full plot; the zoom panels stay bare
                plot = plot + labs(x="Checkpoint Name", y="Count")
            else:
                plot = plot + labs(x="", y="")
            return plot

        # full progression on the left, the two zooms stacked on the right
        combined = make_panel(ordered_names, with_titles=True) | (
            make_panel(
                ordered_names[
                    zoom_top[0] - start_point : zoom_top[1] - start_point + 1
                ],
                with_titles=False,
            )
            / make_panel(
                ordered_names[
                    zoom_bottom[0] - start_point : zoom_bottom[1] - start_point + 1
                ],
                with_titles=False,
            )
        )
        # minimal left/bottom margins; the top and right keep their
        # defaults (the top strip hosts the shared legend, the right
        # margin fits the zoom frame padding)
        combined = combined & theme(
            plot_margin_left=0.005,
            plot_margin_bottom=0.005,
        )
        fig = combined.draw()
        fig.set_size_inches(15.5, 9.5)
        fig.canvas.draw()  # layout pass

        renderer = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()

        ax_full = fig.axes[0]

        # --- shorten the bars: the layout engine keeps the label columns
        #     at their natural size, so shrinking the figure width
        #     shortens the panel axes
        bar_width_fraction = 0.70
        left_margin, right_margin = 0.005, 0.01
        bar_width = ax_full.get_window_extent(renderer).width / fig.dpi
        keep = 1 - left_margin - right_margin
        new_width = (
            fig.get_figwidth() * keep
            - 2 * (1 - bar_width_fraction) * bar_width
        ) / keep
        fig.set_size_inches(new_width, fig.get_figheight())
        fig.canvas.draw()  # layout pass at the reduced width
        renderer = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()

        # --- align the zoom ticks with the full plot: move each zoom
        #     panel so its checkpoints sit at the same heights as in the
        #     full plot (plotnine compositions do not share scales)
        n_points = end_point - start_point + 1

        def align_zoom(ax_zoom, zoom_range):
            n = zoom_range[1] - zoom_range[0] + 1
            y_min, y_max = ax_zoom.get_ylim()
            pos = ax_zoom.get_position()
            # data y of the zoom's extreme ticks in the full plot's
            # category scale (first category sits at data y = 1)
            y_lo = n_points - (zoom_range[1] - start_point)
            y_hi = n_points - (zoom_range[0] - start_point)
            p_lo = inv.transform(ax_full.transData.transform((0, y_lo)))
            p_hi = inv.transform(ax_full.transData.transform((0, y_hi)))
            height = (p_hi[1] - p_lo[1]) * (y_max - y_min) / (n - 1)
            y0 = p_lo[1] - (1 - y_min) / (y_max - y_min) * height
            ax_zoom.set_position((pos.x0, y0, pos.width, height))

        ax_top, ax_bot = fig.axes[1], fig.axes[2]
        align_zoom(ax_top, zoom_top)
        align_zoom(ax_bot, zoom_bottom)
        fig.set_layout_engine(None)  # keep the manual alignment
        fig.canvas.draw()

        # --- dashed frames around the zoom panels, including their
        #     tick labels; the frames share a common left/right extent so
        #     their vertical borders align
        pad_x = 4.0 / (fig.get_figwidth() * 72)
        pad_y = 4.0 / (fig.get_figheight() * 72)

        x_extents = []
        for ax_zoom in (ax_top, ax_bot):
            x_extents.append(ax_zoom.get_window_extent(renderer))
            for t in list(ax_zoom.get_xticklabels()) + list(
                ax_zoom.get_yticklabels()
            ):
                if t.get_visible():
                    x_extents.append(t.get_window_extent(renderer))
        frame_x0 = min(e.x0 for e in x_extents)
        frame_x1 = max(e.x1 for e in x_extents)

        def draw_zoom_frame(ax_zoom):
            y_extents = [ax_zoom.get_window_extent(renderer)]
            for t in list(ax_zoom.get_xticklabels()) + list(
                ax_zoom.get_yticklabels()
            ):
                if t.get_visible():
                    y_extents.append(t.get_window_extent(renderer))
            y0 = min(e.y0 for e in y_extents)
            y1 = max(e.y1 for e in y_extents)
            f0 = inv.transform((frame_x0, y0))
            f1 = inv.transform((frame_x1, y1))
            fig.add_artist(
                Rectangle(
                    (f0[0] - pad_x, f0[1] - pad_y),
                    (f1[0] - f0[0]) + 2 * pad_x,
                    (f1[1] - f0[1]) + 2 * pad_y,
                    transform=fig.transFigure,
                    fill=False,
                    edgecolor="0.3",
                    linestyle=(0, (4, 3)),
                    linewidth=1,
                    zorder=10,
                )
            )

        draw_zoom_frame(ax_top)
        draw_zoom_frame(ax_bot)

        # --- single shared legend above the top zoom frame, aligned
        #     with the right edge of the figure
        palette = generate_dynamic_palette(split_levels)
        handles = [
            Patch(facecolor=palette[cat], edgecolor="none", label=cat)
            for cat in sorted(split_levels)
        ]
        fig.legend(
            handles=handles,
            loc="upper right",
            bbox_to_anchor=(1.0, 1.0),
            frameon=False,
            fontsize=10,
            borderpad=0.2,
        )

        plots_path = pathlib.Path(self.output_directory, "plots")
        if not plots_path.exists():
            plots_path.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            plots_path
            / f"{start_point:02}-{end_point:02}-{filter_type}-zoom-split.pdf",
            format="pdf",
            transparent=True,
        )
        plt.close(fig)

    def __save_checkpoint(self, checkpoint: str) -> None:
        """Saves an intermediate checkpoint state to CSV.

        This method saves the current DataFrame state to a CSV file for later restoration.
        The checkpoint files are stored in a dedicated 'intermediates' directory within
        the output directory. This allows resuming processing from specific points in case
        of interruptions or as part of an iterative workflow.

        Args:
            checkpoint (str): Name of the checkpoint identifier to use for the filename.
                              This is typically formatted as "{index}_{name}" where
                              index is a zero-padded number and name is a descriptive label.

        Note:
            - CSV files are saved with semicolon (;) delimiter to handle commas in data
            - Index is not included in the saved CSV (index=False)
        """
        save_path = pathlib.Path(
            self.output_directory,
            "intermediates",
            f"{checkpoint}.csv",
        )
        logger.debug(f"Saving checkpoint to {save_path}")
        self.current.to_csv(save_path, sep=";", index=False)
        self.checkpoint_number += 1

    def __restore_checkpoint(self, checkpoint: str) -> pd.DataFrame:
        """Restores a checkpoint state from CSV.

        This method loads a previously saved DataFrame state from a CSV file. It handles
        removing any unnamed columns that might have been added by the saving process and
        updates the internal checkpoint counter for tracking purposes.

        Args:
            checkpoint (str): Name of the checkpoint identifier to use for loading.
                              Matches the format used in __save_checkpoint().

        Returns:
            pd.DataFrame: The restored DataFrame containing the state saved at this checkpoint.

        Note:
            - Removes any unnamed columns that might have been added during CSV saving
            - Updates the internal checkpoint counter after loading
            - Uses semicolon (;) delimiter to match how checkpoints are saved
        """
        save_path = pathlib.Path(
            self.output_directory,
            "intermediates",
            f"{checkpoint}.csv",
        )
        logger.debug(f"Getting checkpoint from {save_path}")
        df = pd.read_csv(save_path, sep=";", index_col=False, dtype=str)
        columns = [c for c in df.columns if "Unnamed" in c]
        df.drop(columns=columns, inplace=True)
        self.checkpoint_number += 1
        return df

    def __call__(self, checkpoint: str | None = None) -> None:
        """Executes the main processing pipeline.

        This is the entry point for the dataset processing workflow. It orchestrates all
        steps from raw data loading to final output generation with built-in support for
        checkpointing and resumption.

        The method executes in a series of well-defined phases:
        1. Resets internal checkpoint counter for tracking progress
        2. Creates initial dataset through subclass-specific implementation
        3. Annotates datasets with training/test flags via subclass implementation
        4. Saves final processed results to CSV files

        Args:
            checkpoint (str | None, optional): Optional checkpoint identifier for resuming.
                If provided, the pipeline attempts to restore state from this checkpoint
                and continues processing from that point. Defaults to None.

        Note:
            This method relies on two abstract methods that must be implemented by subclasses:
            - create_data(): For dataset loading and initial processing
            - annotate_sets(): For adding training/test flags

            If a checkpoint is provided but doesn't exist, the pipeline will start from scratch.
        """
        logger.debug("starting running of runner")
        self.checkpoint_number = 0
        self.create_data(checkpoint=checkpoint)
        self.annotate_sets()
        self.save_data()

    @abstractmethod
    def annotate_sets(self) -> None:
        """Annotate the dataset with training and test flags.

        Subclasses must implement this method to add 'training_data'
        and 'test_data' columns to the current DataFrame.
        """
        pass

    def _apply_filter(self, filter_keys: List[str], filter_field: str) -> None:
        """Apply configuration-based filters to the current DataFrame.

        Filters data based on validation criteria defined in the pipeline's
        configuration. Handles both training and test set filtering while
        maintaining proper quality flags.

        Args:
            filter_keys: Path of keys to traverse in the configuration dictionary.
            filter_field: Name of the DataFrame column to filter.

        Raises:
            ValueError: If filter_keys is empty or filter_field doesn't exist.
            KeyError: If a configuration key is not found.
        """
        if len(filter_keys) == 0:
            raise ValueError("Can not filter with empty key list!")
        if not filter_field in self.current.columns:
            raise ValueError(
                f"Can not filter the column {filter_field} because it does not exist!"
            )
        if not "has_test_quality" in self.current.columns:
            self.current["has_test_quality"] = 1

        self.current = self.current.astype({"has_test_quality": np.uint8})
        self.current = self.current.astype({"has_test_quality": bool})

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
                    self.current = self.current[
                        self.current[filter_field].isin(accepted_values)
                        | self.current[filter_field].isna()
                    ]
                else:
                    self.current = self.current[
                        self.current[filter_field].isin(accepted_values)
                    ]
            if "test" in filter_criteria["valid_values"]:
                accepted_values = set(filter_criteria["valid_values"]["test"])
                if "NaN" in accepted_values:
                    accepted_values.remove("NaN")
                    self.current["has_test_quality"] &= (
                        self.current[filter_field].isin(accepted_values)
                        | self.current[filter_field].isna()
                    )
                else:
                    self.current["has_test_quality"] &= self.current[filter_field].isin(
                        accepted_values
                    )

        if "lower_bound" in filter_criteria:
            self.current = self.current.astype({filter_field: np.float32})
            if "training" in filter_criteria["lower_bound"]:
                self.current = self.current[
                    self.current[filter_field]
                    >= filter_criteria["lower_bound"]["training"]
                ]
            if "test" in filter_criteria["lower_bound"]:
                self.current["has_test_quality"] &= (
                    self.current[filter_field] >= filter_criteria["lower_bound"]["test"]
                )

        if "upper_bound" in filter_criteria:
            self.current = self.current.astype({filter_field: np.float32})
            if "training" in filter_criteria["upper_bound"]:
                self.current = self.current[
                    self.current[filter_field]
                    <= filter_criteria["upper_bound"]["training"]
                ]
            if "test" in filter_criteria["upper_bound"]:
                self.current["has_test_quality"] &= (
                    self.current[filter_field] <= filter_criteria["upper_bound"]["test"]
                )

        self.current = self.current.astype({"has_test_quality": np.uint8})
        self.current = self.current.reset_index(drop=True)

    @abstractmethod
    def create_data(self, checkpoint: Optional[str] = None) -> None:
        """Create and process the initial dataset.

        Subclasses must implement this method to:
        1. Load the raw dataset from source files
        2. Apply initial data processing steps
        3. Populate self.current with the processed DataFrame

        Args:
            checkpoint: Optional checkpoint identifier for resuming processing.
        """
        pass

    def setup_docking_directories(self) -> None:
        """Set up directory structure for docking results.

        Creates a hierarchical directory structure for storing docking
        results, organized by PDB ID and ligand information.

        Raises:
            FileNotFoundError: If the configured docking_base_path doesn't exist.
        """
        if not self.docking_path.exists():
            raise FileNotFoundError(f"Docking path {self.docking_path} does not exist!")
        self.current["hash"] = hash_smiles(
            [row["usmiles"] for _, row in self.current.iterrows()]
        )
        for _, row in self.current.iterrows():
            two_letters = row["pdb"].upper()[:2]
            pdb = row["pdb"].upper()
            pocket = row["name"].upper()
            mol_name = row["hash"]
            pathlib.Path(self.docking_path, two_letters, pdb, pocket, mol_name).mkdir(
                exist_ok=True, parents=True
            )
            pdb_path = pathlib.Path(self.docking_path, two_letters, pdb)
            if not pathlib.Path(pdb_path, "protein.pdb").exists():
                copy_pdb_file(self.pdbfile_directory, pdb_path, pdb)

    @tracked_function("ExtractLigand")
    def extract_ligand(self) -> None:
        """Extract ligands from PDB structures using the ligand extraction tool.

        Processes the dataset to extract ligands from protein structures.
        The extracted ligands are saved in tool-specific directories for later use.

        Returns:
            None: Updates self.current with filtered indices.
        """
        self.current = self.current.sort_values(by=["pdb"])
        self.current = self.current.reset_index(drop=True)
        if self.use_cluster:
            config = self.cluster_options["ExtLig"]
        else:
            config = self.cluster_options["local"]
        index = execute_chunked_data(
            ToolProcessingFunction(execute_ligand_extractor),
            self.current,
            100,
            self.use_cluster,
            config,
            self.ligand_extractor_path,
            self.docking_path,
            collection_function=ToolCollectionFunction(),
            chunking_function=PDBChunkingFunction(),
        )
        self.current = self.current[index].reset_index(drop=True)

    @tracked_function("Unicon")
    def unicon(self) -> None:
        """Apply Unicon processing for tautomer and protonation state standardization.

        Standardizes ligand representations by processing each molecule through
        Unicon, which normalizes tautomers and protonation states.

        Returns:
            None: Updates self.current with filtered indices.
        """
        self.current = self.current.reset_index(drop=True)
        if any(pd.isna(self.current["hash"])):
            self.current["hash"] = hash_smiles(self.current["usmiles"])
        if self.use_cluster:
            config = self.cluster_options["unicon"]
        else:
            config = self.cluster_options["local"]
        index = execute_chunked_data(
            ToolProcessingFunction(execute_unicon),
            self.current,
            100,
            self.use_cluster,
            config,
            self.unicon_path,
            self.docking_path,
            collection_function=ToolCollectionFunction(),
        )
        self.current = self.current[index].reset_index(drop=True)

    @tracked_function("Resolved")
    def binding_site_resolved(self) -> None:
        """Filter out binding sites that are not sufficiently resolved.

        Removes structures where missing protein atoms are within 6.5 Å
        of the ligand, indicating an unresolved binding site.

        Returns:
            None: Updates self.current with filtered indices.
        """
        self.current = self.current.reset_index(drop=True)
        if self.use_cluster:
            config = self.cluster_options["fix_structure"]
        else:
            config = self.cluster_options["local"]
        index = execute_chunked_data(
            ToolProcessingFunction(check_binding_site_resolved),
            self.current,
            10,
            self.use_cluster,
            config,
            self.docking_path,
            collection_function=ToolCollectionFunction(),
            chunking_function=PDBChunkingFunction(),
        )
        self.current = self.current[index].reset_index(drop=True)

    @tracked_function("JamdaPreprocess")
    def jamda_preprocess(self) -> None:
        """Run JAMDA preprocessing on the data.

        Executes JAMDA preprocessing on all rows of the current data.
        Any cases where calculations cannot be performed are removed.

        Returns:
            None: Updates self.current with filtered indices.
        """
        if self.use_cluster:
            config = self.cluster_options["jamda_pre"]
        else:
            config = self.cluster_options["local"]
        self.current = self.current.sort_values(by=["pdb"])
        self.current = self.current.reset_index(drop=True)
        index = execute_chunked_data(
            ToolProcessingFunction(jamda_preprocess),
            self.current,
            50,
            self.use_cluster,
            config,
            self.jamda_preprocess_path,
            self.docking_path,
            collection_function=ToolCollectionFunction(),
            chunking_function=PDBChunkingFunction(),
        )
        self.current = self.current[index].reset_index(drop=True)

    @tracked_function("CloseContact")
    def close_contact_filter(self) -> None:
        """Apply close contact filtering to remove problematic structures.

        Removes structures where ligand atoms are too close to protein atoms,
        indicating unresolved binding sites.

        Returns:
            None: Updates self.current with filtered indices.
        """
        if self.use_cluster:
            config = self.cluster_options["close_contact"]
        else:
            config = self.cluster_options["local"]
        self.current = self.current.sort_values(by=["pdb"])
        self.current = self.current.reset_index(drop=True)
        index = execute_chunked_data(
            ToolProcessingFunction(close_contact),
            self.current,
            100,
            self.use_cluster,
            config,
            self.docking_path,
            self.configuration["docking_parameters"]["close_contact_threshold"][
                "lower_bound"
            ]["training"],
            self.configuration["tools"]["ligand_extractor"]["executable_path"],
            collection_function=ToolCollectionFunction(),
            chunking_function=PDBChunkingFunction(),
        )
        self.current = self.current[index].reset_index(drop=True)

    @tracked_function("JamdaInitialize")
    def jamda_initialize(self) -> None:
        """Run JAMDA initialization.

        Prepares the docking grid for each unique protein structure.

        Returns:
            None: Updates self.current with filtered indices.
        """
        if self.use_cluster:
            config = self.cluster_options["jamda_init"]
        else:
            config = self.cluster_options["local"]
        self.current = self.current.sort_values(by=["pdb"])
        self.current = self.current.reset_index(drop=True)
        index = execute_chunked_data(
            ToolProcessingFunction(jamda_initialize),
            self.current,
            25,
            self.use_cluster,
            config,
            self.jamda_dock_path,
            self.docking_path,
            collection_function=ToolCollectionFunction(),
            chunking_function=PDBChunkingFunction(),
        )
        self.current = self.current[index].reset_index(drop=True)

    @tracked_function("JamdaDock")
    def jamda_dock(self) -> None:
        """Run JAMDA docking.

        Performs docking calculations for all ligands in the current dataset.

        Returns:
            None: Updates self.current with filtered indices.
        """
        self.current = self.current.astype({"redock": np.uint8})
        self.current = self.current.astype({"redock": bool})
        self.current = self.current.reset_index(drop=True)
        if self.use_cluster:
            config = self.cluster_options["jamda_dock"]
        else:
            config = self.cluster_options["local"]
        index = execute_chunked_data(
            ToolProcessingFunction(jamda_dock),
            self.current,
            100,
            self.use_cluster,
            config,
            self.jamda_tar_path,
            self.jamda_folder_name,
            self.docking_path,
            collection_function=ToolCollectionFunction(),
        )
        self.current = self.current.astype({"redock": np.uint8})
        self.current = self.current[index].reset_index(drop=True)

    def save_data(self) -> None:
        """Save the current data state as final training and test CSVs.

        Annotates the dataset with training/test flags and saves the
        results to separate CSV files in the final_data directory.

        Returns:
            None: Saves training.csv and test.csv to final_data directory.
        """
        # self.current["pre_activity"] = 0.0
        self.annotate_sets()
        self.current = self.current.astype(
            {
                "training_data": np.uint8,
                "test_data": np.uint8,
            }
        )
        self.current = self.current.astype(
            {
                "training_data": bool,
                "test_data": bool,
            }
        )
        self.current = self.current.reset_index(drop=True)
        training_data = self.current[self.current["training_data"]].reset_index(
            drop=True
        )
        test_data = self.current[self.current["test_data"]].reset_index(drop=True)

        data_directory = pathlib.Path(self.output_directory, "final_data")
        data_directory.mkdir(exist_ok=True)
        training_data.to_csv(pathlib.Path(data_directory, "training.csv"), index=False)
        test_data.to_csv(pathlib.Path(data_directory, "test.csv"), index=False)

    def _standardize_smiles_column(self, column_name: str) -> None:
        """Standardize SMILES in a column using Unicon and RDKit.

        Processes SMILES through Unicon for tautomer/protonation standardization,
        then through RDKit for canonicalization. Drops rows that cannot be processed.

        Args:
            column_name: Name of the SMILES column to standardize.
        """
        if self.use_cluster:
            config = self.cluster_options["unicon"]
        else:
            config = self.cluster_options["local"]
        self.current = self.current.sort_values(by=column_name)
        self.current = self.current.reset_index(drop=True)
        self.current[column_name] = unicon_usmiles(
            self.current[column_name],
            self.use_cluster,
            config,
            self.unicon_path,
            self.unicon_smiles_path,
        )
        self.current = self.current.dropna(axis=0, subset=[column_name])
        self.current[column_name] = rdkit_usmiles(self.current[column_name])
        self.current = self.current.dropna(axis=0, subset=[column_name])
        self.current = self.current.drop_duplicates(ignore_index=True).reset_index(
            drop=True
        )
        self.current["heavy_atoms"] = [
            (
                r["heavy_atoms"]
                if not (
                    ("heavy_atoms" not in self.current.columns)
                    or (pd.isna(r["heavy_atoms"]))
                )
                else Chem.MolFromSmiles(r["usmiles"]).GetNumHeavyAtoms()
            )
            for _, r in self.current.iterrows()
        ]

    @tracked_function("usmiles")
    def usmiles(self) -> None:
        """Standardize USMILES representations in the dataset.

        Processes the 'usmiles' column through Unicon and RDKit to ensure
        consistent formatting. Removes entries with invalid SMILES.

        Returns:
            None: Updates self.current with standardized SMILES.
        """
        self._standardize_smiles_column("usmiles")

    @tracked_function("HeavyAtoms")
    def filter_heavy_atoms(self) -> None:
        """Filter ligands based on the number of heavy atoms.

        Removes ligands with too few or too many heavy atoms according
        to the configuration thresholds.

        Returns:
            None: Updates self.current with filtered data.
        """
        self._apply_filter(["ligand_properties", "heavy_atoms"], "heavy_atoms")

    @tracked_function("Labels")
    def calculate_labels(self) -> None:
        """Calculate standardized activity labels for all datapoints.

        Processes activity data through ChEMBL standard labels and
        percentage-based labels, then annotates censoring information.

        Returns:
            None: Updates self.current with calculated labels.
        """
        self.current = self.current.astype(
            {
                "activity.standard_value": float,
            }
        )
        standard_data = self.current[
            self.current["activity.standard_type"].isin(["IC50", "Ki", "Kd", "EC50"])
        ]
        standard_labelled_data = calculate_standard_labels(standard_data)
        other_data = self.current[
            self.current["activity.standard_type"].isin(["Activity", "Inhibition"])
        ]
        other_labelled_data = calculate_labels_for_percent_data(
            other_data, self.configuration["chembl_db_config"]
        )
        no_activity_data = self.current[pd.isna(self.current["activity.standard_type"])]
        data = pd.concat(
            [standard_labelled_data, other_labelled_data, no_activity_data]
        ).reset_index(drop=True)

        data = annotate_default_censoring(data)
        # flag datapoints based on low-quality (percentage-based)
        # Activity/Inhibition measurements. For pipelines without a
        # later contraction step, both flags are identical per row.
        low_quality = data["activity.standard_type"].isin(["Activity", "Inhibition"])
        data["from_low_quality"] = low_quality.astype(int)
        data["all_low_quality"] = low_quality.astype(int)
        # created here so the contradiction stages can annotate it;
        # resuming from a checkpoint without it will fail
        data["had_contradiction"] = 0
        self.current = data.reset_index(drop=True)

    def filter_docking(self, checkpoint: str | None) -> str | None:
        """Perform docking filtering for new dockings.

        Applies Unicon standardization and runs JAMDA docking into
        previously calculated structures.

        Args:
            checkpoint (str | None): Optional checkpoint identifier for resuming.

        Returns:
            str | None: Current checkpointing state.
        """
        # apply unicon to the ligand, which will be docked
        checkpoint = self.unicon(checkpoint)
        checkpoint = self.jamda_dock(checkpoint)
        return checkpoint

    def filter_ligands(self, checkpoint: Optional[str]) -> str | None:
        """Filter ligands based on chemical properties.

        Applies filters to remove ligands that fall outside the desired
        chemical space, checking heavy atoms and valid elements.

        Args:
            checkpoint (str | None): Checkpoint identifier for state restoration.

        Returns:
            str | None: Current checkpointing state.
        """
        checkpoint = self.filter_heavy_atoms(checkpoint)
        checkpoint = self.filter_elements(checkpoint)
        return checkpoint

    @tracked_function("Elements")
    def filter_elements(self) -> None:
        """Filter ligands based on valid element types.

        Checks that ligands contain only valid elements as defined in
        the configuration. Updates both training data and test quality flags.

        Returns:
            None: Updates self.current with filtered data.
        """
        self.current = self.current.astype({"has_test_quality": np.uint8})
        self.current = self.current.astype({"has_test_quality": bool})
        self.current["element_valid"] = True
        self.current["test_element_valid"] = True
        training_filter = (
            "training"
            in self.configuration["ligand_properties"]["elements"]["valid_values"]
        )
        test_filter = (
            "test"
            in self.configuration["ligand_properties"]["elements"]["valid_values"]
        )
        if training_filter:
            training_elements = self.configuration["ligand_properties"]["elements"][
                "valid_values"
            ]["training"]
        if test_filter:
            test_elements = self.configuration["ligand_properties"]["elements"][
                "valid_values"
            ]["test"]
        for idx, row in self.current.iterrows():
            mol = Chem.MolFromSmiles(row["usmiles"])
            elements = set([a.GetSymbol() for a in mol.GetAtoms()])
            if training_filter and any([e not in training_elements for e in elements]):
                self.current.at[idx, "element_valid"] = False
            if test_filter and any([e not in test_elements for e in elements]):
                self.current.at[idx, "test_element_valid"] = False
        self.current = self.current[self.current["element_valid"]]
        self.current["has_test_quality"] &= self.current["test_element_valid"]
        self.current = self.current.drop(
            ["element_valid", "test_element_valid"], axis=1
        )
        self.current = self.current.astype({"has_test_quality": np.uint8})
        self.current.reset_index(drop=True)

    def _get_pairs_for_target_group(
        self, group: pd.DataFrame, threshold: float = 1.0
    ) -> Generator[Tuple[pd.Series, pd.Series], None, None]:
        """Generate activity pairs for a single variant target group.

        For each assay within the target, yields all compound pairs that
        differ in activity by at least the given threshold, respecting
        censoring relations.

        Args:
            group (pd.DataFrame): DataFrame for a single variant target.
            threshold (float): Minimum activity difference for a valid pair.

        Yields:
            Tuple[pd.Series, pd.Series]: Tuples of (higher_activity_row, lower_activity_row).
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
                    if difference < threshold:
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
                    if difference < 0:
                        continue
                    yield row_1, row_2
