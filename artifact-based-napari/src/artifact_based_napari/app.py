# %%
"""
Napari viewer for ViT D-map exploration.app
"""

import argparse
import glob
import math
import os
from typing import Dict

import napari
import numpy as np
import pyqtgraph as pg
import tifffile
from qtpy import QtCore, QtWidgets
from skimage import filters as skfilters

DEFAULT_COLORMAP = "inferno"

# ============================================================
# HELPERS
# ============================================================


def get_parser():
    parser = argparse.ArgumentParser(
        prog="Napari Artifact Viewer",
        description="Wrapper for Napari-based analysis code.",
    )
    parser.add_argument(
        "--folder",
        required=True,
        metavar="FOLDER",
        help="Path to artifact folder/directory, produced by `inference.py` with `--output artifact`.",
    )
    parser.add_argument(
        "--target",
        required=False,
        metavar="TARGET",
        default="D1",
        help="Output map to plot. See available maps in the artifact directory. Defaults to 'D1'.",
    )

    return parser


def otsu_mask(image_2d):
    """Return boolean mask from Otsu threshold on Gaussian-smoothed image."""
    smoothed = skfilters.gaussian(image_2d.astype(np.float32))
    vmin, vmax = smoothed.min(), smoothed.max()
    if vmax == vmin:
        return np.ones_like(image_2d, dtype=bool)
    norm = (smoothed - vmin) / (vmax - vmin)
    thresh_norm = skfilters.threshold_otsu(norm)
    thresh = thresh_norm * (vmax - vmin) + vmin
    return image_2d > thresh


def geo_mean(x):
    x = np.asarray(x, dtype=float)
    x = x[~(np.isnan(x) | (x <= 0))]
    if len(x) == 0:
        return np.nan
    return float(np.exp(np.mean(np.log(x))))


def geo_std_factor(x):
    x = np.asarray(x, dtype=float)
    x = x[~(np.isnan(x) | (x <= 0))]
    if len(x) < 2:
        return 1.0
    return float(np.exp(np.std(np.log(x))))


def validate_artifact_folder(artifact_folder: str, target: str):
    raw_folder = os.path.join(artifact_folder, "raws")
    if not os.path.exists(raw_folder):
        raise ValueError(f"Artifact folder format invalid. Could not find {raw_folder}")

    global_avg_path = os.path.join(raw_folder, "global_avg.tif")
    if not os.path.exists(global_avg_path):
        raise ValueError(
            f"Artifact folder format invalid. Could not find {global_avg_path}"
        )

    window_means_path = os.path.join(raw_folder, "window_means.tif")
    if not os.path.exists(window_means_path):
        raise ValueError(
            f"Artifact folder format invalid. Could not find {window_means_path}"
        )

    output_map_folder = os.path.join(artifact_folder, "output_maps")
    if not os.path.exists(output_map_folder):
        raise ValueError(
            f"Artifact folder format invalid. Could not find {output_map_folder}"
        )

    output_maps = [
        f for f in os.listdir(output_map_folder) if f.endswith(f"_{target}.tif")
    ]
    if len(output_maps) != 1:
        raise RuntimeError(
            f"Could not find target map for `--target {target}`, available maps: {output_maps}"
        )

    if len(os.listdir(output_map_folder)) == 0:
        raise ValueError(
            f"Artifact folder format invalid. {output_map_folder} is empty."
        )


def load_data(artifact_folder: str, target: str) -> Dict[str, np.ndarray]:
    print("Loading data...")
    raw_folder = os.path.join(artifact_folder, "raws")
    output_map_folder = os.path.join(artifact_folder, "output_maps")

    global_avg = tifffile.imread(os.path.join(raw_folder, "global_avg.tif"))
    print(f"Global avg: {global_avg.shape}")
    raw_means = tifffile.imread(os.path.join(raw_folder, "window_means.tif"))
    print(f"Raw means: {raw_means.shape}")

    output_files = glob.glob(os.path.join(output_map_folder, f"*_{target}.tif"))
    if len(output_files) != 1:
        raise FileNotFoundError(
            f"Expected exactly one _{target}.tif in output_maps, found {len(output_files)}"
        )
    output_map = tifffile.imread(output_files[0])
    print(f"Model {target}: {output_map.shape}")

    if output_map.shape != raw_means.shape:
        raise RuntimeError(
            f"Model output map shape {output_map.shape} is not equal to the window shape {raw_means.shape}."
        )

    return {
        "raw_means": raw_means,
        "global_avg": global_avg,
        f"output_{target}": output_map,
    }


# ============================================================
# CUSTOM AXIS FORMATTER FOR CLEAN TICKS
# ============================================================


class SmartAxisItem(pg.AxisItem):
    """AxisItem that formats log-transformed or linear data cleanly."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_log_mode = True

    def tickStrings(self, values, scale, spacing):
        strings = []
        for val in values:
            if self.is_log_mode:
                # val is log10(x)
                try:
                    natural_val = 10**val if val < 300 else float("inf")
                except OverflowError:
                    natural_val = float("inf")

                natural_val = 10**val
                if natural_val == 0:
                    strings.append("0")
                elif 0.01 <= natural_val <= 1000:
                    strings.append(f"{natural_val:.4g}")
                else:
                    # e.g., 1e-4
                    exp = int(math.floor(val))
                    strings.append(
                        f"10^{exp}" if np.isclose(val, exp) else f"{natural_val:.1e}"
                    )
            else:
                # Linear format without excessive decimals
                strings.append(f"{val:.4g}")
        return strings


# ============================================================
# NAPARI VIEWER
# ============================================================


def build_viewer(
    data: Dict[str, np.ndarray],
    target: str,
) -> napari.Viewer:
    viewer = napari.Viewer(title="Model output map Viewer")

    raw_means = data["raw_means"]
    model_output = data[f"output_{target}"]

    # Layers
    raw_layer = viewer.add_image(raw_means, name="Raw (mean proj.)", colormap="gray")
    model_layer = viewer.add_image(
        model_output, name=f"ViT {target}", colormap=DEFAULT_COLORMAP
    )
    shapes_layer = viewer.add_shapes(
        name="ROI", edge_color="yellow", face_color="transparent"
    )

    # Building histogram_widget and linking
    hist_widget = HistogramWidget(
        viewer=viewer,
        data=data,
        target=target,
        layers={
            "raw_layer": raw_layer,
            "model_layer": model_layer,
            "shapes_layer": shapes_layer,
        },
    )
    viewer.window.add_dock_widget(hist_widget, area="right", name="Histogram")

    viewer.dims.events.current_step.connect(lambda _: hist_widget.request_update())
    shapes_layer.events.data.connect(lambda _: hist_widget.request_update_debounced())

    hist_widget.update_histogram()

    viewer.dims.set_current_step(0, 0)
    viewer.layers.selection.active = model_layer
    return viewer


class HistogramWidget(QtWidgets.QWidget):
    def __init__(
        self,
        viewer: napari.Viewer,
        data: Dict[str, np.ndarray],
        target: str,
        layers: Dict[str, napari.layers.Image],
        parent=None,
    ):
        super().__init__(parent)
        self.setMinimumWidth(420)

        self.viewer = viewer
        self.raw_layer = layers["raw_layer"]
        self.model_layer = layers["model_layer"]
        self.shapes_layer = layers["shapes_layer"]

        self.global_mask = None
        self.per_frame_masks = {}

        self.data = data
        self.target = target
        self.model_output = data[f"output_{target}"].copy()
        self.n_frames = self.model_output.shape[0]

        # Dataset-level bounds for fixed-axis mode
        valid_global = self.model_output[
            ~np.isnan(self.model_output) & (self.model_output > 0)
        ]
        if len(valid_global) > 0:
            self.global_min = float(np.percentile(valid_global, 0.05))
            self.global_max = float(np.percentile(valid_global, 99.95))
        else:
            self.global_min, self.global_max = 1e-4, 1e2

        self.split_nat = None
        self._cached_roi_mask = None

        # --- pyqtgraph Configuration ---
        pg.setConfigOption("background", "#262930")
        pg.setConfigOption("foreground", "#d8d8d8")
        pg.setConfigOptions(antialias=True)

        self.bottom_axis = SmartAxisItem(orientation="bottom")
        self.plot_widget = pg.PlotWidget(axisItems={"bottom": self.bottom_axis})
        self.plot_widget.setLabel(
            "bottom", "D (µm²/s)" if self.target == "D1" else self.target
        )
        self.plot_widget.setLabel("left", "Count")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.legend = self.plot_widget.addLegend(offset=(10, 10))

        # Persistent plot items (stepMode=True expects bin edges where len(x) == len(y) + 1)
        self.hist_all = self.plot_widget.plot(
            stepMode=True,
            fillLevel=0,
            brush=(150, 150, 150, 80),
            pen=(150, 150, 150, 180),
            name="All",
        )
        self.hist_slow = self.plot_widget.plot(
            stepMode=True,
            fillLevel=0,
            brush=(31, 119, 180, 130),
            pen=(31, 119, 180, 255),
            # name="Slow",  # Added to legend manually when needed
        )
        self.hist_fast = self.plot_widget.plot(
            stepMode=True,
            fillLevel=0,
            brush=(214, 39, 40, 130),
            pen=(214, 39, 40, 255),
            # name="Fast",  # Added to legend manually when needed
        )

        self._slow_in_legend = False
        self._fast_in_legend = False

        # Indicator lines
        self.line_mean = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(color=(200, 200, 200), style=QtCore.Qt.DashLine, width=1.5),
        )
        self.line_split = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(color=(210, 70, 230), style=QtCore.Qt.DotLine, width=2.0),
        )
        self.line_slow = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(color=(31, 119, 180), style=QtCore.Qt.DashLine, width=1.2),
        )
        self.line_fast = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(color=(214, 39, 40), style=QtCore.Qt.DashLine, width=1.2),
        )

        self.plot_widget.addItem(self.line_mean)
        self.plot_widget.addItem(self.line_split)
        self.plot_widget.addItem(self.line_slow)
        self.plot_widget.addItem(self.line_fast)

        # --- Controls ---
        self.cb_log = QtWidgets.QCheckBox("Log-scale x-axis")
        self.cb_log.setChecked(True)

        self.cb_fixed_x = QtWidgets.QCheckBox("Lock X range to dataset")
        self.cb_fixed_x.setChecked(True)

        self.cb_otsu = QtWidgets.QCheckBox("Otsu background mask")
        self.cb_otsu.setChecked(False)

        self.cb_global = QtWidgets.QCheckBox("Use global avg for Otsu")
        self.cb_global.setChecked(False)

        self.cb_split = QtWidgets.QCheckBox("Otsu log-space split (slow/fast)")
        self.cb_split.setChecked(False)

        self.clip_label = QtWidgets.QLabel("Clip above (0 = none):")
        self.clip_spin = QtWidgets.QDoubleSpinBox()
        self.clip_spin.setRange(0.0, 1e6)
        self.clip_spin.setValue(0.0)
        self.clip_spin.setDecimals(4)

        # --- Stats label ---
        self.stats_label = QtWidgets.QLabel("Draw an ROI and toggle options…")
        self.stats_label.setWordWrap(True)

        # --- Layout ---
        ctrl_layout = QtWidgets.QVBoxLayout()
        toggles_row = QtWidgets.QHBoxLayout()
        toggles_row.addWidget(self.cb_log)
        toggles_row.addWidget(self.cb_fixed_x)
        ctrl_layout.addLayout(toggles_row)
        ctrl_layout.addWidget(self.cb_otsu)
        ctrl_layout.addWidget(self.cb_global)
        ctrl_layout.addWidget(self.cb_split)
        clip_row = QtWidgets.QHBoxLayout()
        clip_row.addWidget(self.clip_label)
        clip_row.addWidget(self.clip_spin)
        ctrl_layout.addLayout(clip_row)
        ctrl_layout.addWidget(self.stats_label)
        ctrl_layout.addStretch()

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.plot_widget, stretch=1)
        layout.addLayout(ctrl_layout, stretch=0)

        # --- Debounce timer for ROI changes ---
        self._debounce = QtCore.QTimer()
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(80)
        self._debounce.timeout.connect(self.update_histogram)

        # --- Wire signals ---
        self.cb_log.toggled.connect(self.update_histogram)
        self.cb_fixed_x.toggled.connect(self.update_histogram)
        self.cb_otsu.toggled.connect(self._on_otsu_toggled)
        self.cb_global.toggled.connect(self.update_histogram)
        self.cb_split.toggled.connect(self.update_histogram)
        self.clip_spin.valueChanged.connect(self.update_histogram)

    def _on_otsu_toggled(self, checked):
        self.cb_global.setEnabled(checked)
        self.update_histogram()

    def _get_active_mask(self, frame_idx: int) -> np.ndarray | None:
        """Fetch or compute Otsu background mask on-demand."""
        if not self.cb_otsu.isChecked():
            return None

        if self.cb_global.isChecked():
            if self.global_mask is None:
                self.global_mask = otsu_mask(self.data["global_avg"])
            return self.global_mask
        else:
            if frame_idx not in self.per_frame_masks:
                self.per_frame_masks[frame_idx] = otsu_mask(
                    self.data["raw_means"][frame_idx]
                )
            return self.per_frame_masks[frame_idx]

    def update_roi_mask(self):
        """Update cached ROI mask only when shapes are drawn/modified."""
        if len(self.shapes_layer.data) > 0:
            frame_shape = (self.model_output.shape[1], self.model_output.shape[2])
            masks = self.shapes_layer.to_masks(mask_shape=frame_shape)
            if len(masks) > 0:
                self._cached_roi_mask = np.logical_or.reduce(masks)
            else:
                self._cached_roi_mask = None
        else:
            self._cached_roi_mask = None

    def request_update(self):
        """Frame change — immediate."""
        self.update_histogram()

    def request_update_debounced(self):
        """ROI change — update mask cache then trigger debounced histogram update."""
        self.update_roi_mask()
        self._debounce.start()

    def _update_display(self, active_mask: np.ndarray | None):
        """Update Napari layer view efficiently."""
        if active_mask is None:
            base = self.model_output
        elif active_mask.ndim == 2:
            base = np.where(active_mask, self.model_output, np.nan)
        else:
            base = np.where(active_mask, self.model_output, np.nan)

        if self.cb_split.isChecked() and self.split_nat is not None:
            vmin = np.nanmin(base)
            vmax = np.nanmax(base)
            vcenter = np.clip(self.split_nat, vmin + 1e-10, vmax - 1e-10)

            disp = np.full_like(base, np.nan, dtype=np.float32)
            ok = ~np.isnan(base)
            low = ok & (base <= vcenter)
            high = ok & (base > vcenter)
            denom_low = vcenter - vmin
            denom_high = vmax - vcenter

            if denom_low > 1e-15:
                disp[low] = 0.5 * (base[low] - vmin) / denom_low
            if denom_high > 1e-15:
                disp[high] = 0.5 + 0.5 * (base[high] - vcenter) / denom_high

            self.model_layer.data = disp
            self.model_layer.colormap = "coolwarm"
            self.model_layer.contrast_limits = (0.0, 1.0)
        else:
            self.model_layer.data = base
            if self.model_layer.colormap.name == "coolwarm":
                self.model_layer.colormap = DEFAULT_COLORMAP
            self.model_layer.reset_contrast_limits()

    def update_histogram(self):
        """Main update: extract values, compute split, plot histogram, update display."""
        frame_idx = min(self.viewer.dims.current_step[0], self.n_frames - 1)
        self.plot_widget.setTitle(f"Frame {frame_idx}")

        active_mask = self._get_active_mask(frame_idx)
        model_frame = self.model_output[frame_idx]
        valid_mask = ~np.isnan(model_frame) & (model_frame > 0)

        clip_val = self.clip_spin.value()
        if clip_val > 0:
            valid_mask &= model_frame <= clip_val

        if active_mask is not None:
            bg_mask = active_mask if active_mask.ndim == 2 else active_mask[frame_idx]
            valid_mask &= bg_mask

        if self._cached_roi_mask is not None:
            valid_mask &= self._cached_roi_mask

        model_valid_pos = model_frame[valid_mask]

        # Reset line items visibility
        self.line_mean.setVisible(False)
        self.line_split.setVisible(False)
        self.line_slow.setVisible(False)
        self.line_fast.setVisible(False)

        if len(model_valid_pos) == 0:
            self.hist_all.clear()
            self.hist_slow.clear()
            self.hist_fast.clear()
            if self._slow_in_legend:
                self.legend.removeItem(self.hist_slow)
                self._slow_in_legend = False
            if self._fast_in_legend:
                self.legend.removeItem(self.hist_fast)
                self._fast_in_legend = False
            self.stats_label.setText("No valid pixels in selection.")
            self._update_display(active_mask)
            return

        # Split Otsu (calculated on natural log)
        self.split_nat = None
        slow_d, fast_d = np.array([]), np.array([])
        if self.cb_split.isChecked() and len(model_valid_pos) >= 2:
            log_vals = np.log(model_valid_pos)
            try:
                split_log = skfilters.threshold_otsu(log_vals)
                self.split_nat = float(np.exp(split_log))
                slow_d = model_valid_pos[log_vals <= split_log]
                fast_d = model_valid_pos[log_vals > split_log]
            except (ValueError, TypeError):
                self.split_nat = None

        # Coordinates configuration: use explicit linear or log10 space
        use_log = self.cb_log.isChecked()
        self.bottom_axis.is_log_mode = use_log

        # Compute plot values in coordinate space
        plot_vals = np.log10(model_valid_pos) if use_log else model_valid_pos

        # Range and binning
        if self.cb_fixed_x.isChecked():
            x_min = self.global_min
            x_max = min(self.global_max, clip_val) if clip_val > 0 else self.global_max
            x_min_plot = np.log10(x_min) if use_log else x_min
            x_max_plot = np.log10(x_max) if use_log else x_max
        else:
            x_min_plot = plot_vals.min()
            x_max_plot = plot_vals.max()

        if x_min_plot >= x_max_plot:
            x_max_plot = x_min_plot + 1.0

        bins = np.linspace(x_min_plot, x_max_plot, 51)

        # Plot All Histogram
        y_all, _ = np.histogram(plot_vals, bins=bins)
        self.hist_all.setData(x=bins, y=y_all)
        self.hist_all.setVisible(True)

        # Plot Slow / Fast Sub-Histograms
        has_split = (
            self.cb_split.isChecked()
            and self.split_nat is not None
            and len(slow_d) > 0
            and len(fast_d) > 0
        )

        if has_split:
            slow_plot = np.log10(slow_d) if use_log else slow_d
            fast_plot = np.log10(fast_d) if use_log else fast_d
            y_slow, _ = np.histogram(slow_plot, bins=bins)
            y_fast, _ = np.histogram(fast_plot, bins=bins)

            self.hist_slow.setData(x=bins, y=y_slow)
            self.hist_fast.setData(x=bins, y=y_fast)
            self.hist_slow.setVisible(True)
            self.hist_fast.setVisible(True)

            # --- Add to Legend if not already present ---
            if not self._slow_in_legend:
                self.legend.addItem(self.hist_slow, name="Slow")
                self._slow_in_legend = True
            if not self._fast_in_legend:
                self.legend.addItem(self.hist_fast, name="Fast")
                self._fast_in_legend = True

            # Indicator lines in coordinate space
            split_x = np.log10(self.split_nat) if use_log else self.split_nat
            self.line_split.setValue(split_x)
            self.line_split.setVisible(True)

            gm_slow = geo_mean(slow_d)
            gm_fast = geo_mean(fast_d)
            self.line_slow.setValue(np.log10(gm_slow) if use_log else gm_slow)
            self.line_slow.setVisible(True)
            self.line_fast.setValue(np.log10(gm_fast) if use_log else gm_fast)
            self.line_fast.setVisible(True)
        else:
            self.hist_slow.clear()
            self.hist_fast.clear()

            # --- Remove from Legend when split is disabled/invalid ---
            if self._slow_in_legend:
                self.legend.removeItem(self.hist_slow)
                self._slow_in_legend = False
            if self._fast_in_legend:
                self.legend.removeItem(self.hist_fast)
                self._fast_in_legend = False

        # Overall geometric mean line
        gm_vit = geo_mean(model_valid_pos)
        gsf_vit = geo_std_factor(model_valid_pos)
        self.line_mean.setValue(np.log10(gm_vit) if use_log else gm_vit)
        self.line_mean.setVisible(True)

        # View Range management
        if self.cb_fixed_x.isChecked():
            pad = 0.03 * (x_max_plot - x_min_plot)
            self.plot_widget.setXRange(x_min_plot - pad, x_max_plot + pad, padding=0)
            self.plot_widget.enableAutoRange(x=False, y=True)
        else:
            self.plot_widget.enableAutoRange(x=True, y=True)

        # Stats text
        lines = [
            f"ViT: µ_g = {gm_vit:.4f} ×/÷ {gsf_vit:.3f}  (n={len(model_valid_pos)})"
        ]
        if self.split_nat is not None:
            if len(slow_d) > 0:
                lines.append(
                    f"Slow: µ_g = {geo_mean(slow_d):.4f} ×/÷ {geo_std_factor(slow_d):.3f}  (n={len(slow_d)})"
                )
            if len(fast_d) > 0:
                lines.append(
                    f"Fast: µ_g = {geo_mean(fast_d):.4f} ×/÷ {geo_std_factor(fast_d):.3f}  (n={len(fast_d)})"
                )
        self.stats_label.setText("\n".join(lines))

        self._update_display(active_mask)


# ============================================================
# WIRE EVERYTHING
# ============================================================
def run():
    args = get_parser().parse_args()
    artifact_folder = args.folder
    target = args.target

    validate_artifact_folder(artifact_folder, target)

    data = load_data(artifact_folder, target)
    viewer = build_viewer(data, target)

    print(
        "\nReady. Draw an ROI (rectangle/polygon tool on the left panel) and explore."
    )
    napari.run()
