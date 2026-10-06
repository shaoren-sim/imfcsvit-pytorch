**Note:** This viewer is an optional companion to the ImFCSViT codebase. It is intended for interactive exploration of inference outputs and is not required for training or headless inference.

# Quickstart
1. **Install `uv`:** [astral.sh/uv](https://docs.astral.sh/uv/)
2. **Launch single artifact:**
   ```bash
   uv run artifact-viewer --folder path/to/artifact_Cell1 --target D1
   ```
3. **Batch review all artifacts in a folder:**
   * Linux / macOS: `bash ./view_all_artifacts.sh path/to/folder D1`
   * Windows (PowerShell): `.\view_all_artifacts.ps1 -ParentDir "path\to\folder" -Target "D1"`

# Instructions and Explanations
## Step 1: Install `uv`
[`uv`](https://docs.astral.sh/uv) is a modern way of packaging and distributing Python programs, and it is the recommended way to run this code.

Follow the installation instructions on [https://docs.astral.sh/uv/getting-started/installation/#installation-methods](https://docs.astral.sh/uv/getting-started/installation/#installation-methods) to setup `uv` on your system.

`uv` will handle the installation of dependencies, saving time on environment setup.

## Step 2: Execute the `napari` viewer
> **Note** You must be in the `artifact-based-napari` folder for this to execute! Use the `cd` ("[C]hange [D]irectory") command in your terminal.

The most basic use case for this program is to view a single "artifact" folder. You can do this simply by running the following command:

```shell
uv run artifact-viewer --folder path/to/artifact/folder
```

> **Note** If you are on Windows, the path separator is a backwards slash "\"!

The artifact folder (*i.e.*, the product of an inference script) having the following format:
```
├── raws/
│   ├── global_avg.tif
│   └── window_means.tif
└── output_maps/
    └── <filename>_<target>.tif
```

The first time you run this command, `uv` will install the dependencies (*i.e.*, the libraries we will use for visualization and data processing).

Once the installation is successful, `napari` will start with the output maps and corresponding raw file loaded.

![](./assets/00_napari_startup.png)

## Step 3: Data Analysis
`napari` workflows differ from person to person, so this section describes one common analysis methodology. Adapt as necessary depending on your needs.

This is a summary:

1. Check raw file to see if background thresholding is required.
1. Tweak gamma to mitigate extreme `D` values.
1. If required, do a mean/median projection of the D-maps to integrate out noise.

Each step will be detailed below. Note that all steps are optional, and should be only done as required.

## Step 3A: Background Thresholding
To check if background thresholding is required, you can simply hide the ViT model output layer using the **eye icon** on the corresponding layer.

![](./assets/01_napari_hide_layer.png)

This will temporarily hide the D map, and show the underlying raw average image.

![](./assets/02_napari_hidden_d_layer.png)

In this specific example, we can see that there is the presence of on and off-cell regions. To mitigate human bias, we provide an automatic Otsu-based thresholding method on the bottom right, below the histogram.

![](./assets/03_napari_otsu_toggle.png)

Once you hit this button, you should see the histogram shift, reflecting the D-map being masked by the automated Otsu thresholding.

If you now unhide the D-map layer, you will see the high off-cell regions being excluded.

![](./assets/04_napari_post_otsu_d.png)

 > **Note** By default, Otsu-thresholding is applied on a frame-by-frame basis, or more specifically **using the average projection of every 2500 frames**. If you want a constant mask, you can toggle the *Use global avg for Otsu* checkbox beneath the Otsu toggle, which uses the global average projection across all frames instead.

## Step 3B: Rudimentary Data Analysis

The current visualization is extremely noisy, and does not show much in terms of structure. As the vision transformers produce maps for every set of 2500 frames, this means that we have a D-video, as opposed to a single map.

`napari`, much like ImageJ, allows you to scrub through the individual frames of the parameter maps, which you can do via the scrollbar on the bottom of the map visualization.

![](./assets/05_napari_scroller.png)

The histogram of parameter values also updates to reflect the changes of which frame you are looking at.

Also, much like ImageJ, by hovering your mouse cursor over individual pixels, you can see the corresponding pixel coordinates and parameter value on the bottom left of `napari`.

## Step 3C: Colorbar Compression
Currently, the D maps contain extreme values, making it hard to see structure. Fortunately, `napari` contains the functionality to change the colorbar scaling.

The option we are looking for specifically is **Gamma**, which you can find in the upper-left menu.

![](./assets/06_napari_gamma.png)

This effectively changes the slope of the colorbar scaling. You can hit the histogram button to see the effect directly.

![](./assets/07_napari_gamma_hist.png)

Here, we lower the gamma values so the colorbar scales with a power-law scaling, reducing the impact of outlier values, and thus giving us a more clear view of the different diffusion coefficient values.

## Step 3D: Mean/Median Projection (Recommended for 1x1 Models)

In this current example, we are visualizing the outputs of the 1x1 model, which do not seem to show any consistent structure. Our current understanding is that the single pixel models lack data, and are highly susceptible to noise.

One simple way to mitigate this is to do a mean- or median-projection of the D maps, which can be done by right-clicking the D-map layer.

![](./assets/08_mean_proj.png)

> **Note** Statistically, since the values are log-normally distributed for this example, the statistically correct projection is a geometric mean projection. However, this is not supported in `napari`. Median projections are a reasonable substitute, but with just ~20 points per pixel, it is rather noisy.

Now, we observe the presence of fast and slow regions.

![](./assets/09_mean_proj.png)

And by comparing this against the raw file:

![](./assets/10_raw_file.png)

We see correspondence between the ViT maps and the raw files.

> **Note** The histogram display does not reflect the mean projected D maps (as it is wired to the unaveraged D map layer). For more in depth analysis of the mean projected maps, you can save them by using "File -> Save Selected Layers" and using the resulting TIFF file in your analysis program of choice.

## Step 3E: Region Analysis
While automated Otsu thresholding removes human bias, it is not perfect. Thus, we include the ability to define specific ROIs, and have the histogram be updated accordingly.

In the example below, we use the ROI tools to draw a custom ROI, and the histogram updates accordingly.

![](./assets/11_custom_roi.png)

Note that on the bottom right, the histogram always reports the geometric mean and geometric standard deviation, which is the robust statistical measure for log-distributed values.

## Step 4: Cleanup
Once you are done with analysis, simply close the window, and the executing program will handle all the required cleanup and teardown.

# Additional Features
## Alternative Output Maps
By default, the code plots the diffusion coefficient (`D1`) maps. However, the ViT produces 4 maps:

- `D1`: Diffusion Coefficient
- `NO_OF_PARTICLES`: Total number of particles in the 15x15 pixel training simulations.
- `CPS`: Photon counts per-second per-particle in the simulations.
- `PSF_SIGMA_0`: PSF calibration factor.

> **Note** For `NO_OF_PARTICLES`, converting it to particle density as per the publication simply involves dividing it by the total simulation area size, in this case, 225.

To view the different maps, simply pass in the `--target` command line flag with the corresponding identified.

For example, to view the CPS map of this specific artifact:
```
uv run artifact-viewer --folder path/to/artifact/folder --target CPS
```


## Two-population Isolation (Fast vs Slow)
In certain samples, there might be the existence of fast and slow subpopulations. To handle this, as per the publication, we provide a toggle to handle this separation through Otsu-thresholding of the log-space D values.

We only observe this with 3x3 models, and this is an example of the cell from the publication.

Here, the log-space D histogram (after [background removal](#step-3a:-background-thresholding)) clearly shows a bimodal distribution.

![](./assets/13_publication_two_peak_cell.png)

By then toggling the **Otsu log-space split (slow/fast)** option, the histogram will be split through Otsu's method, and the color map will shift to a two-sloped colormap centered around the Otsu split point. Fast components are colored red, and slow components blue.

![](./assets/14_publication_two_peak_split.png)

Here, we observe the presence of slow sub populations in blue. And as the fast component (see bottom right) matches the standard FCS-based fitting, we have confidence that these are not just spurious correlations.

> **Note** While this method was designed for diffusion coefficients (*i.e.*, `--target D1`), there is nothing stopping you from doing this with other parameters. Just know that Otsu is a non-parametric method that only assumes that there are 2 underlying distributions, so it should be applied as necessary, rather than being a default.

## Batch Analysis of Multiple Artifacts
Analyzing individual artifacts can become tedious when you have dozens to review. To streamline this, the repository includes wrapper scripts that load the next artifact as soon as you close the current window.

Assuming you have a folder of artifacts, use the appropriate script for your operating system:

Assuming we have a folder of artifacts, we can use the following script (Unix and Powershell variants provided) to automatically load the next artifact once we close the current window.

```bash
# Linux and MacOS
bash ./view_all_artifacts.sh path/to/folder/of/artifacts D1
```

```powershell
# Windows Powershell
.\view_all_artifacts.ps1 -ParentDir "C:\path\to\folder\of\artifacts" -Target "D1"
```

# Inference
The `napari` viewer relies on the artifacts produced by a trained model. Artifacts can be generated using either the PyTorch-based `inference.py` script (with `--output-format artifact`) or the standalone ONNX inference tool in the [`onnx-inference/`](onnx-inference/) folder. Please refer to the corresponding `README.md` for instructions.
