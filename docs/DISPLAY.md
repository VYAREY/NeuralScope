# Customize the dashboard

[Home](../README.md) · [Connect a model](PYTORCH.md) · [Lab](LAB.md) · [Browser access](ACCESS.md)

## Choose a layout

**Panels → Overview** restores the starting selection for this kind of run. **All** follows all available panels, including new metrics as they arrive. **Training** emphasizes performance and optimization, **Resources** shows available hardware and timing fields, and **Loss only** keeps a single loss curve. A preset can only show data supplied by the current run.

| Panels | Display |
|---|---|
| ![Panel selection with width, order and isolation controls](images/panels.png) | ![The sliders menu showing smoothing, colors and rendering options](images/display.png) |

1. Toggle the checkboxes, choose widths in columns and use the arrows to reorder. The grid fills gaps, so changing a width can move other cards.
2. Use the square in the list to keep one panel. The square in a panel header temporarily expands it. Press **Esc** or **Restore panels** to return.
3. Enter a name and click **Save**. Recall it under **My layout**. Clear **Show timeline** to make more room. Browser storage is local to the device and origin. A different port, browser profile or screen-size category can use a separate layout.
4. To reduce measurement overhead, change what your Python monitor captures. Hiding a panel only changes the display.

## Style gallery

Click the sliders icon in the top bar. Under **Palette**, choose a preset or edit the positive, negative and background swatches. The palette changes immediately. **Reset** restores all display defaults. The screenshots use the same snapshot at step 352.

| Red & Silver · 4×4 dithering | Phosphor · Smooth |
|---|---|
| ![Red and silver dotted network on charcoal](images/red-silver.png) | ![Green and amber smooth network](images/phosphor.png) |
| **Sakura · Pixel** | **Ice · 4×4 dithering** |
| ![Pink and mint network with pixel steps](images/sakura.png) | ![Cyan and violet dithered network](images/ice.png) |

Palette and rendering are independent. **4×4 dithering** uses a repeating dot pattern to encode intensity. **Smooth** draws continuous edges. **Pixel** draws stepped edges. Tune pixel size, node size, line width and brightness. Choose circular or square nodes, toggle the grid or isolate the edges of a selected node.

The default red and silver encode positive and negative values on the graph. The decision map uses the same colors for classes 0 and 1. In the transformer Lab, color highlights the selected path. Line width there represents attention.

## Read the graph

- **Weights** shows the current parameters. **Gradients** shows the derivatives captured before the update. **Δ weights** shows the actual change. **Activations** shows the source activation times the weight on each edge.
- Click a neuron, edge or matrix cell. Matrix rows are destination neurons and columns are sources. **Selection history** follows the selected value over time.
- The **Threshold** slider hides edges below a fraction of the largest magnitude. The underlying mask is unchanged. For the spiral demo, **New run → Connections** chooses Dynamic or Dense. Restart clears the current history.
- Dynamic mode uses 48 of 80 hidden-to-hidden edges. Every 32 steps the demo replaces one weak edge in each of three randomly chosen destination rows. New edges start at zero weight. Dense mode keeps all 116 edges. Biases are separate.
- On rewiring steps the gradient corresponds to the old mask. The displayed weights and mask include the update. Training loss uses the batch before the step. Validation loss and accuracy use the control set after the step.

## Read the charts

Hover over a curve to see its step and value. Select a point or drag the timeline to inspect history. **Compare** pins a reference snapshot. Move to another step and read the deltas on metric cards. Click the pinned button again to clear it. **Latest** returns to the newest data.

- EMA smoothing keeps the raw trace underneath. Choose Off, Light, Medium or Strong.
- Signed log applies sign(x) × log₁₀(1 + 10,000 × |x|). The chart can still show negative values.
- Show all snapshots or a 50, 200 or 500 snapshot window. The refresh rate limits UI polling. It does not change the capture interval in Python.
- The gradient alert threshold applies to runs that report a gradient norm. See **Events** for warnings and mask changes.

| Control | Action |
|---|---|
| Space | Play or pause a controllable demo or recording |
| ← / → | Step through snapshots. At the live edge, → can advance a controllable demo. |
| Scroll or + / − | Zoom the network graph |
| Drag on the graph | Pan |
| F | Fit the network graph |
| Esc | Close a dialog or leave a temporarily expanded panel |

## Export

The download icon offers metrics as CSV, the selected snapshot as JSON, history as JSON, or an interactive HTML recording. CSV and history JSON use the snapshots currently held by the viewer. An HTML recording embeds its data for offline playback. Exported data can include hidden fields, examples and weights. Connection keys are excluded. Review exports before sharing them. Use your training framework to save resumable checkpoints.
