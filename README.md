# NeuralScope

Watch a neural network train, select a connection, and follow its weight, gradient and update across steps. Attach the monitor to a PyTorch training loop, or start with the two examples that run entirely in your browser.

**[Connect PyTorch](docs/PYTORCH.md)** · **[Controls and styles](docs/DISPLAY.md)** · **[Browser and phone access](docs/ACCESS.md)** · **[Lab experiments](docs/LAB.md)**

![Spiral classifier at step 352. The inspector shows the gradient and weight change of an edge removed by the mask.](docs/images/overview.png)

*Step 352 in the browser demo. The selected edge now has a weight of zero. The inspector still shows the gradient from before the update and the change that removed the edge.*

## Try it in a minute

Download the repository with **Code → Download ZIP** and extract it. Keep the files together. Open **Start.html** in a desktop browser. Training starts immediately without Python, a server or a dataset download. GitHub’s file view shows the source code. Open the extracted file on your computer to run it.

1. Click a line between two neurons. Switch between **Weights**, **Gradients**, **Δ weights** and **Activations**. In the last view an edge shows the source activation times its weight.
2. Click a point on the **Decision map**. Watch how a different input changes the activations. Drag the network to pan, scroll to zoom, and press **F** to fit.
3. At step 32, click **±3 edges**. Choose an entry to inspect the moment an edge was enabled or disabled. Click **Latest** to return to the newest snapshot.
4. Open **Panels → Loss only** to keep one chart, or **Panels → All** for every available panel. Click the sliders icon to change the palette and rendering.
5. Click **Lab** above the graph to open the recorded transformer and CNN. If the browser blocks the new tab, open **Lab.html** directly.

## Choose a run

Run commands from the directory containing this README. Windows users can substitute `py -3` for `python3`.

| Goal | Start here | What happens |
|---|---|---|
| Train a small classifier offline | Open `Start.html` | JavaScript trains an MLP from scratch on two spirals. |
| Explore a transformer and a CNN offline | Open `Lab.html` | Inspect 49 recorded snapshots and recompute predictions locally. |
| Watch the spiral demo from a phone | `python3 app/train.py` | Python trains the MLP and a C++ server opens the viewer. |
| Run a fresh Lab experiment | `python3 app/lab.py` | With PyTorch and NumPy, both models train on CPU. Otherwise the server replays the bundled recording. |
| Inspect PyTorch modules and optimizer state | `python3 app/project_example.py` | A CNN sends sampled input, output, gradient and update tensors. |
| See every edge of a small PyTorch MLP | `python3 app/torch_example.py` | A two-class classifier sends weights and a fixed input probe. |

**Windows** launchers are `Start.bat` and `Lab.bat`. On **macOS**, use `Start.command` or `Lab.command`, or run the commands above. Python demos require Python 3.9+ and a browser. Use an environment with PyTorch 2.x and NumPy for the PyTorch examples. For a CPU trial in an empty virtual environment, run `python3 -m pip install torch numpy`. If your training environment already has PyTorch, use that interpreter.

The local server opens a window or browser tab after the first snapshot. If it does not appear, open the **full URL printed in your terminal**, including the part after `#`. Keep the terminal open. Stop with **Ctrl+C**. For a phone, use the phone button in the desktop viewer and scan the separate read-only QR link. [Connection guide and troubleshooting](docs/ACCESS.md)

## Monitor your own model

Keep the entire `app/` directory together. Put it on the Python import path as shown in the [integration guide](docs/PYTORCH.md). For a training loop with an existing model, optimizer, loss function and data loader, wrap the loop once.

```python
from research import ResearchMonitor

model.train()
with ResearchMonitor(model, optimizer, every=10, values=False) as monitor:
    for x, y in loader:
        optimizer.zero_grad(set_to_none=True)
        predictions = model(x)
        loss = criterion(predictions, y)
        monitor.log(loss=loss)
        loss.backward()
        optimizer.step()
    monitor.wait()  # Optional. Keep the final history open until Ctrl+C.
```

The **PyTorch trace** panel opens on the first sampled optimizer step. Your script controls training. The timeline only changes which snapshot you inspect. Start with statistics, then use `values=True` on a small set of layers to see individual entries. Raw samples can contain private training data.

![A real PyTorch trace. BatchNorm2d output is selected, with 256 of 2,304 values captured.](docs/images/trace.png)

*This run uses [project_example.py](app/project_example.py). Select a call on the left, then choose a field such as `y`, `∇ weight` or `Δ weight`. Scroll inside the trace for its histogram and history.*

## Test a prediction in the Lab

At step 32, the toy transformer assigns **95.17%** to “tiles” after “cat jumps on”. Disable the edge from “cat” to “on” in the first head of block 1. The probability falls to **19.74%**. Change the block or the head and compare. This measures one intervention in a deliberately small corpus. Attention alone cannot establish what a model has learned.

![Attention paths and a before-and-after comparison for the selected edge in the transformer](docs/images/attention.png)

The [Lab walkthrough](docs/LAB.md) also covers rotary position embeddings, causal masks, convolution windows, finite differences and Adam updates. The recorded Lab uses its own models. A connected model sends its own measurements to the trace panel.

## What is included

- [Training bridge](app/neuralscope.py), [PyTorch probes](app/research.py), [C++17 server](app/server.cpp) and [browser viewer](app/viewer.html).
- [Display guide](docs/DISPLAY.md) with every palette, layout controls, chart settings, shortcuts and exports.
- [Build and test notes](docs/ACCESS.md#build-and-test) with platform support and limits. Bundled dependencies and their license notices live in [app/third_party](app/third_party).
