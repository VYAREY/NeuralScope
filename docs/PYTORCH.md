# Connect a training project

[Home](../README.md) · [Display](DISPLAY.md) · [Browser access](ACCESS.md) · [Lab](LAB.md)

## 1. Check the environment

Run these commands from the extracted NeuralScope folder using the interpreter that trains your model.

```sh
python3 -c "import torch, numpy; print(torch.__version__)"
python3 app/project_example.py
```

The example trains a CNN on synthetic 8×8 inputs. The first snapshot opens a local viewer. **PyTorch trace → Measurements** lists the calls. Select **1 · BatchNorm2d** and the **y** chip. You should see the shape, a scatter plot, a slice, a histogram and history as more steps arrive. Scroll inside the panel. Stop the example with Ctrl+C.

![The measurements panel showing the input and output relationship in BatchNorm2d](images/trace.png)

## 2. Make the bridge importable

Keep the entire `app` folder, including its binaries, HTML and third-party files. You can place the extracted folder next to your script.

```text
my-project/
  train_model.py
  NeuralScope/
    app/
      research.py
      neuralscope.py
      viewer.html
      bin/
      third_party/
      ...
```

Add the following near the top of `train_model.py`. If you store NeuralScope elsewhere, change the path to its `app` directory. In a notebook, use an absolute path because `__file__` may be undefined.

```python
from pathlib import Path
import sys

bridge = Path(__file__).resolve().parent / "NeuralScope" / "app"
sys.path.insert(0, str(bridge))
from research import ResearchMonitor
```

## 3. Wrap the training loop

Use your existing inputs, device transfers and loss. Keep the monitor outside the epoch loop so all steps belong to the same run. Call the module as `model(x)` so its hooks run.

```python
model.train()
with ResearchMonitor(model, optimizer, name="Classifier", every=10,
                     values=False, auto_open=True) as monitor:
    for epoch in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            monitor.log(loss=loss, epoch=epoch + 1)
            loss.backward()
            optimizer.step()
    monitor.wait()
```

Run `python3 train_model.py` normally, including from an IDE. NeuralScope launches the native server automatically. The first completed optimizer step and every tenth step after counting from 1 are sampled, giving 1, 10, 20 and so on. The viewer opens after the first successful upload. It may open as a separate app window. Use the complete terminal link for a browser tab. Set `auto_open=False` for terminal-only launch. Do not start `Start.html` to connect a project. That file runs its own demo.

Use `monitor.log` after forward and before the optimizer step. Each scalar becomes a chart. For classification you can log `acc=(logits.argmax(-1) == y).float().mean() * 100`. The built-in accuracy chart expects a percentage. Use **Panels → All** to see custom fields. Remove `monitor.wait()` if the process should exit immediately. Export before closing the server.

## 4. Choose how much to capture

| Need | Use |
|---|---|
| Shapes, sampled distributions, activation gradients, optimizer moments | `ResearchMonitor(model, optimizer, values=False)` |
| Individual sample values and element history | `ResearchMonitor(model, optimizer, values=True, include=("features.*", "classifier*"))` |
| Layer norms with lower extra memory | `TorchMonitor(model, optimizer, deltas=False)` with the explicit steps below |
| Every connection in a compatible small MLP | `TorchMonitor(..., graph_input=...)` |
| Just scalar metrics, including from a non-PyTorch loop | `Scope.log` |

Find patterns with `print([name for name, _ in model.named_modules()])`. The example above assumes those module names exist. A flat Sequential usually uses names like `0` and `2`. The root is called `model` by the probe. Exclusions win over inclusions.

| ResearchMonitor option | Default | Effect |
|---|---|---|
| `every` | 20 | Lower for more detail, higher for less overhead. The first step is always sampled. |
| `include`, `exclude` | `("*",)`, `()` | Case-sensitive module and probe name patterns. |
| `values` | False | Send individual FP32 samples in addition to summary statistics. |
| `sample` | 256 | Maximum elements per captured tensor, capped at 2,048. |
| `max_calls` | 36 | Maximum recorded calls per snapshot, capped at 128. Reused modules can appear several times. |
| `inputs`, `outputs`, `parameters`, `gradients` | True | Independently control automatic capture. Explicit probes supply their own fields. |
| `system` | True | Collect process metrics and available framework memory measurements. |
| `nvidia` | None | Set to a device index such as 0 for optional board metrics through nvidia-smi. |
| `auto` | True | Set False for manual step boundaries. |

**Read the timing correctly.** The trace measures CPU wall time around module calls. Asynchronous GPU work may finish later. Copies and summary calculations can synchronize the device and slow training. Snapshot processing is reported separately. Use a profiler for kernel timings.

**Read samples correctly.** The probe captures an initial slice, with at most 18,000 sampled elements across a snapshot. It records up to three input tensors, three output tensors, three direct parameters and two buffers per automatic call, subject to the budget. A large tensor can have anomalies outside that slice. Check capture omissions and queue drops. The three-slot publishing queue drops incoming snapshots when full. Sparse, complex and quantized tensors may have metadata only. Statistics can reveal private values even when raw samples are off.

## 5. Inspect a layer

Select the module in **Calls**. Repeated calls carry an occurrence number. Use the field buttons to compare the values below. The history matches the same name, occurrence and shape across snapshots. An activation index can belong to a different training sample at the next step.

| Field | When it is captured |
|---|---|
| `x`, `y` | Input and output of the forward call |
| `∇ y` | Incoming gradient during backpropagation |
| `weight`, `bias` | Parameter values before the update |
| `∇ weight` | Parameter gradient at optimizer entry |
| `Δ weight` | Updated weight minus the captured weight |
| `exp_avg`, `exp_avg_sq`, `momentum_buffer` | Available weight state after the optimizer step |
| `patch_in`, `patch_out` | Small aligned crops of the first image channel where supported |

### Functional operations such as RoPE

A leaf-module hook cannot see arbitrary intermediate variables inside a fused operation. For a block you control, pass a reference to `monitor.probe` into that block, for example `model.blocks[0].probe = monitor.probe` inside the monitor context. In its forward method insert these calls beside the existing calculations. Keep the real tensors in your computation graph and preserve the original pre-rotation values if your rotation is in-place.

```python
probe = getattr(self, "probe", None)
if probe is not None and probe.active:
    probe.rope("block0.rope", q_before, k_before, q_after, k_after)
    probe.attention("block0.attention", scores, probabilities, mask)
    probe.tap("block0.residual", "Residual", x=skip, y=merged)
```

Use `values=True` and include the probe names in any filters. RoPE expects interleaved pairs in [batch, head, token, dimension]. Attention expects [batch, head, query, key] and a mask where True means blocked. The viewer needs complete vectors or matrices in the sample for the special diagrams. For long contexts, supply a small, clearly named slice. Its row sums can be below one if keys were omitted. Avoid materializing a full attention matrix just to visualize it. See [the working transformer](../app/models_lab.py).

### Explicit boundaries and the MLP graph

For manual research capture pass `auto=False` and call `monitor.begin()` before forward, `monitor.before_step()` after backward, then `optimizer.step()` followed by `monitor.end(loss=loss)`. For the full MLP graph use the separate monitor below, which always uses explicit boundaries.

```python
from neuralscope import TorchMonitor

with TorchMonitor(model, optimizer, every=2, graph_input=[0.4, -0.7]) as monitor:
    for x, y in loader:
        monitor.begin()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        monitor.before_step()
        optimizer.step()
        monitor.end(loss, batch_size=len(x))
    monitor.wait()
```

The fixed input vector must match your input width. It probes the updated network independently of the batch. The graph accepts a flat `nn.Sequential` with 1–7 biased Linear layers up to width 32, no shared weights, and optional ReLU, Tanh, Sigmoid, Identity or GELU. Omit `graph_input` for other architectures. The graph needs deltas. Tracking full deltas clones parameters before sampled steps and can be expensive. For large networks start with `deltas=False` and no graph. Run [torch_example.py](../app/torch_example.py) for a complete example.

### Scalars from any Python trainer

```python
from neuralscope import Scope

with Scope("My run") as scope:
    for step, batch in enumerate(loader, 1):
        loss = train_one_batch(batch)
        scope.log({"loss": float(loss)}, step=step)
    scope.wait()
```

Automatic research capture targets eager PyTorch with one optimizer and a normal training forward pass. Evaluation with gradients disabled does not open a step. Gradient accumulation can produce several calls per step. Check alignment separately with skipped AMP steps, activation checkpointing, compiled graphs or distributed training. Use a single logging rank where appropriate.
