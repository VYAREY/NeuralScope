# Four experiments in the Lab

[Home](../README.md) · [Connect a model](PYTORCH.md) · [Controls](DISPLAY.md)

Open **Lab.html** or click **Lab** above the spiral graph. The bundled Lab opens paused at step 32 of 48. Drag to zero and press **Start** to replay the sequence. **Hints** toggles the explanations. Use **Next** and **Back** to follow a calculation without changing the training step.

For a new CPU run with PyTorch and NumPy installed, use `python3 app/lab.py`. Check the source label. **Recording** means that you are viewing saved data. The local server can also replay the data with `python3 app/lab.py --replay`.

## 1. Does one attention edge change the prediction?

![Attention flow for cat jumps on tiles and the effect of removing the first edge](images/attention.png)

1. Select **Transformer → Connections** at step 32. Keep **cat / jumps / on / tiles**. The first three words are the prefix. The fourth is the target to score.
2. Choose block 1, head 1, query **2 · on**, key **0 · cat** and **Disable → Edge Q ← K**. The selected query loses access to this key. Softmax is recomputed over the remaining keys.
3. Read the baseline probability for “tiles” (95.17%) and the result with the edge removed (19.74%). Switch to block 2 with the same head. The probability stays near 94.9%. These are results for the bundled snapshot.
4. Change “cat” to “dog” while keeping the target fixed. Then compare disabling the entire head, all RoPE rotations or the selected block’s MLP. Only the local calculation changes.

The model has two transformer blocks with two attention heads each. The 13-token vocabulary is used in 20 deliberately simple examples. Each animal always predicts the same object. The graph shows one head at a time and omits the residual and MLP paths. An attention score alone does not measure causal influence. This experiment measures the effect of a specific change for a particular input.

## 2. Follow a token through the transformer

![Query and key rotations in the first pair of RoPE coordinates](images/rope.png)

- **Tokens → Linear** selects an embedding row, applies RMS normalization and shows the projection products for Q, K and V.
- **RoPE → Cycle pairs** changes the frequency pair. Dashed rays show the input and solid rays the rotated vectors. The two radii are drawn separately for readability. Change the query and key positions to change the angles.
- **Mask → Move mask** walks the query through the sequence. Check that the total probability assigned to future positions is zero.
- **Attention → Residual → ReLU** shows how values are combined and added back to the stream. Change the selected component to inspect individual contributions.
- **Prediction → Gradient** compares intermediate readouts with the final prediction and shows the logit gradient for a single target. Intermediate readouts are diagnostic projections.

## 3. Follow a convolution and check the gradient

![A 3-by-3 filter scanning the input, with the corresponding output cell and class probabilities](images/convolution.png)

Select **Convolution → Run filter**. A 3×3 kernel visits 36 positions on an 8×8 image. Click an output cell to see the matching input patch. Change **Kernel**, choose **From batch** or flip individual pixels. Follow **Pixels → ReLU → MaxPool → Linear → Prediction → Backprop**. On the last page select a pixel to compare backpropagation with a central finite difference. They can differ near ReLU corners and changes of the winning pooling index.

## 4. Check one Adam update

![A selected embedding weight with its measured gradient, reconstructed Adam update and history](images/adam.png)

In **Parameters**, select a tensor and a matrix cell. Compare the measured change against the update reconstructed from the gradient history. Step zero records gradients without taking an optimizer step. Reconstruction requires a complete history from zero.

**Measurements** contains the original training pass. Its parameters and gradients precede the update, while the deltas and optimizer moments follow it. **Transformer** and **Convolution** recompute on the selected post-step weights. Edited tokens or pixels never change the recorded batch. A single-example gradient can differ from a training-batch gradient.
