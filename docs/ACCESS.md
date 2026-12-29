# Browser, phone and server access

[Home](../README.md) · [Connect a model](PYTORCH.md) · [Controls](DISPLAY.md)

## On this computer

For the offline demos, open **Start.html** or **Lab.html** in the extracted folder. Neither file needs a server. They run independently of your own training script.

For a live session, start one of these commands from the repository root.

```sh
python3 app/train.py
python3 app/lab.py
python3 app/project_example.py
```

Choose one command per session. A monitored training script starts its own C++ process. NeuralScope tries to open an app window with a supported browser or falls back to the default browser. If you prefer to open a tab yourself, use `python3 app/train.py --no-open` or `auto_open=False` in your monitor.

The terminal prints a URL shaped like `http://127.0.0.1:8765/#<session-key>`. **Copy your actual full link, including the fragment.** The server chooses another port if 8765 is busy. The port alone is insufficient. Leave the terminal running. A new process creates a new key. Closing a tab does not stop the trainer. Press Ctrl+C in the terminal to stop a demo.

The local address belongs to the machine running Python. For training inside a VM, container or remote notebook, the browser on your laptop may be on a different machine. The simplest setup is a browser on the training computer. Do not expose the control port to the public internet.

## On a phone

1. Start a Python session and open the desktop link on the training computer.
2. Connect both devices to the same trusted Wi-Fi network. In the desktop viewer click the phone icon and **Enable access**.
3. Scan the QR code or use **Copy** and open that link on the phone. This link uses the computer’s private network address and a separate key. The phone cannot use the computer’s loopback address.
4. Choose a layout on the phone. It has its own controls for browsing history and exporting received data. Training controls remain on the host computer.
5. On the computer click **Disable access** when finished. Old data already received remains on the other device.

**The link grants read access to every published field.** Transport is HTTP without encryption. Anyone with network access and the viewer link can read the stream, including raw slices or examples when enabled. Use a trusted network, keep the desktop link private and avoid sharing sensitive runs.

<img src="images/mobile.png" width="300" alt="The offline spiral demo in a 390-pixel browser viewport with the graph and inspector stacked">

*Compact layout at a 390-pixel viewport, shown with the offline demo. The phone viewer for a live run hides training controls.*

## Troubleshooting

| Symptom | Check |
|---|---|
| A blank page or HTML source | Extract the archive first and open the HTML file in a browser with JavaScript enabled. GitHub’s source view is a file listing. |
| No tab for a PyTorch project | Wait for the first sampled optimizer step. Use `model.train()`, call the module normally, and copy the URL from the terminal. Use `monitor.wait()` if the script exits quickly. |
| Invalid link or disconnected viewer | Open the newest complete link for the current process. The page can retain the last snapshot after disconnection. |
| The Lab says Recording | Install PyTorch and NumPy in the interpreter that launches the Lab, then run `python3 app/lab.py` without `--replay`. |
| No phone button | Use the desktop owner link of a live Python session. Offline HTML and read-only clients cannot share. |
| Wrong network adapter | Start the demo with `python3 app/train.py --ip 192.168.1.23`, substituting your actual private IPv4 address. A monitor accepts `ip="192.168.1.23"` too. |
| QR link cannot connect | Check the current address, LAN permissions, guest Wi-Fi isolation and private-network firewall rules for the displayed viewer port. The viewer tries 8766 first. |
| Missing tensor values | Enable `values=True` and check filters, sample limits, capture omissions and queue drops. Hide other calls at the source with `include`. |
| The server executable will not start | Use the local build steps below. On macOS or Linux you can run the Python commands directly if a launcher lost its executable bit. |

The server retains up to 2,400 snapshots and 24 MiB of history, evicting old entries when either limit is reached. A single upload must fit in 1 MiB. Export important intervals before eviction. Monitor snapshots are observational data, not resumable training checkpoints.

## Build and test

The repository includes C++17 source, vendored headers and unsigned server builds for Linux x64, Windows x64 and macOS ARM64. Linux x64 was exercised with PyTorch 2.8 CPU and Chromium. Windows and macOS are cross-builds. The narrow screenshot uses browser emulation. Physical phones and GPU capture were not tested.

Run `python3 app/build.py` to compile for your current machine. Use a C++17 compiler on Linux, Xcode Command Line Tools on macOS, or an x64 Developer Command Prompt with `py -3 app/build.py` on Windows. The bridge attempts a local build automatically when the matching executable is missing.

```sh
cd app
python3 -m unittest -v
```

The PyTorch tests require PyTorch and NumPy. They cover optimizer updates, hook cleanup, sample limits, the stored transformer experiment, isolation between sessions and read-only viewer permissions. The phone role is tested over loopback. Optional process memory reporting uses psutil when installed. NVIDIA board sampling uses nvidia-smi when requested. See [third-party notices](../app/third_party).
