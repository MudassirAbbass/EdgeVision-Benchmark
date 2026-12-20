# EdgeVision Benchmark

Time two SqueezeNet exits on the machine running the service. Switch between median and tail latency, then test each exit against a p95 budget.

[SqueezeNet 1.1](study.py) · UCI Digits · [Command-line guide](guide/cli.md) · [Run locally](#run-locally)

![EdgeVision Benchmark — Test bench](guide/screenshots/test-bench.jpg)

## Measurement boundaries

Fire 5 and Fire 9 run on CPU with two threads. Timing follows 100 warm-up inputs and excludes image resizing and prototype matching. Graph size is serialized model size. Rerun on your target hardware because host load and warm-up affect the results. Resolution trials expose the separate centroid benchmark.

### Included reference run

**Trials** 25 · **Threads** 2 · **System** AMD64

The [reference report](reference.json) opens before the first run. Screenshots show fresh local runs. Measurements can vary between machines.

### Files to keep

Keep the two latency percentiles, graph size and accuracy in results.csv. The JSON includes the architecture, thread count and trial count. Use the saved-run menu to reopen a result. Download the files you need before deleting a run or signing out.

## Choose a latency budget

Choose a trial count and start a benchmark. The two gauges share the same maximum for the selected percentile. Switch to **Budget check** and choose an acceptable delay. Review the graph size and held-out accuracy before selecting a smaller network.

![EdgeVision Benchmark — Budget check](guide/screenshots/budget-check.jpg)

## Resolution trials

Set warm-up and measured iterations and run the image benchmark. Optionally provide images with a labeled manifest. Use the CLI to benchmark actual TFLite files.

![EdgeVision Benchmark — Resolution trials](guide/screenshots/resolution-trials.jpg)

See the [CLI guide](guide/cli.md) for inputs, commands and optional dependencies.

## Run locally

Use Python 3.12 in a fresh environment. The first setup needs internet access for packages and checksum-verified assets.

~~~sh
git clone https://github.com/MudassirAbbass/EdgeVision-Benchmark.git
cd EdgeVision-Benchmark
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-service.txt
python fetch_assets.py
python server.py
~~~

On Windows, run `Setup.cmd` once and then `Start.cmd`. In PowerShell, the activation command is `.\.venv\Scripts\Activate.ps1`.

Open [localhost on port 8928](http://127.0.0.1:8928/). The service binds to loopback by default. Set `PORT` to change the port. In VS Code, open [EdgeVision-Benchmark.code-workspace](EdgeVision-Benchmark.code-workspace) and use **Terminal → Run Task** after setup.

## Verification

Run `python -m unittest -v` for the 10 Python tests. To exercise the interface, keep the local server running on its default port. In a second terminal at the repository root, run the following with Node.js and npm installed.

~~~sh
npm install --no-save --package-lock=false playwright
npx playwright install chromium
node tests/workflow.cjs
~~~

The browser test runs **Test bench**, opens **Budget check**, submits the example in **Resolution trials**, downloads an artifact and checks saved results and narrow-screen layout. It removes its test runs on success. Set `CAPTURE=1` to refresh the three screenshot files.

## Code and storage

- [frontend/](frontend/) contains the browser interface. [server.py](server.py) serves it with Flask and Waitress, manages sessions and indexes runs in SQLite.
- [study.py](study.py) runs SqueezeNet 1.1 on UCI Digits. [fetch_assets.py](fetch_assets.py) defines asset URLs and SHA-256 checks.
- [app.py](app.py) handles inputs for **Resolution trials**. [main.py](main.py) is the corresponding CLI. Run `python app.py` for that workflow alone.
- Local assets live in `assets/`. Service files stay under `outputs/service/` unless `DATA_DIR` is set. The browser cookie identifies the session. The service retains up to 50 runs per session and cleans expired runs after seven days. Files are unencrypted. Use non-sensitive data only.

The [Dockerfile](Dockerfile) uses internal port 8080 and `/data`. For private network hosting, configure `WORKSPACE_KEY` with at least 24 random characters, terminate TLS, enable `SECURE_COOKIES=1` and use one process per writable data directory. The shared key is a workspace gate. It does not provide per-user accounts. `PUBLIC_DEMO=1` restricts custom uploads when no key is set.

## Data and model credits

- [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), Alpaydin & Kaynak, via scikit-learn. CC BY 4.0. First ten examples per digit, six used as prototypes and four for evaluation.
- [SqueezeNet 1.1](https://github.com/onnx/models/tree/main/validated/vision/classification/squeezenet), ImageNet weights from ONNX Model Zoo.
- Model and dataset downloads are pinned by SHA-256. Upstream licences and attribution requirements continue to apply. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
