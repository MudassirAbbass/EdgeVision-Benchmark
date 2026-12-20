# EdgeVision

Profile two exits from the same network on this server. The **Model study** tab runs SqueezeNet 1.1 on UCI Digits. **Custom workspace** opens the separate original workflow with user-configurable inputs. The model study does not replace the algorithm in the custom workspace.

## Start the service

Use a clean Python 3.12 environment from this folder. Downloads happen during setup. Inference runs locally without contacting an external inference API.

~~~sh
python -m pip install -r requirements-service.txt
python fetch_assets.py
python -m unittest -v
python server.py
~~~

Open http://127.0.0.1:8080 in a browser. Change the timed inferences control and select **Start benchmark**. Use the history selector to reopen an earlier result, export it or delete the run. Inputs are limited to 1,200 characters in the study and 10 MB total uploads in the service UI. The initial result is a saved run, identified in the interface.

## Measured example

Trials 25 · Threads 2 · System AMD64

Comparison of two SqueezeNet truncation depths on this server CPU after 100 warm-up examples. Excludes image resize and prototype lookup. Evaluate on your target device before deployment.

[Reference report](reference.json) · [Implementation](study.py) · [Verification and downloads](fetch_assets.py)

Results are illustrative and specific to the selected records and runtime. Rerun on representative data before relying on results. A model or metric change can also change the comparison.

## Sources

- [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), Alpaydin & Kaynak, via scikit-learn. CC BY 4.0. First ten examples per digit, six used as prototypes and four for evaluation.
- [SqueezeNet 1.1](https://github.com/onnx/models/tree/main/validated/vision/classification/squeezenet), ImageNet weights from ONNX Model Zoo.
- Model and dataset downloads are pinned by SHA-256. Upstream licences and attribution requirements continue to apply. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## Deployment and data handling

Build with Docker from this directory. For a private deployment, configure a random WORKSPACE_KEY of at least 24 characters through the hosting secret manager, set SECURE_COOKIES=1, terminate TLS at a reverse proxy, and mount a writable DATA_DIR for UID 10001. PORT defaults to 8080. GET /healthz checks SQLite and the presence of the assets. Use one instance and one WSGI process per data directory. No raw credentials should be committed.

The included Render blueprint is for a **public, temporary study preview**. It restricts custom uploads. The preview has no guaranteed persistence. Omit PUBLIC_DEMO and set the workspace key for private runs. Requests use browser-specific random HTTP-only cookies. A shared key is a workspace gate, not individual account management. Losing the cookie loses access to earlier runs. Download artifacts before signing out.

SQLite indexes runs and generated files live under DATA_DIR. Records are stored unencrypted at the application layer. Old runs expire after seven days and cleanup occurs on subsequent visits. The service limits retained runs to 50 per session and 500 total. Only one experiment runs at a time. For a live deployment configure backups, a disk quota, TLS, external rate limits, service monitoring and retention controls. Never submit confidential or identifiable data to the public preview.

## Lightweight desktop mode

The original desktop launcher runs the custom workflow only. Follow the instructions below for that mode and for optional backends.


## Open this project

This folder runs independently. Extract it completely. On Windows double-click Start.cmd. If Python packages are missing, use Setup.cmd to create a local virtual environment and install the base dependencies, then reopen Start.cmd. Python 3.11 or 3.12 is recommended. Where the installed Codex runtime is available, the launcher can use it directly. No other project directory is needed.

On any supported desktop, run these commands in this directory using the same Python environment.

~~~sh
python -m pip install -r requirements.txt
python app.py
~~~

The app opens in your browser on a loopback address. If it does not open, use the URL printed in the terminal. Keep the terminal open while working and press Ctrl+C to exit.

## Workflow

Set warm-up and measured iterations and run the image benchmark. Optionally provide images with a labeled manifest. Use the CLI to benchmark actual TFLite files.

The initial page displays a saved example. Use **Run benchmark** for a new result. The browser saves each run under outputs/runs with separate input and result files. Previous runs reopens reports and does not restore input fields. The command line defaults to outputs. Only use trusted files. Uploads and results remain locally in plain text or their original format, including any partially completed run. For upload-enabled projects keep the batch below 10 MB.

## Verification

Run python -m unittest test_app test_project to exercise core functions, the local server, an end-to-end run and downloads. Tests use temporary folders. The base path is tested on Windows with Python 3.12. The supplied examples are for checking the workflow. They do not establish accuracy on a real dataset.

### Additional packages

The default mode works without the heavy ML stack. Optional engines require a compatible installation from optional.txt. Their numerical results have not been verified on the build computer. Use the same Python environment for the installation and app. On Windows after Setup.cmd use .venv\Scripts\python.exe -m pip install -r optional.txt.

## Command line

Measure accuracy, model file size, latency distribution and peak process memory. Each model gets an isolated worker.

## Quick start

Run in this directory with Python 3.11 or 3.12. A virtual environment is recommended.

~~~sh
python -m pip install -r requirements.txt
python main.py
python -m unittest test_app test_project
~~~

The default run uses local examples. Results go in `outputs/`. Repeating a command can replace its reports. Use `--out DIRECTORY` to keep runs separate.

Install the additional backend dependencies in a separate environment with `python -m pip install -r optional.txt`.

## Compare actual TensorFlow Lite models

~~~sh
python main.py --models small.tflite large.tflite --manifest images.csv --norm unit --threads 1 --warmup 20 --repeats 10
~~~

Run on the device of interest. Supply trusted models with a single fixed-size NHWC image input, batch 1, and a single output of class scores with at least two classes. Images are read by OpenCV. Class IDs are zero-based and must match model order. Paths are relative to the manifest. Choose unit for [0,1], signed for [-1,1] or raw for [0,255] before optional integer quantization. Compare models with identical normalization in one run. A compatible tflite_runtime installation can replace TensorFlow.

The default demo trains three NumPy centroid classifiers on synthetic stripes. It does not measure TFLite performance. Model bytes include file headers. Median and p95 timings include setting inputs and choosing the winning class but exclude image decoding, resizing, normalization and warm-up. Accuracy uses the first measured pass. Peak memory covers the entire worker including libraries and preloaded samples. Keep image counts and runtime versions fixed. Results vary with processor load and temperature. See benchmark.csv.

## Custom baseline

Use python main.py --dataset labeled.csv for real image files with the centroid models. Provide path,label,split columns. Use paths relative to the CSV, labels 0 and 1 and both labels in train and test. The pipeline converts images to 32 by 32 grayscale before downsampling. Duplicate resized content is rejected.


## Export and compare TFLite models

After installing optional.txt run python train.py to fit a small CNN, export float and dynamically quantized TFLite models, then benchmark both on a held-out synthetic split. See outputs/backends/evaluation. Use the --models command for your own models on a target device. The ordinary app fits centroid baselines on synthetic or uploaded data.

tradeoffs.csv marks a model Pareto efficient if no other measured model is at least as accurate and uses no more p95 time, peak process memory and model bytes, with an improvement on at least one dimension. Repeat timing runs to assess noise.
