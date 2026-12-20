# EdgeVision Benchmark command line

Run commands from the repository root. This guide covers **Resolution trials** and its command-line equivalents. The model-backed interface uses `python server.py`.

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
