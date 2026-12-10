# P5 · Evaluation and local deployment

Plate Study estimates protein, calories, fat, carbohydrate and meal weight from a food photograph. An uploaded photo uses the RGB-only M1 model. Four held-out dishes include sensor height measurements, so they use the P4-selected M3 model and show a nominal 90% protein prediction interval. A separate P2 classifier scores 30 ingredients. Both nutrition models use seed 0 in the dashboard.

## Run the dashboard

From the repository root, create a Python 3.11 environment and install the dependencies. The commands below use a macOS or Linux shell.

```bash
cd scripts/deployment
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.26,<2' 'pandas>=2,<4' 'scipy>=1.10,<2' 'Pillow>=10,<13' 'matplotlib>=3.7,<4' 'onnxruntime>=1.16,<2' 'torch>=2,<3' 'torchvision>=0.15,<1'
```

The models, calibration record and example images come from the team's separate handoff. If a prepared P5 directory is already available, set `P5_DATA` to its absolute path. It must contain `runtime/merged/` and `outputs/deployment/calibration.json`.

```bash
export P5_DATA="/path/to/prepared/P5"
export P5_RUNTIME="$P5_DATA/runtime/merged"
export P5_CALIBRATION="$P5_DATA/outputs/deployment/calibration.json"
python web_demo.py
```

Open [Plate Study](http://127.0.0.1:7860) and keep the terminal running. For a presentation, select one of the four dishes and click **Estimate nutrition** to see the M3 interval. Selecting **Change** and uploading a still JPEG, PNG or WebP runs M1. Uploaded photos stay in memory. Stop the server with Ctrl+C.

If starting from the submitted archives, unpack `Full_Source_Code.zip` in a separate directory. With the same Python environment, run the command below using the paths to the extracted folder and the separately supplied `Demo_Runtime.zip`. Then use the extracted folder's `P5/` as `P5_DATA` above.

```bash
export SUBMISSION="/path/to/Nutrition5k_Final_Submission"
python "$SUBMISSION/prepare_submission_runtime.py" --root "$SUBMISSION" --demo-zip "/path/to/Demo_Runtime.zip"
```

## Reproduce the evaluation

Run these from `scripts/deployment/`. Use the complete merged handoff for all four commands. The demo archive supplies enough imagery for the four examples only.

| Command | Inputs and output |
| --- | --- |
| `python analysis.py` | Aligns the P1 manifest with saved M1/M3 predictions for three seeds. Writes subgroup errors and paired plate-bootstrap comparisons to `outputs/analysis/`. |
| `python interval_analysis.py` | Uses saved P3/P4 predictions and P4's champion record to check interval coverage by subgroup. Writes interval results to `outputs/intervals/` and model-table checks to `outputs/p4/`. |
| `python background_test.py` | Replaces the RGB background with gray while keeping M3's sensor input fixed. Uses raw depth to construct masks for the 462 eligible test scans. Writes to `outputs/background/`. |
| `python deployment_validation.py` | Runs the M3 CPU ONNX model on 277 validation and 499 test scans. Fits the interval on validation residuals, checks test predictions, and exercises both dashboard routes. Writes the verified calibration, metrics and timings to `outputs/deployment/`. |

The merged handoff places P1's `n5k/` and depth-processing `src/` beside `P2/`, `P3/` and `P4/`. The dashboard requires the frozen P2 A1 checkpoint, label thresholds and top-30 vocabulary, the M1 and M3 ONNX exports and their JSON metadata, the P1 manifest, and the matching M3 calibration. Full evaluation also uses all saved prediction CSVs, RGB images, cached heights and available raw depth. The original split keeps repeated scans of a plate together.

If working from the four original `Computer Vision*` directories and the completed `P4/` folder instead, point the preparation script at their common parent. These commands create a new local runtime and generate its matching M3 calibration.

```bash
unset P5_RUNTIME P5_CALIBRATION
python prepare_workspace.py --project "/path/to/original/handoffs"
python deployment_validation.py
python web_demo.py
```

## Source and checks

`inference.py` implements preprocessing, model loading, prediction and calibration checks. `web_demo.py` serves the dashboard on localhost and `web_ui.py` contains its interface. The scripts above implement the four evaluation steps.

```bash
python -m unittest discover -s tests -v
python web_demo.py --self-test
node tests/test_web_ui_races.js
```

The first command includes a real-model comparison when the prepared runtime is available. The second exercises image validation and HTTP routing in memory. The last command uses Node.js 18+ to check that changing images during a pending read or request cannot display a stale result.
