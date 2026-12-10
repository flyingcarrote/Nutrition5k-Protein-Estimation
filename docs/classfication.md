# P2 · Ingredient recognition on Nutrition5k

Run these commands from the submission root, the folder containing `requirements.txt`. The notebook, metric checks and single-image demo use the bundled data and work on CPU.

## View the experiments

```bash
python -m pip install -r requirements.txt
jupyter notebook notebooks/P2_Results.ipynb
```

Choose **Run All** to reproduce the model comparison, two test-plate examples and the 2,355 × 30 out-of-fold feature matrix. The notebook also includes saved outputs.

## Verify the reported results

```bash
python -m scripts.verify_p2
```

The verifier recalculates metrics for seven runs from 14 validation and test prediction files. It also checks that all training dishes have out-of-fold predictions and that scans from the same plate stay in one fold.

| File or directory | Contents |
|---|---|
| `data/processed/` | Frozen split, ingredient labels, vocabulary and manifest metadata |
| `results/A/model_comparison.csv` | Validation and test summaries for ResNet-50, DINOv2 and CLIP |
| `results/A/metrics_by_run.csv` | Scores by model, seed and split |
| `results/A/paired_bootstrap.json` | Paired test mAP difference, stored as DINOv2 minus ResNet-50, with a plate-group bootstrap interval |
| `results/A/selection.json` | Validation-based model choice and deployed run |
| `results/A/figures/test_A_A1_resnet50_s0/per_label.csv` | Per-ingredient test performance for the deployed run |

## Try the selected model

```bash
python -m demo.predict_A demo/examples/dish_1566328805.jpg --device cpu
```

The demo loads the bundled seed-0 ResNet-50 weights and prints a score and a thresholded decision for each of 30 ingredients. The example returns chicken, cherry tomatoes, pizza and pineapple. Replace the image path to try another overhead food photo.

## Retrain the experiments

Supply the full Nutrition5k RGB images under `data/imagery/`, preserving the relative paths in the manifest's `rgb_path` column. The image encoders also require their pretrained weights. The commands below use a fresh output directory so the recorded test predictions stay available for comparison. Use a new directory name for each independent rerun.

```bash
export P2_RESULTS_DIR="$PWD/results/rerun_01"
python -m scripts.extract_features A2
python -m scripts.train_A A1 --seeds 0 1 2 --batch 16 --epochs 8
python -m scripts.train_A A2 --seeds 0 1 2 --epochs 40
python -m scripts.train_A A3 --device cpu --batch 8
python -m scripts.evaluate_A
python -m scripts.fusion_A
python -m scripts.verify_p2
unset P2_RESULTS_DIR
```

The first step rebuilds the DINOv2 feature cache. A1 fine-tunes the full classifier, A2 fits a linear head on frozen features, and A3 uses fixed CLIP prompts. Evaluation selects the model family using mean validation mAP, evaluates the test split and computes paired intervals. The fusion step generates training scores using the selected model and the recorded fold policy. The saved experiment selected A1 and used five folds grouped by plate.
