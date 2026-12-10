# P3 handoff | Problem B vision track (M1–M4, pseudo-depth, latency, ONNX)

**Status: complete.** M1–M4 were each trained with seeds 0, 1 and 2 on `manifest_v1` (train 2,355 / val 277 / test 499). Every run was scored on the test set with the unmodified official `compute_eval_statistics.py`. The pseudo-depth quality report, the §7.5 leakage run, CPU latency for all models and ONNX exports for P5 are also done.

| If you are… | Start here |
|---|---|
| P4, building M5 / M6 | **Best P3 structure is M3** (RGB ResNet-50 + depth ResNet-18, late fusion). Use [`train_B.py`](train_B.py) → `Regressor("late")`. Prediction CSVs for paired bootstrap: `results/B/B_*_{val,test}_pred.csv` |
| P5, demo / deployment | `results/B/onnx/` (M1, M3, M4 seed 0) with a `.json` input spec next to each model. Latency table: `results/B/latency_B.csv` |
| P5, bias analysis | All 12 official-split runs: `results/B/B_M{1,2,3,4}_*_test_pred.csv` (D9 format). Depth-hole subgroup (R7) is already broken out in each run's JSON |
| P1, slide 6 (leakage) | `results/B/B_M1_rgb-randsplit_s0.json` vs `B_M1_rgb_s{0,1,2}.json` |
| P1, shared data | `pseudo_depth.zip` → unzip into `n5k/` so files land in `n5k/pseudo_depth/<dish_id>.npy` (the Dataset's `pdepth` modality reads them from there) |

All result files are in the shared Drive folder `Computer Vision/P3/` (the code is also in the local P3 folder).

## Results

Protein PMAE (%) = protein MAE ÷ mean true protein × 100, mean ± sample std over seeds 0/1/2. Lower is better. Test numbers come from the official script (they match our own metric to the last digit).

| Model | Input | Val protein PMAE | Test protein PMAE | Test protein MAE (g) | Test mass PMAE | Test calorie PMAE | Params | CPU ms ¹ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | RGB | 26.93 ± 0.43 | 29.69 ± 1.92 | 5.16 ± 0.33 | 16.44 | 20.45 | 24.2 M | 140 |
| M2 | RGB + sensor depth, early fusion (4-ch conv1) | 25.57 ± 1.00 | 28.46 ± 0.94 | 4.95 ± 0.16 | 15.76 | 19.94 | 24.2 M | 138 |
| M3 | RGB + sensor depth, late fusion (R50 + R18) | **24.09 ± 1.25** | 28.58 ± 1.10 | 4.97 ± 0.19 | 15.72 | 20.00 | 35.5 M | 196 |
| M4 | RGB + Depth Anything V2-S pseudo-depth, late fusion | 25.44 ± 1.23 | 28.90 ± 2.45 | 5.02 ± 0.43 | 15.25 | 20.05 | 35.5 M | 196 (+2,301 for pseudo-depth) |
| Nutrition5k paper, 2D direct prediction | RGB | – | 29.5 | 5.5 | 18.8 | 26.1 | – | – |
| Nutrition5k paper, depth as 4th channel | RGB-D | – | 20.9 | 3.7 | 18.9 | 18.8 | – | – |

¹ Colab CPU, batch 1, 224×224, mean of 100 runs, PyTorch. All models were measured in one session on the same machine (`latency_B.csv`). Through onnxruntime on the same CPU: M1 92 ms, M3 128 ms, M4 120 ms.

Full table, including fat/carb and R²: `results/B/summary_B.csv`; one row per run: `results/B/runs_B.csv`.

**What the numbers say**

- **M1 reproduces the paper.** 29.7% test protein PMAE vs the paper's 29.5% for the same RGB direct-regression setup (Table 3), even though we use ImageNet ResNet-50 instead of their JFT-pretrained InceptionV2.
- **Best P3 structure by the §6.3 rule is M3.** It has the lowest mean validation protein PMAE (24.1%), 1.35 points ahead of M4, which is more than the 1-point margin, so speed is not used as a tie-break. P4 makes the final champion call across all models.
- **Depth helps protein a little.** M3 is 2.8 points better than M1 on validation and 1.1 points on test, which is about the size of the seed-to-seed spread. Whether it is significant should come from P4's paired bootstrap.
- **Depth hardly changes mass error on test** (16.4% → 15.7%), so H2 ("depth helps mass more than protein") is not supported here. The paper shows the same thing for its depth-as-4th-channel model (mass 18.8% → 18.9%).
- **H4: pseudo-depth recovers part of the sensor-depth gain.** On validation M4 recovers about half of the M1 → M3 improvement (1.5 of 2.8 points). On test it is about 70% (0.8 of 1.1), but M4 has the largest seed spread (± 2.5).
- **Depth-hole dishes (R7, 29 test dishes)**, test protein PMAE: M1 28.6, M2 27.6, M3 25.3, M4 26.7. These are noisy (± 5–6 across seeds) because n = 29.

### Leakage experiment (§7.5, with P1)

M1, seed 0, trained and tested on `split_random` instead of the official split:

| Split | Val protein PMAE | Test protein PMAE | Test mass PMAE |
|---|---:|---:|---:|
| Official (plate-disjoint), M1 mean of 3 seeds | 26.9 | 29.7 | 16.4 |
| Random | 16.1 | **18.0** | 10.4 |

A random split makes M1 look almost 12 points better on protein. The same plate is scanned several times as food is added, so with a random split near-identical scans sit in both train and test. The two test sets differ (483 vs 499 dishes), but PMAE is relative to each set's mean, so the comparison is fair. This is the argument for using the official split.

### Pseudo-depth quality (§6.2)

Depth Anything V2-Small on the 499 test dishes, compared with P1's sensor height map (`height224/`). Each image is aligned to the sensor by a least-squares scale + shift. AbsRel is computed in metric depth after aligning the pseudo-depth to inverse sensor depth.

| Region | Pearson r (mean / median) | AbsRel | Height RMSE |
|---|---:|---:|---:|
| Whole image | 0.843 / 0.864 | 0.027 | – |
| Plate + food (> 15 mm above table) | 0.657 | 0.020 | 9.8 mm |
| R7 depth-hole dishes (n = 29), whole / plate + food | 0.766 / 0.475 | – | – |

The camera is ~36 cm above an almost flat scene, so AbsRel is small by construction; Pearson r is the more informative number. R7 dishes score lower partly because their sensor "truth" is itself hole-filled. Example figure for slide 13: `results/B/pdepth_examples_test.png` (rows run from worst to best r). Per-dish numbers: `pdepth_quality_test.csv`.

## P4 | Reusing the M3 structure for M5 / M6

```python
from train_B import Regressor                    # needs src/ (P1's loader) next to train_B.py
import torch

ck = torch.load("results/B/ckpt/B_M3_rgbd-late_s0_best.pt", map_location="cpu", weights_only=False)
m = Regressor("late", pretrained=False); m.load_state_dict(ck["model"])
dmean, dstd = ck["dnorm"]                        # depth channel standardisation: 0.2287 / 0.1941

# inputs: rgb from Nutrition5kDataset (ImageNet-normalised), depth = (height224 - dmean) / dstd
feats = torch.cat([m.backbone(rgb), m.depth_backbone(depth)], 1)   # [N, 2560] visual feature for M6
```

- For a new model, start from `Regressor("late")` (ImageNet weights), swap `m.head`, and train with the same `train_B.py` loop and §6.4 settings.
- Every run's predictions are in D9 format (`dish_id,calories,mass,fat,carb,protein`, raw units, with a header) for val and test. Use them for paired bootstrap against M1 and for conformal calibration (val residuals).

## P5 | ONNX models for the demo

`results/B/onnx/B_M1_rgb_s0.onnx`, `B_M3_rgbd-late_s0.onnx`, `B_M4_pdepth-late_s0.onnx`. All preprocessing is inside the graph:

- `rgb`: float32 `[N,3,224,224]`, the photo resized to 224×224 (no crop) and divided by 255.
- `depth` (M3/M4 only): float32 `[N,1,224,224]` in [0,1]. For M3 it is P1's height map. For M4 it is the Depth Anything V2-Small output, resized to 224×224 and min-max normalised per image (`scripts/run_pseudo_depth.py`, function `infer`).
- Output `nutr`: `[N,5]` = calories (kcal), mass, fat, carb, protein (g), clipped at 0.

Each exported graph was checked against PyTorch (max abs difference ≤ 1e-5, recorded in the `.json` beside each model). For a phone-style demo, M4 is the deployable depth model, but its pseudo-depth step costs ~2.3 s on a Colab CPU at Depth Anything's default 518-px input. M1 needs no depth at all and is ~0.1 s.

## Reproduction

Code (this folder): `train_B.py`, `eval/compute_eval_statistics.py` (official, unmodified), `scripts/run_pseudo_depth.py`, `scripts/pdepth_quality.py`, `scripts/summarize_B.py`, `scripts/bench_export.py`. Copy P1's `src/` next to `train_B.py`.

```bash
python train_B.py --model M1 --seed 0 --data_root n5k                         # also M2, M3; seeds 0 1 2
python scripts/run_pseudo_depth.py --data_root n5k                             # ~2.5 min on a T4
python train_B.py --model M4 --fusion late --seed 0 --data_root n5k
python train_B.py --model M1 --seed 0 --split_col split_random --data_root n5k # §7.5 leakage
python scripts/pdepth_quality.py --data_root n5k --out results/B
python scripts/summarize_B.py --results results/B
python scripts/bench_export.py --results results/B --manifest n5k/processed/manifest_v1.csv \
    --onnx B_M1_rgb_s0 B_M3_rgbd-late_s0 B_M4_pdepth-late_s0 --da
```

Training setup (§6.4): 5 nutrients z-scored with train statistics, equal-weight L1, AdamW (backbone 1e-4, heads 1e-3, weight decay 1e-4), 2-epoch warm-up then cosine, batch 32, up to 60 epochs, early stopping on validation protein MAE with patience 10, AMP. One run takes about 4–12 min on a Colab T4 (with early stopping). A rerun of the same command resumes from the last epoch; a finished run is skipped.
