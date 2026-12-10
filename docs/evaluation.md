# P4 evaluation reproduction

Run scripts from the repository root. The source-only submission excludes datasets, feature caches, checkpoints and generated results. The existing Colab workflow expects the original shared Drive layout (P1/P2/P3); it is not a standalone pipeline. Upload the GitHub main-branch ZIP to My Drive as `Nutrition5k-Protein-Estimation-main.zip`, or adjust CODE_Z and extraction directory in the notebook.

Required external inputs: P1 manifest and loader, DINOv2 feature NPZ, images and height maps; P2 selection.json and ingredient probability CSVs; P3 train_B.py, checkpoints, predictions, latency table and pseudo-depth maps.

Run `python scripts/run_m0.py --help`, `python scripts/run_heads.py --help`, `python scripts/extract_p3_features.py --help` and `python scripts/build_ablation.py --help` for arguments. Full evaluation requires M0 and DINOv2 head runs in addition to the three P3 frozen backbones covered by the notebook. Generate all prediction files before building the full ablation. Run `python -m src.models.heads` for gradient checks.

Conformal coverage is empirical; validation was reused for selection and calibration. Ingredient fusion results apply to the frozen-feature setting.
