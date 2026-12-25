# Autism Spectrum Disorder Benchmark Audit Code

Code repository containing statistical verification scripts, figure generators, and experiment templates for auditing public autism spectrum disorder (ASD) screening datasets (Kinect v2 3D gait, eye tracking, and static facial imagery).

No raw datasets, private videos, images, or manuscript files are included in this repository.

## Structure
```text
├── scripts/
│   ├── verify_all_stats.py       # Analytical CIs, nonparametric tests, power sizing
│   ├── generate_figures.py       # Plotting utilities (Track A/B/C diagnostics)
│   └── generate_fig7.py          # Cross-track diagnostic plot generator
└── experiments_to_run/
    ├── exp1_track_a_multiseed_mcnemar.py
    ├── exp2_track_b_sex_balanced_and_mask_aware.py
    ├── exp3_track_c_110_grouped_loso.py
    └── exp4_track_c_published_baselines_and_neardup.py
```

## Usage
```bash
python scripts/verify_all_stats.py
```
Experiment templates in `experiments_to_run/` require locally obtained raw datasets placed under `datasets/`.
