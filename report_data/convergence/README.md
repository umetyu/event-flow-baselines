# Training and validation curves

The curves show training loss over the full run and a closer view from epoch 100, alongside validation loss and dt1 AEE on Outdoor Day 2. Each point uses up to ten epochs ending at the indicated epoch. Loss is averaged. AEE uses the median to reduce the influence of transient spikes. The dots mark the ends of the curves. All runs use seed 0.

These plots diagnose progress. The [primary test comparison](../kuma/min_loss.csv) selects the first minimum of **unsmoothed training loss** over a completed 200-epoch run. OD2 is for validation only.

[Late training statistics](late_epochs.csv) compare two consecutive, non-overlapping 20-epoch blocks ending at the most recent recorded epoch for each run. For completed models the blocks cover 161–180 and 181–200. Negative change means a decrease. A blank indicates missing measurements. Compare changes within a run, since the objective can differ between configurations.

## Direct flow

![Multi-τ and Hebbian models](direct.png)

![Spatial filters and local update rules](filter_update.png)

The four curves compare fixed and learned spatial filters with either time-averaged pair products or a normalized sequential update. The CNN + pairs run is [S22](../../cluster/kuma/evflow-conv-pair-20261230/). Compare each curve only over epochs observed in both runs.

![Voxel and fixed time surfaces](fixed.png)

## Affine motion with depth

![Voxel input](voxel_depth.png)

![Accumulated time surface input](ts_depth.png)

Run `python3 analysis/flow/convergence.py` with Matplotlib from the repository root after refreshing the training logs.
