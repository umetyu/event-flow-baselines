# Optical flow comparisons

- [Dense and global affine motion on voxel grids](media/Voxel-Dense-vs-Affine-Updated.mp4) · [Still image](media/Dense-vs-Affine.png)
- [Affine motion with K = 1](media/MVSEC-Affine-K1.mp4) · [Vectors](media/MVSEC-Affine-K1.csv)
- [Four input representations at a common timestamp](media/Fig3-MVSEC.png) · [Vectors](media/Fig3.csv)
- [Representation](charts/01-representations.png) · [Decay time](charts/02-decay.png) · [Recurrence](charts/03-architecture.png) · [Motion](charts/04-affine.png) · [Example frame](charts/05-flow.png)

The earlier presentation charts use the checkpoint selected by minimum training loss. Check [data/scores.csv](data/scores.csv) for the recorded selection. The [200-epoch comparison](../../report_data/kuma/) separates these checkpoints from endpoint measurements.

Run charts.py from this directory to redraw the quantitative plots. extract_scores.py, extract_motion.py and extract_frame.py use the original cluster directory layout through environment variables. qualitative.py additionally reads the local frame archive. Sensor arrays and weights are excluded.
