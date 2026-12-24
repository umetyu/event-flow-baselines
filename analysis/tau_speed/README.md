# Image speed and effective weights at epoch 171

This analysis uses the seed 0 Differentiable Hebbian run on Kuma. The three learned weights, plasticity coefficients and rate logit in extract.py come from the epoch 171 checkpoint. They are all the learned parameters needed to reproduce the frontend. This is an intermediate checkpoint.

## Sampling and metrics

Each MVSEC dt1 recording contributes 100 evenly spaced candidate intervals. The loader processes them in time order with hot-pixel filtering over the sampled intervals. This subsampling differs from a full sequential evaluation. We require positive durations and at least 20 active pixels with finite, nonzero ground-truth displacement. The masks follow the project's AEE convention, which excludes zero-flow vectors. Of 400 candidate intervals, 385 qualify. The 1,606,202 pixel observations include repeat locations in different windows.

Speed is the magnitude of ground-truth displacement divided by its dt1 duration in seconds. Each pixel contributes one speed in px/s. The final coefficient W is w + alpha * H after the first three updates. All reconstructed final activations were checked against the original forward method. Within a pixel, add absolute W across active polarities. Divide by the sum across scales to obtain its three shares. For a window, sum absolute W over valid sites and active polarities before normalizing, following the original weight summary.

In correlations.csv, rho compares window mean speed to window share across windows. pixel_rho averages the per-window Spearman correlations across pixels. Both comparisons are descriptive. All three shares sum to one. The four recordings differ in event distributions and motion. Pooled correlations mix these differences. Macro averages give each recording equal weight. The slow and fast groups use the bottom and top speed quintiles, ties included. The raw columns use signed coefficients averaged across active polarities at each site. The contribution columns use absolute W times the time-surface value before tanh. Neither quantity measures the causal importance of a channel for flow accuracy.

## Reproduction

Use the matching EV-FlowNet repository at 529a6fb2fbd9be088ab610803bdf61e5d786ed7c with miconi.patch applied once. Set EVFLOW_DATA to the directory containing MVSEC. Run the extraction from the repository root with the root on PYTHONPATH. The supplied windows.csv permits all analysis and plotting without the training data or a GPU.

    PYTHONPATH=. python /path/to/extract.py > /path/to/windows.csv

From this folder with NumPy, SciPy and Matplotlib installed, run the following commands.

    python analyze.py
    python plot.py

The figure labels refer to the 385-window sample provided here.
