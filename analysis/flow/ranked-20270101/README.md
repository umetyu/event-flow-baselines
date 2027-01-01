# Illustration of the five-model AEE ranking

Figure 2 compares three voxel outputs and three direct inputs, with voxel direct shared across both groups. The selection is conditioned on ranking. Use the four-sequence means to compare performance. The example illustrates the ordering and exaggerates the direct versus affine margin.

On Kuma, run [select_interval.py](../select_interval.py) from the S25 code directory with the training environment and EVFLOW_DATA set, and redirect standard output to representative.npz. Run plot_interval.py in this directory with that archive and the repository results present. The generated archive is excluded from Git. No training or checkpoint selection used these examples.

We sampled 72 evenly spaced dt1 indices on indoor_flying1. We required at least 2,000 events and 2,000 valid pixels, with a positive input duration. Of 54 eligible intervals, four preserved the full ordering by mean AEE. We selected the interval with the smallest root mean square deviation from the five model means among these four. The selected interval (index 133, 4.293–4.325 s) contained 3,900 valid pixels. All predictions use the same mask and the earliest minimum-training-loss checkpoint of each run. The rank_penalty column is zero for a full match and one otherwise.

[All candidate scores](interval_scores.csv) · [Same-interval flow estimates](flow.pdf) · [Four-sequence means](scores.pdf)

### Exploratory affine projection

[Diagnostic code](../affine_projection.py) · [Two available examples](projection.csv)

Fit the six affine coefficients by least squares on all event-active pixels of the predicted voxel direct flow. Add the non-affine residual of S17, obtained by subtracting its own affine fit on the same pixels. Use GT only for scoring. This combines two networks at inference and is not a result for a standalone affine + depth model. The residual is not a measurement of depth accuracy. The two saved intervals are from a single sequence, including the ranking-selected illustration. No average improvement over the benchmark is implied.
