# S21 cross-scale coupling

Internal diagnostic for CNN + Hebbian direct flow, seed 0, epoch 198 (first minimum of training loss in 200 epochs). The same S21 checkpoint is used for every sample. The feature extractor keeps all six input time surfaces. It also appends the symmetric off-diagonal weights between scales after four updates, separately for each polarity. There is no per-scale mixture.

For each MVSEC sequence, select 32 evenly spaced starting event indices and take 1,000 events per window, matching training window size. Reset state at each window. This uses raw events without augmentation or hot-pixel filtering. These windows are independent of ground-truth frame boundaries and differ from the dt1 evaluation intervals.

Sum the absolute value of each final symmetric pair map over both polarities and the full image. Divide by the sum for all three pairs within that window. Average these shares with equal weight per window and sequence. The 20–80 ms pair was largest in all 128 sampled windows. To describe participation by scale, the split columns assign half of each pair share to each endpoint. This convention gives 30.58%, 35.35%, 34.07% for 5, 20, 80 ms. It ignores the sign and excludes the original six channels. Neither summary measures influence on flow or AEE.

Run measure.py from the S21 code directory with the training environment, EVFLOW_DATA and PYTHONPATH=. set, redirecting stdout to windows.csv. Run python3 summarize.py > summary.csv in this directory to reproduce the averages. Only aggregate map magnitudes and event indices are stored.

## Image speed and window duration

![Scatter plots of coupling shares versus speed and window duration](speed.png)

Match each of the same 128 windows to the MVSEC dt1 interval covering its midpoint. Use the interval-end flow map as in the project loader. For each active pixel with finite nonzero GT displacement, divide its magnitude by the GT interval in seconds. Average those speeds over the valid pixels. This is apparent image speed, not drone speed. GT is used only for the diagnostic. Require at least 50 valid pixels. Of 126 matched windows, 102 fall fully inside their matched interval (25, 27, 25, 25 respectively). Use these 102 for the main analysis. Even then, speed is averaged over the GT interval and cannot resolve faster within-interval changes.

The [summary](speed_summary.csv) reports Spearman correlations across windows with equal weight per retained window. The strength columns use summed absolute coupling and the share columns use its fraction of the three-pair total. Single scales use the half-split convention above. The 5 ms share rises from 30.87% to 31.47% between the slowest and fastest speed quartiles. Its association with speed (+0.54) is much weaker than with duration (−0.97). Speed and duration correlate at −0.54. Rank each variable within each sequence, standardize, regress the speed and coupling ranks separately on duration ranks within sequence, then correlate the pooled residuals. Adjusted correlations of speed with the 5, 20 and 80 ms shares are −0.05, −0.15 and +0.17.

The midpoint group includes boundary crossings. The masked columns restrict coupling sums to the GT-valid active pixels, excluding surrounding pixels reached by the spatial filter. The 5 ms share versus speed changes sign under this mask (−0.40). Median within-window pixel correlations between local speed and local scale strength are +0.06 for each scale. Correlations are descriptive. Relative shares sum to one and do not establish speed-specific adaptation or predictive importance.

Run speed_measure.py like measure.py, redirecting stdout to speed_windows.csv. Run python3 speed_analysis.py and python3 speed_plot.py here to reproduce the table and figure. The analysis verifies the full-image strengths against windows.csv.
