# S21 cross-scale coupling

Internal diagnostic for CNN + Hebbian direct flow, seed 0, epoch 198 (first minimum of training loss in 200 epochs). The same S21 checkpoint is used for every sample. The feature extractor keeps all six input time surfaces. It also appends the symmetric off-diagonal weights between scales after four updates, separately for each polarity. There is no per-scale mixture.

For each MVSEC sequence, select 32 evenly spaced starting event indices and take 1,000 events per window, matching training window size. Reset state at each window. This uses raw events without augmentation or hot-pixel filtering. These windows are independent of ground-truth frame boundaries and differ from the dt1 evaluation intervals.

Sum the absolute value of each final symmetric pair map over both polarities and the full image. Divide by the sum for all three pairs within that window. Average these shares with equal weight per window and sequence. The 20–80 ms pair was largest in all 128 sampled windows. To describe participation by scale, the split columns assign half of each pair share to each endpoint. This convention gives 30.58%, 35.35%, 34.07% for 5, 20, 80 ms. It ignores the sign and excludes the original six channels. Neither summary measures influence on flow or AEE.

Run measure.py from the S21 code directory with the training environment, EVFLOW_DATA and PYTHONPATH=. set, redirecting stdout to windows.csv. Run python3 summarize.py > summary.csv in this directory to reproduce the averages. Only aggregate map magnitudes and event indices are stored.
