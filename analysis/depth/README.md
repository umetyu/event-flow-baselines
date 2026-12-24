# Reproduce the depth comparison

[Results and measurement details](../../report_data/depth/) cover 7 checkpoints at 10 common timestamps. Depth GT is used only in the offline comparison. The original model parameters and full sensor recordings stay on Kuma.

For the original run layout, set EVFLOW_DATA to the preprocessed data directory and ACC13_ROOT to the parent of the S10 runs directory. From the project root, run the commands below in a GPU allocation. Use a separate copy of the scripts if you want to preserve earlier outputs. These commands read the current checkpoints. The original intermediate predictions are already saved in Acc13-Depth-maps.npz.

~~~bash
export PYTHONPATH="$PWD"
python analysis/depth/extract.py
cd analysis/depth
python check_gt.py "$ACC13_ROOT/depth_gt" "$EVFLOW_DATA/MVSEC/indoor_flying1_data.h5"
mkdir -p comparison
python plot.py comparison
python draw_gt.py comparison
~~~

To reproduce the **archived numbers** using the original predictions, place the two NPZ files from report_data/depth in a fresh working directory. Use the code below to reconstruct the arrays needed by metrics_gt.py. Neither network weights nor new inference are required. Run check_gt.py as above from that directory, pointing to the analysis scripts by path. Then run metrics_gt.py with an existing output directory. The camera frames are required only for plotting.

~~~python
import numpy as np
p = np.load("Acc13-Depth-maps.npz")
e = np.load("event_mask.npz")
assert np.array_equal(p["dt1_index"], e["dt1_index"])
ids = [13, 2, 4, 6, 8, 10, 12]
np.savez("depth.npz", ids=ids, t=p["time_s"], idx=p["dt1_index"],
         counts=e["active"][:, None], **{f"rho{i}": r for i, r in zip(ids, p["relative_inverse_depth"])},
         **{f"epoch{i}": n for i, n in zip(ids, p["epochs"])})
~~~

The separate diag.py and ablate.py probes use the S10 checkpoint layout. Run from the project root. The raw reports diag.json and ablate.csv are preserved. The probe measurements use different epochs from the archived predictions. For S11, use the training depth CSV because the prediction heads include normalization.
