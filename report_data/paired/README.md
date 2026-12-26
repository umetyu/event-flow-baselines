# S14–S17 matched checkpoints

These figures use the [saved measurements](../kuma/metrics/). A dash indicates a missing measurement or an undefined correlation. Results are provisional and use one seed. Compare measured entries in the same column. The shading spans the observed range in each group and can exaggerate small differences.

![Validation and test AEE](flow.svg)

[Paired differences in pixels](deltas.csv) subtract the control from the candidate using unrounded values. A negative difference means lower AEE. OD2 averages five consecutive epochs ending at the stated epoch. The four-sequence MVSEC test mean uses the checkpoint at that epoch. Model decisions use OD2 only.

- S14 compares each pair representation with Static, Multi-τ and Miconi. S16 changes the timing of the pair interaction relative to Spatial.
- S15 compares Separate, Centered and Smooth with the original S10 affine model for each input. S17 removes three correction coefficients from Centered.

![Relative inverse depth and ground truth agreement](depth.svg)

The four-sequence test and the ten Indoor Flying 1 frames are reserved for reporting. A lower flow error alone does not establish better depth. The uniform baseline has constant inverse depth, so its rank correlation is undefined.

After syncing the metrics, run `python3 analysis/flow/paired.py` from the repository root to regenerate both figures and the table.
