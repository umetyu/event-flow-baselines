# Optical flow and depth comparisons

The [primary comparison](../kuma/min_loss.csv) uses the epoch with the lowest training loss for each model. The first table shows each test sequence separately.

![Test and validation AEE at the minimum training loss](min_loss.svg)

## Supplementary S14–S22 matched checkpoints

These figures use the [saved measurements](../kuma/metrics/). A dash indicates a missing measurement or an undefined correlation. Results are provisional and use one seed. Compare measured entries in the same column. The shading spans the observed range in each group and can exaggerate small differences.

![Validation and test AEE](flow.svg)

[Paired differences in pixels](deltas.csv) subtract the control from the candidate using unrounded values. A negative difference means lower AEE. OD2 averages five consecutive epochs ending at the stated epoch. The four-sequence MVSEC test mean uses the checkpoint at that epoch. Model decisions use OD2 only.

- S14 compares each pair representation with Static, Multi-τ and Miconi. S16 changes the timing of the pair interaction relative to Spatial. [S19](../../cluster/kuma/evflow-pixel-oja-20261227/) removes the spatial average from S14 Oja and compares with both Oja and Pixel.
- [S21](../../cluster/kuma/evflow-conv-oja-20261229/) replaces the fixed spatial average in S14 Oja with a trainable 3×3 convolution per time scale. The local Hebbian update takes the convolution outputs as its input. Compare with S14 Oja first and S14 Pixel second.
- S15 compares Separate, Centered and Smooth with the original S10 affine model for each input. S17 removes three correction coefficients from Centered. [S18 Angular](../../cluster/kuma/evflow-angular-20261227/) keeps the same six outputs as S17 and separates rotation and translation in the flow equation.

## Checkpoint selection and test AEE

[Differences at the minimum training loss](min_loss_deltas.csv) compare each model with its controls at their independently selected epochs. A negative difference favors the candidate. Blank cells indicate pending evaluations. Both epochs and their individual OD2 validation scores are included. The four-sequence test mean gives each MVSEC sequence equal weight.

The ranking depends on checkpoint selection. S14 Static scored 0.7921 px at its minimum training loss (epoch 197), ahead of S14 Oja at 0.8400 px (epoch 198). At epoch 200 the order reversed, with 0.8612 and 0.8150 px respectively. Static uses products of the final time surfaces. The comparison against the matched fixed-filter control, S14 Spatial, instead favors Oja by 0.0309 px at minimum training loss. These observations cover one seed.

### Spatial filters and local updates

Both S21 and S14 Oja reached their minimum training loss at epoch 198. Replacing the fixed spatial mean with a learned convolution reduced test AEE on all four sequences, from 0.8400 to 0.8102 px on average (3.55%). At the selected checkpoints S21 was 5.11% below Multi-τ (0.8539 px), only 0.0013 px below Pixel (0.8116 px), and 0.0290 px above Voxel (0.7812 px). The comparison with S14 Oja isolates the spatial filter. The comparison with S22 tests the sequential update with learned spatial filters.

### Affine motion with relative inverse depth

| Input | S10 original | S15 Separate | S15 Centered | S15 Smooth | S17 Tied | S18 Angular |
|---|---:|---:|---:|---:|---:|---:|
| Voxel | 0.9101 | 0.8812 | 0.8714 | 0.8889 | 0.8832 | 0.9690 |
| Accumulated TS 20 ms | 1.0215 | 0.9914 | 0.9756 | 1.1491 | 0.9902 | 0.9828 |

At the minimum training loss, Centered reduced test AEE relative to the original depth model by 0.0386 px on Voxel and 0.0460 px on TS 20 ms. The Voxel result was below the affine-only error of 0.9241 px but above direct flow at 0.7812 px. The separate depth check below uses ten IF1 frames at fixed epochs. Its ranking cannot be inferred from flow AEE.

## Training results at 200 epochs

All 18 runs in S14–S21 reached epoch 200. The [evaluation table](../kuma/scores.csv) separates the test measurements taken during training from the independent reruns of checkpoint 0199.

- Pixel had the lowest dense OD2 validation AEE (1.9793 px). Lagging the pair update increased validation error at four of five checkpoints. Removing spatial averaging from Oja helped at four checkpoints, but Pixel Oja still trailed Pixel at four. [S20](../../cluster/kuma/evflow-diagonal-20261228/) replaced the cross-scale products in Pixel with squared changes at each scale. Pixel achieved lower OD2 validation AEE at all five checkpoints. At 200 epochs the gap was 0.0337 px (1.67% of S20). The test AEE from the training logs was 0.8581 px for Pixel and 0.8857 px for S20. This comparison supports keeping the cross-scale terms for this seed.
- S21 improved on S14 Oja at epochs 20 and 50 on OD2, then trailed it at 100, 150 and 200. The final five-epoch means were 2.1065 px for S21 and 2.0700 px for S14 Oja. [S22](../../cluster/kuma/evflow-conv-pair-20261230/) keeps the learned filters and replaces the sequential update with mean pairwise products.
- Oja had the lowest dense test AEE at epoch 200 (0.8150 px), down 5.36% from Static. At epoch 150 it trailed Static. The final ranking is specific to this checkpoint and seed.
- For Voxel, Smooth had the lowest validation AEE (2.3136 px). Angular improved on Tied in all five TS 20 ms validation comparisons and in just one Voxel comparison. At epoch 200, Angular trailed Tied on the test set for both inputs.
- On the ten IF1 frames, Voxel Tied had mean relative inverse-depth MAE 0.3584 versus 0.3722 for uniform depth. Its mean rank correlation was 0.265. These measurements do not establish metric depth accuracy.

![Relative inverse depth and ground truth agreement](depth.svg)

The four-sequence test and the ten Indoor Flying 1 frames are reserved for reporting. A lower flow error alone does not establish better depth. The uniform baseline has constant inverse depth, so its rank correlation is undefined.

### How consistent is the depth signal?

All 15 evaluations across S15, S17 and S18 used the same ten IF1 frames, ground truth indices and pixel counts. The table counts checkpoints with lower mean relative inverse-depth MAE than a uniform prediction. Each column uses its own uniform reference. The five checkpoints share one training run and the same frames.

| Model | All valid pixels | Valid pixels with events |
|---|---:|---:|
| S17 Voxel | 5/5 | 5/5 |
| S18 Voxel | 2/5 | 0/5 |
| S17 TS 20 ms | 0/5 | 0/5 |
| S18 TS 20 ms | 0/5 | 0/5 |

S17 Voxel reduced MAE by 2.9–4.1% on all valid pixels and 2.2–4.8% on event pixels. Its mean rank correlation on valid pixels ranged from 0.183 to 0.265. This is a modest, repeatable gain on these frames. S18 Voxel improved by 4.4% at [epoch 150](../kuma/metrics/gt-s18-ep150-summary.csv) and by just 0.1% at [epoch 200](../kuma/metrics/gt-s18-ep200-summary.csv). Its event-pixel MAE exceeded the uniform reference at both checkpoints. For TS 20 ms, S18's improvement over S17 in OD2 flow error did not translate into lower depth error than a uniform prediction on IF1.

After syncing the metrics, run `python3 analysis/flow/paired.py` from the repository root to regenerate the flow and depth figures and the difference tables.

## Camera motion and inverse depth

![Motion and relative inverse-depth accuracy](if1-motion.svg)

For the 200-epoch S15 TS 20 ms checkpoints, we matched the ten [Indoor Flying 1 depth measurements](../kuma/metrics/gt-s15-ep200-frames.csv) to [MVSEC](https://daniilidis-group.github.io/mvsec/download/) left-camera poses. Each dt1 input starts at timestamp i and ends at i + 1 in the processed flow_dt1 array. We linearly interpolated positions and used spherical interpolation of orientations at both endpoints. The speeds below are displacement magnitude and relative rotation angle divided by elapsed time, not accumulated path lengths. Each window lasted approximately 31.86 ms.

A win means lower relative inverse-depth MAE than a uniform prediction on all valid pixels of the same frame. Each model had seven wins and three losses. The two models use the same frames, and the winning sets differ. Spearman correlations compare motion with uniform MAE minus model MAE across the ten frames.

| Model | Mean translation, win / loss (m/s) | Mean rotation, win / loss (deg/s) | Translation correlation | Rotation correlation |
|---|---:|---:|---:|---:|
| Centered | 0.479 / 0.631 | 10.54 / 6.59 | −0.37 | +0.30 |
| Smooth | 0.468 / 0.656 | 10.02 / 7.81 | −0.82 | +0.14 |

With a threefold longer pose window around the same midpoint, translation correlations were −0.28 and −0.75, while angular correlations were −0.03 and +0.08. Frames 950 and 1061 have similar angular speeds (9.61 and 9.53 deg/s) but different translation speeds (0.20 and 0.72 m/s). Both models beat the uniform baseline on 950 and lost on 1061. These selected frames from one sequence cannot isolate the effect of motion from scene geometry or event density. They serve as diagnostics only.

[Per-window motion](if1-motion.csv) · [Sensitivity checks](if1-motion-stats.csv). In the statistics, rho_gain uses MAE reduction, rho_depth_rank uses within-frame depth rank correlation, and loo_min and loo_max are the extremes of rho_gain when omitting one frame. The event region restricts the metric to valid pixels with events.

Run [extract.py](../../analysis/depth/motion/extract.py) in the directory containing indoor_flying1_gt.hdf5 with the processed sequence under ~/evflow-data/MVSEC. Redirect stdout to report_data/paired/if1-motion.csv and run [compare.py](../../analysis/depth/motion/compare.py) to reproduce the statistics and chart. Only derived values are saved.
