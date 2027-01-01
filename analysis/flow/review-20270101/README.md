# MVSEC dt1 figures, 1 January 2027

The figures use the minimum training loss checkpoints. The seven reported scores are equal-weight means over the four sequences in [min_loss.csv](../../../report_data/kuma/min_loss.csv). The affine run S23_02 returned constant coefficients on sampled inputs. Its loss is shown for diagnosis. The S23_01 evaluation was pending.

For direct flow, S14_04 uses fixed spatial averaging and S21_01 learns three spatial filters. Both start with the same spatial averaging operation, use the same local update and select epoch 198. Their AEE values were 0.8400 and 0.8102 px respectively for seed 0. Only S21_01 appears in the main chart.

Run plot.py from this directory with NumPy and Matplotlib. Supply reference.npz from [extract_frame.py](../extract_frame.py) and example.npz from [extract_review_frame.py](../extract_review_frame.py) using the original run directories on Kuma. Both scripts write binary data to standard output. The plot checks that time interval, target and mask agree. The archives are excluded from this snapshot. Run method.py with ReportLab and the macOS Arial fonts to reproduce the schematic.
