# Results

Mean over sequences per run; `±` is the standard deviation over seeds.

| config | model | input | window | params | MVSEC_dt1 AEE | MVSEC_dt1 AEE_percent | MVSEC_dt1_ckpt-val_best AEE | MVSEC_dt1_ckpt-val_best AEE_percent | MVSEC_dt1_ckpt-val_od2_best AEE | MVSEC_dt1_ckpt-val_od2_best AEE_percent | MVSEC_dt1_stride50 AEE | MVSEC_dt1_stride50 AEE_percent | MVSEC_dt4 AEE | MVSEC_dt4 AEE_percent | MVSEC_dt4_ckpt-val_best AEE | MVSEC_dt4_ckpt-val_best AEE_percent | MVSEC_dt4_ckpt-val_od2_best AEE | MVSEC_dt4_ckpt-val_od2_best AEE_percent | train best_loss | train epoch_time_s | train epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALIFEVFlowNet | ALIFRecEVFlowNet | cnt2 | 1000 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.746 |  | 100.000 |
| ALIFFireNet | ALIFFireNet | cnt2 | 1000 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.718 |  | 100.000 |
| EVFlowNet | RecEVFlowNet | cnt2 | 1000 |  | 0.791 | 0.036 |  |  |  |  | 0.872 | 0.047 | 2.690 | 0.262 |  |  |  |  | 0.731 |  | 100.000 |
| FireFlowNet | FireFlowNet | cnt2 | 1000 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.748 |  | 100.000 |
| FireNet | FireNet | cnt2 | 1000 |  | 1.100 | 0.069 |  |  |  |  | 1.171 | 0.080 | 3.947 | 0.441 |  |  |  |  | 0.703 |  | 100.000 |
| LIFEVFlowNet | SpikingRecEVFlowNet | cnt2 | 1000 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.719 |  | 100.000 |
| LIFFireFlowNet | LIFFireFlowNet | cnt2 | 1000 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.731 |  | 100.000 |
| LIFFireNet | LIFFireNet | cnt2 | 1000 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.715 |  | 100.000 |
| LeakyEVFlowNet | LeakyRecEVFlowNet | cnt2 | 1000 |  | 0.953 | 0.051 |  |  |  |  | 1.038 | 0.068 | 3.338 | 0.364 |  |  |  |  | 0.703 |  | 100.000 |
| LeakyFireFlowNet | LeakyFireFlowNet | cnt2 | 1000 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.699 |  | 100.000 |
| LeakyFireNet | LeakyFireNet | cnt2 | 1000 |  | 1.132 | 0.081 |  |  |  |  | 1.207 | 0.091 | 4.070 | 0.429 |  |  |  |  | 0.704 |  | 100.000 |
| PLIFEVFlowNet | PLIFRecEVFlowNet | cnt2 | 1000 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.718 |  | 100.000 |
| PLIFFireNet | PLIFFireNet | cnt2 | 1000 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.715 |  | 100.000 |
| RNNEVFlowNet | RNNRecEVFlowNet | cnt2 | 1000 |  | 1.027 | 0.067 |  |  |  |  | 1.101 | 0.078 | 3.603 | 0.376 |  |  |  |  | 0.716 |  | 100.000 |
| RNNFireNet | RNNFireNet | cnt2 | 1000 |  | 1.206 | 0.086 |  |  |  |  | 1.275 | 0.096 | 4.382 | 0.478 |  |  |  |  | 0.706 |  | 100.000 |
| XLIFEVFlowNet | XLIFRecEVFlowNet | cnt2 | 1000 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.714 |  | 100.000 |
| XLIFFireNet | XLIFFireNet | cnt2 | 1000 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.716 |  | 100.000 |
| opt-cmax-timestamp_n30000 | CMaxOptimizer | cnt2 | 1000 | 0 |  |  |  |  |  |  | 1.174 | 0.084 |  |  |  |  |  |  |  |  |  |
| opt-cmax-variance_n30000 | CMaxOptimizer | cnt2 | 1000 | 0 |  |  |  |  |  |  | 1.740 | 0.168 |  |  |  |  |  |  |  |  |  |
| opt-gallego_n30000 | CMaxOptimizer | cnt2 | 1000 | 0 |  |  |  |  |  |  | 2.478 | 0.281 |  |  |  |  |  |  |  |  |  |
| opt-shiba_n30000 | ExternalCMax | cnt2 | 1000 | 0 |  |  |  |  |  |  | 0.909 | 0.059 |  |  |  |  |  |  |  |  |  |
| opt-zero_n30000 | CMaxOptimizer | cnt2 | 1000 | 0 |  |  |  |  |  |  | 1.602 | 0.126 |  |  |  |  |  |  |  |  |  |
| s2_evflownet-cnt_w1000 | EVFlowNet | cnt2 | 1000 | 14128552 | 1.734 | 0.172 |  |  |  |  |  |  | 6.346 | 0.556 |  |  |  |  | 0.713 | 368.528 | 100.000 |
| s2_evflownet-voxel5_w1000 | EVFlowNet | voxel5 | 1000 | 14130280 | 0.752 | 0.022 |  |  |  |  | 1.066 | 0.054 | 2.667 | 0.296 |  |  |  |  | 0.689 | 383.741 | 100.000 |
| s2_evflownet-voxel9_w7500 | EVFlowNet | voxel9 | 7500 | 14132584 | 2.054 | 0.211 |  |  |  |  | 1.942 | 0.170 | 8.386 | 0.841 |  |  |  |  | 0.672 | 139.936 | 100.000 |
| s5_evflownet-ts3pol_w1000 | EVFlowNet | ts6 | 1000 | 14130856 | 1.203 | 0.071 |  |  |  |  |  |  | 4.423 | 0.517 |  |  |  |  | 0.693 | 396.749 | 100.000 |
| s5_evflownet-ts5pol_w1000 | EVFlowNet | ts10 | 1000 | 14133160 | 1.282 | 0.093 |  |  |  |  |  |  | 4.704 | 0.529 |  |  |  |  | 0.693 | 417.327 | 100.000 |
| s5b_evflownet-cnt_w1000 | EVFlowNet | cnt2 | 1000 | 14128552 | 1.267 | 0.096 | 1.525 | 0.140 | 1.445 | 0.125 |  |  | 4.601 | 0.507 | 5.541 | 0.526 | 5.255 | 0.529 | 0.694 | 364.830 | 200.000 |
| s5b_evflownet-ts5pol_w1000 | EVFlowNet | ts10 | 1000 | 14133160 | 1.154 | 0.066 | 1.240 | 0.074 | 1.255 | 0.071 |  |  | 4.209 | 0.496 | 4.510 | 0.536 | 4.619 | 0.555 | 0.693 | 415.668 | 100.000 |
| s5b_evflownet-voxel5_w1000 | EVFlowNet | voxel5 | 1000 | 14130280 | 0.807 | 0.024 | 0.794 | 0.027 | 0.762 | 0.023 |  |  | 2.897 | 0.345 | 2.830 | 0.317 | 2.737 | 0.309 | 0.691 | 375.600 | 100.000 |
| s6_evflownet-tsn_w1000 | EVFlowNet | ts2 | 1000 | 14128552 | 0.814 | 0.028 | 0.899 | 0.036 | 1.351 | 0.099 |  |  | 2.892 | 0.330 | 3.276 | 0.380 | 4.933 | 0.574 | 0.686 | 388.174 | 200.000 |
| s6_evflownet-tsv20_w1000 | EVFlowNet | ts2 | 1000 | 14128552 | 0.962 | 0.036 |  |  |  |  |  |  | 3.455 | 0.443 |  |  |  |  | 0.703 | 385.889 | 100.000 |
| s6_evflownet-tsw20-vel_w1000 | EVFlowNet | ts2 | 1000 | 14128552 | 0.835 | 0.013 |  |  | 0.755 | 0.014 |  |  | 3.078 | 0.428 |  |  | 2.729 | 0.330 | 0.690 | 376.427 | 100.000 |
| s6_evflownet-tsw20_w1000 | EVFlowNet | ts2 | 1000 | 14128552 | 1.255 | 0.089 | 1.524 | 0.092 | 1.245 | 0.073 |  |  | 4.567 | 0.512 | 5.657 | 0.748 | 4.576 | 0.556 | 0.694 | 378.279 | 100.000 |
| s6_evflownet-tsw5-vel_w1000 | EVFlowNet | ts2 | 1000 | 14128552 | 0.812 | 0.013 |  |  | 0.892 | 0.013 |  |  | 2.985 | 0.397 |  |  | 3.330 | 0.468 | 0.690 | 381.623 | 100.000 |
| s6_evflownet-tsw5_w1000 | EVFlowNet | ts2 | 1000 | 14128552 | 1.288 | 0.071 | 1.621 | 0.128 | 1.621 | 0.128 |  |  | 4.768 | 0.602 | 5.916 | 0.700 | 5.916 | 0.700 | 0.694 | 389.293 | 100.000 |
| s6_evflownet-tsw80-vel_w1000 | EVFlowNet | ts2 | 1000 | 14128552 | 1.049 | 0.044 |  |  | 0.905 | 0.028 |  |  | 3.706 | 0.404 |  |  | 3.309 | 0.415 | 0.696 | 379.502 | 100.000 |
| s6_evflownet-tsw80_w1000 | EVFlowNet | ts2 | 1000 | 14128552 | 1.468 | 0.122 | 1.384 | 0.092 | 1.384 | 0.092 |  |  | 5.506 | 0.560 | 5.065 | 0.608 | 5.065 | 0.608 | 0.698 | 394.879 | 100.000 |
| s6_gru-evflownet-cnt-lr5e-05_w1000 | RecEVFlowNet | cnt2 | 1000 | 32932072 | 0.838 | 0.039 | 0.845 | 0.042 | 0.845 | 0.042 |  |  | 2.847 | 0.285 | 2.896 | 0.293 | 2.896 | 0.293 | 0.694 | 480.876 | 200.000 |
| s6_gru-evflownet-tsn-lr5e-05_w1000 | RecEVFlowNet | ts2 | 1000 | 32932072 | 0.865 | 0.045 | 0.855 | 0.042 | 0.820 | 0.037 |  |  | 2.882 | 0.281 | 2.921 | 0.301 | 2.824 | 0.293 | 0.699 | 487.631 | 100.000 |
| s6_gru-evflownet-tsn_w1000 | RecEVFlowNet | ts2 | 1000 | 32932072 | 181.365 | 1.000 |  |  |  |  |  |  | 734.865 | 1.000 |  |  |  |  | 1.968 | 495.424 | 2.000 |
| s6_gru-evflownet-tsw20-lr5e-05_w1000 | RecEVFlowNet | ts2 | 1000 | 32932072 | 0.720 | 0.030 | 0.786 | 0.035 | 0.694 | 0.026 |  |  | 2.492 | 0.233 | 2.672 | 0.259 | 2.345 | 0.219 | 0.694 | 496.981 | 100.000 |
| s6_gru-evflownet-tsw20_w1000 | RecEVFlowNet | ts2 | 1000 | 32932072 |  |  | 0.899 | 0.046 | 0.851 | 0.038 |  |  |  |  | 3.172 | 0.337 | 3.013 | 0.335 | 0.704 | 485.715 | 100.000 |
| s6_gru-evflownet-tsw5-lr5e-05_w1000 | RecEVFlowNet | ts2 | 1000 | 32932072 | 0.763 | 0.035 | 0.844 | 0.044 | 0.825 | 0.035 |  |  | 2.619 | 0.259 | 2.910 | 0.294 | 2.901 | 0.299 | 0.698 | 484.965 | 100.000 |
| s6_gru-evflownet-tsw5_w1000 | RecEVFlowNet | ts2 | 1000 | 32932072 | 1.933 | 0.158 |  |  |  |  |  |  | 7.047 | 0.808 |  |  |  |  | 0.848 | 498.784 | 2.000 |
| s6_gru-evflownet-tsw80-lr5e-05_w1000 | RecEVFlowNet | ts2 | 1000 | 32932072 | 0.677 | 0.021 | 0.714 | 0.030 | 0.685 | 0.024 |  |  | 2.367 | 0.232 | 2.445 | 0.235 | 2.362 | 0.223 | 0.695 | 486.274 | 100.000 |
| s6_gru-evflownet-voxel5-lr5e-05_w1000 | RecEVFlowNet | voxel5 | 1000 | 32933800 | 0.830 | 0.043 | 0.829 | 0.040 | 0.829 | 0.040 |  |  | 2.842 | 0.283 | 2.834 | 0.290 | 2.834 | 0.290 | 0.694 | 490.864 | 100.000 |
| s6_gru-evflownet-voxel5_w1000 | RecEVFlowNet | voxel5 | 1000 | 32933800 | 0.791 | 0.038 | 0.805 | 0.033 | 0.805 | 0.033 |  |  | 2.719 | 0.269 | 2.807 | 0.300 | 2.807 | 0.300 | 0.699 | 492.274 | 100.000 |
