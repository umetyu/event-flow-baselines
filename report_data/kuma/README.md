# Kuma 実験一覧

集計日時 2026-12-30T01:34:06+01:00。57 条件のうち 56 条件で200 epoch目のMVSEC AEEを記録済み。

[数値一覧](scores.csv) · [ジョブIDと状態](jobs.csv) · [系列ごとの評価](evaluation.csv) · [学習曲線用CSV](metrics/) · [実際の設定](configs/) · [GPUテスト](checks/) · [深度とGT](../depth/)

AEEはIndoor Flying 1〜3とOutdoor Day 1のdt1を各系列で計算し、4系列を等しく平均した値（px）。小さいほど良い。表の実験名から設定、進捗から学習ログを開けます。空欄と「—」は未測定です。

- **200 epoch** は学習ログのepoch列が199の行で測ったAEE。**直近の測定** には測定したepochを併記しています。
- **別評価** は従来版では学習lossが最小の重み、S10〜S21では200 epochの重みを別ジョブで評価した結果です。評価の対象は scores.csv の eval_checkpoint で確認できます。
- 学習ログのepochは0始まりです。表と .tanh.csv、.depth.csv のepochは1始まりです。OD2は検証用です。
- 同じ実験名でも、旧Izar版と再学習後の設定は異なることがあります。旧結果は[以前の記録](../)に保存しています。

## Reset TS・Affine・Hebbian（従来版）

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s6_tsv20](configs/s6_evflownet-tsv20_w1000_seed0.yml) | [200](metrics/s6_evflownet-tsv20_w1000_seed0.csv) | 0.8872 (ep. 200) | 0.8872 | 0.8872 | completed / completed |
| [s6_tsv5](configs/s6_evflownet-tsv5_w1000_seed0.yml) | [200](metrics/s6_evflownet-tsv5_w1000_seed0.csv) | 0.9439 (ep. 200) | 0.9439 | 0.9310 | completed / completed |
| [s6_tsv80](configs/s6_evflownet-tsv80_w1000_seed0.yml) | [200](metrics/s6_evflownet-tsv80_w1000_seed0.csv) | 1.1074 (ep. 200) | 1.1074 | 1.0241 | completed / completed |
| [s6_tsvm](configs/s6_evflownet-tsvm_w1000_seed0.yml) | [200](metrics/s6_evflownet-tsvm_w1000_seed0.csv) | 0.9080 (ep. 200) | 0.9080 | 0.8181 | completed / completed |
| [s6_gru-tsv20](configs/s6_gru-evflownet-tsv20-lr5e-05_w1000_seed0.yml) | [200](metrics/s6_gru-evflownet-tsv20-lr5e-05_w1000_seed0.csv) | 0.9083 (ep. 200) | 0.9083 | 0.8037 | completed / completed |
| [s6_gru-tsv5](configs/s6_gru-evflownet-tsv5-lr5e-05_w1000_seed0.yml) | [200](metrics/s6_gru-evflownet-tsv5-lr5e-05_w1000_seed0.csv) | 1.1249 (ep. 200) | 1.1249 | 0.8217 | completed / completed |
| [s6_gru-tsv80](configs/s6_gru-evflownet-tsv80-lr5e-05_w1000_seed0.yml) | [200](metrics/s6_gru-evflownet-tsv80-lr5e-05_w1000_seed0.csv) | 0.7817 (ep. 200) | 0.7817 | 0.8010 | completed / completed |
| [s6_gru-tsvm](configs/s6_gru-evflownet-tsvm-lr5e-05_w1000_seed0.yml) | [200](metrics/s6_gru-evflownet-tsvm-lr5e-05_w1000_seed0.csv) | 0.8368 (ep. 200) | 0.8368 | 0.8220 | completed / completed |
| [s7_tsv5-aff1](configs/s7_evflownet-tsv5-aff1_w1000_seed0.yml) | [200](metrics/s7_evflownet-tsv5-aff1_w1000_seed0.csv) | 1.6344 (ep. 200) | 1.6344 | 1.6241 | completed / completed |
| [s9_tsvm-hebb-spatial](configs/s9_evflownet-tsvm-hebb-spatial_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-spatial_w1000_seed0.csv) | 0.8297 (ep. 200) | 0.8297 | 0.8407 | completed / completed |
| [s9_tsvm-hebb-temporal](configs/s9_evflownet-tsvm-hebb-temporal_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-temporal_w1000_seed0.csv) | 0.8853 (ep. 200) | 0.8853 | 0.8851 | completed / completed |
| [s9_tsvm-hebb](configs/s9_evflownet-tsvm-hebb_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb_w1000_seed0.csv) | 0.8536 (ep. 200) | 0.8536 | 0.8598 | completed / completed |
| [s7_voxel5-aff1](configs/s7_evflownet-voxel5-aff1_w1000_seed0.yml) | [200](metrics/s7_evflownet-voxel5-aff1_w1000_seed0.csv) | 0.9012 (ep. 200) | 0.9012 | 0.9241 | completed / completed |
| [s9_tsvm-hebb-pixelwise-fused2](configs/s9_evflownet-tsvm-hebb-pixelwise-fused2_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-pixelwise-fused2_w1000_seed0.csv) | 0.9424 (ep. 200) | 0.9424 | 0.8870 | completed / completed |
| [s9_tsvm-hebb-pixelwise-spatiotemporal](configs/s9_evflownet-tsvm-hebb-pixelwise-spatiotemporal_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-pixelwise-spatiotemporal_w1000_seed0.csv) | 0.9223 (ep. 200) | 0.9223 | 0.8400 | completed / completed |
| [s9_tsvm-hebb-pixelwise](configs/s9_evflownet-tsvm-hebb-pixelwise_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-pixelwise_w1000_seed0.csv) | 0.8479 (ep. 200) | 0.8479 | 0.8681 | completed / completed |
| [s9_tsvm-hebb-global-adaptive](configs/s9_evflownet-tsvm-hebb-global-adaptive_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-global-adaptive_w1000_seed0.csv) | 0.9127 (ep. 200) | 0.9127 | 0.8623 | completed / completed |
| [s9_tsvm-differentiable-hebbian](configs/s9_evflownet-tsvm-differentiable-hebbian_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-differentiable-hebbian_w1000_seed0.csv) | 0.8197 (ep. 200) | 0.8197 | 0.8242 | completed / completed |
| [s9_tsvm-learnable-mixing](configs/s9_evflownet-tsvm-learnable-mixing_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-learnable-mixing_w1000_seed0.csv) | 1.0008 (ep. 200) | 1.0008 | 0.9191 | completed / completed |
| [s9_tsvm-hebb-lagged-spatial](configs/s9_evflownet-tsvm-hebb-lagged-spatial_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-lagged-spatial_w1000_seed0.csv) | 0.8403 (ep. 200) | 0.8403 | 0.8110 | completed / completed |

## 全イベント積算とVoxel（S10）

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s10_01_ts5-dense](configs/s10_01_evflownet-ts5-dense_w1000_seed0.yml) | [200](metrics/s10_01_evflownet-ts5-dense_w1000_seed0.csv) | 0.9635 (ep. 200) | 0.9635 | 0.9635 | completed / completed |
| [s10_02_ts5-ad1](configs/s10_02_evflownet-ts5-ad1_w1000_seed0.yml) | [200](metrics/s10_02_evflownet-ts5-ad1_w1000_seed0.csv) | 1.1022 (ep. 200) | 1.1022 | 1.1022 | completed / completed |
| [s10_03_ts20-dense](configs/s10_03_evflownet-ts20-dense_w1000_seed0.yml) | [200](metrics/s10_03_evflownet-ts20-dense_w1000_seed0.csv) | 0.8809 (ep. 200) | 0.8809 | 0.8809 | completed / completed |
| [s10_04_ts20-ad1](configs/s10_04_evflownet-ts20-ad1_w1000_seed0.yml) | [200](metrics/s10_04_evflownet-ts20-ad1_w1000_seed0.csv) | 1.0082 (ep. 200) | 1.0082 | 1.0082 | completed / completed |
| [s10_05_ts80-dense](configs/s10_05_evflownet-ts80-dense_w1000_seed0.yml) | [200](metrics/s10_05_evflownet-ts80-dense_w1000_seed0.csv) | 0.9770 (ep. 200) | 0.9770 | 0.9770 | completed / completed |
| [s10_06_ts80-ad1](configs/s10_06_evflownet-ts80-ad1_w1000_seed0.yml) | [200](metrics/s10_06_evflownet-ts80-ad1_w1000_seed0.csv) | 1.1133 (ep. 200) | 1.1133 | 1.1133 | completed / completed |
| [s10_07_multi-dense](configs/s10_07_evflownet-multi-dense_w1000_seed0.yml) | [200](metrics/s10_07_evflownet-multi-dense_w1000_seed0.csv) | 0.8615 (ep. 200) | 0.8615 | 0.8615 | completed / completed |
| [s10_08_multi-ad1](configs/s10_08_evflownet-multi-ad1_w1000_seed0.yml) | [200](metrics/s10_08_evflownet-multi-ad1_w1000_seed0.csv) | 1.0726 (ep. 200) | 1.0726 | 1.0726 | completed / completed |
| [s10_09_miconi-dense](configs/s10_09_evflownet-miconi-dense_w1000_seed0.yml) | [200](metrics/s10_09_evflownet-miconi-dense_w1000_seed0.csv) · [飽和率](metrics/s10_09_evflownet-miconi-dense_w1000_seed0.tanh.csv) | 0.8395 (ep. 200) | 0.8395 | 0.8395 | completed / completed |
| [s10_10_miconi-ad1](configs/s10_10_evflownet-miconi-ad1_w1000_seed0.yml) | [200](metrics/s10_10_evflownet-miconi-ad1_w1000_seed0.csv) · [飽和率](metrics/s10_10_evflownet-miconi-ad1_w1000_seed0.tanh.csv) | 0.9031 (ep. 200) | 0.9031 | 0.9031 | completed / completed |
| [s10_11_spatial-dense](configs/s10_11_evflownet-spatial-dense_w1000_seed0.yml) | [200](metrics/s10_11_evflownet-spatial-dense_w1000_seed0.csv) · [飽和率](metrics/s10_11_evflownet-spatial-dense_w1000_seed0.tanh.csv) | 0.9168 (ep. 200) | 0.9168 | 0.9168 | completed / completed |
| [s10_12_spatial-ad1](configs/s10_12_evflownet-spatial-ad1_w1000_seed0.yml) | [200](metrics/s10_12_evflownet-spatial-ad1_w1000_seed0.csv) · [飽和率](metrics/s10_12_evflownet-spatial-ad1_w1000_seed0.tanh.csv) | 1.0347 (ep. 200) | 1.0347 | 1.0347 | completed / completed |
| [s10_13_voxel5-ad1](configs/s10_13_evflownet-voxel5-ad1_w1000_seed0.yml) | [200](metrics/s10_13_evflownet-voxel5-ad1_w1000_seed0.csv) | 0.9070 (ep. 200) | 0.9070 | 0.9070 | completed / completed |

## Depthのゼロ初期化とGroupNorm（S11）

S10の06と10を対照とします。4段すべての深度予測で1×1畳み込みの重みとバイアスをゼロにし、その直前にGroupNormを追加しました。Depthの空間標準偏差と勾配を .depth.csv に記録します。

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s11_06_ts80-ad1-gn0](configs/s11_06_evflownet-ts80-ad1-gn0_w1000_seed0.yml) | [200](metrics/s11_06_evflownet-ts80-ad1-gn0_w1000_seed0.csv) · [逆深度・勾配](metrics/s11_06_evflownet-ts80-ad1-gn0_w1000_seed0.depth.csv) | 1.0699 (ep. 200) | 1.0699 | 1.0699 | completed / completed |
| [s11_10_miconi-ad1-gn0](configs/s11_10_evflownet-miconi-ad1-gn0_w1000_seed0.yml) | [200](metrics/s11_10_evflownet-miconi-ad1-gn0_w1000_seed0.csv) · [逆深度・勾配](metrics/s11_10_evflownet-miconi-ad1-gn0_w1000_seed0.depth.csv) · [飽和率](metrics/s11_10_evflownet-miconi-ad1-gn0_w1000_seed0.tanh.csv) | 0.9319 (ep. 200) | 0.9319 | 0.9319 | completed / completed |

## Affineと並進を分離（S12）

S11と同じ設定で、[Affine 6係数と並進3係数を分けて推定](../../docs/affine-depth-s12.md)します。固定80 msとMiconiをそれぞれS11の同じ入力と比較します。

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s12_06_ts80-ad1-separate](configs/s12_06_evflownet-ts80-ad1-separate_w1000_seed0.yml) | [200](metrics/s12_06_evflownet-ts80-ad1-separate_w1000_seed0.csv) · [逆深度・勾配](metrics/s12_06_evflownet-ts80-ad1-separate_w1000_seed0.depth.csv) | 1.1315 (ep. 200) | 1.1315 | 1.1315 | completed / completed |
| [s12_10_miconi-ad1-separate](configs/s12_10_evflownet-miconi-ad1-separate_w1000_seed0.yml) | [200](metrics/s12_10_evflownet-miconi-ad1-separate_w1000_seed0.csv) · [逆深度・勾配](metrics/s12_10_evflownet-miconi-ad1-separate_w1000_seed0.depth.csv) · [飽和率](metrics/s12_10_evflownet-miconi-ad1-separate_w1000_seed0.tanh.csv) | 0.9258 (ep. 200) | 0.9258 | 0.9258 | completed / completed |

## 逆深度の平滑化（S13）

S12の学習損失に[逆深度の空間差分](../../cluster/kuma/evflow-depthtv-20261225/)を追加しました。CSVの loss は合計、loss_without_tv は従来項、weighted_depth_tv は追加分です。

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s13_06_ts80-ad1-tv](configs/s13_06_evflownet-ts80-ad1-tv_w1000_seed0.yml) | [200](metrics/s13_06_evflownet-ts80-ad1-tv_w1000_seed0.csv) · [逆深度・勾配](metrics/s13_06_evflownet-ts80-ad1-tv_w1000_seed0.depth.csv) | 1.1389 (ep. 200) | 1.1389 | 1.1389 | completed / completed |
| [s13_10_miconi-ad1-tv](configs/s13_10_evflownet-miconi-ad1-tv_w1000_seed0.yml) | [200](metrics/s13_10_evflownet-miconi-ad1-tv_w1000_seed0.csv) · [逆深度・勾配](metrics/s13_10_evflownet-miconi-ad1-tv_w1000_seed0.depth.csv) · [飽和率](metrics/s13_10_evflownet-miconi-ad1-tv_w1000_seed0.tanh.csv) | 0.8983 (ep. 200) | 0.8983 | 0.8983 | completed / completed |

## τペアの共活動（S14）

[同じepochでのAEE比較](matched.csv) · [条件と判定方法](../../cluster/kuma/evflow-lateral-20261226/)。両方の測定が揃うと掲載します。改善率が正なら誤差が減少しています。

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s14_01_multi-static](configs/s14_01_evflownet-multi-static_w1000_seed0.yml) | [200](metrics/s14_01_evflownet-multi-static_w1000_seed0.csv) | 0.8612 (ep. 200) | 0.8612 | 0.8612 | completed / completed |
| [s14_02_multi-pixel](configs/s14_02_evflownet-multi-pixel_w1000_seed0.yml) | [200](metrics/s14_02_evflownet-multi-pixel_w1000_seed0.csv) | 0.8581 (ep. 200) | 0.8581 | 0.8581 | completed / completed |
| [s14_03_multi-spatial](configs/s14_03_evflownet-multi-spatial_w1000_seed0.yml) | [200](metrics/s14_03_evflownet-multi-spatial_w1000_seed0.csv) | 0.8611 (ep. 200) | 0.8611 | 0.8611 | completed / completed |
| [s14_04_multi-oja](configs/s14_04_evflownet-multi-oja_w1000_seed0.yml) | [200](metrics/s14_04_evflownet-multi-oja_w1000_seed0.csv) · [飽和率](metrics/s14_04_evflownet-multi-oja_w1000_seed0.tanh.csv) | 0.8150 (ep. 200) | 0.8150 | 0.8150 | completed / completed |

## Voxelと加算TS 20 msの逆深度（S15）

[同じepochでのAEE比較](matched.csv) · [条件と判定方法](../../cluster/kuma/evflow-lateral-20261226/)。両方の測定が揃うと掲載します。改善率が正なら誤差が減少しています。

[IF1の逆深度とGTの比較 ep020](metrics/gt-s15-ep020-summary.csv)

[IF1の逆深度とGTの比較 ep050](metrics/gt-s15-ep050-summary.csv)

[IF1の逆深度とGTの比較 ep100](metrics/gt-s15-ep100-summary.csv)

[IF1の逆深度とGTの比較 ep150](metrics/gt-s15-ep150-summary.csv)

[IF1の逆深度とGTの比較 ep200](metrics/gt-s15-ep200-summary.csv)

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s15_01_voxel5-ad1-separate](configs/s15_01_evflownet-voxel5-ad1-separate_w1000_seed0.yml) | [200](metrics/s15_01_evflownet-voxel5-ad1-separate_w1000_seed0.csv) · [逆深度・勾配](metrics/s15_01_evflownet-voxel5-ad1-separate_w1000_seed0.depth.csv) | 0.8789 (ep. 200) | 0.8789 | 0.8789 | completed / completed |
| [s15_02_voxel5-ad1-centered](configs/s15_02_evflownet-voxel5-ad1-centered_w1000_seed0.yml) | [200](metrics/s15_02_evflownet-voxel5-ad1-centered_w1000_seed0.csv) · [逆深度・勾配](metrics/s15_02_evflownet-voxel5-ad1-centered_w1000_seed0.depth.csv) | 0.8738 (ep. 200) | 0.8738 | 0.8738 | completed / completed |
| [s15_03_voxel5-ad1-smooth](configs/s15_03_evflownet-voxel5-ad1-smooth_w1000_seed0.yml) | [200](metrics/s15_03_evflownet-voxel5-ad1-smooth_w1000_seed0.csv) · [逆深度・勾配](metrics/s15_03_evflownet-voxel5-ad1-smooth_w1000_seed0.depth.csv) | 0.8753 (ep. 200) | 0.8753 | 0.8753 | completed / completed |
| [s15_04_ts20-ad1-separate](configs/s15_04_evflownet-ts20-ad1-separate_w1000_seed0.yml) | [200](metrics/s15_04_evflownet-ts20-ad1-separate_w1000_seed0.csv) · [逆深度・勾配](metrics/s15_04_evflownet-ts20-ad1-separate_w1000_seed0.depth.csv) | 0.9520 (ep. 200) | 0.9520 | 0.9520 | completed / completed |
| [s15_05_ts20-ad1-centered](configs/s15_05_evflownet-ts20-ad1-centered_w1000_seed0.yml) | [200](metrics/s15_05_evflownet-ts20-ad1-centered_w1000_seed0.csv) · [逆深度・勾配](metrics/s15_05_evflownet-ts20-ad1-centered_w1000_seed0.depth.csv) | 0.9325 (ep. 200) | 0.9325 | 0.9325 | completed / completed |
| [s15_06_ts20-ad1-smooth](configs/s15_06_evflownet-ts20-ad1-smooth_w1000_seed0.yml) | [200](metrics/s15_06_evflownet-ts20-ad1-smooth_w1000_seed0.csv) · [逆深度・勾配](metrics/s15_06_evflownet-ts20-ad1-smooth_w1000_seed0.depth.csv) | 1.0086 (ep. 200) | 1.0086 | 1.0086 | completed / completed |

## τペアの時間差（S16）

[S14 Spatialとの比較方法](../../cluster/kuma/evflow-lagpair-20261226/) · [同じepochのAEEと直近5 epochのOD2平均](matched.csv)

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s16_01_multi-lagpair](configs/s16_01_evflownet-multi-lagpair_w1000_seed0.yml) | [200](metrics/s16_01_evflownet-multi-lagpair_w1000_seed0.csv) | 0.8965 (ep. 200) | 0.8965 | 0.8965 | completed / completed |

## Affineの補正3係数を省略（S17）

[S15 Centeredとの比較方法](../../cluster/kuma/evflow-tied-20261226/) · [同じepochのAEEと直近5 epochのOD2平均](matched.csv)

[IF1の逆深度とGTの比較 ep020](metrics/gt-s17-ep020-summary.csv)

[IF1の逆深度とGTの比較 ep050](metrics/gt-s17-ep050-summary.csv)

[IF1の逆深度とGTの比較 ep100](metrics/gt-s17-ep100-summary.csv)

[IF1の逆深度とGTの比較 ep150](metrics/gt-s17-ep150-summary.csv)

[IF1の逆深度とGTの比較 ep200](metrics/gt-s17-ep200-summary.csv)

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s17_01_voxel5-ad1-tied](configs/s17_01_evflownet-voxel5-ad1-tied_w1000_seed0.yml) | [200](metrics/s17_01_evflownet-voxel5-ad1-tied_w1000_seed0.csv) · [逆深度・勾配](metrics/s17_01_evflownet-voxel5-ad1-tied_w1000_seed0.depth.csv) | 0.8877 (ep. 200) | 0.8877 | 0.8877 | completed / completed |
| [s17_02_ts20-ad1-tied](configs/s17_02_evflownet-ts20-ad1-tied_w1000_seed0.yml) | [200](metrics/s17_02_evflownet-ts20-ad1-tied_w1000_seed0.csv) · [逆深度・勾配](metrics/s17_02_evflownet-ts20-ad1-tied_w1000_seed0.depth.csv) | 0.9529 (ep. 200) | 0.9529 | 0.9529 | completed / completed |

## 回転と並進を分けるAffine近似（S18）

[S17との比較方法](../../cluster/kuma/evflow-angular-20261227/) · [同じepochでのAEE](matched.csv)

[IF1の逆深度とGTの比較 ep020](metrics/gt-s18-ep020-summary.csv)

[IF1の逆深度とGTの比較 ep050](metrics/gt-s18-ep050-summary.csv)

[IF1の逆深度とGTの比較 ep100](metrics/gt-s18-ep100-summary.csv)

[IF1の逆深度とGTの比較 ep150](metrics/gt-s18-ep150-summary.csv)

[IF1の逆深度とGTの比較 ep200](metrics/gt-s18-ep200-summary.csv)

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s18_01_voxel5-ad1-angular](configs/s18_01_evflownet-voxel5-ad1-angular_w1000_seed0.yml) | [200](metrics/s18_01_evflownet-voxel5-ad1-angular_w1000_seed0.csv) · [逆深度・勾配](metrics/s18_01_evflownet-voxel5-ad1-angular_w1000_seed0.depth.csv) | 0.9162 (ep. 200) | 0.9162 | 0.9162 | completed / completed |
| [s18_02_ts20-ad1-angular](configs/s18_02_evflownet-ts20-ad1-angular_w1000_seed0.yml) | [200](metrics/s18_02_evflownet-ts20-ad1-angular_w1000_seed0.csv) · [逆深度・勾配](metrics/s18_02_evflownet-ts20-ad1-angular_w1000_seed0.depth.csv) | 0.9716 (ep. 200) | 0.9716 | 0.9716 | completed / completed |

## 画素ごとのOja型更新（S19）

[S14 OjaとPixelとの比較方法](../../cluster/kuma/evflow-pixel-oja-20261227/) · [同じepochのAEE](matched.csv)

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s19_01_multi-pixel-oja](configs/s19_01_evflownet-multi-pixel-oja_w1000_seed0.yml) | [200](metrics/s19_01_evflownet-multi-pixel-oja_w1000_seed0.csv) · [飽和率](metrics/s19_01_evflownet-multi-pixel-oja_w1000_seed0.tanh.csv) | 0.8342 (ep. 200) | 0.8342 | 0.8342 | completed / completed |

## 各τの変化量の二乗（S20）

[S14 Pixelとの比較方法](../../cluster/kuma/evflow-diagonal-20261228/) · [同じepochのAEE](matched.csv)

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s20_01_multi-diagonal](configs/s20_01_evflownet-multi-diagonal_w1000_seed0.yml) | [200](metrics/s20_01_evflownet-multi-diagonal_w1000_seed0.csv) | 0.8857 (ep. 200) | 0.8857 | 0.8857 | completed / completed |

## 学習可能な畳み込みとOja型更新（S21）

[S14 Ojaとの比較方法](../../cluster/kuma/evflow-conv-oja-20261229/) · [同じepochのAEE](matched.csv)

| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |
|:--|:--|--:|--:|--:|:--|
| [s21_01_multi-conv-oja](configs/s21_01_evflownet-multi-conv-oja_w1000_seed0.yml) | [191](metrics/s21_01_evflownet-multi-conv-oja_w1000_seed0.csv) · [飽和率](metrics/s21_01_evflownet-multi-conv-oja_w1000_seed0.tanh.csv) | 0.8390 (ep. 150) | — | — | running / pending |

## Voxel 5 · Affine K=1 と Affine K=1＋Depth

MVSEC dt1の4系列平均AEE。両方で測定したepochだけを表示します。改善率は正ならDepthありの方が低誤差です。

Affine単体は[Izarの100 epochまで](../checkpoint_aee.csv)と[Kumaで再開した続き](metrics/s7_evflownet-voxel5-aff1_w1000_seed0.csv)をつなぎ、[Depthあり](metrics/s10_13_evflownet-voxel5-ad1_w1000_seed0.csv)と比較します。両方ともseed 0です。
固定5 msの旧Affineは最新イベントのみ、新しいDepthありは全イベント積算のため、この比較からは除外しています。

| Epoch | Affine (px) | ＋Depth (px) | 改善率 |
|--:|--:|--:|--:|
| 1 | 1.5524 | 1.5415 | +0.70% |
| 2 | 1.5626 | 1.7440 | -11.61% |
| 3 | 1.5480 | 1.5541 | -0.39% |
| 4 | 1.6449 | 1.5885 | +3.43% |
| 5 | 1.8300 | 1.5077 | +17.61% |
| 10 | 1.4629 | 1.3256 | +9.39% |
| 20 | 1.3381 | 0.9905 | +25.98% |
| 50 | 0.9570 | 0.9914 | -3.59% |
| 100 | 0.9444 | 0.9362 | +0.87% |
| 150 | 0.9078 | 0.9223 | -1.60% |
| 200 | 0.9012 | 0.9070 | -0.65% |

## 再集計

Kumaのプロジェクト所有者の環境で、別ディレクトリに最新のCSVとYAMLを出力できます。実行中のジョブは変更しません。

~~~bash
python tools/export_kuma_snapshot.py "/scratch/$USER" /tmp/kuma-snapshot-$$
python tools/index_kuma_results.py /tmp/kuma-snapshot-$$
~~~
