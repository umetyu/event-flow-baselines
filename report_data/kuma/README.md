# 学習lossが最小のepochでのAEE

2027-01-02T00:53:04+01:00 時点で、Voxel基準を含む72条件のうち64条件のテスト結果を確認済みです。

[主比較と系列別AEE](min_loss.csv) · [重みの選択と再評価](../../cluster/kuma/evflow-minloss-20261230/) · [学習ログ](metrics/) · [設定](configs/) · [深度とGT](../depth/)

各モデルで200 epochの学習を終えてから、学習lossが最小になった最初のepochを選びます。選択に検証lossやAEEは使いません。表は1始まり、学習ログは0始まりです。

- **MVSEC** は選択した重みのテストAEEです。Indoor Flying 1〜3とOutdoor Day 1のdt1を等しく平均します。単位はpxで、小さいほど良い値です。
- **OD2** は同じepoch単独の検証AEEです。**200** は最終epochのテストAEEで参考値です。未測定は「—」としました。
- [従来の集計](scores.csv) と [評価ログ](evaluation.csv) の別評価は従来版とS22〜S25で最小学習loss、S10〜S21で200 epochを使用しています。[元のジョブ](jobs.csv) と追加評価のIDは別です。

## 入力ごとの出力方式の比較

[追加5本の設定とジョブID](../../cluster/kuma/evflow-motion5-20261231/)。最小学習lossの重みを使ったMVSEC dt1の平均AEE（px）を示します。未評価の欄は — です。

| 入力 | Direct Flow | Affine (K=1) | Affine (K=1) + Depth |
|:--|--:|--:|--:|
| Voxel 5 | 0.7812 | 0.9241 | 0.8832 |
| Multi-τ | 0.8539 | 0.9700 | 0.9709 |
| Miconi | 0.8123 | 1.6037 | 0.9319 |
| CNN + Hebbian (Oja) | 0.8102 | 1.6070 | 0.9329 |

**Affine単体の注意点**　MiconiとCNN＋Hebbianは、学習loss最小時の重みで調べた64窓すべてに各モデル内で同一の6係数を返しました。この2本のAEE差には学習の失敗が影響します。[入力を変えた診断結果](../../cluster/kuma/evflow-motion5-20261231/)

## Direct Flow の主な比較

| 入力・手法 | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) |
|:--|--:|--:|--:|--:|--:|
| Voxel 5 | 191 | 0.6830 | **0.7812** | — | 0.7849 |
| 積算TS 5 ms | 197 | 0.6873 | **0.9939** | 2.3739 | 0.9635 |
| 積算TS 20 ms | 193 | 0.6879 | **0.8890** | 2.1651 | 0.8809 |
| 積算TS 80 ms | 195 | 0.6937 | **1.0684** | 3.5680 | 0.9770 |
| Multi-τ | 197 | 0.6849 | **0.8539** | 2.0925 | 0.8615 |
| Miconi | 197 | 0.6857 | **0.8123** | 2.4935 | 0.8395 |
| S14 Static | 197 | 0.6861 | **0.7921** | 2.1773 | 0.8612 |
| S14 Pixel | 193 | 0.6853 | **0.8116** | 1.9691 | 0.8581 |
| S14 Spatial | 197 | 0.6860 | **0.8709** | 2.1037 | 0.8611 |
| S14 Oja | 198 | 0.6852 | **0.8400** | 2.1069 | 0.8150 |
| S16 Lag pair | 199 | 0.6842 | **0.8461** | 2.1662 | 0.8965 |
| S19 Pixel Oja | 199 | 0.6863 | **0.8419** | 2.0587 | 0.8342 |
| S20 Diagonal | 197 | 0.6851 | **0.8715** | 2.0390 | 0.8857 |
| S21 CNN + Oja | 198 | 0.6853 | **0.8102** | 2.0278 | 0.8184 |
| S22 CNN + pairs | 199 | 0.6868 | **0.8230** | 1.9949 | 0.9019 |

Voxel 5は[既存の学習記録](../metrics/s5b_evflownet-voxel5_w1000_seed0.csv)を使用しました。以下の各表では実験名から設定、学習済みepoch数からログを開けます。

## 空間フィルタとOja型更新の比較

[比較の設計と原案用の英文](../../cluster/kuma/evflow-conv-pair-20261230/)。単位はpx。差はOja型から積平均を引いた値で、負ならOja型のテストAEEが低いことを示します。

| 空間フィルタ | τペアの積平均 | Oja型逐次更新 | 差 (px) |
|:--|--:|--:|--:|
| 固定3×3平均 | s14_03 · 0.8709 | s14_04 · 0.8400 | -0.0309 |
| 学習可能な3×3 CNN | s22_01 · 0.8230 | s21_01 · 0.8102 | -0.0127 |

## Reset TS・Affine・Hebbian（従来版）

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s6_tsv20](configs/s6_evflownet-tsv20_w1000_seed0.yml) | [200](metrics/s6_evflownet-tsv20_w1000_seed0.csv) | 200 | 0.6893 | **0.8872** | 2.4244 | 0.8872 | 取得済み |
| [s6_tsv5](configs/s6_evflownet-tsv5_w1000_seed0.yml) | [200](metrics/s6_evflownet-tsv5_w1000_seed0.csv) | 197 | 0.6890 | **0.9310** | 2.2315 | 0.9439 | 取得済み |
| [s6_tsv80](configs/s6_evflownet-tsv80_w1000_seed0.yml) | [200](metrics/s6_evflownet-tsv80_w1000_seed0.csv) | 199 | 0.6917 | **1.0241** | 4.0868 | 1.1074 | 取得済み |
| [s6_tsvm](configs/s6_evflownet-tsvm_w1000_seed0.yml) | [200](metrics/s6_evflownet-tsvm_w1000_seed0.csv) | 199 | 0.6856 | **0.8181** | 2.4862 | 0.9080 | 取得済み |
| [s6_gru-tsv20](configs/s6_gru-evflownet-tsv20-lr5e-05_w1000_seed0.yml) | [200](metrics/s6_gru-evflownet-tsv20-lr5e-05_w1000_seed0.csv) | 157 | 0.6958 | **0.8037** | 1.8013 | 0.9083 | 取得済み |
| [s6_gru-tsv5](configs/s6_gru-evflownet-tsv5-lr5e-05_w1000_seed0.yml) | [200](metrics/s6_gru-evflownet-tsv5-lr5e-05_w1000_seed0.csv) | 147 | 0.6946 | **0.8217** | 1.8418 | 1.1249 | 取得済み |
| [s6_gru-tsv80](configs/s6_gru-evflownet-tsv80-lr5e-05_w1000_seed0.yml) | [200](metrics/s6_gru-evflownet-tsv80-lr5e-05_w1000_seed0.csv) | 189 | 0.6919 | **0.8010** | 1.7960 | 0.7817 | 取得済み |
| [s6_gru-tsvm](configs/s6_gru-evflownet-tsvm-lr5e-05_w1000_seed0.yml) | [200](metrics/s6_gru-evflownet-tsvm-lr5e-05_w1000_seed0.csv) | 191 | 0.6917 | **0.8220** | 2.0403 | 0.8368 | 取得済み |
| [s7_tsv5-aff1](configs/s7_evflownet-tsv5-aff1_w1000_seed0.yml) | [200](metrics/s7_evflownet-tsv5-aff1_w1000_seed0.csv) | 12 | 0.8124 | **1.6241** | 3.1073 | 1.6344 | 取得済み |
| [s9_tsvm-hebb-spatial](configs/s9_evflownet-tsvm-hebb-spatial_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-spatial_w1000_seed0.csv) | 199 | 0.6871 | **0.8407** | 2.0158 | 0.8297 | 取得済み |
| [s9_tsvm-hebb-temporal](configs/s9_evflownet-tsvm-hebb-temporal_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-temporal_w1000_seed0.csv) | 197 | 0.6858 | **0.8851** | 2.0073 | 0.8853 | 取得済み |
| [s9_tsvm-hebb](configs/s9_evflownet-tsvm-hebb_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb_w1000_seed0.csv) | 197 | 0.6867 | **0.8598** | 2.6161 | 0.8536 | 取得済み |
| [s7_voxel5-aff1](configs/s7_evflownet-voxel5-aff1_w1000_seed0.yml) | [200](metrics/s7_evflownet-voxel5-aff1_w1000_seed0.csv) | 198 | 0.6969 | **0.9241** | 3.2401 | 0.9012 | 取得済み |
| [s9_tsvm-hebb-pixelwise-fused2](configs/s9_evflownet-tsvm-hebb-pixelwise-fused2_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-pixelwise-fused2_w1000_seed0.csv) | 195 | 0.6868 | **0.8870** | 4.2309 | 0.9424 | 取得済み |
| [s9_tsvm-hebb-pixelwise-spatiotemporal](configs/s9_evflownet-tsvm-hebb-pixelwise-spatiotemporal_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-pixelwise-spatiotemporal_w1000_seed0.csv) | 199 | 0.6860 | **0.8400** | 2.0907 | 0.9223 | 取得済み |
| [s9_tsvm-hebb-pixelwise](configs/s9_evflownet-tsvm-hebb-pixelwise_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-pixelwise_w1000_seed0.csv) | 199 | 0.6855 | **0.8681** | 2.5387 | 0.8479 | 取得済み |
| [s9_tsvm-hebb-global-adaptive](configs/s9_evflownet-tsvm-hebb-global-adaptive_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-global-adaptive_w1000_seed0.csv) | 199 | 0.6853 | **0.8623** | 2.8444 | 0.9127 | 取得済み |
| [s9_tsvm-differentiable-hebbian](configs/s9_evflownet-tsvm-differentiable-hebbian_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-differentiable-hebbian_w1000_seed0.csv) | 199 | 0.6870 | **0.8242** | 3.3173 | 0.8197 | 取得済み |
| [s9_tsvm-learnable-mixing](configs/s9_evflownet-tsvm-learnable-mixing_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-learnable-mixing_w1000_seed0.csv) | 195 | 0.6881 | **0.9191** | 3.0157 | 1.0008 | 取得済み |
| [s9_tsvm-hebb-lagged-spatial](configs/s9_evflownet-tsvm-hebb-lagged-spatial_w1000_seed0.yml) | [200](metrics/s9_evflownet-tsvm-hebb-lagged-spatial_w1000_seed0.csv) | 197 | 0.6863 | **0.8110** | 3.1493 | 0.8403 | 取得済み |

## 全イベント積算とVoxel（S10）

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s10_01_ts5-dense](configs/s10_01_evflownet-ts5-dense_w1000_seed0.yml) | [200](metrics/s10_01_evflownet-ts5-dense_w1000_seed0.csv) | 197 | 0.6873 | **0.9939** | 2.3739 | 0.9635 | 取得済み |
| [s10_02_ts5-ad1](configs/s10_02_evflownet-ts5-ad1_w1000_seed0.yml) | [200](metrics/s10_02_evflownet-ts5-ad1_w1000_seed0.csv) | 197 | 0.6976 | **1.1368** | 2.7586 | 1.1022 | 取得済み |
| [s10_03_ts20-dense](configs/s10_03_evflownet-ts20-dense_w1000_seed0.yml) | [200](metrics/s10_03_evflownet-ts20-dense_w1000_seed0.csv) | 193 | 0.6879 | **0.8890** | 2.1651 | 0.8809 | 取得済み |
| [s10_04_ts20-ad1](configs/s10_04_evflownet-ts20-ad1_w1000_seed0.yml) | [200](metrics/s10_04_evflownet-ts20-ad1_w1000_seed0.csv) | 198 | 0.6984 | **1.0215** | 2.9936 | 1.0082 | 取得済み |
| [s10_05_ts80-dense](configs/s10_05_evflownet-ts80-dense_w1000_seed0.yml) | [200](metrics/s10_05_evflownet-ts80-dense_w1000_seed0.csv) | 195 | 0.6937 | **1.0684** | 3.5680 | 0.9770 | 取得済み |
| [s10_06_ts80-ad1](configs/s10_06_evflownet-ts80-ad1_w1000_seed0.yml) | [200](metrics/s10_06_evflownet-ts80-ad1_w1000_seed0.csv) | 199 | 0.7121 | **1.0995** | 2.8894 | 1.1133 | 取得済み |
| [s10_07_multi-dense](configs/s10_07_evflownet-multi-dense_w1000_seed0.yml) | [200](metrics/s10_07_evflownet-multi-dense_w1000_seed0.csv) | 197 | 0.6849 | **0.8539** | 2.0925 | 0.8615 | 取得済み |
| [s10_08_multi-ad1](configs/s10_08_evflownet-multi-ad1_w1000_seed0.yml) | [200](metrics/s10_08_evflownet-multi-ad1_w1000_seed0.csv) | 198 | 0.6911 | **0.9994** | 2.9640 | 1.0726 | 取得済み |
| [s10_09_miconi-dense](configs/s10_09_evflownet-miconi-dense_w1000_seed0.yml) | [200](metrics/s10_09_evflownet-miconi-dense_w1000_seed0.csv) · [飽和率](metrics/s10_09_evflownet-miconi-dense_w1000_seed0.tanh.csv) | 197 | 0.6857 | **0.8123** | 2.4935 | 0.8395 | 取得済み |
| [s10_10_miconi-ad1](configs/s10_10_evflownet-miconi-ad1_w1000_seed0.yml) | [200](metrics/s10_10_evflownet-miconi-ad1_w1000_seed0.csv) · [飽和率](metrics/s10_10_evflownet-miconi-ad1_w1000_seed0.tanh.csv) | 195 | 0.7013 | **0.9085** | 2.7842 | 0.9031 | 取得済み |
| [s10_11_spatial-dense](configs/s10_11_evflownet-spatial-dense_w1000_seed0.yml) | [200](metrics/s10_11_evflownet-spatial-dense_w1000_seed0.csv) · [飽和率](metrics/s10_11_evflownet-spatial-dense_w1000_seed0.tanh.csv) | 197 | 0.6892 | **0.9332** | 4.0939 | 0.9168 | 取得済み |
| [s10_12_spatial-ad1](configs/s10_12_evflownet-spatial-ad1_w1000_seed0.yml) | [200](metrics/s10_12_evflownet-spatial-ad1_w1000_seed0.csv) · [飽和率](metrics/s10_12_evflownet-spatial-ad1_w1000_seed0.tanh.csv) | 197 | 0.6974 | **1.0156** | 3.9472 | 1.0347 | 取得済み |
| [s10_13_voxel5-ad1](configs/s10_13_evflownet-voxel5-ad1_w1000_seed0.yml) | [200](metrics/s10_13_evflownet-voxel5-ad1_w1000_seed0.csv) | 197 | 0.6890 | **0.9101** | 2.6020 | 0.9070 | 取得済み |

## Depthのゼロ初期化とGroupNorm（S11）

S10の06と10を対照とします。4段すべての深度予測で1×1畳み込みの重みとバイアスをゼロにし、その直前にGroupNormを追加しました。Depthの空間標準偏差と勾配を .depth.csv に記録します。

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s11_06_ts80-ad1-gn0](configs/s11_06_evflownet-ts80-ad1-gn0_w1000_seed0.yml) | [200](metrics/s11_06_evflownet-ts80-ad1-gn0_w1000_seed0.csv) · [逆深度・勾配](metrics/s11_06_evflownet-ts80-ad1-gn0_w1000_seed0.depth.csv) | 198 | 0.7020 | **1.1433** | 2.7532 | 1.0699 | 取得済み |
| [s11_10_miconi-ad1-gn0](configs/s11_10_evflownet-miconi-ad1-gn0_w1000_seed0.yml) | [200](metrics/s11_10_evflownet-miconi-ad1-gn0_w1000_seed0.csv) · [逆深度・勾配](metrics/s11_10_evflownet-miconi-ad1-gn0_w1000_seed0.depth.csv) · [飽和率](metrics/s11_10_evflownet-miconi-ad1-gn0_w1000_seed0.tanh.csv) | 200 | 0.6960 | **0.9319** | 2.8443 | 0.9319 | 取得済み |

## Affineと並進を分離（S12）

S11と同じ設定で、[Affine 6係数と並進3係数を分けて推定](../../docs/affine-depth-s12.md)します。固定80 msとMiconiをそれぞれS11の同じ入力と比較します。

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s12_06_ts80-ad1-separate](configs/s12_06_evflownet-ts80-ad1-separate_w1000_seed0.yml) | [200](metrics/s12_06_evflownet-ts80-ad1-separate_w1000_seed0.csv) · [逆深度・勾配](metrics/s12_06_evflownet-ts80-ad1-separate_w1000_seed0.depth.csv) | 199 | 0.7076 | **1.1290** | 2.8779 | 1.1315 | 取得済み |
| [s12_10_miconi-ad1-separate](configs/s12_10_evflownet-miconi-ad1-separate_w1000_seed0.yml) | [200](metrics/s12_10_evflownet-miconi-ad1-separate_w1000_seed0.csv) · [逆深度・勾配](metrics/s12_10_evflownet-miconi-ad1-separate_w1000_seed0.depth.csv) · [飽和率](metrics/s12_10_evflownet-miconi-ad1-separate_w1000_seed0.tanh.csv) | 195 | 0.6945 | **0.9136** | 3.0689 | 0.9258 | 取得済み |

## 逆深度の平滑化（S13）

S12の学習損失に[逆深度の空間差分](../../cluster/kuma/evflow-depthtv-20261225/)を追加しました。CSVの loss は合計、loss_without_tv は従来項、weighted_depth_tv は追加分です。

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s13_06_ts80-ad1-tv](configs/s13_06_evflownet-ts80-ad1-tv_w1000_seed0.yml) | [200](metrics/s13_06_evflownet-ts80-ad1-tv_w1000_seed0.csv) · [逆深度・勾配](metrics/s13_06_evflownet-ts80-ad1-tv_w1000_seed0.depth.csv) | 199 | 0.7063 | **1.0552** | 2.7961 | 1.1389 | 取得済み |
| [s13_10_miconi-ad1-tv](configs/s13_10_evflownet-miconi-ad1-tv_w1000_seed0.yml) | [200](metrics/s13_10_evflownet-miconi-ad1-tv_w1000_seed0.csv) · [逆深度・勾配](metrics/s13_10_evflownet-miconi-ad1-tv_w1000_seed0.depth.csv) · [飽和率](metrics/s13_10_evflownet-miconi-ad1-tv_w1000_seed0.tanh.csv) | 200 | 0.6943 | **0.8983** | 3.2998 | 0.8983 | 取得済み |

## τペアの共活動（S14）

[同じepochでのAEE比較](matched.csv) · [条件と判定方法](../../cluster/kuma/evflow-lateral-20261226/)。両方の測定が揃うと掲載します。改善率が正なら誤差が減少しています。

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s14_01_multi-static](configs/s14_01_evflownet-multi-static_w1000_seed0.yml) | [200](metrics/s14_01_evflownet-multi-static_w1000_seed0.csv) | 197 | 0.6861 | **0.7921** | 2.1773 | 0.8612 | 取得済み |
| [s14_02_multi-pixel](configs/s14_02_evflownet-multi-pixel_w1000_seed0.yml) | [200](metrics/s14_02_evflownet-multi-pixel_w1000_seed0.csv) | 193 | 0.6853 | **0.8116** | 1.9691 | 0.8581 | 取得済み |
| [s14_03_multi-spatial](configs/s14_03_evflownet-multi-spatial_w1000_seed0.yml) | [200](metrics/s14_03_evflownet-multi-spatial_w1000_seed0.csv) | 197 | 0.6860 | **0.8709** | 2.1037 | 0.8611 | 取得済み |
| [s14_04_multi-oja](configs/s14_04_evflownet-multi-oja_w1000_seed0.yml) | [200](metrics/s14_04_evflownet-multi-oja_w1000_seed0.csv) · [飽和率](metrics/s14_04_evflownet-multi-oja_w1000_seed0.tanh.csv) | 198 | 0.6852 | **0.8400** | 2.1069 | 0.8150 | 取得済み |

## Voxelと加算TS 20 msの逆深度（S15）

[同じepochでのAEE比較](matched.csv) · [条件と判定方法](../../cluster/kuma/evflow-lateral-20261226/)。両方の測定が揃うと掲載します。改善率が正なら誤差が減少しています。

[IF1の逆深度とGTの比較 ep020](metrics/gt-s15-ep020-summary.csv)

[IF1の逆深度とGTの比較 ep050](metrics/gt-s15-ep050-summary.csv)

[IF1の逆深度とGTの比較 ep100](metrics/gt-s15-ep100-summary.csv)

[IF1の逆深度とGTの比較 ep150](metrics/gt-s15-ep150-summary.csv)

[IF1の逆深度とGTの比較 ep200](metrics/gt-s15-ep200-summary.csv)

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s15_01_voxel5-ad1-separate](configs/s15_01_evflownet-voxel5-ad1-separate_w1000_seed0.yml) | [200](metrics/s15_01_evflownet-voxel5-ad1-separate_w1000_seed0.csv) · [逆深度・勾配](metrics/s15_01_evflownet-voxel5-ad1-separate_w1000_seed0.depth.csv) | 199 | 0.6901 | **0.8812** | 2.4479 | 0.8789 | 取得済み |
| [s15_02_voxel5-ad1-centered](configs/s15_02_evflownet-voxel5-ad1-centered_w1000_seed0.yml) | [200](metrics/s15_02_evflownet-voxel5-ad1-centered_w1000_seed0.csv) · [逆深度・勾配](metrics/s15_02_evflownet-voxel5-ad1-centered_w1000_seed0.depth.csv) | 197 | 0.6868 | **0.8714** | 2.5127 | 0.8738 | 取得済み |
| [s15_03_voxel5-ad1-smooth](configs/s15_03_evflownet-voxel5-ad1-smooth_w1000_seed0.yml) | [200](metrics/s15_03_evflownet-voxel5-ad1-smooth_w1000_seed0.csv) · [逆深度・勾配](metrics/s15_03_evflownet-voxel5-ad1-smooth_w1000_seed0.depth.csv) | 199 | 0.6911 | **0.8889** | 2.3676 | 0.8753 | 取得済み |
| [s15_04_ts20-ad1-separate](configs/s15_04_evflownet-ts20-ad1-separate_w1000_seed0.yml) | [200](metrics/s15_04_evflownet-ts20-ad1-separate_w1000_seed0.csv) · [逆深度・勾配](metrics/s15_04_evflownet-ts20-ad1-separate_w1000_seed0.depth.csv) | 199 | 0.7011 | **0.9914** | 2.5698 | 0.9520 | 取得済み |
| [s15_05_ts20-ad1-centered](configs/s15_05_evflownet-ts20-ad1-centered_w1000_seed0.yml) | [200](metrics/s15_05_evflownet-ts20-ad1-centered_w1000_seed0.csv) · [逆深度・勾配](metrics/s15_05_evflownet-ts20-ad1-centered_w1000_seed0.depth.csv) | 199 | 0.6992 | **0.9756** | 2.4889 | 0.9325 | 取得済み |
| [s15_06_ts20-ad1-smooth](configs/s15_06_evflownet-ts20-ad1-smooth_w1000_seed0.yml) | [200](metrics/s15_06_evflownet-ts20-ad1-smooth_w1000_seed0.csv) · [逆深度・勾配](metrics/s15_06_evflownet-ts20-ad1-smooth_w1000_seed0.depth.csv) | 195 | 0.7049 | **1.1491** | 2.6648 | 1.0086 | 取得済み |

## τペアの時間差（S16）

[S14 Spatialとの比較方法](../../cluster/kuma/evflow-lagpair-20261226/) · [同じepochのAEEと直近5 epochのOD2平均](matched.csv)

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s16_01_multi-lagpair](configs/s16_01_evflownet-multi-lagpair_w1000_seed0.yml) | [200](metrics/s16_01_evflownet-multi-lagpair_w1000_seed0.csv) | 199 | 0.6842 | **0.8461** | 2.1662 | 0.8965 | 取得済み |

## Affineの補正3係数を省略（S17）

[S15 Centeredとの比較方法](../../cluster/kuma/evflow-tied-20261226/) · [同じepochのAEEと直近5 epochのOD2平均](matched.csv)

[IF1の逆深度とGTの比較 ep020](metrics/gt-s17-ep020-summary.csv)

[IF1の逆深度とGTの比較 ep050](metrics/gt-s17-ep050-summary.csv)

[IF1の逆深度とGTの比較 ep100](metrics/gt-s17-ep100-summary.csv)

[IF1の逆深度とGTの比較 ep150](metrics/gt-s17-ep150-summary.csv)

[IF1の逆深度とGTの比較 ep200](metrics/gt-s17-ep200-summary.csv)

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s17_01_voxel5-ad1-tied](configs/s17_01_evflownet-voxel5-ad1-tied_w1000_seed0.yml) | [200](metrics/s17_01_evflownet-voxel5-ad1-tied_w1000_seed0.csv) · [逆深度・勾配](metrics/s17_01_evflownet-voxel5-ad1-tied_w1000_seed0.depth.csv) | 198 | 0.6881 | **0.8832** | 2.4800 | 0.8877 | 取得済み |
| [s17_02_ts20-ad1-tied](configs/s17_02_evflownet-ts20-ad1-tied_w1000_seed0.yml) | [200](metrics/s17_02_evflownet-ts20-ad1-tied_w1000_seed0.csv) · [逆深度・勾配](metrics/s17_02_evflownet-ts20-ad1-tied_w1000_seed0.depth.csv) | 199 | 0.6989 | **0.9902** | 2.9359 | 0.9529 | 取得済み |

## 回転と並進を分けるAffine近似（S18）

[S17との比較方法](../../cluster/kuma/evflow-angular-20261227/) · [同じepochでのAEE](matched.csv)

[IF1の逆深度とGTの比較 ep020](metrics/gt-s18-ep020-summary.csv)

[IF1の逆深度とGTの比較 ep050](metrics/gt-s18-ep050-summary.csv)

[IF1の逆深度とGTの比較 ep100](metrics/gt-s18-ep100-summary.csv)

[IF1の逆深度とGTの比較 ep150](metrics/gt-s18-ep150-summary.csv)

[IF1の逆深度とGTの比較 ep200](metrics/gt-s18-ep200-summary.csv)

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s18_01_voxel5-ad1-angular](configs/s18_01_evflownet-voxel5-ad1-angular_w1000_seed0.yml) | [200](metrics/s18_01_evflownet-voxel5-ad1-angular_w1000_seed0.csv) · [逆深度・勾配](metrics/s18_01_evflownet-voxel5-ad1-angular_w1000_seed0.depth.csv) | 199 | 0.6903 | **0.9690** | 2.5472 | 0.9162 | 取得済み |
| [s18_02_ts20-ad1-angular](configs/s18_02_evflownet-ts20-ad1-angular_w1000_seed0.yml) | [200](metrics/s18_02_evflownet-ts20-ad1-angular_w1000_seed0.csv) · [逆深度・勾配](metrics/s18_02_evflownet-ts20-ad1-angular_w1000_seed0.depth.csv) | 195 | 0.7025 | **0.9828** | 2.5151 | 0.9716 | 取得済み |

## 画素ごとのOja型更新（S19）

[S14 OjaとPixelとの比較方法](../../cluster/kuma/evflow-pixel-oja-20261227/) · [同じepochのAEE](matched.csv)

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s19_01_multi-pixel-oja](configs/s19_01_evflownet-multi-pixel-oja_w1000_seed0.yml) | [200](metrics/s19_01_evflownet-multi-pixel-oja_w1000_seed0.csv) · [飽和率](metrics/s19_01_evflownet-multi-pixel-oja_w1000_seed0.tanh.csv) | 199 | 0.6863 | **0.8419** | 2.0587 | 0.8342 | 取得済み |

## 各τの変化量の二乗（S20）

[S14 Pixelとの比較方法](../../cluster/kuma/evflow-diagonal-20261228/) · [同じepochのAEE](matched.csv)

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s20_01_multi-diagonal](configs/s20_01_evflownet-multi-diagonal_w1000_seed0.yml) | [200](metrics/s20_01_evflownet-multi-diagonal_w1000_seed0.csv) | 197 | 0.6851 | **0.8715** | 2.0390 | 0.8857 | 取得済み |

## 学習可能な畳み込みとOja型更新（S21）

[S14 Ojaとの比較方法](../../cluster/kuma/evflow-conv-oja-20261229/) · [同じepochのAEE](matched.csv)

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s21_01_multi-conv-oja](configs/s21_01_evflownet-multi-conv-oja_w1000_seed0.yml) | [200](metrics/s21_01_evflownet-multi-conv-oja_w1000_seed0.csv) · [飽和率](metrics/s21_01_evflownet-multi-conv-oja_w1000_seed0.tanh.csv) | 198 | 0.6853 | **0.8102** | 2.0278 | 0.8184 | 取得済み |

## 学習可能な畳み込みとτペアの積（S22）

[S21から逐次更新を外した対照](../../cluster/kuma/evflow-conv-pair-20261230/) · [同じepochのAEE](matched.csv)

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s22_01_multi-conv-pair](configs/s22_01_evflownet-multi-conv-pair_w1000_seed0.yml) | [200](metrics/s22_01_evflownet-multi-conv-pair_w1000_seed0.csv) · [飽和率](metrics/s22_01_evflownet-multi-conv-pair_w1000_seed0.tanh.csv) | 199 | 0.6868 | **0.8230** | 1.9949 | 0.9019 | 取得済み |

## 出力3方式の追加比較（S23）

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s23_01_conv-oja-ad1](configs/s23_01_evflownet-conv-oja-ad1_w1000_seed0.yml) | [200](metrics/s23_01_evflownet-conv-oja-ad1_w1000_seed0.csv) · [逆深度・勾配](metrics/s23_01_evflownet-conv-oja-ad1_w1000_seed0.depth.csv) · [飽和率](metrics/s23_01_evflownet-conv-oja-ad1_w1000_seed0.tanh.csv) | 198 | 0.6903 | **0.9329** | 2.4955 | 0.9972 | 取得済み |
| [s23_02_conv-oja-aff1](configs/s23_02_evflownet-conv-oja-aff1_w1000_seed0.yml) | [200](metrics/s23_02_evflownet-conv-oja-aff1_w1000_seed0.csv) · [飽和率](metrics/s23_02_evflownet-conv-oja-aff1_w1000_seed0.tanh.csv) | 12 | 0.8123 | **1.6070** | 3.0941 | 1.6342 | 取得済み |
| [s23_03_miconi-aff1](configs/s23_03_evflownet-miconi-aff1_w1000_seed0.yml) | [200](metrics/s23_03_evflownet-miconi-aff1_w1000_seed0.csv) · [飽和率](metrics/s23_03_evflownet-miconi-aff1_w1000_seed0.tanh.csv) | 12 | 0.8118 | **1.6037** | 3.0783 | 1.6351 | 取得済み |
| [s23_04_multi-ad1](configs/s23_04_evflownet-multi-ad1_w1000_seed0.yml) | [200](metrics/s23_04_evflownet-multi-ad1_w1000_seed0.csv) · [逆深度・勾配](metrics/s23_04_evflownet-multi-ad1_w1000_seed0.depth.csv) | 189 | 0.6901 | **0.9709** | 2.5943 | 0.9589 | 取得済み |
| [s23_05_multi-aff1](configs/s23_05_evflownet-multi-aff1_w1000_seed0.yml) | [200](metrics/s23_05_evflownet-multi-aff1_w1000_seed0.csv) | 198 | 0.7046 | **0.9700** | 2.6821 | 0.9867 | 取得済み |

## Affine単体の再学習（S24）

[S24の設定と係数の診断方法](../../cluster/kuma/evflow-affine-relu-20270101/)。元のS23は上表に残し、最後の残差ブロックの出力だけをLeakyReLUに変更した再学習を別に示します。

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s24_01_conv-oja-aff1-leaky](configs/s24_01_evflownet-conv-oja-aff1-leaky_w1000_seed0.yml) | [200](metrics/s24_01_evflownet-conv-oja-aff1-leaky_w1000_seed0.csv) · [飽和率](metrics/s24_01_evflownet-conv-oja-aff1-leaky_w1000_seed0.tanh.csv) · [係数と勾配](metrics/s24_01_evflownet-conv-oja-aff1-leaky_w1000_seed0.affine.csv) | 12 | 0.8108 | **—** | 3.0831 | 1.6194 | 評価待ち |
| [s24_02_miconi-aff1-leaky](configs/s24_02_evflownet-miconi-aff1-leaky_w1000_seed0.yml) | [200](metrics/s24_02_evflownet-miconi-aff1-leaky_w1000_seed0.csv) · [飽和率](metrics/s24_02_evflownet-miconi-aff1-leaky_w1000_seed0.tanh.csv) · [係数と勾配](metrics/s24_02_evflownet-miconi-aff1-leaky_w1000_seed0.affine.csv) | 199 | 0.7117 | **—** | 4.1769 | 1.0784 | 評価待ち |

## 両残差ブロックの出力をLeakyReLUにしたAffine（S25）

[S25の設定とID](../../cluster/kuma/evflow-affine-both-20270101/) · [S23_02・S24_01との比較](matched.csv)

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s25_01_conv-oja-aff1-leaky-both](configs/s25_01_evflownet-conv-oja-aff1-leaky-both_w1000_seed0.yml) | [26](metrics/s25_01_evflownet-conv-oja-aff1-leaky-both_w1000_seed0.csv) · [飽和率](metrics/s25_01_evflownet-conv-oja-aff1-leaky-both_w1000_seed0.tanh.csv) · [係数と勾配](metrics/s25_01_evflownet-conv-oja-aff1-leaky-both_w1000_seed0.affine.csv) | — | — | **—** | — | — | 学習中 |

## Hebbianの更新率・競争・相対τとVoxelの空間プーリング（S26）

| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |
|:--|:--|--:|--:|--:|--:|--:|:--|
| [s26_01_conv-oja-eta05](configs/s26_01_evflownet-conv-oja-eta05_w1000_seed0.yml) | 0 | — | — | **—** | — | — | pending |
| [s26_02_conv-oja-competition](configs/s26_02_evflownet-conv-oja-competition_w1000_seed0.yml) | 0 | — | — | **—** | — | — | pending |
| [s26_03_conv-oja-relative](configs/s26_03_evflownet-conv-oja-relative_w1000_seed0.yml) | 0 | — | — | **—** | — | — | pending |
| [s26_04_voxel5-ad1-grid2](configs/s26_04_evflownet-voxel5-ad1-grid2_w1000_seed0.yml) | 0 | — | — | **—** | — | — | pending |
| [s26_05_voxel5-ad1-grid4](configs/s26_05_evflownet-voxel5-ad1-grid4_w1000_seed0.yml) | 0 | — | — | **—** | — | — | pending |

## 参考 · 同じepochでのVoxel 5 · Affine K=1 と Affine K=1＋Depth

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

リポジトリ直下で実行します。学習や評価のジョブは変更しません。

~~~bash
KUMA_HOST=umetsu@kuma1.hpc.epfl.ch bash tools/sync_kuma_results.sh
~~~
