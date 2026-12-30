# S22　CNNの出力からτペアの積を計算する対照実験

[実装](../../../models/lateral.py) · [設定](../../../configs/exp/s22_01_evflownet-multi-conv-pair_w1000_seed0.yml) · [テスト](../../../tests/test_conv_pair.py) · [学習loss最小時の比較](../../../report_data/kuma/) · [進捗](../../../report_data/kuma/jobs.csv)

## 原案用の記述

### Does a local Hebbian update improve flow estimates after spatial filtering?

We compare two spatial filters and two ways to combine decay scales. The spatial filter is either a fixed 3 × 3 average or a learned 3 × 3 kernel for each decay constant. We apply each filter to changes in accumulated time surfaces at four points in a 1,000-event window. For each polarity, the control averages the three pairwise products of filtered activations across the four steps. The alternative updates a local weight matrix at each step using a normalized Hebbian rule. Both variants append six features to the same six time-surface channels and predict dense flow with EV-FlowNet.

| Spatial filter | Mean pairwise products | Sequential Oja-type update |
|---|---|---|
| Fixed 3 × 3 mean | S14 Spatial | S14 Oja |
| Learned 3 × 3 kernels | S22 CNN + pairs | S21 CNN + Oja |

The primary comparison is S21 versus S22. Both models learn 27 spatial filter parameters from the same initialization. Their learned kernels may differ after training. The comparison tests the full update rule, including its nonlinearity and row normalization. The S14 pair provides the same comparison with fixed spatial filters. We select the checkpoint with the lowest training loss within 200 epochs and report mean dt1 AEE on Indoor Flying 1–3 and Outdoor Day 1. Each run uses seed 0, so the differences are descriptive.

## 解釈と実行記録

- S21のOD2検証AEEはS14 Ojaに対して20・50 epochで低く、100・150 epochで高かった。両方がOja型なので、これだけでは逐次更新の有用性を判断できない。
- S22では各時点の畳み込み出力を x として、各画素・極性で τ の組ごとに xᵢ xⱼ を4時点で平均する。S21の行列 W は使わない。入力は窓ごとにリセットし、5・20・80 msで全イベントを積算する。S22の飽和記録は畳み込み前の変化量への tanh を対象とし、S21の更新時の tanh とは別に扱う。
- 学習可能な空間フィルタのもとで逐次更新が役立つなら、S21のAEEがS22を下回ると予想する。固定平均ではS14 OjaとS14 Spatialで同様に比較する。評価が揃うまで優劣は保留する。
- 2026年12月30日、Kumaで単体テスト12件に合格。GPUテスト5456153、学習5456154、最小学習lossの重みでのdt1評価5456155を成功依存で登録した。200 epoch時点の参考値は学習ログから取得する。
- 実行先は /scratch/umetsu/evflow-conv-pair-20261230。S21のコードを別ディレクトリに複製し、本条件に関する変更だけを適用した。学習には[共通スクリプト](../evflow-lateral-20261226/train.sbatch)を使用する。実行時に checked.sha256 で照合する。

## GPUテストの結果

[5456153の測定記録](../../../report_data/kuma/checks/check-s22-5456153.out)では12件のテストと実データでの4回の最適化が完了した。4回目の畳み込みカーネルの勾配ノルムは0.004377、初期値からの最大変化は0.000772。入力の変化量に対するtanhの絶対値が0.99以上になったのは2,382,183件中0件だった。重みを復元したモデルでMVSECの推論に成功し、MVSEC_OKとS22_OKを確認した。精度の判定には本学習の結果を使う。

## 161 epoch時点の途中経過

CNN出力のτペアを単純平均するS22と、逐次更新するS21を同じ時点で比較した。表は各時点までの直近5 epochのOD2検証AEE平均（px）。固定フィルタの対照も併記する。

| Epoch | S14 Spatial | S14 Oja | S22 CNN + pairs | S21 CNN + Oja |
|---:|---:|---:|---:|---:|
| 20 | 2.3004 | 2.4217 | 2.3499 | 2.2631 |
| 50 | 2.0664 | 2.2098 | 2.1190 | 2.1025 |
| 100 | 2.0799 | 1.9851 | 2.0353 | 2.1162 |
| 150 | 2.1068 | 2.0725 | 2.0213 | 2.2776 |
| 161 | 2.1317 | 2.0356 | 2.0448 | 2.4584 |

S21の方が20・50 epochでは低く、100・150・161 epochではS22の方が低かった。S21は150 epoch付近で検証誤差が上昇した後、200 epochでは2.1065 pxまで戻った。S22の学習中に採否は決めない。S22の学習中の変化量に対する |tanh| ≥ 0.99 は、161 epochまでに82,532,822,116件中0件だった。[学習曲線](../../../report_data/convergence/filter_update.png)
