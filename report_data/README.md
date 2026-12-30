# 実験データ

- [学習loss・検証loss・検証AEEの推移](convergence/) と [終盤の20 epochごとの変化](convergence/late_epochs.csv) を確認できます。
- [主比較のCSV](kuma/min_loss.csv) は各モデルで学習lossが最小になったepochのMVSEC dt1 AEEです。
- [Kumaの実験一覧](kuma/) から条件ごとの設定、進捗、各epochのlossとAEEを確認できます。
- [深度マップとGTの比較](depth/) には途中の重みでの分析をまとめました。
- [過去のAEE表](history/MVSEC-AEE-dt1.xlsx) と [Izarの再開記録](history/Izar-reset12-20261216.csv) も参照できます。

## 以前のEV-FlowNetの学習曲線

[各実験のCSV](metrics/) では、1行が1 epochです。横軸に `epoch` を使います。番号は0始まりで、200 epoch目は199です。空欄は未測定です。

| 列 | 意味 |
|---|---|
| loss | UZH-FPVの学習CMax loss |
| val_loss_od2 | outdoor_day2の検証用チャンクでのCMax loss |
| val_loss | 旧実験の検証用チャンクでのCMax loss |
| epoch_time_s | 検証前に記録した学習時間（秒） |
| aee_od2_dt1 | outdoor_day2の120秒区間に対する、各epoch終了時の重みの検証AEE（px） |
| aee_mvsec_dt1 | MVSECテスト4系列のAEEの平均（px）。指定したepochのみ |

MVSECのテストは、従来のチェックポイントと同じepoch 0、1、2、3、4、9、19、49、99、149、199で測ります。OD2の検証AEEは毎epochです。いずれも学習更新や重みの選択には使いません。

## Reset TSと窓長入力の実験

各条件でseedは0です。Reset TSでは1,000イベントごとに履歴を消し、全条件で変位を予測します。

| 実験 | 目標epoch数 | 実験名 |
|---|---:|---|
| Reset TS 5 ms | 200 | s6_evflownet-tsv5_w1000_seed0 |
| Reset TS 20 ms | 200 | s6_evflownet-tsv20_w1000_seed0 |
| Reset TS 80 ms | 200 | s6_evflownet-tsv80_w1000_seed0 |
| Reset TS 5/20/80 ms | 200 | s6_evflownet-tsvm_w1000_seed0 |
| ConvGRU Reset TS 5 ms | 200 | s6_gru-evflownet-tsv5-lr5e-05_w1000_seed0 |
| ConvGRU Reset TS 20 ms | 200 | s6_gru-evflownet-tsv20-lr5e-05_w1000_seed0 |
| ConvGRU Reset TS 80 ms | 200 | s6_gru-evflownet-tsv80-lr5e-05_w1000_seed0 |
| ConvGRU Reset TS 5/20/80 ms | 200 | s6_gru-evflownet-tsvm-lr5e-05_w1000_seed0 |
| EV-FlowNet Reset TS 5 ms、Affine K=1 | 200 | s7_evflownet-tsv5-aff1_w1000_seed0 |
| Reset TS 5/20/80 ms＋Temporal Hebbian | 200 | s9_evflownet-tsvm-hebb-temporal_w1000_seed0 |
| Reset TS 5/20/80 ms＋Spatial Hebbian | 200 | s9_evflownet-tsvm-hebb-spatial_w1000_seed0 |
| Reset TS 5/20/80 ms＋Spatiotemporal Hebbian | 200 | s9_evflownet-tsvm-hebb_w1000_seed0 |
| Voxel＋窓長、速度出力 | 200 | s8_evflownet-voxel5-vel-dt_w1000_seed0 |
| 持ち越しTS 20 ms＋窓長、変位出力 | 200 | s8_evflownet-tsw20-dt_w1000_seed0 |

ConvGRUは入力のTSを毎窓リセットし、隠れ状態は同一系列内で引き継ぎます。学習率はConvGRUで5×10⁻⁵、通常のEV-FlowNetとAffineで2×10⁻⁴です。Affineは5 msのEV-FlowNetと同じ入力から画像全体に1つのアフィン変位を推定します。

通常のEV-FlowNetのReset TS 20 msは[最初の100 epoch](metrics/s6_evflownet-tsv20_w1000_seed0.csv)から再開します。検証lossと毎epochのAEEは再開後のepoch 100から記録します。この実験のテストAEEの記録対象はepoch 149、199です。

Izarの学習ジョブはMLflowに記録し、各epoch終了時に実験名ごとのCSVを更新します。GitHubには同期した時点の値が表示されます。検証AEEは重みの選択には使いません。

## Hebbian層の比較（step 9）

[実験設定](../configs/exp/s9_evflownet-tsvm-hebb_w1000_seed0.yml) は [Reset Multi-τ TS](../configs/exp/s6_evflownet-tsvm_w1000_seed0.yml) と同じEV-FlowNet、変位出力、seed 0を使います。τは5、20、80 msに固定します。[HebbianTS](../models/hebbian.py) を入力直後に挿入し、出力も6チャンネルのままにします。

結合先だけを変え、同じ窓の中で比較します。Temporalは同じ画素の異なる減衰時定数を参照します。過去の窓は参照しません。

| 条件 | 参照する画素 | 参照するτ | 出力のτごとの結合数 |
|---|---|---|---:|
| [① Temporal](../configs/exp/s9_evflownet-tsvm-hebb-temporal_w1000_seed0.yml) | 同じ画素 | 他の2種類 | 2 |
| [② Spatial](../configs/exp/s9_evflownet-tsvm-hebb-spatial_w1000_seed0.yml) | 周囲8画素 | 同じτ | 8 |
| [③ Spatiotemporal](../configs/exp/s9_evflownet-tsvm-hebb_w1000_seed0.yml) | 周囲8画素 | 他の2種類 | 16 |

- 2つの極性は結合重みを共有しますが、正負の入力値は混ぜません。
- 学習時は入力と出力の積をバッチと空間について合計し、両者のノルムで割ります。各出力への結合の総和が1になるように正規化して、更新率0.01の指数移動平均で重みを更新します。共活動がない場合はその行を維持します。
- 初期の結合は0で、初回は入力がそのまま通ります。結合先からの寄与は最大25%です。更新した重みは次のバッチから使い、モデルとともに保存します。検証・テストでは固定します。

この比較では層全体の効果を測ります。入力を混ぜる効果と、結合を学習する効果の分離には、固定結合の対照実験が必要です。

## 過去の評価

[保存済みチェックポイントのAEE](checkpoint_aee.csv) は [runs.csv](runs.csv) から抽出しています。過去の実験では重みを保存した一部のepochのみを測定しました。OD2は検証用です。MVSECのテストAEEはindoor_flying1〜3とoutdoor_day1の4系列のAEEを等しく重み付けした平均です。どちらもdt1、単位はpxです。

学習lossが最小の重みによる評価は [summary.md](summary.md) にまとめています。最終epochの値や各epochのAEEとは区別してください。
