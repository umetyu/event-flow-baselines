# S11 逆深度の評価

[200 epoch の最終評価と比較画像](check-5402517/) — 固定80 ms と Miconi の両方を同じ10時点で評価しました。

## 途中評価

[フレーム別CSV](DepthGN-GT-frames.csv) · [集計CSV](DepthGN-GT-summary.csv) · [予測マップ](DepthGN-maps.npz) · [解析コード](../../../analysis/depth/s11/)

Kuma 5392238 で学習途中の2本を測定しました。両モデルとも深度ヘッドの直前にGroupNormを入れ、出力層をゼロ初期化しました。対象は以前のS10と同じIndoor Flying 1の10時点です。GTは評価のみに使いました。各時点で予測逆深度と正解逆深度をそれぞれ有効画素の平均で割り、順位相関と平均絶対誤差（MAE）を計算し、10時点で平均しています。

| 条件 | Epoch | Spearman順位相関 ↑ | MAE ↓ | 一様予測よりMAEが小さい時点 |
|---|---:|---:|---:|---:|
| 全画素1 | — | 定義なし | 0.3722 | — |
| 固定80 ms | 22 | −0.047 | 0.3891 | 2/10 |
| Miconi | 16 | 0.059 | 0.4028 | 2/10 |

両モデルとも画素によって予測値は変化しますが、現時点では平均誤差が一様予測を上回っています。イベント発生画素だけで再計算した値は集計CSVの event 行にあります。学習途中の異なるepochのため、最終性能の比較には使えません。

## 2回目の評価（Kuma 5392686）

[フレーム別CSV](check-5392686/DepthGN-GT-frames.csv) · [集計CSV](check-5392686/DepthGN-GT-summary.csv) · [予測マップ](check-5392686/DepthGN-maps.npz)

初回と同じ10時点と有効画素を使いました。固定80 msは22→44 epochでMAEが0.3891から0.4205に、Miconiは16→32 epochで0.4028から0.4129に上昇しました。両モデルとも平均誤差が一様予測（0.3722）を上回りました。

| 条件 | Epoch | Spearman順位相関 ↑ | MAE ↓ | 一様予測よりMAEが小さい時点 |
|---|---:|---:|---:|---:|
| 固定80 ms | 44 | 0.023 | 0.4205 | 0/10 |
| Miconi | 32 | 0.022 | 0.4129 | 1/10 |

## 3回目の評価（Kuma 5392702）

[模様への反応と逆深度を平滑化した場合の比較](check-5392702/)

![Indoor Flying 1のGTとS11予測の比較](check-5392702/S11-depth-comparison.png)

[フレーム別CSV](check-5392702/DepthGN-GT-frames.csv) · [集計CSV](check-5392702/DepthGN-GT-summary.csv) · [予測マップ](check-5392702/DepthGN-maps.npz) · [作図コード](../../../analysis/depth/s11/compare.py)

左から参照画像、GT、固定80 ms（45 epoch）、Miconi（33 epoch）。赤が近く、青が遠く、灰色はGTの欠損です。各マップをGT有効画素の平均逆深度で個別に正規化し、共通の色範囲0.4〜1.6で表示しました。評価は表示範囲で切り詰める前の数値を使います。カメラ画像は比較用でモデルには入力していません。GTとの時刻差は各行に記載しています。

| 条件 | Epoch | Spearman順位相関 ↑ | MAE ↓ | 一様予測よりMAEが小さい時点 |
|---|---:|---:|---:|---:|
| 固定80 ms | 45 | −0.003 | 0.4005 | 2/10 |
| Miconi | 33 | 0.069 | 0.4149 | 2/10 |

作図にはMVSEC Indoor Flying 1の同じ時点の参照画像が必要です。extract.py の depth.npz からは参照画像とフレーム番号のみを読み、予測は保存済みのマップを使います。

~~~bash
python analysis/depth/s11/compare.py report_data/depth/s11/check-5392702 if1_gt10.npz depth.npz plots
~~~

## 4回目の評価（Kuma 5395733）

[固定80 msの166 epochとMiconiの123 epochの比較図・評価CSV](check-5395733/)

## 再計算

[元の手順](../../../analysis/depth/)で作成した同じ10フレームの `if1_gt10.npz` と、評価回に対応する `DepthGN-maps.npz` を作業用ディレクトリに置き、後者を `depth.npz` として読み込ませます。マップの counts はイベントの有無だけを含みます。metrics_gt.py はGTフレームの時刻とインデックスが一致することを確認します。

~~~bash
ln -s DepthGN-maps.npz depth.npz
python /path/to/repo/analysis/depth/s11/metrics_gt.py .
~~~

新たに推論するときはKumaのS11バッチの code ディレクトリから、学習時と同じ環境で PYTHONPATH をそのディレクトリに設定し、extract.py を実行します。実行時点の last_state.pth が使われるため、保存した評価の再現には上記のマップを使ってください。
