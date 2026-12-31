# S23　入力を固定したときのAffineとDepthの効果

[出力方式別のAEE](../../../report_data/kuma/README.md)で、各行のDirect Flowを基準にAffineの制約による誤差の変化を調べます。次に、同じ行のAffineとAffine＋Depthを比べ、相対逆深度で誤差がどの程度変わるかを調べます。

| 条件 | 入力 | 出力 | Direct Flowの対照 | 学習ID | 評価ID |
|---|---|---|---|---:|---:|
| S23_01 | CNN＋Hebbian (Oja) | Affine＋Depth | S21_01 | 5472311 | 5472312 |
| S23_02 | CNN＋Hebbian (Oja) | Affine | S21_01 | 5472313 | 5472314 |
| S23_03 | Miconi | Affine | S10_09 | 5472315 | 5472316 |
| S23_04 | Multi-τ | Affine＋Depth | S10_07 | 5472317 | 5472318 |
| S23_05 | Multi-τ | Affine | S10_07 | 5472319 | 5472320 |

VoxelはS5b・S7・S17_01、MiconiのAffine＋DepthはS11_10を再利用します。Multi-τの旧Depth版S10_08は初期化が異なるため、この表にはS23_04を使います。

## 条件

- 5本ともEV-FlowNet、1窓1,000イベント、損失は10,000イベント分。窓ごとにリセットし、正負別に5・20・80 msの全イベントを積算します。出力は変位です。
- AffineはK=1で6係数を推定します。Depthありでは画素ごとの相対逆深度を組み合わせます。Depthヘッドの最終層をゼロ初期化し、直前にGroupNormを入れます。
- seed 0で200 epoch学習し、学習lossが最小になった最初のepochの重みでMVSEC dt1のIndoor Flying 1〜3とOutdoor Day 1のAEEを等しく平均します。OD2の検証値は別に記録します。

## 実行記録

Kumaの /scratch/umetsu/evflow-motion5-20261231 に実行環境を分離しました。[学習](../evflow-lateral-20261226/train.sbatch)と[評価](../evflow-conv-pair-20261230/eval.sbatch)のスクリプトは既存版をそのまま使用します。[ファイル照合](checked.sha256)は code ディレクトリ基準です。

[投入スクリプト](run.sh)は共通GPU試験5472310の成功後に5本の学習を独立して開始し、各学習の正常終了後に対応する評価を開始します。[GPU試験](../../../check_motion5.py)では実データで勾配、重みの更新、逆深度の変動、MVSEC入力での推論を確認します。[現在の登録IDと状態](../../../report_data/kuma/jobs.csv)は同期時点の記録です。
