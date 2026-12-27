# S19　Oja型更新から3×3平均を外す

[実装](../../../models/lateral.py) · [テスト](../../../tests/test_pixel_oja.py) · [設定](../../../configs/exp/s19_01_evflownet-multi-pixel-oja_w1000_seed0.yml) · [比較図](../../../report_data/paired/) · [同じepochでの差](../../../report_data/kuma/matched.csv)

**観測**　OD2検証AEEの直近5 epoch平均は、3×3平均を加えたS14 SpatialがPixelに比べて20 epochでは0.0369 px高く、50 epochでは0.0115 px低かった。100・150・200 epochではいずれもPixelの方が低い。空間平均後の更新をOja型にすると100・150・200 epochでSpatialよりも誤差が下がったが、150・200 epochではPixelに届かなかった。S16で時間差を加えても20・50 epochでSpatialより検証誤差が大きかった。

**仮説と変更**　3×3平均により個々の画素の変化が薄まるなら、S14 Ojaからこの平均だけを外すとOD2検証AEEが下がるはずだ。各画素と極性で独立に、窓内4時点の変化から接続を逐次更新する。行ごとの正規化、τの組み合わせ、最終入力12チャンネル、ネットワーク、損失、seed 0はS14 Ojaと同じ。全イベント加算TSと接続は窓ごとにリセットする。

**判定**　同じ20・50・100・150・200 epochでS14 Ojaを主対照として比較する。S14 Pixelを副対照に、空間平均を外した後も逐次更新の利点があるかを見る。少なくとも20・50 epochの両時点を確認し、一貫しない場合は保留する。MVSEC dt1の4系列平均は報告用。GTは入力や採否に使わない。

**Kuma**　専用フォルダ /scratch/umetsu/evflow-pixel-oja-20261227 の code に実装・設定を置き、親フォルダにはこのフォルダのスクリプトとハッシュ一覧、[S14共通のtrain.sbatchとeval.sbatch](../evflow-lateral-20261226/) を配置した。GPUテスト5415561の成功を条件に学習5415565、200 epochの別評価5415566を登録した。再実行時は既存IDを確認し、重複投入を避ける。

[GPUテスト記録](../../../report_data/kuma/checks/check-s19-5415561.out)ではCUDA補間・勾配、8件のテストと実データ4更新、MVSEC推論が成功した。4回目の損失は1.2581、計測した794,280件のうち |tanh| ≥ 0.99 は0件。これは動作確認であり、本学習の精度は未評価。
