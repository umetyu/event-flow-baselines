# S20　異なるτの積は必要か

S14 PixelのOD2検証AEEは20・50・100・150・200 epochの全時点でStaticより低かった。S19の逐次更新も5時点中4時点でPixelを上回れなかった。ただしStaticとの比較では時間差分と集約も変わる。さらに[512窓の診断](../../../report_data/kuma/checks/pair-audit.csv)では、Pixelの5–80 msで逆方向の更新が占める絶対量は0.0157%だった。これだけでは異なるτを掛け合わせる利点を判定できない。

**仮説**　各τの変化の大きさだけで同程度の情報が得られるなら、τ同士を接続しなくてもOD2のAEEは系統的に悪化しない。

**変更は積の相手だけ**　[実装](../../../models/lateral.py)では画素・極性ごとに加算TSの変化を a = tanh(Δ log(1+X)) とする。窓内4時点でS14 Pixelが平均する (a₅a₂₀, a₅a₈₀, a₂₀a₈₀) を、S20では (a₅², a₂₀², a₈₀²) に置き換える。入力は最終加算TS 6枚と追加6枚のまま。窓ごとのリセット、変位、Dense EV-FlowNet、損失、seed 0、学習量は共通。S20はτ間の相互作用を除いた対照である。

**判定**　[比較図と差分](../../../report_data/paired/)で、20・50・100・150・200 epochのOD2検証AEEの直近5回平均をS14 Pixelと比べる。S20の誤差が継続して高ければ異なるτの積を残す。推移が交差したら保留する。単一seedでの近い値は同等性の証明にはならない。MVSEC dt1の4系列テストは報告専用。

**Kuma**　専用フォルダ /scratch/umetsu/evflow-diagonal-20261228 の code に[設定](../../../configs/exp/s20_01_evflownet-multi-diagonal_w1000_seed0.yml)と実装を置く。親にこのフォルダのスクリプト、ハッシュと[S14共通のtrain.sbatch、eval.sbatch](../evflow-lateral-20261226/)を置く。[単体テスト](../../../tests/test_diagonal.py)を含むCPUテスト11件が成功。GPUテスト5433908、学習5433914、200 epoch別評価5433915を順に成功依存で登録。実行状態は[ジョブ一覧](../../../report_data/kuma/jobs.csv)を参照。
