# S12　Affine と視差の合成

[固定80 ms](../configs/exp/s12_06_evflownet-ts80-ad1-separate_w1000_seed0.yml) と [Miconi](../configs/exp/s12_10_evflownet-miconi-ad1-separate_w1000_seed0.yml) の2条件をS11と比較するための設定。新しい設定だけで `depth_composition: separate_translation` を有効にする。既存の S10・S11 の設定と重みは従来の式を使う。

## 式

画面座標を $x,y \in [-1,1]$、各解像度で空間平均が1の相対逆深度を $\rho$ とする。1回の入力で全画面に共通の係数を9個出力する。うち6個は奥行きに依存しない2D Affine、3個は奥行きに依存する横・縦・前後方向の移動を近似する係数。いずれも同じEncoderの特徴を使い、4解像度で共有する。

$$
\begin{aligned}
u &= ax+by+c+\rho(x t_z-t_x) \\
v &= dx+ey+f+\rho(y t_z-t_y)
\end{aligned}
$$

- 並進の3係数が0なら、逆深度に関係なく同じAffineが適用される。
- $t_z>0$ なら中心から外側へ広がる。$t_x>0$ は左向き、$t_y>0$ は上向きの視差を生む。
- $\rho=1$ なら画像全体が1つのAffineで表せる。実効的な6係数は $a+t_z,b,c-t_x,d,e+t_z,f-t_y$ になる。
- S11 では定数項と等方的な拡大率から視差を決めていた。新しい式ではその結び付けを外した。既存の Affine 係数をそのまま新しい式に移すと意味が変わるため、S12 は独立して学習する。

この式は、投影中心を画像の中心に置き、焦点距離と未知のスケールを係数に吸収した微小運動の近似。回転の効果を含む奥行き非依存の動きをAffineで近似する。一般の3D回転を厳密に再投影する場合はカメラ内部パラメータと剛体運動が必要になる。[Zhu et al., CVPR 2019, §3.4.1](https://openaccess.thecvf.com/content_CVPR_2019/papers/Zhu_Unsupervised_Event-Based_Learning_of_Optical_Flow_Depth_and_Egomotion_CVPR_2019_paper.pdf#page=5)

フローの損失から並進と逆深度を一意に復元できる保証はない。特に一様な逆深度では、定数項と横・縦の並進は交換可能。3係数の追加でフローの自由度も増えるため、AEEとGT深度に対する相関・誤差はそれぞれ評価する。

## 検証

GroupNorm、ゼロ初期化、全イベント積算、reset、各解像度の深度出力、変位単位、損失はS11のまま。追加層は512入力に対する3出力とバイアスで合計1,539パラメータ。深度と並進が初期値のとき、並進の勾配は1回目から、深度の勾配は並進が非ゼロになった後に流れる。

~~~bash
python -m unittest -v tests.test_separate_translation
~~~

テストは解析式、2種類の合成入力を使った勾配、重みの保存形式と再読込、推論時の解像度を確認する。実データでの精度は別途評価する。
