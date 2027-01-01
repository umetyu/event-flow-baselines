"""Regenerate the compact dt1 table from a Kuma directory exported by export_kuma_snapshot.py."""
import csv
from pathlib import Path
import sys

base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("report_data/kuma")
def read(name):
    with (base / name).open() as stream:
        return list(csv.DictReader(stream))
def fmt(value):
    return f"{float(value):.4f}" if value else "—"

jobs = {r["run"]:r for r in read("jobs.csv")}
scores = read("scores.csv")
assert sorted(jobs)==sorted(s['run'] for s in scores)
stamp = next(iter(jobs.values()))["as_of"]
groups = [
    ("Reset TS・Affine・Hebbian（従来版）",lambda s: not s["run"].startswith(("s10_", "s11_", "s12_", "s13_", "s14_", "s15_", "s16_", "s17_", "s18_", "s19_", "s20_", "s21_", "s22_", "s23_", "s24_", "s25_", "s26_"))),
    ("全イベント積算とVoxel（S10）",lambda s: s["run"].startswith("s10_")),
    ("Depthのゼロ初期化とGroupNorm（S11）",lambda s: s["run"].startswith("s11_")),
    ("Affineと並進を分離（S12）",lambda s: s["run"].startswith("s12_")),
    ("逆深度の平滑化（S13）",lambda s: s["run"].startswith("s13_")),
    ("τペアの共活動（S14）",lambda s: s["run"].startswith("s14_")),
    ("Voxelと加算TS 20 msの逆深度（S15）",lambda s: s["run"].startswith("s15_")),
    ("τペアの時間差（S16）",lambda s: s["run"].startswith("s16_")),
    ("Affineの補正3係数を省略（S17）",lambda s: s["run"].startswith("s17_")),
    ("回転と並進を分けるAffine近似（S18）",lambda s: s["run"].startswith("s18_")),
    ("画素ごとのOja型更新（S19）",lambda s: s["run"].startswith("s19_")),
    ("各τの変化量の二乗（S20）",lambda s: s["run"].startswith("s20_")),
    ("学習可能な畳み込みとOja型更新（S21）",lambda s: s["run"].startswith("s21_")),
    ("学習可能な畳み込みとτペアの積（S22）",lambda s: s["run"].startswith("s22_")),
    ("出力3方式の追加比較（S23）",lambda s: s["run"].startswith("s23_")),
    ("Affine単体の再学習（S24）",lambda s: s["run"].startswith("s24_")),
    ("両残差ブロックの出力をLeakyReLUにしたAffine（S25）",lambda s: s["run"].startswith("s25_")),
    ("Hebbianの更新率・競争・相対τとVoxelの空間プーリング（S26）",lambda s: s["run"].startswith("s26_")),
]
from min_loss_aee import VOXEL, build
if not (base/"min_loss.csv").exists():
    build(base)
minimum = {r["run"]:r for r in read("min_loss.csv")}
assert minimum.keys() == set(jobs) | {VOXEL}
ready = sum(bool(r["mvsec_dt1"]) for r in minimum.values())
lines = ["# 学習lossが最小のepochでのAEE", "",
         f"{stamp} 時点で、Voxel基準を含む{len(minimum)}条件のうち{ready}条件のテスト結果を確認済みです。", "",
         "[主比較と系列別AEE](min_loss.csv) · [重みの選択と再評価](../../cluster/kuma/evflow-minloss-20261230/) · [学習ログ](metrics/) · [設定](configs/) · [深度とGT](../depth/)", "",
         "各モデルで200 epochの学習を終えてから、学習lossが最小になった最初のepochを選びます。選択に検証lossやAEEは使いません。表は1始まり、学習ログは0始まりです。", "",
         "- **MVSEC** は選択した重みのテストAEEです。Indoor Flying 1〜3とOutdoor Day 1のdt1を等しく平均します。単位はpxで、小さいほど良い値です。",
         "- **OD2** は同じepoch単独の検証AEEです。**200** は最終epochのテストAEEで参考値です。未測定は「—」としました。",
         "- [従来の集計](scores.csv) と [評価ログ](evaluation.csv) の別評価は従来版とS22〜S25で最小学習loss、S10〜S21で200 epochを使用しています。[元のジョブ](jobs.csv) と追加評価のIDは別です。", "",
         "## 入力ごとの出力方式の比較", "",
         "[追加5本の設定とジョブID](../../cluster/kuma/evflow-motion5-20261231/)。最小学習lossの重みを使ったMVSEC dt1の平均AEE（px）を示します。未評価の欄は — です。", "",
         "| 入力 | Direct Flow | Affine (K=1) | Affine (K=1) + Depth |",
         "|:--|--:|--:|--:|"]
for label, tags in [
    ("Voxel 5", ("s5b", "s7_evflownet-voxel5-aff1", "s17_01")),
    ("Multi-τ", ("s10_07", "s23_05", "s23_04")),
    ("Miconi", ("s10_09", "s23_03", "s11_10")),
    ("CNN + Hebbian (Oja)", ("s21_01", "s23_02", "s23_01")),
]:
    row = [label]
    for tag in tags:
        r, = [v for n, v in minimum.items() if n.startswith(tag + "_")]
        row.append(fmt(r["mvsec_dt1"]))
    lines.append("| " + " | ".join(row) + " |")
lines += ["", "**Affine単体の注意点**　MiconiとCNN＋Hebbianは、学習loss最小時の重みで調べた64窓すべてに各モデル内で同一の6係数を返しました。"
          "この2本のAEE差には学習の失敗が影響します。[入力を変えた診断結果](../../cluster/kuma/evflow-motion5-20261231/)", "",
          "## Direct Flow の主な比較", "",
         "| 入力・手法 | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) |",
         "|:--|--:|--:|--:|--:|--:|"]
def cells(r):
    return (f"{r['min_epoch'] or '—'} | {fmt(r['min_train_loss'])} | **{fmt(r['mvsec_dt1'])}** | "
            f"{fmt(r['od2_dt1'])} | {fmt(r['epoch200_mvsec_dt1'])}")
for prefix, label in [
    ("s5b","Voxel 5"), ("s10_01","積算TS 5 ms"), ("s10_03","積算TS 20 ms"),
    ("s10_05","積算TS 80 ms"), ("s10_07","Multi-τ"), ("s10_09","Miconi"),
    ("s14_01","S14 Static"), ("s14_02","S14 Pixel"), ("s14_03","S14 Spatial"),
    ("s14_04","S14 Oja"), ("s16_01","S16 Lag pair"), ("s19_01","S19 Pixel Oja"),
    ("s20_01","S20 Diagonal"), ("s21_01","S21 CNN + Oja"),
    ("s22_01","S22 CNN + pairs")]:
    r, = [r for n,r in minimum.items() if n.startswith(prefix+"_")]
    lines.append(f"| {label} | {cells(r)} |")
lines += ["", "Voxel 5は[既存の学習記録](../metrics/"+VOXEL+".csv)を使用しました。以下の各表では実験名から設定、学習済みepoch数からログを開けます。"]
lines += ["", "## 空間フィルタとOja型更新の比較", "",
          "[比較の設計と原案用の英文](../../cluster/kuma/evflow-conv-pair-20261230/)。単位はpx。差はOja型から積平均を引いた値で、負ならOja型のテストAEEが低いことを示します。", "",
          "| 空間フィルタ | τペアの積平均 | Oja型逐次更新 | 差 (px) |",
          "|:--|--:|--:|--:|"]
for label, pair, oja in [("固定3×3平均", "s14_03", "s14_04"), ("学習可能な3×3 CNN", "s22_01", "s21_01")]:
    a,b = [next(r["mvsec_dt1"] for n,r in minimum.items() if n.startswith(key+"_")) for key in (pair,oja)]
    diff = f"{float(b)-float(a):+.4f}" if a and b else "—"
    lines.append(f"| {label} | {pair} · {fmt(a)} | {oja} · {fmt(b)} | {diff} |")
for title, selected in groups:
    lines += ["", "## "+title,""]
    if "S14" in title or "S15" in title:
        lines += ["[同じepochでのAEE比較](matched.csv) · [条件と判定方法](../../cluster/kuma/evflow-lateral-20261226/)。両方の測定が揃うと掲載します。改善率が正なら誤差が減少しています。",""]
    if "S17" in title:
        lines += ["[S15 Centeredとの比較方法](../../cluster/kuma/evflow-tied-20261226/) · [同じepochのAEEと直近5 epochのOD2平均](matched.csv)",""]
    if "S16" in title:
        lines += ["[S14 Spatialとの比較方法](../../cluster/kuma/evflow-lagpair-20261226/) · [同じepochのAEEと直近5 epochのOD2平均](matched.csv)",""]
    if "S25" in title:
        lines += ["[S25の設定とID](../../cluster/kuma/evflow-affine-both-20270101/) · [S23_02・S24_01との比較](matched.csv)", ""]
    if "S24" in title:
        lines += ["[S24の設定と係数の診断方法](../../cluster/kuma/evflow-affine-relu-20270101/)。元のS23は上表に残し、最後の残差ブロックの出力だけをLeakyReLUに変更した再学習を別に示します。", ""]
    if "S22" in title:
        lines += ["[S21から逐次更新を外した対照](../../cluster/kuma/evflow-conv-pair-20261230/) · [同じepochのAEE](matched.csv)", ""]
    if "S21" in title:
        lines += ["[S14 Ojaとの比較方法](../../cluster/kuma/evflow-conv-oja-20261229/) · [同じepochのAEE](matched.csv)", ""]
    if "S20" in title:
        lines += ["[S14 Pixelとの比較方法](../../cluster/kuma/evflow-diagonal-20261228/) · [同じepochのAEE](matched.csv)", ""]
    if "S19" in title:
        lines += ["[S14 OjaとPixelとの比較方法](../../cluster/kuma/evflow-pixel-oja-20261227/) · [同じepochのAEE](matched.csv)", ""]
    if "S18" in title:
        lines += ["[S17との比較方法](../../cluster/kuma/evflow-angular-20261227/) · [同じepochでのAEE](matched.csv)", ""]
    if any(stage in title for stage in ("S15", "S17", "S18")):
        stage = next(s.lower() for s in ("S15", "S17", "S18") if s in title)
        for path in sorted((base/"metrics").glob(f"gt-{stage}-ep*-summary.csv")):
            lines += [f"[IF1の逆深度とGTの比較 {path.stem.split('-')[2]}](metrics/{path.name})", ""]
    if "S13" in title:
        lines += ["S12の学習損失に[逆深度の空間差分](../../cluster/kuma/evflow-depthtv-20261225/)を追加しました。CSVの loss は合計、loss_without_tv は従来項、weighted_depth_tv は追加分です。",""]
    if "S12" in title:
        lines += ["S11と同じ設定で、[Affine 6係数と並進3係数を分けて推定](../../docs/affine-depth-s12.md)します。固定80 msとMiconiをそれぞれS11の同じ入力と比較します。",""]
    if "S11" in title:
        lines += ["S10の06と10を対照とします。4段すべての深度予測で1×1畳み込みの重みとバイアスをゼロにし、その直前にGroupNormを追加しました。Depthの空間標準偏差と勾配を .depth.csv に記録します。",""]
    lines += ["| 設定 | 学習済みepoch | 選択epoch | 学習loss | MVSEC (px) | OD2 (px) | 参考 200 (px) | 最小loss評価 |",
              "|:--|:--|--:|--:|--:|--:|--:|:--|"]
    for s in filter(selected,scores):
        n=s['run']
        j=jobs[n]
        display=n.replace('_w1000_seed0','').replace('evflownet-','').replace('-lr5e-05','')
        progress=s['epochs_done']
        if (base / "metrics" / (n+".csv")).exists():
            progress=f"[{progress}](metrics/{n}.csv)"
        for suffix, label in (("depth","逆深度・勾配"), ("tanh","飽和率"), ("affine","係数と勾配")):
            record = f"metrics/{n}.{suffix}.csv"
            if (base / record).exists():
                progress += f" · [{label}]({record})"
        r = minimum[n]
        state = {"pending":"評価待ち", "training":"学習中"}.get(r["source"],"取得済み")
        if not int(s["epochs_done"]):
            state = j["train_state"].lower()
        lines.append(f"| [{display}](configs/{n}.yml) | {progress} | {cells(r)} | {state} |")
# Earlier Izar checkpoints are not repeated in the resumed run's CSV.
def mvsec_epochs(rows):
    return {int(r["epoch"])+1: float(r["aee_mvsec_dt1"]) for r in rows if r["aee_mvsec_dt1"]}


voxel = "s7_evflownet-voxel5-aff1_w1000_seed0"
depth = "s10_13_evflownet-voxel5-ad1_w1000_seed0"
history = Path(__file__).resolve().parents[1] / "report_data/checkpoint_aee.csv"
plain = {}
if history.exists():
    with history.open() as f:
        plain = mvsec_epochs(r for r in csv.DictReader(f) if r["run"] == voxel)
plain.update(mvsec_epochs(read(f"metrics/{voxel}.csv")))
with_depth = mvsec_epochs(read(f"metrics/{depth}.csv"))
lines += ["", "## 参考 · 同じepochでのVoxel 5 · Affine K=1 と Affine K=1＋Depth", "",
          "MVSEC dt1の4系列平均AEE。両方で測定したepochだけを表示します。改善率は正ならDepthありの方が低誤差です。", "",
          f"Affine単体は[Izarの100 epochまで](../checkpoint_aee.csv)と[Kumaで再開した続き](metrics/{voxel}.csv)をつなぎ、[Depthあり](metrics/{depth}.csv)と比較します。両方ともseed 0です。",
          "固定5 msの旧Affineは最新イベントのみ、新しいDepthありは全イベント積算のため、この比較からは除外しています。", "",
          "| Epoch | Affine (px) | ＋Depth (px) | 改善率 |", "|--:|--:|--:|--:|"]
for epoch in sorted(plain.keys() & with_depth.keys()):
    a, b = plain[epoch], with_depth[epoch]
    lines.append(f"| {epoch} | {a:.4f} | {b:.4f} | {100*(1-b/a):+.2f}% |")

lines += ["", "## 再集計", "",
          "リポジトリ直下で実行します。学習や評価のジョブは変更しません。", "",
          "~~~bash", 'KUMA_HOST=umetsu@kuma1.hpc.epfl.ch bash tools/sync_kuma_results.sh', "~~~",""]
(base/"README.md").write_text("\n".join(lines))
