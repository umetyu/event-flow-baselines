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
    ("Reset TS・Affine・Hebbian（従来版）",lambda s: not s["run"].startswith(("s10_", "s11_", "s12_", "s13_", "s14_", "s15_", "s16_", "s17_", "s18_", "s19_", "s20_", "s21_"))),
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
]
lines = ["# Kuma 実験一覧", "", f"集計日時 {stamp}。{len(scores)} 条件のうち {sum(bool(s['epoch200_mvsec_dt1']) for s in scores)} 条件で200 epoch目のMVSEC AEEを記録済み。",
         "", "[数値一覧](scores.csv) · [ジョブIDと状態](jobs.csv) · [系列ごとの評価](evaluation.csv) · [学習曲線用CSV](metrics/) · [実際の設定](configs/) · [GPUテスト](checks/) · [深度とGT](../depth/)",
         "", "AEEはIndoor Flying 1〜3とOutdoor Day 1のdt1を各系列で計算し、4系列を等しく平均した値（px）。小さいほど良い。表の実験名から設定、進捗から学習ログを開けます。空欄と「—」は未測定です。",
         "", "- **200 epoch** は学習ログのepoch列が199の行で測ったAEE。**直近の測定** には測定したepochを併記しています。",
         "- **別評価** は従来版では学習lossが最小の重み、S10〜S21では200 epochの重みを別ジョブで評価した結果です。評価の対象は scores.csv の eval_checkpoint で確認できます。",
         "- 学習ログのepochは0始まりです。表と .tanh.csv、.depth.csv のepochは1始まりです。OD2は検証用です。",
         "- 同じ実験名でも、旧Izar版と再学習後の設定は異なることがあります。旧結果は[以前の記録](../)に保存しています。"]
for title, selected in groups:
    lines += ["", "## "+title,""]
    if "S14" in title or "S15" in title:
        lines += ["[同じepochでのAEE比較](matched.csv) · [条件と判定方法](../../cluster/kuma/evflow-lateral-20261226/)。両方の測定が揃うと掲載します。改善率が正なら誤差が減少しています。",""]
    if "S17" in title:
        lines += ["[S15 Centeredとの比較方法](../../cluster/kuma/evflow-tied-20261226/) · [同じepochのAEEと直近5 epochのOD2平均](matched.csv)",""]
    if "S16" in title:
        lines += ["[S14 Spatialとの比較方法](../../cluster/kuma/evflow-lagpair-20261226/) · [同じepochのAEEと直近5 epochのOD2平均](matched.csv)",""]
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
    lines += ["| 設定 | 学習済みepochとログ | 直近の測定 (px) | 200 epoch (px) | 別評価 (px) | 学習 / 評価 |",
              "|:--|:--|--:|--:|--:|:--|"]
    for s in filter(selected,scores):
        n=s['run']
        j=jobs[n]
        display=n.replace('_w1000_seed0','').replace('evflownet-','').replace('-lr5e-05','')
        progress=s['epochs_done']
        if (base / "metrics" / (n+".csv")).exists():
            progress=f"[{progress}](metrics/{n}.csv)"
        for suffix, label in (("depth","逆深度・勾配"), ("tanh","飽和率")):
            record = f"metrics/{n}.{suffix}.csv"
            if (base / record).exists():
                progress += f" · [{label}]({record})"
        recent=fmt(s['latest_mvsec_dt1'])
        if s['latest_test_epoch']:
            recent+=f" (ep. {s['latest_test_epoch']})"
        state=" / ".join(j[k].lower() for k in ('train_state','eval_state'))
        lines.append(f"| [{display}](configs/{n}.yml) | {progress} | {recent} | {fmt(s['epoch200_mvsec_dt1'])} | {fmt(s['eval_mean'])} | {state} |")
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
lines += ["", "## Voxel 5 · Affine K=1 と Affine K=1＋Depth", "",
          "MVSEC dt1の4系列平均AEE。両方で測定したepochだけを表示します。改善率は正ならDepthありの方が低誤差です。", "",
          f"Affine単体は[Izarの100 epochまで](../checkpoint_aee.csv)と[Kumaで再開した続き](metrics/{voxel}.csv)をつなぎ、[Depthあり](metrics/{depth}.csv)と比較します。両方ともseed 0です。",
          "固定5 msの旧Affineは最新イベントのみ、新しいDepthありは全イベント積算のため、この比較からは除外しています。", "",
          "| Epoch | Affine (px) | ＋Depth (px) | 改善率 |", "|--:|--:|--:|--:|"]
for epoch in sorted(plain.keys() & with_depth.keys()):
    a, b = plain[epoch], with_depth[epoch]
    lines.append(f"| {epoch} | {a:.4f} | {b:.4f} | {100*(1-b/a):+.2f}% |")

lines += ["", "## 再集計", "",
          "Kumaのプロジェクト所有者の環境で、別ディレクトリに最新のCSVとYAMLを出力できます。実行中のジョブは変更しません。", "",
          "~~~bash", 'python tools/export_kuma_snapshot.py "/scratch/$USER" /tmp/kuma-snapshot-$$',
          "python tools/index_kuma_results.py /tmp/kuma-snapshot-$$", "~~~",""]
(base/"README.md").write_text("\n".join(lines))
