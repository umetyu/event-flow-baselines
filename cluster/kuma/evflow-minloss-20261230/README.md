# 最小学習lossの重みでMVSEC dt1を評価する

[比較表](../../../report_data/kuma/) と [系列別CSV](../../../report_data/kuma/min_loss.csv) の主指標は、各モデルの学習lossが最小だったepochのテストAEEです。200 epochのうち同値なら最初を採用します。学習コードはlossが厳密に下がったときに MLflow の `artifacts/model/data/model.pth` を更新します。評価用の重みを選ぶときに検証lossやAEEは参照しません。

- 既存のVoxel基準と従来版20条件は保存済みの最小学習loss評価を使います。
- S11_10 と S13_10 は200 epoch目が最小のため、同じ重みでの既存評価を使います。
- [対象一覧](runs.tsv) の先頭34条件は配列ジョブ5456049で同時実行数を4に制限しました。最後のS21は学習5443365が成功してから5456050で評価します。学習はやり直しません。
- 各実験の元のコードと設定を使い、Indoor Flying 1〜3 と Outdoor Day 1 の全区間を stride 1 で評価します。4系列のAEEを等しく平均します。検証用のOutdoor Day 2は選択したepochの単独の値を別に記録します。

## 確認と集計

Kumaの `/scratch/$USER/evflow-minloss-20261230` で `bash -l submit.sh check` を実行すると、投入せずに各実験の学習ジョブID、loss履歴、保存重みを確認できます。対象一覧の列は識別子、実験ディレクトリ、実験名、学習ジョブIDです。配列の添字は行番号から1を引いた値です。

元の評価ログは変更しません。追加の出力は `results/<識別子>/<ジョブID>/` に保存します。4系列の値を検証した後にだけ `results/<識別子>/score.csv` を公開します。失敗時は `logs/` と `sacct` を確認し、実行中のジョブと完了済みの結果を除いて該当分だけを再評価します。

手元のリポジトリ直下で `KUMA_HOST=umetsu@kuma1.hpc.epfl.ch bash tools/sync_kuma_results.sh` を実行すると数値を取り込みます。`tools/min_loss_aee.py` は学習ログと実験名・epoch・lossを照合します。テストAEEが未測定の行は空欄にし、最後のepochの値は参考列に残します。ログは0始まり、比較表と追加評価CSVは1始まりです。
