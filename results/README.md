# Experimental evidence

[Report](../output/pdf/capstone_report.pdf) · [Reproduction guide](../REPRODUCING.md) · [Numerical audit](submission_audit.json)

Each report figure appears on the page that discusses it. Figures 1–3 introduce the mechanism with worked examples. The remaining figures use the measurements below.

| Report | Question | Measurements | Code |
| --- | --- | --- | --- |
| Figures 1–3, pp. 2–4 | How does each head read tokens and contribute to the output? | [Attention implementation](../src/attention.py) and [verification](verification.json) | [Worked diagrams](../src/report_mechanisms.py) |
| Figure 4, p. 5 | How does a gate derivative predict the effect of removing a head? How many heads should we remove? | [41 gate settings](gate_trace.json) · [Head masks](masks.json) · [Selection scores](selection.json) | [Sweep](../src/trace_gate.py) · [Pruning](../src/run_experiments.py) |
| Figure 5, p. 6 | Where do two heads attend, and how does each affect the classifier? | [Sentence and tokens](illustration_attention.json) · [All 144 maps](../report/figures/A1_all_attention_heads.pdf) · [Single-head interventions](probe_interventions.json) | [Capture](../src/collect_attention.py) · [Interventions](../src/probe_interventions.py) |
| Figure 6, p. 7 | Which predictions change at a fixed budget? | [80 configurations](evaluation_summary.csv) · [Per-sentence outputs](predictions/) · [Review examples](failure_analysis.json) · [CPU timings](benchmark.json) | [Paired analysis](../src/analyze_results.py) · [Timing](../src/benchmark_pruning.py) |
| Figures 7–8, pp. 8–9 | Which attention family matters most for translation? | [Recorded attention maps](../team_study/nmt_attention_maps.png) · [Training and evaluation records](../team_study/nmt_metrics_summary.json) · [Matched comparisons](integration/team_comparisons.json) | [Original experiment](../team_study/upstream/nmt_experiments.py) · [Verification](../src/team_evidence.py) |
| Figure 9, p. 10 | Does ranking by decision margin help? | [Derivative arrays](scores/) · [Concentration](calibration_analysis.json) · [Paired effects](analysis.json) | [Margin derivatives](../src/margin_extension.py) · [Intervals](../src/uncertainty.py) |
| Appendix A | Does scaling scores within a layer affect the ranking? | [Six additional masks](integration/predictions/) · [Scores by calibration seed](integration/bert_score_scaling.json) | [Matched comparison](../src/compare_score_scaling.py) |

## Reading one BERT record

In `iterative_s13_k58.npz`, `iterative` means the ranking was recomputed during pruning, `s13` identifies the calibration draw and `k58` means 58 heads were removed. The reference file is `baseline.npz`. Every primary file pairs the same 872 validation rows by `ids`.

| Array | Meaning |
| --- | --- |
| `ids`, `labels` | Row IDs in the [validation split](../data/sst2/validation.parquet) and true labels, 0 for negative and 1 for positive |
| `logits` | Two scores per sentence, negative then positive. The larger score determines the prediction. |
| `mask` | A 12 × 12 array indexed by layer and head. A 0 removes the head and a 1 keeps it. |
| `losses` | Cross-entropy for each sentence |

[Prediction summaries](evaluation_summary.csv) count new errors and corrections relative to the full model. Several pruning rules select the same heads. The 80 primary configurations contain 73 distinct masks. The six additional configurations test score scaling with a different gradient aggregation rule.

## Scope of the translation evidence

The [source record](../team_study/provenance.json) pins the team’s code and results by Git commit and SHA-256. The release includes training history, per-head scores, pruning curves and two rendered cross-attention maps. It omits the trained weights, full decoded captions and raw attention tensors. We can check the recorded score differences and masks. Recomputing the original corpus BLEU from predictions would require the missing captions.
