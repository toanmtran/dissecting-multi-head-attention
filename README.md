# Dissecting Multi-Head Attention

**Group 11** · Introduction to Deep Learning · Dr. Tran Van Dang · Topic 58

[**Report (PDF)**](output/pdf/capstone_report.pdf) · [**Slides (PDF)**](output/pdf/capstone_slides.pdf) · [Speaker notes](slides/speaker_notes.md) · [LaTeX source](report/report.tex) · [All 144 attention maps](report/figures/A1_all_attention_heads.pdf)

A Transformer uses several attention heads in parallel. Each head decides which words to draw information from. If we switch some heads off, how much of the model’s behavior survives?

We reproduce the head pruning method from [Michel, Levy and Neubig, *Are Sixteen Heads Really Better than One?* (NeurIPS 2019)](https://papers.nips.cc/paper/2019/hash/2c601ad9d2ff9bc8b282670cdd54f69f-Abstract.html). We rank heads by how strongly a small change in their output affects the loss, then remove low-ranked heads without retraining. We compare individual decisions in sentiment classification and the roles of different heads in translation.

## What changes when heads are removed?

BERT labels movie-review sentences as positive or negative. On the 872 validation sentences of the Stanford Sentiment Treebank (SST-2), **removing 43 of 144 heads leaves accuracy unchanged, yet 20 labels change**. Ten new mistakes cancel out ten corrections.

| Heads removed | Correct | Accuracy | New errors | Errors corrected |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 805 | 92.32% | — | — |
| 43 | 805 | 92.32% | 10 | 10 |
| 58 | 796 | 91.28% | 22 | 13 |

A separate set of 512 training examples selected 58 removals under a one-percentage-point tolerance. On validation, accuracy fell by 1.03 points, just outside that tolerance.

[![Accuracy against heads removed, and the change in decision margin for each review after 58 removals.](report/figures/study_sentiment_results.png)](report/figures/study_sentiment_results.pdf)

*Left.* Iterative pruning updates the ranking after each step. Static pruning keeps the original ranking. The shaded band spans three random removal orders. *Right.* Each point represents one review. Its margin is the positive class score minus the negative class score. Crossing zero changes the label. Orange points are new errors and green points are corrections. [Individual examples](results/failure_analysis.json)

**Translation.** The English–German Transformer scores 39.16 BLEU on Multi30k validation captions. BLEU measures overlap with reference translations. Removing 24 heads from one family at a time costs 0.62 points for encoder self-attention, 2.69 for decoder self-attention and **9.13 for cross-attention**, where the decoder reads the English sentence. These scores come from the [team’s archived training run](team_study/README.md).

**Alternative ranking.** We ranked BERT heads by sensitivity of the decision margin instead of the loss. Across three fixed calibration samples, this improved mean accuracy by **1.72 percentage points** at 115 removals (paired 95% interval +0.73 to +2.71). At 72 removals the gain was 0.38 points and the interval included zero. [Comparison and uncertainty](results/analysis.json)

## Verify the results

With Python 3.12 and NumPy, run the following from the repository root.

~~~shell
python -m pip install numpy==2.1.3
python src/check_results.py
~~~

The check reads all 86 saved BERT configurations and verifies the archived translation comparisons. It needs no GPU, model download or account.

| To inspect | Start here |
| --- | --- |
| Evidence for each figure | [Results guide](results/README.md) · [BERT scores (CSV)](results/evaluation_summary.csv) · [Translation scores](results/integration/team_comparisons.json) |
| Implementation | [Attention and gates](src/attention.py) · [Pruning and evaluation](src/run_experiments.py) · [Margin ranking](src/margin_extension.py) · [Translation model](team_study/upstream/nmt_transformer.py) |
| Reproduction | [Setup and commands](REPRODUCING.md) · [Experiment protocols](research/) · [Numerical audit](results/submission_audit.json) |
| Course materials | [Requirement checklist](SUBMISSION_CHECKLIST.md) · [Report sources](report/) · [Presentation sources](slides/) |
