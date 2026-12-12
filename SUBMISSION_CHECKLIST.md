# Course submission

**Group 11** · Introduction to Deep Learning · Dr. Tran Van Dang · Topic 58

[Report](output/pdf/capstone_report.pdf) · [Presentation](output/pdf/capstone_slides.pdf) · [Results by figure](results/README.md) · [Reproduction guide](REPRODUCING.md)

| Course requirement | Evidence in this submission |
| --- | --- |
| Read and present Michel, Levy and Neubig (NeurIPS 2019) | Section 1 introduces their question, original tasks and findings. Section 2 builds the attention mechanism. Slides 1–3 introduce context, the worked example and the intervention. |
| Reproduce the algorithm on a standard benchmark | Section 3 derives the Taylor score and explains how training examples rank heads and select a budget. Figure 4 shows the choice. The BERT implementation recreates scaled dot-product attention. Appendix B checks predictions and derivatives. |
| Visualize attention across heads and layers | Figure 5 shows two measured BERT matrices, with an intact prediction and two single-head interventions on the pictured sentence. Figure 7 traces two cross-attention maps from the translation release. The separate 12-page atlas contains all 144 BERT heads. |
| Analyze model successes and failures | Section 4 follows individual sentiment decisions, counts new errors and repairs, and compares removing equal numbers of heads from translation components. Figures 6 and 8 give the benchmark results. |
| Perform an ablation and test a modification | Section 4 and Appendix A compare global score scaling under matched rules. Section 5 derives a binary-margin score, tests it at two fixed budgets and gives paired uncertainty in Figure 9. |
| Supply presentation and reproducible evidence | The course archive contains both PDFs, editable sources, presenter notes, the reviewed translation records, BERT prediction arrays, figure programs and the numerical audit. |

The [LaTeX source](report/report.tex) uses XeLaTeX and BibTeX. The [presentation notes](slides/speaker_notes.md) accompany the ten slides.
