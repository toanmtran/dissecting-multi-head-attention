# Reproducing the experiments

[Report](output/pdf/capstone_report.pdf) · [Results by figure](results/README.md) · [Original run environment](results/environment.json)

Run commands from the repository root using Python 3.12 in a virtual environment. The supplied PDFs, CSV tables and figure files open directly. Choose the level of verification you need.

| Goal | Requirements | Downloads after setup |
| --- | --- | --- |
| Check the main results | NumPy | None |
| Audit the submitted evidence | NumPy, SciPy, pandas, PyArrow, pypdf and PyMuPDF | None |
| Rebuild the report from saved figures | Python, XeLaTeX and BibTeX | None with a complete TeX installation |
| Regenerate analyses and plots | [Python dependencies](requirements.txt) | None |
| Repeat BERT inference | Python dependencies, CPU and public model files | Model and SST-2 splits |
| Train a new translation model | [Separate translation environment](team_study/README.md) and Multi30k | Public caption corpus |

## 1. Check the submitted measurements

~~~shell
python -m pip install numpy==2.1.3
python src/check_results.py
~~~

The script reads all 80 primary configurations and six follow-up configurations. It pairs rows by sentence ID, derives predictions from the saved scores and checks the accuracy, new errors and repairs against the CSV. It also verifies the selected budget, recomputes the paired ranking comparisons and checks the supplied translation files against their recorded SHA-256 hashes.

The expected counts are 805 correct for the full classifier, 805 after 43 removals and 796 after 58. For the ranking comparison, we average the three differences for each sentence before resampling 872 sentences with replacement. The 95% intervals describe variation across sentences for these particular masks.

For the full audit, install the remaining verification packages and run Python with assertions enabled.

~~~shell
python -m pip install scipy==1.13.0 pandas==2.2.3 pyarrow==24.0.0 pypdf==6.12.2 PyMuPDF==1.27.2.3
python src/audit_submission.py
~~~

The audit checks the validation labels, masks, losses, gradients, held-out indices, timing records, source hashes, figures, slide objects and PDFs. A clean checkout verifies the submitted PDFs against [the recorded hashes](results/submission_audit.json). The original run also checked all downloaded inputs. Without those downloads the audit verifies the two bundled inputs, the model card and validation data. It repeats the text-overlap checks when the training split is present.

## 2. Build the report and submission archives

All nine report figures, generated numbers, fonts and references are included. To compile the existing [LaTeX source](report/report.tex), install a TeX distribution with XeLaTeX and BibTeX and run the first command below. The next two commands require the audit packages above. Run in a working copy because rebuilding replaces the compiled report.

~~~shell
python src/build_report.py
python src/audit_submission.py --record
python src/package_submission.py
~~~

The build writes [the report PDF](output/pdf/capstone_report.pdf). Adding `--render` also creates page previews in `tmp/pdfs/report/`. The `--record` option checks the build log and stores the current audit results. The packager checks the PDF hashes and creates two archives.

- `output/capstone_submission.zip` contains the course submission and an integrity manifest.
- `output/capstone_report_source.zip` opens in Overleaf with `report.tex` as the main file and XeLaTeX as the compiler.

The [slides](output/pdf/capstone_slides.pdf) use a [separate export process](slides/README.md). Rebuilding the report leaves the presentation unchanged.

## 3. Regenerate analyses and figures offline

Install the full Python environment. The original BERT runs used four CPU threads. The first command selects the CPU build of PyTorch.

~~~shell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
python -m pip install -r requirements.txt
~~~

The following commands read the measurements already in Git. They write summaries, LaTeX values, the nine figures, the 12-page attention atlas and numerical slide inputs. Use a separate copy to preserve the original exports.

~~~shell
python src/analyze_results.py
python src/team_evidence.py
python src/compare_score_scaling.py
python src/generate_report_data.py
python src/joint_numbers.py
python src/make_report_figures.py
python src/attention_atlas.py
python src/prepare_slide_data.py
~~~

Then follow section 2 to compile and check the report. File hashes can change with PDF timestamps or software versions. The [results guide](results/README.md) links each comparison to the underlying measurements.

## 4. Repeat BERT inference from scratch

The experiment freezes a released [SST-2 classifier](https://huggingface.co/gchhablani/bert-base-cased-finetuned-sst2/tree/e3a2a13efbaaf56afd02eb7333952ea22a693c45) and implements the attention calculation with a separate gate for every head. The [input manifest](data/input_manifest.json) gives exact revisions and checksums. Weights and training data are downloaded only for a new run.

The experiment scripts reuse completed records. To start with empty results, create a separate run directory with the following command from the repository root. It copies the code, protocols, dependency list and input manifest. It stops if `bert-run` already exists.

~~~shell
python src/prepare_run.py
cd bert-run
~~~

Use the environment from section 3. The fetch step needs internet access. The remaining BERT commands run locally.

~~~shell
python src/fetch_resources.py
python src/prepare_data.py
python src/verify_core.py
python src/run_experiments.py --stage masks
python src/margin_extension.py
python src/run_experiments.py --stage evaluate
python src/run_experiments.py --stage diagnose
python src/collect_attention.py
python src/probe_interventions.py
python src/trace_gate.py
python src/benchmark_pruning.py
python src/analyze_results.py
python src/compare_score_scaling.py --evaluate
~~~

Compare the resulting `results/evaluation_summary.csv` with the [submitted scores](results/evaluation_summary.csv). CPU timings depend on the machine and thread count. The experimental decisions are recorded in the [primary protocol](research/protocol.json), [margin experiment](research/protocol_amendment.json), [uncertainty calculation](research/analysis_notes.json) and [score-scaling comparison](research/integration_protocol.json).

## 5. Check the translation results

Run `python src/team_evidence.py` from the original repository root to verify the pinned team records and reconstruct the comparisons. The [translation guide](team_study/README.md) describes the training environment and command for a new run. The supplied run contains corpus scores, head rankings and masks. Its trained model and full decoded captions were unavailable. A new training run provides an independent measurement.
