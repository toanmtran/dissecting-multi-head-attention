# Presentation

[Ten-slide PDF](../output/pdf/capstone_slides.pdf) · [Speaker notes](speaker_notes.md) · [Report](../output/pdf/capstone_report.pdf)

The talk follows one sentiment example from attention weights to a changed prediction, then compares the costs of removing different types of attention in translation.

| Source | Contents |
| --- | --- |
| [build_deck.mjs](build_deck.mjs) | Slide layouts, text, charts and notes |
| [deck_data.json](deck_data.json) | Measurements used in the slides |
| [deck_snapshot.json](deck_snapshot.json) | Saved presentation objects for all ten slides |
| [export_reviewed_pdf.mjs](export_reviewed_pdf.mjs) | Vector PDF export from the saved objects |

## Regeneration

Running `python src/prepare_slide_data.py` at the repository root refreshes the numerical inputs. The presentation snapshot is a separate saved file. Updating the inputs alone leaves the snapshot and PDF unchanged.

Exporting the snapshot requires Node.js, the Artifact Tool JavaScript runtime used to author the deck and the Python packages in [requirements.txt](../requirements.txt). The runtime is separate from the Python environment. With it installed, pass the path to its module.

~~~shell
node slides/export_reviewed_pdf.mjs /path/to/artifact_tool.mjs
~~~

The exporter embeds the bundled Source Sans 3 fonts and writes `output/pdf/capstone_slides.pdf`. The supplied PDF and notes open without the authoring runtime.
