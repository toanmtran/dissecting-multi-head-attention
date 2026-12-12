"""Produce consistent LaTeX values from the two reviewed study summaries."""
import argparse
import json
from pathlib import Path


def generate(evidence, output):
    bert = json.loads((evidence / "bert_score_scaling.json").read_text())
    team = json.loads((evidence / "team_comparisons.json").read_text())
    nmt = team["nmt_global_72"]
    roles = team["nmt_roles"]
    fields = {"BatchScaled":bert["mean_accuracy_pct"]["scaled"], "BatchRaw":bert["mean_accuracy_pct"]["raw"],
              "BatchGain":bert["mean_raw_minus_scaled_pp"], "BatchLow":bert["paired_95_pp"][0],
              "BatchHigh":bert["paired_95_pp"][1], "NmtBase":team["nmt_val_baseline"],
              "NmtTestBase":team["nmt_test_baseline"], "NmtScaled":nmt["scaled"]["static_validation_bleu"],
              "NmtRaw":nmt["raw"]["static_validation_bleu"], "NmtTestScaled":nmt["scaled"]["iterative_test_bleu"],
              "NmtTestRaw":nmt["raw"]["iterative_test_bleu"]}
    fields["NmtGain"] = fields["NmtRaw"] - fields["NmtScaled"]
    fields["NmtTestGain"] = fields["NmtTestRaw"] - fields["NmtTestScaled"]
    for name, role in zip(("Encoder","Decoder","Cross"),roles):
        fields["Nmt"+name] = role["half_bleu"]
        fields["Drop"+name] = role["half_loss_bleu"]
    lines = [rf"\newcommand{{\{name}}}{{{value:.2f}}}" for name,value in fields.items()]
    # Each table row is a matched pair of masks evaluated on the same labels.
    matched = [f"{row['seed']} & {row['scaled']['correct']} & {row['raw']['correct']} & "
               f"{row['shared_removed_heads']} & {row['raw_minus_scaled_pp']:+.2f}" for row in bert["rows"]]
    lines.append(r"\newcommand{\BatchSeedRows}{" + (r"\\"+"\n").join(matched) + r"\\}")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path, default=root / ("evidence" if (root/"evidence").exists() else "results/integration"))
    parser.add_argument("--output",type=Path, default=root / ("generated/joint_numbers.tex" if (root/"evidence").exists() else "report/generated/joint_numbers.tex"))
    args = parser.parse_args()
    generate(args.evidence,args.output)
