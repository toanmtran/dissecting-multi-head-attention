"""Prepare the figures and paired comparisons for the team presentation."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def main():
    t = read("results/integration/team_comparisons.json")
    new = read("results/integration/bert_score_scaling.json")
    rows = read("results/evaluation.json")
    analysis = read("results/analysis.json")
    selected = read("results/selection.json")["chosen"]
    failure = read("results/failure_analysis.json")
    cal = read("results/calibration_analysis.json")
    counts = [0]+sorted(row["pruned"] for row in rows.values() if row["method"]=="iterative")
    series = []
    for method, label, color in (("iterative","Iterative Taylor","#23639B"),("static","Static Taylor","#087C80"),("random","Random","#677989")):
        values = [100*rows["baseline"]["accuracy"]]
        for count in counts[1:]:
            values.append(100*float(np.mean([r["accuracy"] for r in rows.values() if r["method"]==method
                and r["pruned"]==count and (method=="random" or r["seed"]==13)])))
        series.append({"name":label,"color":color,"values":values})
    a = np.load(ROOT/"results/illustration_attention.npz")["attention"]
    scores = np.load(ROOT/"results/scores/calibration_13.npz")["raw"]
    tokens = read("results/illustration_attention.json")["tokens"]
    maps = []
    for layer in (5,11):
        h = int(scores[layer].argmax())
        weights = a[layer,h]
        key = int(weights[7].argmax())
        maps.append({"layer":layer+1,"head":h+1,"matrix":weights.tolist(),"key":tokens[key],
                     "weight":f"{weights[7,key]:.2f}","keyPosition":key+1})
    cases = [[c["category"],c["text"].strip(),f"{c['baseline_positive_probability']:.3f}",f"{c['pruned_positive_probability']:.3f}"]
             for c in failure["cases"] if c["category"] in ("New error","Recovered error")]
    bridge = [["Validation measure","Layer-scaled","Raw scores","Difference"],
              ["SST-2 accuracy",f"{new['mean_accuracy_pct']['scaled']:.2f}%",f"{new['mean_accuracy_pct']['raw']:.2f}%",
               f"+{new['mean_raw_minus_scaled_pp']:.2f} pp"]]
    nmt = t["nmt_global_72"]
    scaled,raw = [nmt[k]["static_validation_bleu"] for k in ("scaled","raw")]
    bridge.append(["Multi30k BLEU",f"{scaled:.2f}",f"{raw:.2f}",f"+{raw-scaled:.2f} BLEU"])
    margin = [["Removed","Loss Taylor","Margin","Paired gain, 95% interval"]]
    for v in analysis["margin_mean_comparison"]:
        k = v["pruned"]
        accuracies = [100*np.mean([r["accuracy"] for r in rows.values() if r["method"]==m and r["pruned"]==k]) for m in ("static","margin")]
        margin.append([f"{k} / 144",*[f"{acc:.2f}%" for acc in accuracies],
                       f"{v['gain_pp']:+.2f} pp  [{v['ci_low_pp']:+.2f}, {v['ci_high_pp']:+.2f}]"])
    selected_row = next(x for x in analysis["rows"] if x["name"]==selected)
    data = {"curve":{"counts":counts,"series":series},"maps":maps,"tokens":tokens,"cases":cases,
            "chosen":{"accuracy":100*rows[selected]["accuracy"],"lost":selected_row["lost_correct"],"recovered":selected_row["recovered_errors"]},
            "roles":t["nmt_roles"], "nmtBaseline":t["nmt_val_baseline"],"bridge":bridge,"bridgeCI":new["paired_95_pp"],
            "margin":margin,"concentration":{key:100*float(np.mean([r["top5_share"] for r in cal["concentration"] if r["method"]==key]))
                                            for key in ("margin","taylor")}}
    (ROOT/"slides/deck_data.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
