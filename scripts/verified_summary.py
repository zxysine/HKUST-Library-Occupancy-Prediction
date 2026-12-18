"""Export only rechecked aggregate figures, never per-round values."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay import A3, CROSS, DEP, FLOOR, STAGES

FLOORS = ["1F", "GF", "LG1", "LG3", "LG4"]


def headline(base):
    data = base / "outputs"
    f = pd.read_csv(data / FLOOR / "results/prediction_rows.csv")
    c = pd.read_csv(data / CROSS / "results/factorial_predictions.csv")
    c = c[c.split.eq("historical") & c.model.eq("A4+D4") & c.opening.eq("five_open_reference")].set_index("timestamp")
    z = f[f.split.eq("historical") & f.teach_core]
    sets = [z[z.model.eq(m)&z.source.eq(s)].set_index("timestamp").sort_index() for m,s in
            [("F1a","actual_total"),("F6d","actual_total"),("F6d","A4+D4")]]
    for q in sets:
        if len(q)!=309 or set(q.index)!=set(c.index):
            raise ValueError("Headline comparisons do not share the same 309 snapshots.")
        np.testing.assert_allclose(q.five, c.loc[q.index, "observed"])
    np.testing.assert_allclose(sets[-1].input_total, c.loc[sets[-1].index,"predicted"])
    def metrics(key,e):
        e=np.asarray(e).flatten()
        return [key, float(np.abs(e).mean()), float(np.sqrt((e**2).mean())), float(e.mean())]
    r=[metrics("A4+D4, five-floor total", c.error)]
    for q, k in zip(sets, ["F1a, observed total", "F6d, observed total", "A4+D4+F6d, end to end"]):
        r.append(metrics(k, q[["est_"+l for l in FLOORS]].to_numpy()-q[["actual_"+l for l in FLOORS]].to_numpy()))
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--figure",type=Path)
    a=p.parse_args()
    r=headline(a.run_dir)
    z=[]
    for stage in STAGES:
        p=a.run_dir/"logs"/f"{stage}_comparison.json"
        checks=json.loads(p.read_text())
        if not all(v["ok"] for v in checks.values()):
            raise ValueError(f"{stage} has unresolved differences.")
        z.append((stage, len(checks), sum(v.get("byte_identical",False) for v in checks.values()),
                 max(v.get("max_absolute_diff",0) for v in checks.values())))
    lines=["# Verified historical results","",
        "The original scripts ran in an isolated workspace. Comparisons require identical table shapes, column order, "
        "categorical fields, timestamp order and missingness. Numeric comparisons use absolute tolerance 5e-6 "
        "and relative tolerance 2e-8 to accommodate cross-runtime arithmetic. Parameter JSON is checked recursively "
        "where listed by the runner. This report contains aggregate errors only.","",
        "| Stage | Checks | Byte-identical files | Largest absolute CSV difference |",
        "|---|---:|---:|---:|"]
    lines.extend(f"| {stage} | {n} | {b} | {diff:.3g} |" for stage,n,b,diff in z)
    lines+=["", "## Matched 2026 normal-opening comparison", "",
      "All four rows use the exact same 309 dates and clock times, including the same observed total. "
      "The total-forecast row scores one value per round. All floor rows score five values per round.",
      "", "| Setup | MAE | RMSE | Bias |","|---|---:|---:|---:|"]
    lines.extend(f"| {label} | {mae:.2f} | {rmse:.2f} | {bias:+.2f} |" for label,mae,rmse,bias in r)
    lines+=["","The F6d allocation result conditions on an observed total. The end-to-end result uses the predicted total. "
        "See the [independent allocation test](FINAL_TEST.md) for the separate field results.", "", "![Matched floor error aggregates](verified-floor-mae.svg)"]
    a.out.write_text("\n".join(lines)+"\n")
    if a.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "hkust-aggregate",
                             "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
        fig, ax = plt.subplots(figsize=(7.5, 2.65), layout="constrained")
        labels = [item[0] for item in r[1:]]
        values = [item[1] for item in r[1:]]
        ax.barh(np.arange(3), values, color=["#89959f","#237482","#2b5679"])
        ax.set(yticks=np.arange(3), yticklabels=labels, xlabel="Mean absolute error (people per floor)",
               xlim=(0, max(values) * 1.22), title="Five-floor forecasts on 309 matched historical snapshots")
        ax.invert_yaxis()
        for j,v in enumerate(values): ax.text(v+.7, j, f"{v:.2f}", va="center")
        fig.savefig(a.figure, metadata={"Date": None})
        plt.close(fig)
        a.figure.write_text("\n".join(line.rstrip() for line in a.figure.read_text().splitlines()) + "\n")
    print(f"{sum(x[1] for x in z)} historical checks and the 309-snapshot join verified.")


if __name__=="__main__":
    main()
