"""Compute the timing baseline, then compare changes in research access and staffing."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

from verify import verify_inputs, check
from select_rules import ROOT, freeze, process, reports
from instruments import subsets
from tables import tables
from diagnostics import matched, extra
from example import demonstration, calendars
from charts import charts
from targets import targets
from crosscheck import check_measures
from windows import window_study
from alternatives import attainable
from extensions import compare
from implement import delivered
from authority_curve import curves
from response import run as response_checks
from reader import build
# linked.py makes the baseline modules importable in this isolated working directory.
from technology import paths
import evaluate


def baseline(part):
    """Fit trajectories and independently check the six 90-day procedures."""
    folder = ROOT / "baseline" / part
    paths(part, folder)
    frame = evaluate.contexts(part).query('panel == "broad"')
    records = []
    with np.load(folder / "first_use.npz", allow_pickle=False) as z:
        first, half = z["u90"], z["h90"]
    for start in range(0, len(frame), 512):
        chunk = frame.iloc[start:start + 512].reset_index(drop=True)
        schedule = evaluate.sched(chunk)
        history = evaluate.histories(chunk, "persistent", schedule)
        dates = evaluate.date_table(chunk, first[chunk.row], half[chunk.row], 90, "protected")
        metrics, _ = evaluate.evaluate(chunk, 90, "persistent", "protected", schedule, *history, dates)
        records.append(metrics[["path", "context", "wait", "noise", "scope", "rule", "timely"]])
    values = pd.concat(records, ignore_index=True)
    assert len(values) == 6 * len(frame)
    values.loc[values.timely.abs() < 1.e-11, "timely"] = 0.
    values.to_csv(folder / "primary_results.csv.gz", index=False, float_format="%.11g",
                  compression={"method": "gzip", "mtime": 0})


def run(folder, reference):
    verify_inputs()
    subprocess.run([sys.executable, "-B", str(ROOT / "baseline" / "plan.py")], check=True)
    out = folder / "results"
    out.mkdir()
    baseline("discovery")
    process("discovery", out)
    chosen = freeze(out)
    benchmark = json.loads((reference / "decisions.json").read_text())
    assert chosen == [c["rule_id"] for c in benchmark], "Discovery selection changed."
    baseline("validation")
    process("validation", out)
    reports(out)
    for step in (tables, matched, extra, subsets, demonstration, calendars, targets,
                 check_measures, check, window_study, attainable, compare, delivered,
                 curves, response_checks):
        print("Running", step.__module__, step.__name__, flush=True)
        step(out)
    charts(out, folder / "figures")
    build(out, folder / "explore.html")
    subprocess.run([sys.executable, "-B", str(ROOT / "check_outputs.py"), str(folder)], check=True)
    for expected in sorted(reference.glob("*.csv")):
        pd.testing.assert_frame_equal(pd.read_csv(expected), pd.read_csv(out / expected.name),
                                      rtol=1.e-7, atol=1.e-7)
    print("Reference tables and benchmark tests passed.", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())

