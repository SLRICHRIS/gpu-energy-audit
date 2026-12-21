"""Validate total GPU energy across all held-out multilingual jobs.

This is a post hoc analysis of saved out-of-fold predictions. We never
rescale predictions to the measured total. Run from the released archive
after run.py, coupling.py and route.py, or use the included CSV files.
"""
from pathlib import Path
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
JOULES_PER_KWH = 3_600_000


def read(stem):
    return pd.read_csv(RESULTS / (stem + ".csv"), float_precision="round_trip")


def job_predictions():
    jobs = read("Jobs_500").set_index("key", verify_integrity=True)
    assert len(jobs) == 500 and jobs.setup.nunique() == 5
    assert jobs.groupby("group").fold.nunique().eq(1).all()
    assert jobs.groupby("fold").group.nunique().to_dict() == dict.fromkeys(range(1, 6), 23)
    for fold in range(1, 6):
        held_out = jobs.fold.eq(fold)
        assert set(jobs[held_out].group).isdisjoint(jobs[~held_out].group)

    def align(stem):
        records = read(stem).query("study == 'jobs'").set_index("key", verify_integrity=True)
        assert set(records.index) == set(jobs.index)
        records = records.loc[jobs.index]
        for field in ["fold", "setup", "joules"]:
            assert records[field].equals(jobs[field])
        return records

    saved = align("predictions")
    line = align("route_predictions")
    # In the uncoupled system, training phase readings cannot affect
    # total predictions. Check the per-job prediction errors independently.
    matched = read("paired_jobs").set_index("key", verify_integrity=True).loc[jobs.index]
    np.testing.assert_allclose(100 * abs(saved.no_parts_J / jobs.joules - 1),
                               matched.uncoupled_mape, atol=1e-8, rtol=1e-8)
    saved["line_J"] = line.line_J
    saved["uncoupled_J"] = saved.no_parts_J
    return saved


def report(g, method, scope, group):
    measured = g.joules.to_numpy()
    predicted = g[method + "_J"].to_numpy()
    assert np.isfinite(predicted).all() and (predicted > 0).all()
    assert np.isfinite(measured).all() and (measured > 0).all()
    residual = predicted - measured
    bias = 100 * residual.sum() / measured.sum()
    np.testing.assert_allclose(bias, 100 * (predicted.sum() / measured.sum() - 1), atol=1e-10)
    return dict(scope=scope, group=group, model=method, n_jobs=len(g),
                measured_kWh=measured.sum()/JOULES_PER_KWH,
                predicted_kWh=predicted.sum()/JOULES_PER_KWH,
                signed_difference_Wh=residual.sum()/3600,
                signed_error_pct=bias, aggregate_error_pct=abs(bias),
                job_mape_pct=100*np.mean(abs(residual)/measured),
                summed_absolute_error_pct=100*np.abs(residual).sum()/measured.sum())


def main():
    d = job_predictions()
    methods = ["token_rate", "ridge_tokens", "median_watts", "line", "ridge_timed",
               "two_constant", "no_parts", "random_forest", "extra_trees", "independent",
               "separate_contrast", "uncoupled", "joint"]
    records = []
    for method in methods:
        overall = report(d, method, "all", "all")
        records.append(overall)
        for scope in ("fold", "setup"):
            rows = [report(g, method, scope, name) for name, g in d.groupby(scope)]
            assert len(rows) == 5 and sum(r["n_jobs"] for r in rows) == len(d)
            for key in ("measured_kWh", "predicted_kWh", "signed_difference_Wh"):
                np.testing.assert_allclose(sum(r[key] for r in rows), overall[key], atol=1e-9)
            records.extend(rows)

    table = pd.DataFrame(records)
    pooled = table[table.scope.eq("all")].set_index("model")
    metrics = read("metrics").query("study == 'jobs' and subset == 'all'").set_index("model")
    for method in pooled.index.intersection(metrics.index):
        np.testing.assert_allclose(pooled.loc[method, "signed_error_pct"],
                                   metrics.loc[method, "bias_pct"], atol=1e-9)
        np.testing.assert_allclose(pooled.loc[method, "job_mape_pct"],
                                   metrics.loc[method, "mape"], atol=1e-9)
    assert pooled.loc["joint", "aggregate_error_pct"].round(2) == 0.12
    assert pooled.loc["joint", "signed_error_pct"] > 0
    table.to_csv(RESULTS / "aggregate_energy.csv", index=False)
    print(pooled[["measured_kWh", "predicted_kWh", "signed_error_pct",
                  "aggregate_error_pct", "job_mape_pct"]].round(6).to_string())
    print(table[table.model.eq("joint")].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
