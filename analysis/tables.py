"""Build seven CSV tables from a completed analysis, then validate numerical entries.

Run 'python tables.py' from a completed run directory. Files in tables/
use the displayed precision. verification.csv also retains the unrounded
values. Empty cells mark comparisons without a reported measurement.
"""
from pathlib import Path
import csv

import numpy as np
import pandas as pd


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def result(stem):
    return read(Path("results") / f"{stem}.csv")


def table_i(calls):
    # The two rows are identified by source file and record, never by energy.
    seq = calls.loc[calls.source_file.eq("share_kvfp8_tp2_20261108_1831.jsonl")]
    pair = seq.set_index("record", verify_integrity=True).loc[[1, 2]]
    assert pair.sequence.nunique() == 1
    return [
        ("New input tokens", *pair.fresh_tokens),
        ("Reused input tokens", *pair.cached_tokens),
        ("Generated tokens", *pair.output_tokens),
        ("Energy before first token (J)", *pair.part_joules),
        ("Energy after first token (J)", *(pair.joules - pair.part_joules)),
        ("Measured GPU energy (J)", *pair.joules),
    ]


def table_ii(calls, jobs):
    def counts(name, frame):
        return name, frame.joules.count(), frame.part_joules.count()

    rows = []
    for name, setup in [
        ("Qwen3-8B, zero-shot", "Qwen3-8B_0shot"),
        ("Qwen3-8B, cross-model study", "Qwen3-8B"),
        ("Qwen3-14B", "Qwen3-14B"),
        ("Llama-3.1-8B", "Llama-3.1-8B"),
        ("Llama-3.1-70B", "Llama-3.1-70B"),
    ]:
        rows.append(counts(name, jobs.loc[jobs.setup.eq(setup)]))
    rows.append(counts("Completed jobs", jobs))
    for month, setup, hardware in [
        ("October", "H100_x1", "one H100 GPU"),
        ("October", "H100_x2", "two H100 GPUs"),
        ("November", "H100_x2", "two H100 GPUs"),
    ]:
        group = calls.loc[calls.month.eq(month) & calls.setup.eq(setup)]
        rows.append(counts(f"{month}, {hardware}", group))
    rows.append(counts("Individual calls", calls))
    return rows


def table_iii():
    # The trace file contains fixed-tree controls. For the tuned comparisons
    # use the first/later breakdown after grouped validation on October data.
    raw = read("additional/starts/trace_starts.csv")
    split = result("first_call_checks")
    for part, count in [("first", 33), ("later", 264)]:
        for frame, col in [(raw, "group"), (split, "subset")]:
            counts = frame.loc[frame[col].eq(part), "n"]
            assert not counts.empty and counts.eq(count).all()
    starts = raw.pivot(index="model", columns="group", values="share_pp")
    fit = split.pivot(index="method", columns="subset", values="error_pp")
    rows = []
    for label, scores, key in [
        ("Time split", starts, "time"),
        ("One constant correction", starts, "mean"),
        ("Random Forest, tuned", fit, "random_forest_share_cv"),
        ("Extra Trees, tuned", fit, "extra_trees_share_cv"),
        ("Joint kernel, totals only", starts, "no_parts"),
        ("Uncoupled, fixed settings", fit, "uncoupled_fixed"),
        ("Joint kernel, fixed settings", fit, "coupled_fixed"),
        ("Uncoupled, matched settings", fit, "uncoupled_share_cv"),
        ("Joint kernel, tuned share", fit, "coupled_share_cv"),
    ]:
        rows.append((label, scores.at[key, "first"], scores.at[key, "later"]))
    return rows


def table_iv(metrics):
    trials = result("random_summary")
    by_study = trials.groupby("study")
    assert by_study.size().eq(100).all() and by_study.repeat.nunique().eq(100).all()
    averages = by_study[["mape", "part_pp"]].mean()
    rows = [("Random selection", *averages.loc["calls"], *averages.loc["jobs"])]
    for label, key in [
        ("Ignore totals in selection", "prior"),
        ("Largest variance first", "max"),
        ("Trace reduction, Eq. (14)", "joint"),
    ]:
        rows.append((label, *metrics.loc[("calls", key)], *metrics.loc[("jobs", key)]))

    # Hold total noise fixed and change only the weight on the 467 phase readings.
    sweep = result("phase_weight_checks").query(
        "budget == 467 and setting == 'fixed' and test == 'November' and stratum == 'all'"
    ).set_index("phase_noise", verify_integrity=True)
    assert sweep.n.eq(297).all() and sweep.total_noise.eq(0.02).all()
    assert sweep.length.eq(1).all() and sweep.variance.eq(1).all()
    for noise in [0.005, 0.02, 0.08]:
        jobs = (None, None)
        if noise == 0.02:
            jobs = tuple(metrics.loc[("jobs", "all_parts")])
        rows.append((f"All, λh = {noise}", sweep.at[noise, "MAPE"], sweep.at[noise, "share_pp"], *jobs))
    return rows


def average_uniform(frame):
    # Every estimator must cover exactly the same 100 distinct draw IDs.
    draws = frame.loc[frame.selection.eq("uniform")]
    fields = ["mape", "share_pp", "metered_J", "predicted_J"]
    assert np.isfinite(draws[fields].to_numpy()).all()
    for _, group in draws.groupby("method"):
        np.testing.assert_array_equal(np.sort(group.repeat), np.arange(100))
    return draws.groupby("method")[fields].mean()


def table_v(hybrids):
    controls = read("validation/matched_random.csv").set_index("method", verify_integrity=True)
    kernels = average_uniform(hybrids)
    trees = average_uniform(result("tree_cv_draws"))
    rows = []
    for label, key in [
        ("Time split", "time"),
        ("Offsets by position", "first_offset"),
        ("Offsets by cache hit", "miss_offset"),
        ("Linear correction", "OLS"),
        ("Ridge correction", "ridge_0.1"),
    ]:
        rows.append((label, None, controls.at[key, "share_pp"], controls.at[key, "metered_J"], None))
    for label, scores, key in [
        ("Random Forest, tuned", trees, "random_forest_tuned"),
        ("Extra Trees, tuned", trees, "extra_trees_tuned"),
        ("Kernel, fixed settings", kernels, "fixed"),
        ("Kernel, joint tuning", kernels, "joint_cv"),
        ("Kernel, separate tuning", kernels, "separate_cv"),
        ("Tuned total, Extra Trees share", trees, "kernel_extra_trees_tuned_share"),
        ("Tuned total, fixed share", kernels, "tune_total_fix_share"),
    ]:
        rows.append((label, *scores.loc[key]))
    return rows


def table_vi(metrics, jobs, routes, hybrids):
    # In the five time-split baselines, the phase share equals elapsed time
    # fraction. The line model's total comes from a separate prediction file.
    agg = result("aggregate_energy").query("scope == 'all'").set_index("model")
    phase = result("baseline_phases").set_index(["unit", "method"]).share_mae_pp
    rows = []
    for label, key in [
        ("Joules per token", "token_rate"),
        ("Ridge, tokens only", "ridge_tokens"),
        ("Median power × time", "median_watts"),
        ("Linear regression on time", "line"),
        ("Ridge, tokens and time", "ridge_timed"),
        ("Fixed power per phase", "two_constant"),
        ("Joint, training totals only", "no_parts"),
        ("Time plus mean correction", "mean_correction"),
        ("Random Forest, fixed", "random_forest"),
        ("Extra Trees, fixed", "extra_trees"),
        ("Independent kernel", "independent"),
        ("Separate contrast", "separate_contrast"),
        ("Uncoupled, fixed settings", "uncoupled"),
        ("Joint, fixed settings", "joint"),
    ]:
        if key == "mean_correction":
            rows.append((label, None, phase.at[("call", key)], None, phase.at[("job", key)], None))
            continue
        if key == "line":
            call_total = routes.at[("calls", key), "mape"]
            call_share, job_share = phase.at[("call", "time")], phase.at[("job", "time")]
        elif key == "uncoupled":
            calls = result("paired_calls")
            call_total, call_share = calls.uncoupled_mape.mean(), calls.uncoupled_share.mean()
            job_share = result("paired_jobs").uncoupled_share.mean()
        else:
            call_total, call_share = metrics.loc[("calls", key)]
            job_share = metrics.at[("jobs", key), "part_pp"]
        rows.append((label, call_total, call_share, agg.at[key, "job_mape_pct"],
                     job_share, agg.at[key, "aggregate_error_pct"]))

    predictions = result("balanced_predictions")
    truth = jobs.set_index("key", verify_integrity=True).joules
    for label, name in [("Uncoupled, joint settings", "matched_uncoupled"), ("Joint tuning", "balanced")]:
        cv = predictions.loc[predictions.method.eq(name)]
        cv_calls = cv.loc[cv.study.eq("calls")]
        cv_jobs = cv.loc[cv.study.eq("jobs")].set_index("key", verify_integrity=True)
        assert set(cv_jobs.index) == set(truth.index) and cv_jobs.share_pp.count() == 378
        assert cv_calls.key.nunique() == len(cv_calls) == cv_calls.share_pp.count() == 297
        # Pool the held-out job predictions before measuring the absolute error.
        sum_error = 100 * abs(cv_jobs.estimate_J.sum() / truth.sum() - 1)
        rows.append((label, cv_calls.mape.mean(), cv_calls.share_pp.mean(),
                     cv_jobs.mape.mean(), cv_jobs.share_pp.mean(), sum_error))
    ml = result("likelihood_results").set_index("model").loc["marginal_likelihood"]
    rows.append(("Marginal likelihood", ml.total_mape_pct, ml.share_mae_pp, None, None, None))
    separate = hybrids.loc[hybrids.selection.eq("trace")].set_index("method").loc["separate_cv"]
    rows.append(("Separate tuning", separate.mape, separate.share_pp, None, None, None))
    return rows


def table_vii(routes):
    wu = read("validation/wu/duration_scores.csv").query("target == 'gross_GPU_J'")
    score = wu.pivot(index="model", columns="dataset", values="MAPE_pct")
    rows = []
    for label, key in [
        ("Input and output tokens", "tokens"),
        ("Wu et al., token terms", "Wu_terms"),
        ("Wu terms plus duration", "Wu_terms_plus_time"),
    ]:
        rows.append((label, score.at[key, "H100"], score.at[key, "Gemma"], None))
    for label, key in [
        ("Linear regression on time", "line"),
        ("Extra Trees, fixed", "extra_trees"),
        ("Compact model", "compact"),
    ]:
        rows.append((label, *(routes.at[(study, key), "mape"]
                              for study in ("calls", "gemma", "windows"))))
    return rows


def build_tables():
    calls, jobs = result("Calls_966"), result("Jobs_500")
    routes = result("route_scores").set_index(["study", "method"])
    hybrids = read("additional/hybrid/hybrid_draws.csv")
    metrics = result("metrics").query("subset == 'all'").set_index(["study", "model"])
    metrics = metrics[["mape", "part_pp"]].sort_index()
    both = ["Call MAPE (%)", "Call share (pp)", "Job MAPE (%)", "Job share (pp)"]
    return {
        "I": (["Logged quantity", "First call", "Second call"], table_i(calls)),
        "II": (["Configuration or session", "Totals (n)", "Phase readings (n)"],
               table_ii(calls, jobs)),
        "III": (["Estimator", "First call (pp)", "Later calls (pp)"], table_iii()),
        "IV": (["Phase readings", *both], table_iv(metrics)),
        "V": (["Estimator", "Total MAPE (%)", "Share (pp)", "Phase MAE, metered total (J)",
               "Phase MAE, predicted total (J)"], table_v(hybrids)),
        "VI": (["Estimator", *both, "Aggregate error (%)"], table_vi(metrics, jobs, routes, hybrids)),
        "VII": (["Total predictor", "H100 MAPE (%)", "Gemma MAPE (%)", "Window MAPE (%)"],
                table_vii(routes)),
    }

# Rounded targets for checking outputs only, independent of the fitting process.
# These numbers are used exclusively for validation. A dash is unreported.
REFERENCE = {
    "I": """
        65575 1043
        0 65568
        256 256
        2725 224
        865 865
        3590 1089
    """,
    "II": """
        122 0
        114 114
        113 113
        116 116
        35 35
        500 378
        202 202
        467 467
        297 297
        966 966
    """,
    "III": """
        6.39 4.98
        10.94 1.79
        11.61 1.38
        11.08 1.37
        1.70 4.05
        8.91 1.15
        1.30 1.89
        8.81 1.25
        1.98 2.94
    """,
    "IV": """
        6.05 1.71 1.492 0.424
        5.88 1.67 1.486 0.414
        6.13 1.51 1.489 0.411
        5.85 1.82 1.489 0.398
        9.20 1.23 - -
        7.27 1.44 1.492 0.301
        6.37 1.56 - -
    """,
    "V": """
        - 5.14 116.72 -
        - 2.27 64.01 -
        - 2.06 62.33 -
        - 2.09 63.86 -
        - 1.96 64.42 -
        10.57 1.39 33.09 84.47
        10.26 1.35 26.80 77.82
        6.05 1.71 24.72 48.63
        4.16 1.98 29.40 44.33
        2.51 1.76 29.48 39.62
        2.51 1.35 26.80 37.80
        2.51 1.71 24.72 35.95
    """,
    "VI": """
        59.17 5.14 82.008 0.835 41.37
        20.94 5.14 40.467 0.835 9.10
        22.95 5.14 2.828 0.835 1.44
        18.20 5.14 4.523 0.835 0.15
        12.10 5.14 1.621 0.835 0.19
        10.14 19.28 1.950 0.700 0.11
        6.21 3.79 1.495 0.642 0.15
        - 2.80 - 0.495 -
        10.58 2.52 1.614 0.466 0.03
        10.29 2.54 1.607 0.445 0.04
        7.49 2.32 1.501 0.493 0.10
        7.49 2.16 1.501 0.373 0.10
        6.21 2.01 1.495 0.366 0.15
        5.85 1.82 1.489 0.398 0.12
        3.49 2.09 1.466 0.373 0.15
        3.12 2.83 1.467 0.360 0.13
        2.69 2.63 - - -
        2.33 2.83 - - -
    """,
    "VII": """
        68.06 9.71 -
        68.06 6.44 -
        14.73 4.67 -
        18.20 0.58 18.12
        10.29 0.77 5.02
        5.85 1.37 3.72
    """,
}


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation checks.")
    all_tables = build_tables()
    destination = Path("tables")
    destination.mkdir(exist_ok=True)
    checks = []
    # Rounding precision in each table, independent of the reference values.
    digits = {
        "I": [0, 0],
        "II": [0, 0],
        "III": [2, 2],
        "IV": [2, 2, 3, 3],
        "V": [2, 2, 2, 2],
        "VI": [2, 2, 3, 3, 2],
        "VII": [2, 2, 2],
    }
    for number, (name, (headings, rows)) in enumerate(all_tables.items(), start=1):
        with (destination / f"table{number}.csv").open("w", encoding="utf-8", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(headings)
            for label, *values in rows:
                cells = [
                    "" if value is None else f"{value:.{places}f}"
                    for value, places in zip(values, digits[name], strict=True)
                ]
                writer.writerow([label, *cells])

        # Compare unrounded observations to targets at half of the last
        # printed unit. Counts must match exactly. Do not silently impute dashes.
        references = REFERENCE[name].strip().splitlines()
        for (label, *values), ref in zip(rows, references, strict=True):
            for metric, actual, expected, precision in zip(
                headings[1:], values, ref.split(), digits[name], strict=True
            ):
                if expected == "-":
                    if actual is not None:
                        raise ValueError(f"Unexpected numeric entry in Table {name}: {label}, {metric}")
                    continue
                tolerance = 0.5 * 10.0 ** -precision
                if name == "II" or (name == "I" and "(J)" not in label):
                    tolerance = 0.0
                observed = float(actual)
                delta = abs(observed - float(expected))
                checks.append({
                    "table": name, "row": label, "metric": metric,
                    "expected": expected, "actual": observed, "tolerance": tolerance,
                    "passed": bool(np.isfinite(observed) and delta <= tolerance
                                   and f"{observed:.{precision}f}" == expected)
                })

    verification = pd.DataFrame(checks)
    verification.to_csv(destination / "verification.csv", index=False)
    passed = int(verification.passed.sum())
    print(f"Tables I–VII rebuilt. {passed}/{len(checks)} numeric cells match the reference values.")
    if passed < len(checks):
        print("Inspect the following entries in tables/verification.csv before reporting results.")
        print(verification.loc[~verification.passed].to_string(index=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
