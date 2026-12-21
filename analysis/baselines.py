"""Reproduce the token regressions and metered phase comparisons.

Run python baselines.py from the research kit after run.py. The only other
inputs are source/husom/alpaca.csv and source/husom/codefeedback.csv.

Wu et al., "Prefill, Decode, and Context" (2026), motivate the token features.
We refit their functional form to each archive's per-call GPU joules. Their
original task-level, idle-adjusted target and fitted weights are not used.
These regressions predict totals only. The phase comparison uses measured
totals for every method, including the two stored models from run.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def gemma(name):
    """Use the same complete cases and GPU kWh-to-joule conversion as variable.py."""
    raw = pd.read_csv(ROOT / "source" / "husom" / f"{name}.csv")
    assert raw.model_name.eq("gemma:7b").all()
    return pd.DataFrame({
        "input_tokens": raw.prompt_token_length,
        "output_tokens": raw.response_token_length,
        "joules": raw.energy_consumption_llm_gpu * 3.6e6,
    }).dropna(subset=["input_tokens"])


def design(data):
    """P is the full prompt, including any reused tokens. C is the reply."""
    p = data.input_tokens.to_numpy(dtype=float)
    c = data.output_tokens.to_numpy(dtype=float)
    return np.column_stack([p, c, p * c + 0.5 * c**2])


def token_regressions(dataset, train, test):
    """Fit both models by ordinary least squares through the origin."""
    x, z = design(train), design(test)
    y = train.joules.to_numpy()
    truth = test.joules.to_numpy()
    assert (truth > 0).all() and (y > 0).all()
    rows = []
    predictions = {}
    for terms in (2, 3):
        # Scale columns using training data only. No centering or intercept.
        scale = x[:, :terms].max(axis=0)
        coef, _, rank, _ = np.linalg.lstsq(x[:, :terms] / scale, y, rcond=None)
        coef = coef / scale
        estimate = z[:, :terms] @ coef
        predictions[terms] = estimate
        rows.append({
            "dataset": dataset, "terms": terms, "rank": rank,
            "n_train": len(train), "n_test": len(test),
            "total_mape_pct": 100 * np.mean(np.abs(estimate / truth - 1)),
            "total_mae_J": np.mean(np.abs(estimate - truth)),
            # Leave non-identifiable coefficients blank.
            "a_J_per_prompt_token": coef[0] if rank == terms else np.nan,
            "b_J_per_reply_token": coef[1] if rank == terms else np.nan,
            "c_J_per_token_squared": coef[2] if rank == terms == 3 else np.nan,
        })
    if dataset == "H100":
        # For C = 256, PC + C²/2 = 256P + 128C for both train and test.
        assert train.output_tokens.eq(256).all() and test.output_tokens.eq(256).all()
        assert rank == 2
        np.testing.assert_allclose(predictions[2], predictions[3], rtol=1e-10)
    return rows


def correction(train, selected):
    """Use only the same selected training labels as the joint estimator."""
    keys = selected.sort_values("order").key
    assert keys.is_unique and len(keys) == int(np.ceil(train.part_joules.count() / 10))
    labeled = train.set_index("key", verify_integrity=True).loc[keys]
    assert labeled.part_joules.notna().all()
    return (labeled.part_joules / labeled.joules
            - labeled.part_seconds / labeled.seconds).mean()


def phase_predictions(study, data, picks, predictions):
    """Match test rows and training picks within each setup and held-out fold."""
    outputs, offsets = [], []
    ref = predictions.loc[predictions.study.eq(study) & predictions.part_joules.notna()]
    for (fold, setup), saved in ref.groupby(["fold", "setup"]):
        block = data.loc[data.setup.eq(setup)]
        if study == "calls":
            train = block.loc[block.month.eq("October")]
            test = block.loc[block.month.eq("November")]
        else:
            train = block.loc[block.fold.ne(fold)]
            test = block.loc[block.fold.eq(fold) & block.part_joules.notna()]
            assert set(train.group).isdisjoint(test.group)
        assert set(train.key).isdisjoint(test.key)
        assert set(test.key) == set(saved.key)
        selected = picks.loc[picks.study.eq(study) & picks.fold.eq(fold)
                             & picks.setup.eq(setup)]
        offset = correction(train, selected)
        saved = saved.set_index("key", verify_integrity=True).loc[test.key]
        np.testing.assert_allclose(test.joules, saved.joules)
        np.testing.assert_allclose(test.part_joules, saved.part_joules)
        columns = ["key", "joules", "part_joules"]
        if study == "calls":
            columns.append("sequence")
        out = test[columns].copy()
        out["time"] = test.part_seconds / test.seconds
        out["mean_correction"] = (out.time + offset).clip(0, 1)
        out["no_parts"] = saved.no_parts_share.to_numpy()
        out["joint"] = saved.joint_share.to_numpy()
        outputs.append(out)
        offsets.append({
            "study": study, "fold": fold, "setup": setup,
            "readings": len(selected), "mean_correction_pp": 100 * offset,
        })
    scores = pd.concat(outputs, ignore_index=True)
    assert scores.key.is_unique and not scores.isna().any().any()
    return scores, offsets


def score_phases(unit, data):
    """A phase gets E*q joules, the other E*(1-q). Absolute errors coincide."""
    rows = []
    for method in ("time", "mean_correction", "no_parts", "joint"):
        assert data[method].between(0, 1).all()
        total = data.joules
        signed_error = total * data[method] - data.part_joules
        if unit == "nine_call_sequence":
            groups = data.groupby("sequence")
            assert groups.ngroups == 33 and groups.size().eq(9).all()
            # Sum signed errors before taking the absolute value, so offsets
            # between calls in a sequence can cancel.
            signed_error = signed_error.groupby(data.sequence).sum()
            total = groups.joules.sum()
        rows.append({
            "unit": unit, "method": method, "n": len(total),
            "share_mae_pp": 100 * (signed_error / total).abs().mean(),
            "metered_phase_mae_J": signed_error.abs().mean(),
        })
    return rows


def main():
    calls = pd.read_csv(RESULTS / "Calls_966.csv").query("setup == 'H100_x2'")
    october = calls.loc[calls.month.eq("October")]
    november = calls.loc[calls.month.eq("November")]
    alpaca, feedback = gemma("alpaca"), gemma("codefeedback")
    assert (len(october), len(november), len(alpaca), len(feedback)) == (467, 297, 5099, 3388)
    totals = token_regressions("H100", october, november)
    totals += token_regressions("Gemma", alpaca, feedback)

    jobs = pd.read_csv(RESULTS / "Jobs_500.csv")
    picks = pd.read_csv(RESULTS / "picks.csv")
    stored = pd.read_csv(RESULTS / "predictions.csv", usecols=[
        "study", "setup", "fold", "key", "joules", "part_joules",
        "joint_share", "no_parts_share",
    ])
    call_data, call_offsets = phase_predictions("calls", calls, picks, stored)
    job_data, job_offsets = phase_predictions("jobs", jobs, picks, stored)
    assert len(call_data) == 297 and len(job_data) == 378
    assert len(call_offsets) == 1 and call_offsets[0]["readings"] == 47
    phases = score_phases("call", call_data) + score_phases("job", job_data)
    phases += score_phases("nine_call_sequence", call_data)
    for name, rows in (("baseline_totals", totals), ("baseline_phases", phases),
                       ("baseline_offsets", call_offsets + job_offsets)):
        table = pd.DataFrame(rows)
        table.to_csv(RESULTS / f"{name}.csv", index=False)
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
