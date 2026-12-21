"""Read-only checks for the archived experiment. Run with python check.py."""
from run import splits  # Also sets the linear algebra thread limits before NumPy loads.
from prepare import datasets, RESULT, GRID
from compare import columns
from model import TwoClocks, features
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9, equal_nan=True)


def direct(x, z, ix):
    """Fit both latent powers in one solve, without the production conditioning code."""
    s = (x.part_seconds / x.seconds).to_numpy()
    r = (z.part_seconds / z.seconds).to_numpy()
    watts = (x.joules / x.seconds).to_numpy()
    scale = np.median(watts)
    target = np.r_[watts / scale - 1,
                   (x.part_joules.iloc[ix] / x.seconds.iloc[ix] - s[ix] * watts[ix]) / scale]
    # The second observation is s(1-s) times the difference of normalized powers.
    rows = np.r_[np.arange(len(x)), ix]
    contrast = s[ix] * (1 - s[ix])
    weights = (np.r_[s, contrast], np.r_[1 - s, -contrast])
    matrix = 0.02 * np.eye(len(rows))
    cross = []
    for a, b, weight in zip(features(x), features(z), weights):
        scaler = StandardScaler().fit(a)
        train, test = scaler.transform(a)[rows], scaler.transform(b)
        gamma = 0.5 / a.shape[1]
        matrix += (1 + rbf_kernel(train, gamma=gamma)) * np.outer(weight, weight)
        cross.append((1 + rbf_kernel(test, train, gamma=gamma)) * weight)
    coef = solve(matrix, target, assume_a="pos")
    first, second = [1 + kernel @ coef for kernel in cross]
    power = np.maximum(r * first + (1 - r) * second, 1e-8)
    return z.seconds.to_numpy() * scale * power, np.clip(r * first / power, 0, 1)


def read(name):
    return pd.read_csv(RESULT / (name + ".csv"))


def check():
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are enabled.")
    jobs, calls, excluded = datasets()
    for source, name in [(jobs, "Jobs_500"), (calls, "Calls_966"), (excluded, "excluded")]:
        pd.testing.assert_frame_equal(source.reset_index(drop=True), read(name), check_dtype=False)
    p, picks, sizes = read("predictions"), read("picks"), read("split_sizes")
    assert not p.duplicated(["study", "key"]).any()
    ids = ["study", "fold", "setup"]
    sizes = sizes.set_index(ids, verify_integrity=True)
    checked = selected = tested = 0
    for study, fold, train, test in splits(jobs, calls):
        assert set(train.key).isdisjoint(test.key)
        if study != "calls":
            assert set(train.group).isdisjoint(test.group)
        if "sequence" in test:
            assert set(train.sequence).isdisjoint(test.sequence)
        for setup, y in test.groupby("setup"):
            x = train[train.setup == setup].reset_index(drop=True)
            z = columns(y)
            assert set(z) <= {"setup", "input_tokens", "output_tokens", "seconds",
                              "part_seconds", "fresh_tokens", "cache_bits"}
            row = (study, fold, setup)
            take = picks[(picks.study == study) & (picks.fold == fold) & (picks.setup == setup)]
            ix = pd.Index(x.key).get_indexer(take.sort_values("order").key)
            n = x.part_joules.count()
            assert len(ix) == len(set(ix)) == (n + 9) // 10
            assert (ix >= 0).all() and x.part_joules.iloc[ix].notna().all()
            assert sorted(take.order) == list(range(1, len(ix) + 1))
            close(sizes.loc[row].values, [len(x), n, len(ix), len(y), y.part_joules.count()])
            saved = p[(p.study == study) & (p.fold == fold) & (p.setup == setup)].set_index("key").loc[y.key]
            close(saved.joules, y.joules)
            close(saved.part_joules, y.part_joules)
            energy, share = direct(x, z, ix)
            close(saved.joint_J, energy)
            close(saved.joint_share, share)
            # Change every hidden phase label, preserving the eligibility mask.
            hidden = x.part_joules.notna() & ~x.index.isin(ix)
            x.loc[hidden, "part_joules"] = x.loc[hidden, "joules"] * 0.731
            learner = TwoClocks(x, z)
            np.testing.assert_array_equal(learner.choose(), ix)
            result = learner.predict(x, ix)
            close(result.total, energy)
            close(result.share, share)
            checked += 1
            selected += len(ix)
            tested += len(y)
    assert (checked, selected, tested) == (len(sizes), len(picks), len(p))
    close(p.measured_based_gCO2e, p.joules * GRID / 3_600_000)
    close(p.joint_gCO2e, p.joint_J * GRID / 3_600_000)
    metrics = read("metrics").query("subset == 'all'").set_index(["study", "model"], verify_integrity=True)
    count = 0
    for study, d in p.groupby("study"):
        for col in d.filter(regex="_J$").dropna(axis=1, how="all"):
            name = col[:-2]
            e, q = d[col], d[name + "_share"]
            assert np.isfinite(e).all() and (e > 0).all() and q.between(0, 1).all()
            loss = 100 * abs(e - d.joules) / d.joules
            part = 100 * abs(q - d.part_joules / d.joules)
            m = metrics.loc[(study, name)]
            close([m.n, m.mape, m["median"], m.p90, m.part_n, m.part_pp, m.part_p90],
                  [len(d), loss.mean(), loss.median(), loss.quantile(.9),
                   part.count(), part.mean(), part.quantile(.9)])
            count += 1
    assert count == len(metrics)
    draws = read("random_draws").groupby(["study", "repeat"])[
        ["total_loss", "part_loss", "n_total", "n_parts"]].sum()
    random = read("random_summary").set_index(["study", "repeat"], verify_integrity=True).sort_index()
    assert draws.index.equals(random.index) and draws.groupby(level=0).size().eq(100).all()
    close(random.mape, draws.total_loss / draws.n_total)
    close(random.part_pp, draws.part_loss / draws.n_parts)
    for item in read("paired_intervals").itertuples():
        metric = "mape" if item.task == "total" else "part_pp"
        values = metrics.loc[item.study, metric]
        close(item.delta, values["joint"] - values[item.reference])
        assert item.low <= item.high and item.draws == 20_000
    print(f"Passed {checked} setup fits, {selected} selections, {tested} test predictions "
          f"and {count} model summaries, including carbon, hidden-label and random-draw checks.")


if __name__ == "__main__":
    check()
