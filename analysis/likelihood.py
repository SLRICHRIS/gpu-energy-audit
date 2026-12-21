"""Fit the two-GPU joint model by October marginal likelihood.

Run python likelihood.py after run.py. Inputs and output live in results/.
Both fits use all 467 October totals and the SAME 47 phase readings from
picks.csv. This isolates the effect of fitting the kernel and noise parameters.
The November comparison is retrospective, on an already examined split.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from model import Estimate, arr, features


RESULTS = Path(__file__).resolve().parent / "results"
NAMES = ("length", "kernel_scale_1", "kernel_scale_2", "noise_var_p", "noise_var_h")
STARTS = np.array([
    [1.0, 1.0, 1.0, 0.02, 0.02],  # Paper defaults
    [0.5, 0.2, 0.1, 0.005, 0.0005],
    [2.0, 0.1, 0.1, 0.001, 0.0001],
])
BOUNDS = np.array([
    [0.25, 4.0], [1e-4, 4.0], [1e-4, 4.0], [1e-6, 0.25], [1e-6, 0.25]
])


def training_data():
    """Mask unselected October phase energies before constructing any targets."""
    picks = pd.read_csv(RESULTS / "picks.csv")
    keys = picks.loc[picks.study == "calls"].sort_values("order").key.tolist()
    rows = []
    with (RESULTS / "Calls_966.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["setup"] != "H100_x2" or row["month"] != "October":
                continue
            if row["key"] not in keys:
                row["part_joules"] = np.nan
            rows.append(row)
    train = pd.DataFrame(rows).set_index("key", verify_integrity=True)
    selected = train.index.get_indexer(keys)
    assert len(train) == 467 and len(set(keys)) == len(keys) == 47
    assert np.all(selected >= 0) and train.part_joules.notna().sum() == 47
    return train, selected


def distance_term(a, b):
    """Squared standardized distance divided by twice the feature count."""
    return cdist(a, b, "sqeuclidean") / (2 * a.shape[1])


class JointLikelihood:
    """Exact Gaussian likelihood of the stacked observations [p - 1, h_B].

    Phase i has kernel v_i * (1 + exp(-D_i / length**2)). Therefore its
    marginal prior variance is 2*v_i. Target-specific noise parameters are
    variances on normalized p and h, not standard deviations in joules.
    """

    def __init__(self, train, selected):
        self.n = len(train)
        self.k = len(selected)
        self.eye = np.eye(self.n + self.k)
        time = arr(train.seconds)
        s = arr(train.part_seconds) / time
        energy = arr(train.joules)
        self.power = np.median(energy / time)
        h = (arr(train.part_joules.iloc[selected]) - s[selected] * energy[selected])
        h /= time[selected] * self.power
        self.y = np.r_[energy / time / self.power - 1, h]

        # A total observes s*f1 + (1-s)*f2. A contrast observes u*(f1-f2).
        u = (s * (1 - s))[selected]
        self.weights = (np.r_[s, u], np.r_[1 - s, -u])
        self.outer = [np.outer(w, w) for w in self.weights]
        rows = np.r_[np.arange(self.n), selected]
        raw = features(train)
        self.scalers = [StandardScaler().fit(x) for x in raw]
        self.x = [sc.transform(x)[rows] for sc, x in zip(self.scalers, raw)]
        self.distances = [distance_term(x, x) for x in self.x]

    def covariance(self, params):
        """Return the full observation covariance and its kernel derivatives."""
        length, v1, v2, var_p, var_h = params
        d1, d2 = [d / length**2 for d in self.distances]
        r1, r2 = np.exp(-d1), np.exp(-d2)
        m1 = v1 * self.outer[0] * (1 + r1)
        m2 = v2 * self.outer[1] * (1 + r2)
        cov = m1 + m2
        cov[np.diag_indices_from(cov)] += np.r_[np.full(self.n, var_p),
                                               np.full(self.k, var_h)]
        d_length = 2 * (r1 * d1 * v1 * self.outer[0] + r2 * d2 * v2 * self.outer[1])
        return cov, d_length, m1, m2

    def objective(self, log_params):
        """Negative log marginal likelihood and gradient in log coordinates."""
        params = np.exp(log_params)
        cov, d_length, m1, m2 = self.covariance(params)
        factor = cho_factor(cov, lower=True)
        alpha = cho_solve(factor, self.y)
        value = (0.5 * self.y @ alpha + np.log(np.diag(factor[0])).sum()
                 + 0.5 * len(self.y) * np.log(2 * np.pi))
        deriv = 0.5 * (cho_solve(factor, self.eye) - np.outer(alpha, alpha))
        grad = [np.sum(deriv * d) for d in (d_length, m1, m2)]
        grad.extend([params[3] * np.trace(deriv[:self.n, :self.n]),
                     params[4] * np.trace(deriv[self.n:, self.n:])])
        return value, np.array(grad)

    def fit(self):
        """Check the gradient and select a converged optimum on training data."""
        point = np.log(STARTS[1])
        steps = np.eye(len(point)) * 1e-5
        numeric = [(self.objective(point + dx)[0] - self.objective(point - dx)[0])
                   / 2e-5 for dx in steps]
        np.testing.assert_allclose(self.objective(point)[1], numeric,
                                   rtol=1e-5, atol=1e-4)
        fits = []
        for start in STARTS:
            fit = minimize(self.objective, np.log(start), jac=True,
                           method="L-BFGS-B", bounds=np.log(BOUNDS),
                           options={"maxiter": 120, "ftol": 1e-12, "gtol": 1e-6})
            print("start", start, "NLL", fit.fun, "success", fit.success, fit.message)
            if fit.success and np.isfinite(fit.fun):
                fits.append(fit)
        if not fits:
            raise RuntimeError("No optimizer start converged")
        best = min(fits, key=lambda fit: fit.fun)
        return np.exp(best.x), len(fits)

    def predict(self, test_inputs, params):
        length, v1, v2, _, _ = params
        factor = cho_factor(self.covariance(params)[0])
        alpha = cho_solve(factor, self.y)
        deviations = []
        for i, (x, v) in enumerate(zip(features(test_inputs), (v1, v2))):
            z = self.scalers[i].transform(x)
            d = distance_term(z, self.x[i]) / length**2
            deviations.append((v * (1 + np.exp(-d))) @ (self.weights[i] * alpha))
        f1, f2 = deviations
        time = arr(test_inputs.seconds)
        s = arr(test_inputs.part_seconds) / time
        p = np.maximum(1 + s * f1 + (1 - s) * f2, 1e-8)
        h = s * (1 - s) * (f1 - f2)
        total = time * self.power * p
        part = np.clip(s * total + time * self.power * h, 0, total)
        return Estimate(total, part)


def score(pred, test):
    energy = arr(test.joules)
    first = arr(test.part_joules)
    rest = energy - first
    return {
        "total_mape_pct": 100 * np.mean(np.abs(pred.total / energy - 1)),
        "share_mae_pp": 100 * np.mean(np.abs(pred.share - first / energy)),
        "phase_mae_J": np.mean([np.abs(pred.part - first),
                                np.abs((pred.total - pred.part) - rest)]),
    }


def main():
    train, selected = training_data()
    model = JointLikelihood(train, selected)
    fitted, converged = model.fit()

    # Only after optimization do we load November inputs and responses for scoring.
    calls = pd.read_csv(RESULTS / "Calls_966.csv", float_precision="round_trip")
    test = calls.query("month == 'November' and setup == 'H100_x2'")
    assert len(test) == 297 and set(train.index).isdisjoint(test.key)
    inputs = test[["input_tokens", "output_tokens", "fresh_tokens", "cache_bits",
                   "seconds", "part_seconds"]]
    reference = pd.read_csv(RESULTS / "predictions.csv", float_precision="round_trip")
    reference = reference.query("study == 'calls'").set_index("key").loc[test.key]
    records = []
    for name, params in (("default", STARTS[0]), ("marginal_likelihood", fitted)):
        prediction = model.predict(inputs, params)
        if name == "default":
            np.testing.assert_allclose(prediction.total, reference.joint_J, rtol=1e-9)
            np.testing.assert_allclose(prediction.share, reference.joint_share, atol=1e-9)
        records.append({
            "model": name, "training_totals": model.n, "phase_readings": model.k,
            "test_calls": len(test), "starts": len(STARTS) if name != "default" else 0,
            "converged_starts": converged if name != "default" else 0,
            **dict(zip(NAMES, params)),
            "training_nll": model.objective(np.log(params))[0],
            **score(prediction, test),
        })
    summary = pd.DataFrame(records)
    summary.to_csv(RESULTS / "likelihood_results.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
