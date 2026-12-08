"""Run numerical checks on the generated profiles and independently refine key results."""
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np

from analysis import direct, grid_fields, histogram, js_distance, reduce_cells, residual, target_fields
from dataset import trees
from diversity import ASSET, measure
from engine import Mixture, schedule, solve
from precompute import ROOT

RNG = 62026


def near(actual, expected, abs_tol, rel_tol=0):
    np.testing.assert_allclose(actual, expected, atol=abs_tol, rtol=rel_tol)


def derivatives(gmm):
    max_gradient_error = max_native_error = max_bayes_error = 0.0
    rng = np.random.default_rng(RNG)
    for sigma in (0.0, 0.02, 0.2, 1, 5):
        for c in (0, 1):
            points = gmm.sample(rng, 64, sigma, c)
            got = gmm.evaluate(c, points, sigma, True)
            ref = gmm.reference(c, points, sigma)
            near(got, ref, 1e-7, 1e-10)
            max_native_error = max(max_native_error, np.max(np.abs(got - ref)))
            expected = []
            bayes = []
            for axis in np.eye(2) * 1e-7:
                a = gmm.fields(points + axis, sigma, c)
                b = gmm.fields(points - axis, sigma, c)
                expected.append((a[0][:, 0] - b[0][:, 0]) / 2e-7)
                bayes.append(((a[0][:, 0] - a[1]) - (b[0][:, 0] - b[1])) / 2e-7)
            near(got[:, 1:3], np.array(expected).T, 5e-6)
            max_gradient_error = max(max_gradient_error, np.max(np.abs(got[:, 1:3] - np.array(expected).T)))
            c_values, _, u, g = gmm.fields(points, sigma, c)
            near(g, c_values[:, 1:3] - u[:, :2], 3e-10)
            near(g, np.array(bayes).T, 5e-6)
            max_bayes_error = max(max_bayes_error, np.max(np.abs(g - np.array(bayes).T)))
            near(gmm.cfg_score(points, sigma, c, 0), u[:, :2], 1e-12)
            near(gmm.cfg_score(points, sigma, c, 1), c_values[:, 1:3], 1e-12)
            near(gmm.cfg_score(points, sigma, c, 4), u[:, :2] + 4 * g, 3e-10)
    print(f"Native vs SciPy max error {max_native_error:.3g}; finite-difference score "
          f"{max_gradient_error:.3g}, Bayes gradient {max_bayes_error:.3g}")


def two_gaussians(threads):
    # Well-resolved fixture for the independent lecture expression and logZ time derivative.
    gmm = Mixture([(np.array([1.]), np.array([[offset, 0.]]), np.array([0.4 * np.eye(2)]))
                   for offset in (-0.65, 0.65)], threads)
    for sigma in (0.0, 0.2, 1.0):
        c, log_u, u, g = target_fields(grid_fields(gmm, sigma, 160, 10)[0], 0)
        h = 20 / 160
        for w in (0, 1, 4):
            d, _, r, m = residual(c, log_u, u, g, w, h)
            alternative, log_z_prime = direct(c, u, g, w, d * h**2)
            near(alternative, r, 1e-10)
            if w == 4:
                assert m["fp"] > 0.01
            if sigma > 0:
                values = []
                for offset in (-1e-5, 1e-5):
                    shifted = np.sqrt(sigma**2 + offset)
                    fields, h = grid_fields(gmm, shifted, 160, 10)
                    values.append(residual(*target_fields(fields, 0), w, h)[3]["logZ"])
                near((values[1] - values[0]) / 2e-5, log_z_prime, 1e-8)
    print("Two-Gaussian fixture: slide terms, zero controls and variance finite-difference logZ passed")


def manifest_checks(m):
    tol = m["tolerance"]
    worst = worst_relative = worst_weighted = zero_error = tail = 0.0
    control_gap = 0.0
    # The short profiles use a wider finite-sample budget.
    js_budget = 0.005 * np.sqrt(10000 / m["samples"])
    for tag, entry in m["datasets"].items():
        w = int(tag.split("-")[-1])
        for frame in entry["frames"]:
            direct_max = frame["directMaxError"]
            budget = tol["directAbs"] + tol["directRelative"] * frame["fp"]
            assert frame["directWeightedError"] <= budget and direct_max <= budget, (tag, frame)
            near(frame["signed"], 0, 1e-10)
            assert abs(frame["directSigned"]) <= budget
            assert frame["outsideBound"] < 1e-7 and frame["overflow"] <= 1 / m["samples"]
            worst = max(worst, direct_max)
            worst_weighted = max(worst_weighted, frame["directWeightedError"])
            tail = max(tail, frame["outsideBound"])
            if w in (0, 1):
                near(frame["fp"], 0, 1e-14)
                near(frame["logZ"], 0, 1e-7)
                zero_error = max(zero_error, direct_max)
                noise = frame["baseline"]
                control_gap = max(control_gap, max(0, min(noise) - frame["js"], frame["js"] - max(noise)))
                assert control_gap < js_budget, (tag, frame)
            else:
                worst_relative = max(worst_relative, direct_max / max(1e-8, frame["fp"]))
        if w > 1:
            first = entry["frames"][0]
            near(first["js"], first["baseline"][0], js_budget)
    print(f"All {len(m['datasets']) * len(m['comparisonFrames'])} profile frames: max direct error {worst:.4g}, "
          f"max weighted error {worst_weighted:.4g}, max direct error / mean |R| {worst_relative:.3g}")
    print(f"Max direct zero-control error {zero_error:.3g}, tilt tail upper bound {tail:.3g}, "
          f"max JS gap from 6-seed control range {control_gap:.4g} nats")


def binary_checks(directory, m):
    def load(name, shape):
        with gzip.open(directory / name, "rb") as stream:
            values = np.frombuffer(stream.read(), dtype="<f4").reshape(shape)
        assert np.isfinite(values).all()
        return values

    near(m["noise"][0] ** 2, 1, 0)
    near(m["initialization"]["displayVariance"], 1, 0)
    initial = np.random.default_rng(m["displaySeed"]).standard_normal((m["particles"], 2)).astype("<f4")
    for tag, preset in m["datasets"].items():
        _, w = tag.split("-")
        trajectory = load(preset["trajectory"], (len(m["displayFrames"]), m["particles"], 2))
        np.testing.assert_array_equal(trajectory[0], initial)
        density = load(preset["density"], (len(m["comparisonFrames"]), 3, m["grid"], m["grid"]))
        assert (density[:, :2] >= 0).all()
        if w in ("0", "1"):
            assert not np.any(density[:, 2])
    for group in m["common"].values():
        magnitude = load(group["magnitude"], (len(m["comparisonFrames"]), m["grid"], m["grid"]))
        assert (magnitude >= 0).all()
    side = m["contours"]["side"]
    load(m["contours"]["file"], (2, side, side))
    contours = m["samplingContours"]
    values = load(contours["file"], (contours["length"],))
    assert len(contours["frames"]) == len(m["displayFrames"])
    offset = 0
    for step, frame in zip(m["displayFrames"], contours["frames"]):
        if m["noise"][step] == 0:
            assert frame is None
            continue
        assert frame["offset"] == offset
        end = offset + 2 * frame["side"]**2
        cells = values[offset:end].reshape(2, -1)
        for density, levels in zip(cells, frame["levels"]):
            assert np.min(density) >= 0 and 0 < levels[2] <= levels[1] <= levels[0] <= np.max(density)
        near(frame["mass"], 1, 0.002)
        offset = end
    assert offset == len(values)
    print("Static binaries: shape, finite values, common initialization and zero residual assets passed")


def diversity_checks(directory, m, threads):
    stored = json.loads((directory / ASSET).read_text())
    computed = measure(directory, m, threads)
    assert stored["particles"] == computed["particles"]
    near(stored["sigma"], computed["sigma"], 1e-12)
    for letter, groups in computed["classes"].items():
        actual = stored["classes"][letter]
        assert actual["branches"] == groups["branches"]
        for w, sample in groups["profiles"].items():
            profile = actual["profiles"][w]
            for key in ("counts", "moves", "examples"):
                assert profile[key] == sample[key]
            matrix = np.asarray(profile["moves"])
            assert matrix.sum() == m["particles"]
            np.testing.assert_array_equal(matrix.sum(axis=1), groups["profiles"]["1"]["counts"])
            np.testing.assert_array_equal(matrix.sum(axis=0), profile["counts"])
            if w == "1":
                np.testing.assert_array_equal(matrix, np.diag(profile["counts"]))
            near(profile["probability"], sample["probability"], 1e-10)
            if sample["effective"] is None:
                assert profile["effective"] is None
            else:
                near(profile["effective"], sample["effective"], 1e-10)
    print("Branch shares, matched transitions and effective diversity passed")


def converge_solver(gmm, m):
    rng = np.random.default_rng(RNG + 1)
    worst = []
    for target, w in [(0, 0), (0, 1), (0, 4), (1, 4), (1, 8)]:
        initial, _ = gmm.matched(rng, 384, m["noise"][0], target, w)
        results = []
        for steps in (128, 256, 512):
            sigmas = schedule(steps)
            saved = {steps, int(np.argmin(abs(sigmas - 0.2)))}
            results.append(dict(solve(gmm, initial, sigmas, target, w, saved)))
        rms = lambda a, b: np.sqrt(np.mean(np.sum((a - b)**2, axis=1)))
        error = rms(results[0][128], results[2][512])
        refined = rms(results[1][256], results[2][512])
        assert error < 0.025 and refined < error + 0.0001
        k0, k2 = min(results[0]), min(results[2])
        noise_error = rms(results[0][k0], results[2][k2])
        assert noise_error < 0.025
        worst.append((error, refined, noise_error))
    print("Solver RMS max across checked classes/presets "
          "(128 vs 512 endpoint, 256 vs 512 endpoint, near σ=0.2):", np.max(worst, axis=0))


def refine(gmm, m):
    # Increase the domain and then increase resolution independently.
    previous = {}
    for frame in (0, 20, 28, 32):
        sigma = m["noise"][m["comparisonFrames"][frame]]
        bound = m["bounds"][frame]
        size = m["common"]["A"]["frames"][frame]["integrationGrid"]
        refinements = [(bound * 1.14, int(np.ceil(size * 1.14))),
                       (bound, int(np.ceil(size * 1.25)))]
        for label, (bound2, size2) in zip(("domain", "grid"), refinements):
            fields, step = grid_fields(gmm, sigma, size2, bound2)
            for target, letter in enumerate("AB"):
                terms = target_fields(fields, target)
                _, _, _, metric = residual(*terms, 4, step)
                ref = m["datasets"][f"{letter}-4"]["frames"][frame]
                near(metric["logZ"], ref["logZ"], 1e-6)
                near(metric["fp"], ref["fp"], 1e-6, 0.035)
                gap = abs(metric["fp"] - ref["fp"]) / max(1e-8, ref["fp"])
                previous[label] = max(previous.get(label, 0), gap)
    print("Max relative FP change under domain and grid refinement:", previous)


def sample_refinement(gmm, m):
    # Independent larger matched run. Vary both statistical count and metric bin width.
    target, w, count = 0, 4, 20000
    steps = schedule(m["solver"]["steps"])
    rng = np.random.default_rng(RNG + 2)
    initial, _ = gmm.matched(rng, count, steps[0], target, w)
    checks = (0, 20, 32)
    indexes = {m["comparisonFrames"][i]: i for i in checks}
    for step, points in solve(gmm, initial, steps, target, w, set(indexes)):
        j = indexes[step]
        sigma, bound = steps[step], m["bounds"][j]
        n = m["common"]["A"]["frames"][j]["integrationGrid"]
        fields, h = grid_fields(gmm, sigma, n, bound)
        density, _, _, _ = residual(*target_fields(fields, target), w, h)
        values = []
        for bins in (30, 40, 60):
            reference = reduce_cells(density * h**2, n // bins)
            values.append(js_distance(reference, histogram(points, bound, bins)))
        ref = m["datasets"]["A-4"]["frames"][j]["js"]
        near(values[1], ref, 0.025)
        if step:
            assert min(values) > 0.1
        print(f"20,000 independent matched samples, σ={sigma:.5g}, JS at 30/40/60 bins: {values}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--quick", action="store_true", help="skip independent full-tree refinement runs")
    args = parser.parse_args()
    start = time.perf_counter()
    m = json.loads((args.data / "manifest.json").read_text())
    gmm = Mixture(trees(m["dataset"]["depth"]), args.threads)
    for weights, means, cov in gmm.classes:
        assert len(means) == m["dataset"]["componentsPerClass"] and np.isfinite(means).all()
        assert np.linalg.eigvalsh(cov).min() > 0 and weights.min() > 0
        near(weights.sum(), 1, 1e-13)
    derivatives(gmm)
    two_gaussians(args.threads)
    manifest_checks(m)
    binary_checks(args.data, m)
    diversity_checks(args.data, m, args.threads)
    if not args.quick:
        converge_solver(gmm, m)
        refine(gmm, m)
        sample_refinement(gmm, m)
    print(f"Validation passed in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
