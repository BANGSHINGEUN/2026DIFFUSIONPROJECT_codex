"""Generate static CFG assets. Existing intermediates permit interrupted runs to resume."""
import argparse
import gzip
import json
import resource
from pathlib import Path
import time

import numpy as np

from analysis import (direct, grid, grid_fields, histogram, js_distance, reduce_cells,
                      residual, smooth_display, tail_bound, target_fields)
from dataset import UPSTREAM, export, trees
from diversity import export_diversity
from engine import Mixture, RHO, SIGMA_MAX, SIGMA_MIN, schedule, solve

ROOT = Path(__file__).resolve().parents[1]
PRESETS = (0, 0.5, 1, 2, 4, 8, 16)
TARGET_SIGMAS = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32)
DISPLAY_SEED = 291
MATCH_SEED = 1729
BASELINE_SEED = 6801


def write_json(path, data, pretty=False):
    path.write_text(json.dumps(data, indent=2 if pretty else None, allow_nan=False) + "\n")


def binary(path, arrays):
    with gzip.open(path, "wb", compresslevel=4) as stream:
        stream.write(np.asarray(arrays, dtype="<f4").tobytes(order="C"))


def contour_levels(density):
    ordered = np.sort(density)[::-1]
    thresholds = np.searchsorted(np.cumsum(ordered), np.array([0.50, 0.80, 0.95]) * ordered.sum())
    return ordered[thresholds].tolist()


def sampling_contours(output, gmm, sigmas, tree_bound):
    """Conditional densities at the saved sampling frames, with HDR contour levels."""
    filename = "sampling-contours.f32.gz"
    frames = []
    length = 0
    with gzip.open(output / filename, "wb", compresslevel=4) as stream:
        max_effective = float(np.hypot(sigmas[0], max(TARGET_SIGMAS)))
        for sigma in [*sigmas, max_effective]:
            if sigma == 0:
                frames.append(None)  # The clean frame uses the existing tree grid.
                continue
            side = 96 if sigma >= 0.07 else 160 if sigma >= 0.025 else 256
            bound = tree_bound + 5 * sigma
            points, step = grid(side, bound)
            density = [np.exp(gmm.evaluate(c, points, sigma)[:, 0]) for c in (0, 1)]
            levels = [contour_levels(values) for values in density]
            mass = [float(values.sum() * step**2) for values in density]
            frames.append({"side": side, "bound": bound, "levels": levels, "mass": mass,
                           "offset": length})
            for values, thresholds in zip(density, levels):
                # This floor is far below the outermost contour. Dropping the remote
                # tails improves compression without using the raster for metrics.
                values[values < thresholds[-1] * 1e-4] = 0
                stream.write(np.asarray(values, dtype="<f4").tobytes(order="C"))
            length += 2 * side**2
    ceiling = {**frames.pop(), "sigma": max_effective}
    return {"file": filename, "length": length, "frames": frames, "ceiling": ceiling}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--particles", type=int, default=1200)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--depth", type=int, default=6)
    args = parser.parse_args()
    if min(args.samples, args.particles, args.threads) < 1 or args.steps < 32 or not 0 <= args.depth <= 6:
        parser.error("positive counts/threads, at least 32 steps and depth 0–6 are required")

    start = time.perf_counter()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = ROOT / ".cache" / f"assets-v2-d{args.depth}-s{args.steps}-n{args.samples}-p{args.particles}"
    cache.mkdir(parents=True, exist_ok=True)
    classes = trees(args.depth)
    gmm = Mixture(classes, args.threads)
    sigmas = schedule(args.steps)
    frames = np.unique(np.r_[np.arange(0, len(sigmas), 2), len(sigmas) - 1])
    comparisons = np.unique(np.r_[np.arange(0, len(sigmas), 4), len(sigmas) - 1])
    side = 120
    geometry = max(np.abs(c[1]).max() for c in classes)
    max_variance = max(np.linalg.eigvalsh(c[2]).max() for c in classes)
    bounds = [float(geometry + 6.5 * np.sqrt(sigma**2 + max_variance)) for sigma in sigmas[comparisons]]
    tree_bound = float(geometry + 4 * np.sqrt(max_variance))
    contour_n = 256
    contour_points, _ = grid(contour_n, tree_bound)
    write_json(output / "gmm.json", export(classes))
    clean = np.array([np.exp(gmm.evaluate(label, contour_points, 0)[:, 0])
                      for label in range(2)])
    binary(output / "trees.f32.gz", clean)
    clean_levels = [contour_levels(values) for values in clean]
    sampling = sampling_contours(output, gmm, sigmas[frames], tree_bound)
    datasets = {}
    common = {}
    initial = np.random.default_rng(DISPLAY_SEED).standard_normal((args.particles, 2))
    saved = set(frames) | set(comparisons)
    for target, letter in enumerate("AB"):
        for w in PRESETS:
            tag = f"{letter}-{w}"
            cached = cache / f"run-{tag}.npz"
            # Preserve existing integer seeds and reserve a distinct stream for the half-strength run.
            matched_seed = MATCH_SEED + 101 * target + (50 if w == 0.5 else w)
            if not cached.exists():
                stamp = time.perf_counter()
                matched, acceptance = gmm.matched(np.random.default_rng(matched_seed),
                                                  args.samples, sigmas[0], target, w)
                display, stats = [], []
                both = np.concatenate((initial, matched))
                for i, x in solve(gmm, both, sigmas, target, w, saved):
                    if i in frames:
                        display.append(x[:args.particles])
                    if i in comparisons:
                        stats.append(x[args.particles:])
                np.savez(cached, display=display, stats=stats, acceptance=acceptance)
                print(f"{tag}: {time.perf_counter() - stamp:.1f} s solver and initialization", flush=True)
            with np.load(cached) as run:
                binary(output / f"trajectory-{tag}.f32.gz", run["display"])
                datasets[tag] = {
                    "trajectory": f"trajectory-{tag}.f32.gz", "density": f"density-{tag}.f32.gz",
                    "rejectionRate": 1 - float(run["acceptance"]),
                    "matchedSeed": matched_seed, "frames": [],
                }

    # One grid evaluation serves all guidance strengths; store M once per class.
    for target, letter in enumerate("AB"):
        common[letter] = {"magnitude": f"guidance-{letter}.f32.gz", "frames": []}
    stored = {key: [] for key in datasets}
    stored_magnitude = {letter: [] for letter in "AB"}
    samples = {}
    for tag in datasets:
        with np.load(cache / f"run-{tag}.npz") as run:
            samples[tag] = run["stats"]
    for frame, (sigma, bound) in enumerate(zip(sigmas[comparisons], bounds)):
        if sigma <= 0.016:
            factor = 9
        elif sigma <= 0.036:
            factor = 6
        else:
            factor = 3 if sigma < 0.12 else 2
        n = side * factor
        fields, step = grid_fields(gmm, sigma, n, bound)
        center_points, display_step = grid(side, bound)
        center_fields = [gmm.evaluate(label, center_points, sigma) for label in (0, 1)]
        rng = np.random.default_rng(BASELINE_SEED + frame)
        for target, letter in enumerate("AB"):
            c, log_u, u, g = target_fields(fields, target)
            c_center = center_fields[target]
            u_center, _, g_center = gmm.combine(c_center, center_fields[1 - target])
            magnitude_center = np.sum(g_center*g_center, axis=1).reshape(side, side)
            stored_magnitude[letter].append(magnitude_center)
            scales = np.zeros(4)
            for w in PRESETS:
                tag = f"{letter}-{w}"
                density, magnitude, r, metrics = residual(c, log_u, u, g, w, step)
                mass = density * step**2
                compare, normalizer = direct(c, u, g, w, mass)
                region = density > density.max() * 1e-5
                raw_reference = reduce_cells(mass, factor)
                empirical = histogram(samples[tag][frame], bound, side)
                reference = smooth_display(raw_reference) / display_step**2
                actual = smooth_display(empirical) / display_step**2
                # Weighted mean residual per cell. R itself is evaluated at display centers.
                weighted = reduce_cells(mass * r, factor) / display_step**2
                stored[tag].append([reference, actual, weighted])
                baseline = []
                if w in (0, 1):
                    for _ in range(6):
                        random_points = gmm.sample(rng, args.samples, sigma, None if w == 0 else target)
                        baseline.append(js_distance(reduce_cells(raw_reference, 3),
                                                    reduce_cells(histogram(random_points, bound, side), 3)))
                elif frame == 0:
                    random_points, _ = gmm.matched(rng, args.samples, sigma, target, w)
                    baseline.append(js_distance(reduce_cells(raw_reference, 3),
                                                reduce_cells(histogram(random_points, bound, side), 3)))
                normal_r = 0.5 * w * (1 - w) * (magnitude_center - metrics["meanM"])
                center_density = np.exp(w * c_center[:, 0] + (1 - w) * u_center - metrics["logZ"])
                active = center_density.reshape(side, side) >= density.max() * 1e-5
                # Shared color limits at this class/noise across all presets.
                if np.any(active):
                    scales[2] = max(scales[2], np.quantile(np.abs(normal_r[active]), 0.98))
                scales[0] = max(scales[0], reference.max(), actual.max())
                scales[1] = max(scales[1], np.quantile(np.abs((actual-reference)[reference > reference.max()*0.01]), 0.98))
                scales[3] = max(scales[3], np.quantile(np.abs(weighted[reference > reference.max()*0.01]), 0.98))
                error = np.abs(compare - r)
                metrics.update({
                    "js": js_distance(reduce_cells(raw_reference, 3), reduce_cells(empirical, 3)),
                    "baseline": baseline, "overflow": float(max(0, 1 - empirical.sum())),
                    "outsideBound": tail_bound(classes, sigma, bound, target, w, metrics["logZ"]),
                    "directWeightedError": float(np.sum(error * mass)),
                    "directMaxError": float(np.max(error[region])),
                    "directSigned": float(np.sum(compare * mass)), "directLogZDerivative": normalizer,
                })
                datasets[tag]["frames"].append(metrics)
            common[letter]["frames"].append({
                "densityMax": float(scales[0]), "differenceLimit": float(scales[1]),
                "residualLimit": float(scales[2]), "weightedLimit": float(scales[3]),
                "magnitudeLimit": float(np.quantile(magnitude_center, 0.96)), "integrationGrid": n,
            })
        print(f"Grids {frame + 1}/{len(comparisons)} (σ={sigma:.5f}, {n}²)", flush=True)
    for tag, arrays in stored.items():
        binary(output / datasets[tag]["density"], arrays)
    for letter, arrays in stored_magnitude.items():
        binary(output / common[letter]["magnitude"], arrays)
    manifest = {
        "version": 1, "dataset": {"geometry": "NVIDIA EDM2 seeded toy GMM", "depth": args.depth,
            "componentsPerClass": len(classes[0][0]), "seed": 2, "upstreamCommit": UPSTREAM,
            "classPriors": {"A": 0.5, "B": 0.5}},
        "presets": PRESETS, "noise": sigmas.tolist(), "displayFrames": frames.tolist(),
        "comparisonFrames": comparisons.tolist(), "bounds": bounds, "grid": side, "jsBins": side // 3,
        "gridLayout": "Float32 little-endian C order, y ascending, cell centers, square centers at origin",
        "densityLayout": ["tilt density (smoothed)", "histogram density (smoothed)", "density-weighted FP residual (cell averaged)"],
        "contours": {"side": contour_n, "bound": tree_bound, "levels": clean_levels, "file": "trees.f32.gz"},
        "samplingContours": sampling,
        "particles": args.particles, "samples": args.samples, "displaySeed": DISPLAY_SEED,
        "baselineSeed": BASELINE_SEED,
        "initialization": {"display": "shared standard normal", "displayVariance": 1.0,
                           "comparison": "matched tilt via rejection / direct at w=0,1"},
        "solver": {"steps": args.steps, "method": "Heun with terminal Euler", "rho": RHO,
                   "sigmaMax": SIGMA_MAX, "sigmaMin": SIGMA_MIN},
        "timeConvention": "variance t = sigma²; R inverse variance-time; F density per variance-time",
        "estimator": "histogram; both display densities smoothed by identical one-cell Gaussian; JS uses unsmoothed aggregated masses plus overflow",
        "tolerance": {"directAbs": 1e-5, "directRelative": 0.005, "residualDisplay": 1e-5, "maskRelative": 1e-5},
        "common": common, "datasets": datasets,
    }
    export_diversity(output, manifest, args.threads)
    write_json(output / "manifest.json", manifest)
    print(f"Generated assets in {time.perf_counter() - start:.1f}s | "
          f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
