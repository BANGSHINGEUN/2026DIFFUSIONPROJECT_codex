"""Attribute paired solver endpoints to clean-tree branch groups."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, xlogy

from dataset import tree_geometry
from engine import Mixture

ASSET = "diversity.json"
LABELS = {
    "": "Trunk", "L": "Left stem", "LL": "Left → left", "LR": "Left → right",
    "R": "Right stem", "RL": "Right → left", "RR": "Right → right",
}


def clean_groups(classes, paths, target):
    grouped = [path[:2] for path in paths[target]]
    # Preserve the original component weights when summing densities within a branch.
    branches = []
    components = []
    index = np.array(grouped)
    for key in dict.fromkeys(grouped):
        members = index == key
        weights, means, cov = (array[members] for array in classes[target])
        components.append((weights, means, cov))
        branches.append({
            "label": LABELS[key],
            "segments": means.reshape(-1, 8, 2).round(5).tolist(),
        })
    branches.append({"label": f"Other class ({'AB'[1 - target]})", "segments": []})
    return branches, components + [classes[1 - target]]


def endpoint_bins(group_model, gmm, target, points, spread=0):
    scores = np.stack([group_model.evaluate(i, points, spread)[:, 0]
                       for i in range(len(group_model.classes))])
    # The equal class priors cancel. This guard also verifies that the group
    # mixtures reconstruct the original class density with their original weights.
    np.testing.assert_allclose(logsumexp(scores[:-1], axis=0),
                               gmm.evaluate(target, points, spread)[:, 0], atol=1e-9)
    return np.argmax(scores, axis=0)


def summarize_profiles(gmm, group_model, target, weights, trajectory, probe, sigma, spread=0):
    def probability(points):
        conditional = gmm.evaluate(target, points, sigma)[:, 0]
        other = gmm.evaluate(1 - target, points, sigma)[:, 0]
        return float(np.exp(conditional - np.logaddexp(conditional, other)).mean())

    size = len(group_model.classes)
    return summarize_paths(weights, trajectory, lambda p: endpoint_bins(group_model, gmm, target, p, spread),
                           probability, probe, size, size - 1)


def summarize_paths(weights, trajectory, classify, probability, probe, size, target_groups):
    baseline = trajectory(1)
    origins = classify(baseline[-1])
    profiles = {}
    for w in weights:
        values = baseline if w == 1 else trajectory(w)
        np.testing.assert_array_equal(values[0], baseline[0])
        destinations = origins if w == 1 else classify(values[-1])
        counts = np.bincount(destinations, minlength=size)
        transitions = np.bincount(origins * size + destinations, minlength=size**2).reshape(size, size)
        target_counts = counts[:target_groups]
        effective = None
        if target_counts.sum():
            shares = target_counts / target_counts.sum()
            effective = float(np.exp(-xlogy(shares, shares).sum()))

        # Pick a real matched particle with median displacement for each observed move.
        distance = np.linalg.norm(values[-1] - baseline[-1], axis=1)
        examples = [[None] * size for _ in range(size)]
        for start, end in zip(*transitions.nonzero()):
            if start != end:
                ids = np.flatnonzero((origins == start) & (destinations == end))
                examples[start][end] = int(ids[np.argsort(distance[ids], kind="stable")[len(ids) // 2]])
        profiles[f"{w:g}"] = {"counts": counts.tolist(), "moves": transitions.tolist(),
                                 "examples": examples, "effective": effective, "probability": probability(values[probe])}
    return profiles, origins


def measure(data, manifest, threads=4):
    classes, paths = tree_geometry(manifest["dataset"]["depth"])
    gmm = Mixture(classes, threads)
    frame_count = len(manifest["displayFrames"])
    particle_count = manifest["particles"]
    sigmas = np.asarray(manifest["noise"])[manifest["displayFrames"]]
    probe = int(np.argmin(np.abs(sigmas - 0.35)))
    sigma = sigmas[probe]
    summary = {"particles": particle_count, "sigma": float(sigma), "classes": {}}

    def trajectory(letter, w):
        asset = manifest["datasets"][f"{letter}-{w}"]["trajectory"]
        with gzip.open(data / asset, "rb") as stream:
            return np.frombuffer(stream.read(), dtype="<f4").reshape(frame_count, particle_count, 2)

    for target, letter in enumerate("AB"):
        branches, components = clean_groups(classes, paths, target)
        group_model = Mixture(components, threads)
        profiles, _ = summarize_profiles(gmm, group_model, target, manifest["presets"],
                                         lambda w: trajectory(letter, w), probe, sigma)
        summary["classes"][letter] = {"branches": branches, "profiles": profiles}

    return summary


def export_diversity(data, manifest, threads):
    result = measure(data, manifest, threads)
    (data / ASSET).write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    export_diversity(args.data, manifest, args.threads)
