"""Base controls and common endpoint measurements for the tree-condition experiments."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from analysis import grid
from dataset import segment_geometry, tree_geometry
from diversity import LABELS, summarize_paths
from engine import Mixture
from precompute import ROOT, contour_levels, write_json
from target_noise import save_sweep

# Resolve the change from unconditional to conditional flow most finely.
WEIGHTS = np.r_[np.arange(0, 2, .125), np.arange(2, 4, .25), np.arange(4, 8, .5), np.arange(8, 17)]


def subset(model, mask, normalize=False):
    weights, means, cov = (v[mask] for v in model)
    return (weights / weights.sum() if normalize else weights), means, cov


class TreeEvent:
    def __init__(self, joint, mask, threads):
        self.prior = float(joint[0][mask].sum())
        self.full = mask.all()
        parts = [subset(joint, mask)]
        if not self.full:
            parts.append(subset(joint, ~mask))
        self.joint = Mixture(parts, threads)

    def posterior(self, xy, sigma):
        if self.full:
            return 1.
        a, b = (self.joint.evaluate(i, xy, sigma)[:, 0] for i in (0, 1))
        return float(np.exp(a - np.logaddexp(a, b)).mean())

    def cfg_score(self, points, sigma, target, w):
        a = self.joint.evaluate(0, points, sigma)
        if self.full or w == 1:
            return a[:, 1:3]
        b = self.joint.evaluate(1, points, sigma)
        outside = np.exp(b[:, 0] - np.logaddexp(a[:, 0], b[:, 0]))
        return a[:, 1:3] + (w - 1) * outside[:, None] * (a[:, 1:3] - b[:, 1:3])


def groups_for_event(joint, paths, labels, tree, prefix, mask):
    branches, components = [], []
    for label in ('AB' if tree is None else tree):
        members = mask & (labels == label)
        short_paths = np.array([s[len(prefix):len(prefix)+2] for s in paths])
        for key in dict.fromkeys(short_paths[members]):
            group = subset(joint, members & (short_paths == key))
            components.append(group)
            name = 'Terminal branch' if prefix and members.sum() == 8 else LABELS[key]
            branches.append({'label': f'{label} · {name}' if tree is None else name,
                             'cohort': {'L': 'Left', 'R': 'Right'}.get(key[:1], 'Trunk'),
                             'segments': group[1].reshape(-1, 8, 2).round(5).tolist()})
    inside = len(branches)
    if not mask.all():
        components.append(subset(joint, ~mask))
        branches.append({'label': 'Outside condition', 'cohort': 'Other', 'segments': []})
    return branches, components, inside


def classify(model, xy, sigma):
    return np.argmax([model.evaluate(i, xy, sigma)[:, 0] for i in range(len(model.classes))], axis=0)


def common_metrics(groups, endpoints, spread):
    bins = classify(groups, endpoints, spread)
    counts = np.bincount(bins, minlength=len(groups.classes))
    probs = counts[counts > 0] / len(bins)
    radius = np.sqrt(np.mean(np.sum((endpoints - endpoints.mean(axis=0))**2, axis=1)))
    return {'effective': float(np.exp(-probs @ np.log(probs))), 'radius': float(radius)}


def old_paths(data, record, shape):
    with gzip.open(data / record['file']) as f:
        encoded = np.frombuffer(f.read(), '<i2').copy().reshape(shape)
    for axis in (0, 1):
        np.cumsum(encoded, axis=axis, dtype=np.int16, out=encoded)
    if 'offset' in record:
        encoded = encoded.astype(np.int32) + np.array(record['offset'], dtype=np.int32)
    return encoded, record['scale']


def endpoint_comparison(data, base, events, groups, frame_count, particles):
    """Measure every condition on the same partition using the displayed coordinates."""
    comparison = {}
    for spread, original in base.items():
        comparison[spread] = {}
        for key, event in events.items():
            profile = event['profiles'][spread] if 'profiles' in event else original
            asset = profile['sweeps'][key]
            weights = asset.get('weights', profile['weights'])
            encoded, scale = old_paths(data, asset, (len(weights), frame_count, particles, 2))
            metrics = {f'{w:g}': common_metrics(groups, encoded[i, -1] * scale, float(spread))
                       for i, w in enumerate(weights)}
            comparison[spread][key] = ({f'{w:g}': metrics['0'] for w in profile['weights']}
                                       if key == 'all' else metrics)
    return comparison


def save_contours(data, folder, key, event, manifest, spreads):
    # Both layers are normalized densities. Layer zero is the selected event.
    # Layer one supplies the muted context outside that event.
    noise = np.array(manifest['noise'])[manifest['displayFrames']]
    sigmas = np.unique(np.r_[noise[noise > min(spreads)], spreads, np.hypot(noise[0], max(spreads))])
    dest = folder / f'contours-{key}.f32.gz'
    frames, length = [], 0
    with gzip.open(dest, 'wb', compresslevel=4) as f:
        for sigma in sigmas:
            side = 256 if sigma in spreads or sigma < .025 else (160 if sigma < .07 else 96)
            bound = manifest['contours']['bound'] + 5 * sigma
            points, _ = grid(side, bound)
            layers, levels = [], []
            for i, group in enumerate(event.joint.classes):
                density = np.exp(event.joint.evaluate(i, points, sigma)[:, 0] - np.log(group[0].sum()))
                thresholds = contour_levels(density)
                density[density < thresholds[-1] * 1e-4] = 0
                layers.append(density.astype('<f4'))
                levels.append(thresholds)
            if event.full:
                layers.append(np.zeros_like(layers[0]))
                levels.append(levels[0])
            frames.append({'sigma': float(sigma), 'side': side, 'bound': bound, 'levels': levels, 'offset': length})
            for layer in layers:
                f.write(layer.tobytes())
            length += sum(layer.size for layer in layers)
    return {'file': str(dest.relative_to(data)), 'length': length, 'frames': frames}


def generate(data, threads):
    manifest = json.loads((data / "manifest.json").read_text())
    base = json.loads((data / "target-noise/sweeps.json").read_text())
    depth = manifest["dataset"]["depth"]
    classes, per_tree = tree_geometry(depth)
    paths = np.concatenate(per_tree)
    labels = np.repeat(["A", "B"], [len(p) for p in per_tree])
    joint = tuple(np.concatenate(pair) for pair in zip(*classes))
    joint[0][:] *= 0.5
    all_mask = np.ones(len(paths), dtype=bool)
    _, groups, _ = groups_for_event(joint, paths, labels, None, "", all_mask)
    fixed_groups = Mixture(groups, threads)
    frames = manifest["displayFrames"]
    sigmas = np.array(manifest["noise"])
    n = manifest["particles"]
    probe = int(np.argmin(abs(sigmas[frames] - 0.35)))
    folder = data / "conditions"
    folder.mkdir(exist_ok=True)
    whole = TreeEvent(joint, all_mask, threads)
    whole_record = dict(
        title="Both trees (A + B)",
        tree=None,
        prefix="",
        prior=1.0,
        range=[0, len(paths)],
        branches=len(paths) // 8,
        contours=save_contours(data, folder, "all", whole, manifest, list(map(float, base))),
        profiles={},
    )
    count_a = len(per_tree[0])
    catalog = {
        "all": whole_record,
        "A": dict(
            title="Tree A", tree="A", prefix="", prior=0.5, range=[0, count_a], branches=count_a // 8
        ),
    }
    branches, _, inside = groups_for_event(joint, paths, labels, None, "", all_mask)
    for spread_key, source in base.items():
        spread = float(spread_key)
        effective = np.hypot(sigmas[frames[probe]], spread)
        asset = source["sweeps"]["A"]
        # The unconditional flow uses one shared path for every guidance strength.
        with gzip.open(data / asset["file"]) as f:
            delta = np.frombuffer(f.read(len(frames) * n * 4), "<i2").reshape(len(frames), n, 2)
        path = (np.cumsum(delta, axis=0, dtype=np.int16) * asset["scale"]).astype("f4")
        filename = folder / f"sweep-all-{spread_key}.i16.gz"
        save_sweep(filename, path[None], scale=asset["scale"])
        summaries, origins = summarize_paths(
            [1.0],
            lambda w: path,
            lambda xy: classify(fixed_groups, xy, spread),
            lambda xy: 1.0,
            probe,
            len(branches),
            inside,
        )
        stats = folder / f"diversity-all-{spread_key}.json"
        write_json(
            stats,
            {
                "particles": n,
                "sigma": effective,
                "classes": {
                    "all": {
                        "branches": branches,
                        "targetGroups": inside,
                        "referenceGroups": origins.tolist(),
                        "profiles": summaries,
                    }
                },
            },
        )
        whole_record["profiles"][spread_key] = {
            "weights": source["weights"],
            "sweeps": {
                "all": {"file": str(filename.relative_to(data)), "scale": asset["scale"], "weights": [0.0]}
            },
            "diversity": str(stats.relative_to(data)),
        }
    comparison = endpoint_comparison(data, base, catalog, fixed_groups, len(frames), n)
    write_json(folder / "comparison.json", comparison)
    widths = segment_geometry(joint)[4]
    write_json(
        folder / "index.json",
        {
            "events": catalog,
            "groupCount": len(groups),
            "geometry": [
                {
                    "tree": str(labels[i]),
                    "segment": joint[1][i : i + 8].round(6).tolist(),
                    "width": float(widths[i // 8]),
                }
                for i in range(0, len(paths), 8)
            ],
            "comparison": "conditions/comparison.json",
            "families": [
                str(file.relative_to(data))
                for file in (
                    data / "tree-conditions" / (name + ".json") for name in ("subtree", "path", "thickness", "band")
                )
                if file.exists()
            ],
        },
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    generate(args.data, args.threads)
