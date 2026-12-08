"""Connected branches of Tree A and local shape conditions on both trees."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from analysis import grid
from conditions import WEIGHTS, TreeEvent, classify, common_metrics, groups_for_event, save_contours, subset
from dataset import segment_geometry, tree_geometry
from diversity import summarize_paths
from engine import Mixture, solve
from precompute import ROOT, contour_levels, write_json
from target_noise import save_sweep

FAMILIES = {
    "subtree": ("subtree",),
    "path": ("root-to-tip",),
    "thickness": ("thick-root", "slender-stems"),
    "band": ("core", "edge"),
}
TITLES = {
    "subtree": "A · Rooted subtree",
    "root-to-tip": "A · Root-to-tip path",
    "thick-root": "A + B · Thick root segments",
    "slender-stems": "A + B · Slender stems",
    "core": "A + B · Branch centerlines",
    "edge": "A + B · Branch edges",
}


def centerline_distance(points, geo):
    start, length, tangent, normal, width = geo
    delta = points[:, None] - start
    along = np.clip(np.einsum("pki,ki->pk", delta, tangent), 0, length)
    residual = delta - along[:, :, None] * tangent
    nearest = np.sum(residual**2, axis=2).argmin(axis=1)
    cross = np.abs(np.sum(delta[np.arange(len(points)), nearest] * normal[nearest], axis=1))
    return float(np.mean(cross / width[nearest]))


def band_model(joint, geo, order=4):
    # Integrate over the clean scalar transverse residual Z. X given Z is
    # Gaussian along the segment, with its full original tangential variance.
    weights, means, cov = joint
    n, width = np.repeat(geo[3], 8, axis=0), np.repeat(geo[4], 8)
    v = np.einsum("kij,kj->ki", cov, n) / width[:, None]
    rest = cov - v[:, :, None] * v[:, None, :]
    limit = ndtri(0.75)
    nodes, quadrature = np.polynomial.legendre.leggauss(order)
    z = limit * nodes
    masses = limit * quadrature * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    masses *= 0.5 / masses.sum()
    return [
        (
            np.concatenate([weights * p for p in masses]),
            np.concatenate([means + v * s for s in z]),
            np.tile(rest, (order, 1, 1)),
        )
    ]


class BandScore:
    """One half of the clean transverse mass of every component in the joint mixture."""

    def __init__(self, joint, core_parts, positive, threads):
        self.base = Mixture([joint], threads)
        self.core = Mixture(core_parts, threads)
        self.positive = positive
        self.prior = 0.5

    def fields(self, xy, sigma):
        u = self.base.evaluate(0, xy, sigma)
        core = self.core.evaluate(0, xy, sigma)
        log_p = np.minimum(core[:, 0] - u[:, 0], -1e-12)
        log_q = np.log(-np.expm1(log_p))
        factor = 1 if self.positive else -np.exp(log_p - log_q)[:, None]
        return u, log_p if self.positive else log_q, factor * (core[:, 1:] - u[:, 1:])

    def cfg_score(self, xy, sigma, target, w):
        u, _, grad = self.fields(xy, sigma)
        return u[:, 1:] + w * grad

    def posterior(self, xy, sigma):
        return float(np.exp(self.fields(xy, sigma)[1]).mean())


def branch_selections(paths, labels, geo):
    starts, lengths, tangents, _, widths = geo
    a_ids = np.flatnonzero(labels == "A")
    a_paths = paths[a_ids]
    depths = np.char.str_len(a_paths)
    leaves = a_ids[depths == depths.max()]
    ends = starts[leaves] + lengths[leaves, None] * tangents[leaves]
    terminal = leaves[np.argmax(np.linalg.norm(ends - starts[a_ids[0]], axis=1))]
    tip = str(paths[terminal])
    names = {paths[i]: i for i in a_ids}
    chain = np.array([names[tip[:i]] for i in range(len(tip) + 1)])
    selections = {"root-to-tip": (chain, dict(tip=tip))}
    if tip:
        fork = tip[0]
        ids = a_ids[(a_paths == "") | np.char.startswith(a_paths, fork)]
        tips = [int(i) for i in leaves if paths[i].startswith(fork)]
        selections["subtree"] = (ids, dict(fork=fork, tips=tips))
    cutoff = 0.010
    for key, mask in (("thick-root", widths >= cutoff), ("slender-stems", widths < cutoff)):
        if mask.any():
            selections[key] = (np.flatnonzero(mask), dict(widthCutoff=cutoff))
    return selections


def save_model(data, folder, name, parts):
    dest = folder / f"model-{name}.f32.gz"
    with gzip.open(dest, "wb", compresslevel=4) as f:
        for w, m, c in parts:
            rows = np.column_stack((w, m, c[:, 0, 0], c[:, 0, 1], c[:, 1, 1]))
            f.write(rows.astype("<f4").tobytes())
    return {"file": str(dest.relative_to(data)), "counts": [len(p[0]) for p in parts]}


def read_model(data, spec):
    with gzip.open(data / spec["file"]) as f:
        rows = np.frombuffer(f.read(), "<f4").astype(float).reshape(-1, 6)
    if len(rows) != sum(spec["counts"]):
        raise ValueError("Unexpected number of spatial model coefficients")
    parts = []
    for layer in np.split(rows, np.cumsum(spec["counts"])[:-1]):
        cov = layer[:, [3, 4, 4, 5]].reshape(-1, 2, 2)
        parts.append((layer[:, 0], layer[:, 1:3], cov))
    return parts


def shape_contours(data, folder, family, event, manifest, spreads):
    sigmas = np.array(manifest["noise"])[manifest["displayFrames"]]
    levels_at = np.unique(np.r_[sigmas[sigmas > min(spreads)], spreads, np.hypot(sigmas[0], max(spreads))])
    path = folder / f"contours-{family}.f32.gz"
    frames, length = [], 0
    with gzip.open(path, "wb", compresslevel=4) as f:
        for sigma in levels_at:
            side = 256 if sigma in spreads or sigma < 0.025 else (160 if sigma < 0.07 else 96)
            bound = manifest["contours"]["bound"] + 5 * sigma
            xy, _ = grid(side, bound)
            u, lp, _ = event.fields(xy, sigma)
            density = np.exp(u[:, 0])
            layers = [density * np.exp(lp) / event.prior, density * (-np.expm1(lp)) / (1 - event.prior)]
            levels = [contour_levels(v) for v in layers]
            frames.append(dict(sigma=float(sigma), side=side, bound=bound, levels=levels, offset=length))
            for v, ls in zip(layers, levels):
                v[v < ls[-1] * 1e-4] = 0
                f.write(v.astype("<f4").tobytes())
            length += 2 * side**2
    return dict(file=str(path.relative_to(data)), length=length, frames=frames)


def pack_paths(file, paths, scale):
    # All conditions share the same coordinate quantum, including their w=0 trajectories.
    lo = np.rint(paths.min(axis=(0, 1, 2)) / scale)
    hi = np.rint(paths.max(axis=(0, 1, 2)) / scale)
    offset = np.where((lo < -32768) | (hi > 32767), np.ceil((lo + hi) / 2), 0).astype(int)
    save_sweep(file, paths, scale=scale, offset=offset)
    return {"scale": scale, **({"offset": offset.tolist()} if offset.any() else {})}


def measure_endpoints(
    samples, event, effective, spread, model, fixed, geo, branches, key, family, statsfile
):
    def trajectory(w):
        return samples[WEIGHTS.searchsorted(w)]

    inside = sum(group["cohort"] != "Other" for group in branches)
    summary, origins = summarize_paths(
        WEIGHTS,
        trajectory,
        lambda xy: classify(model, xy, spread),
        lambda xy: event.posterior(xy, effective),
        1,
        len(branches),
        inside,
    )
    metrics = {}
    for w, endpoints in zip(WEIGHTS, samples[:, -1]):
        key_w = f"{w:g}"
        metrics[key_w] = common_metrics(fixed, endpoints, spread)
        if family == "band":
            summary[key_w]["transverse"] = centerline_distance(endpoints, geo)
    write_json(
        statsfile,
        {
            "particles": samples.shape[2],
            "sigma": effective,
            "classes": {
                key: {
                    "branches": branches,
                    "targetGroups": inside,
                    "referenceGroups": origins.tolist(),
                    "profiles": summary,
                }
            },
        },
    )
    return metrics


def build(data, family, threads):
    manifest = json.loads((data / "manifest.json").read_text())
    original = json.loads((data / "target-noise/sweeps.json").read_text())
    classes, paths = tree_geometry(manifest["dataset"]["depth"])
    joint = tuple(np.concatenate(v) for v in zip(*classes))
    joint[0][:] *= 0.5
    labels = np.repeat(["A", "B"], [len(p) for p in paths])
    paths = np.concatenate(paths)
    geo = segment_geometry(joint)
    _, groups, _ = groups_for_event(joint, paths, labels, None, "", np.ones(len(paths), bool))
    fixed = Mixture(groups, threads)
    n = manifest["particles"]
    frames = manifest["displayFrames"]
    sigmas = np.array(manifest["noise"])
    probe = int(np.argmin(abs(sigmas[frames] - 0.35)))
    folder = data / "tree-conditions"
    folder.mkdir(exist_ok=True)
    with gzip.open(data / manifest["datasets"]["A-1"]["trajectory"]) as f:
        initial = np.frombuffer(f.read(n * 8), "<f4").reshape(n, 2).astype(float)

    selected = branch_selections(paths[::8], labels[::8], geo)
    if family == "band":
        parts = band_model(joint, geo)
        spec = save_model(data, folder, family, parts)
    records, comparisons = {}, {s: {} for s in original}
    for key in FAMILIES[family]:
        if family == "band":
            positive = key == "core"
            event = BandScore(joint, parts, positive, threads)
            attrs = dict(model=spec, positive=positive, limit=float(ndtri(0.75)))
            branches, components, _ = groups_for_event(joint, paths, labels, None, "", np.ones(len(paths), bool))
            contours = shape_contours(data, folder, key, event, manifest, list(map(float, original)))
        else:
            if key not in selected:
                continue
            ids, attrs = selected[key]
            segment_ids = np.arange(len(paths)) // 8
            mask = np.isin(segment_ids, ids)
            event = TreeEvent(joint, mask, threads)
            attrs = dict(attrs, ranges=[[int(8 * i), int(8 * i + 8)] for i in ids], branches=len(ids))
            if family != "path":
                tree = "A" if family == "subtree" else None
                branches, components, _ = groups_for_event(joint, paths, labels, tree, "", mask)
            else:
                components, branches = [], []
                for j, i in enumerate(ids):
                    selected_group = subset(joint, segment_ids == i)
                    components.append(selected_group)
                    path = str(paths[8 * i])
                    label = f"Branch {path}" if path else "Root"
                    cohort = "Root" if j == 0 else "Tip" if j == len(ids)-1 else "Path interior"
                    branches.append(
                        dict(label=label, cohort=cohort, segments=[selected_group[1].round(6).tolist()])
                    )
                components.append(subset(joint, ~mask))
                branches.append(dict(label="Outside condition", cohort="Other", segments=[]))
            contours = save_contours(data, folder, key, event, manifest, list(map(float, original)))
        group_model = Mixture(components, threads)
        record = dict(
            attrs,
            title=TITLES[key],
            tree="A" if family in ("subtree", "path") else None,
            family=family,
            prior=event.prior,
            contours=contours,
            profiles={},
        )
        records[key] = record
        for s, original_profile in original.items():
            spread = float(s)
            effective = float(np.hypot(sigmas[frames[probe]], spread))
            file = folder / f"sweep-{key}-{s}.i16.gz"
            statsfile = folder / f"diversity-{key}-{s}.json"
            paths_by_w = np.empty((len(WEIGHTS), len(frames), n, 2), "f4")
            for i, w in enumerate(WEIGHTS):
                if w == 0:
                    asset = original_profile["sweeps"]["A"]
                    with gzip.open(data / asset["file"]) as f:
                        first = np.frombuffer(f.read(len(frames) * n * 4), "<i2").reshape(len(frames), n, 2)
                    paths_by_w[i] = np.cumsum(first, axis=0, dtype=np.int16) * asset["scale"]
                    paths_by_w[i, 0] = initial
                else:
                    for j, (_, xy) in enumerate(
                        solve(event, initial, sigmas, 0, w, set(frames), target_sigma=spread)
                    ):
                        paths_by_w[i, j] = xy
            scale = original_profile["sweeps"]["A"]["scale"]
            encoding = pack_paths(file, paths_by_w, scale)

            # Summaries follow the same fixed-point coordinates that the browser decodes.
            samples = np.rint(paths_by_w[:, [0, probe, -1]] / scale).astype(np.int32) * scale
            comparisons[s][key] = measure_endpoints(
                samples,
                event,
                effective,
                spread,
                group_model,
                fixed,
                geo,
                branches,
                key,
                family,
                statsfile,
            )
            record["profiles"][s] = dict(
                weights=WEIGHTS.tolist(),
                sweeps={key: dict(file=str(file.relative_to(data)), **encoding)},
                diversity=str(statsfile.relative_to(data)),
            )
            print(f"{key} · σ {s} complete", flush=True)
    # Publish a family only when all of its spreads have been written.
    return records, comparisons


def publish_families(data):
    path = data / "conditions/index.json"
    catalog = json.loads(path.read_text())
    catalog["families"] = [
        f"tree-conditions/{name}.json" for name in FAMILIES if (data / "tree-conditions" / f"{name}.json").exists()
    ]
    temp = path.with_name("index.spatial.tmp")
    write_json(temp, catalog)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--family", choices=FAMILIES)
    args = parser.parse_args()
    for family in [args.family] if args.family else FAMILIES:
        events, metrics = build(args.data, family, args.threads)
        folder = args.data / "tree-conditions"
        write_json(folder / f"{family}.json", dict(events=events, comparison=metrics))
    publish_families(args.data)


if __name__ == "__main__":
    main()
