"""Build matched-particle guidance sweeps for six endpoint noise levels."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from analysis import grid
from dataset import tree_geometry
from diversity import clean_groups, summarize_profiles
from engine import Mixture, solve
from precompute import ROOT, TARGET_SIGMAS, binary, contour_levels, write_json

WEIGHTS = np.arange(129) / 8


def save_sweep(path, paths, *, scale=None, offset=None):
    # Fixed-point coordinates, differenced first in time and then across weights.
    # Arithmetic wraps modulo 2^16. Decoding sums in the opposite order.
    if scale is None:
        scale = float(np.max(np.abs(paths))) / 32767
    codes = np.rint(paths / scale)
    if offset is not None:
        codes -= offset
    if codes.min() < -32768 or codes.max() > 32767:
        raise ValueError("Trajectory exceeds the signed 16-bit coordinate range")
    encoded = codes.astype("<i2")
    encoded[:, 1:] -= encoded[:, :-1]
    encoded[1:] -= encoded[:-1]
    with gzip.open(path, "wb", compresslevel=4) as stream:
        stream.write(encoded.tobytes())
    return scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    data = args.data
    manifest = json.loads((data / "manifest.json").read_text())
    count = manifest["particles"]
    initial_file = manifest["datasets"]["A-1"]["trajectory"]
    with gzip.open(data / initial_file, "rb") as stream:
        initial = np.frombuffer(stream.read(8 * count), dtype="<f4").reshape(count, 2).astype(float)
    sigmas = np.array(manifest["noise"])
    frames = manifest["displayFrames"]
    saved_frames = set(frames)
    probe = int(np.argmin(abs(sigmas[frames] - 0.35)))
    classes, names = tree_geometry(manifest["dataset"]["depth"])
    gmm = Mixture(classes, args.threads)
    profiles = {}
    destination = data / "target-noise"
    destination.mkdir(exist_ok=True)

    for spread in TARGET_SIGMAS:
        key = str(spread)
        side, bound = 256, manifest["contours"]["bound"] + 5 * spread
        points, _ = grid(side, bound)
        density = [np.exp(gmm.evaluate(c, points, spread)[:, 0]) for c in (0, 1)]
        contour_file = f"target-noise/density-{key}.f32.gz"
        levels = [contour_levels(values) for values in density]
        for values, thresholds in zip(density, levels):
            values[values < thresholds[-1] * 1e-4] = 0
        binary(data / contour_file, density)
        profile = {"contours": {"file": contour_file, "side": side, "bound": bound, "levels": levels},
                   "weights": WEIGHTS.tolist(), "sweeps": {}}
        stats = {"particles": count, "sigma": float(np.hypot(sigmas[frames[probe]], spread)), "classes": {}}
        for target, letter in enumerate("AB"):
            paths = np.empty((len(WEIGHTS), len(frames), count, 2), dtype="float32")
            for index, w in enumerate(WEIGHTS):
                for saved, (_, positions) in enumerate(solve(gmm, initial, sigmas, target, w, saved_frames,
                                                             target_sigma=spread)):
                    paths[index, saved] = positions
                if index % 8 == 0:
                    print(f"Target σ = {key}, {letter}, w = {w:g}", flush=True)
            filename = f"target-noise/sweep-{key}-{letter}.i16.gz"
            scale = save_sweep(data / filename, paths)
            profile["sweeps"][letter] = {"file": filename, "scale": scale}
            branches, components = clean_groups(classes, names, target)
            group_model = Mixture(components, args.threads)
            measured, origins = summarize_profiles(
                gmm, group_model, target, WEIGHTS, lambda w: paths[WEIGHTS.searchsorted(w)], probe, stats["sigma"], spread)
            stats["classes"][letter] = {"branches": branches, "profiles": measured, "referenceGroups": origins.tolist()}
        profile["diversity"] = f"target-noise/diversity-{key}.json"
        write_json(data / profile["diversity"], stats)
        profiles[key] = profile
    write_json(destination / "sweeps.json", profiles, pretty=True)


if __name__ == "__main__":
    main()
