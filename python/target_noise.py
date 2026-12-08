"""Build the sampling presets for fixed extra noise in the endpoint distribution."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from analysis import grid
from dataset import trees
from engine import Mixture, solve
from precompute import ROOT, binary, contour_levels, write_json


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
    frames = set(manifest["displayFrames"])
    gmm = Mixture(trees(manifest["dataset"]["depth"]), args.threads)
    profiles = {}
    destination = data / "target-noise"
    destination.mkdir(exist_ok=True)

    for spread in (0.02, 0.2):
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
                   "trajectories": {}}
        profiles[key] = profile

        for target, label in enumerate("AB"):
            for w in manifest["presets"]:
                tag = f"{label}-{w}"
                filename = f"target-noise/trajectory-{key}-{tag}.f32.gz"
                samples = [points for _, points in solve(gmm, initial, sigmas, target, w, frames,
                                                        target_sigma=spread)]
                binary(data / filename, samples)
                profile["trajectories"][tag] = filename
                print(f"Target σ = {key}, {tag}", flush=True)
    write_json(destination / "profiles.json", profiles, pretty=True)


if __name__ == "__main__":
    main()
