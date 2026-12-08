# Geometry adapted from NVIDIA EDM2 toy_example.py.
# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Licensed under CC BY-NC-SA 4.0. See LICENSE and NOTICE.md.
"""Reproduce the two seeded EDM2 trees using the original coordinate transform."""
import numpy as np

UPSTREAM = "4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc"


def tree_geometry(depth=6):
    rng = np.random.RandomState(2)
    origin = np.array([0.0030, 0.0325])
    scale = np.array([1.3136, 1.3844])
    result = []
    branches = []
    for angle in (np.pi * 0.25, np.pi * 1.25):
        weights, means, covariances, paths = [], [], [], []

        def branch(level, position, direction, path):
            if level >= 7:
                return
            axis = np.array([np.cos(direction), np.sin(direction)])
            length = 0.292 * 0.8**level * (rng.randn() * 0.2 + 1)
            thickness = 0.2 * 0.8**level / length
            size = scale * length * 0.06
            outer = np.outer(axis, axis)
            covariance = (outer + (np.eye(2) - outer) * thickness**2) * np.outer(size, size)
            for offset in np.linspace(0.07, 0.93, num=8):
                weights.append(length * 0.5**level)
                means.append((position + axis * length * offset) * scale)
                covariances.append(covariance)
                paths.append(path)
            for sign, fork in ((1, "L"), (-1, "R")):
                branch(level + 1, position + axis * length,
                       direction + sign * 0.7**level * (rng.randn() * 0.2 + 1), path + fork)

        branch(0, origin, angle, "")
        keep = np.array([len(path) <= depth for path in paths])
        weights = np.array(weights)[keep]
        result.append((weights / weights.sum(), np.array(means)[keep],
                       np.array(covariances)[keep]))
        branches.append(np.array(paths)[keep])
    return result, branches


def segment_geometry(joint):
    """Recover endpoints, local axes and transverse SD from the eight component centers per segment."""
    segments = joint[1].reshape(-1, 8, 2)
    delta = (segments[:, -1] - segments[:, 0]) / 0.86
    start = segments[:, 0] - 0.07 * delta
    length = np.linalg.norm(delta, axis=1)
    tangent = delta / length[:, None]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    width = np.sqrt(np.einsum("ki,kij,kj->k", normal, joint[2][::8], normal))
    return start, length, tangent, normal, width


def trees(depth=6):
    return tree_geometry(depth)[0]


def export(classes):
    return {
        "seed": 2, "upstreamCommit": UPSTREAM, "classPriors": {"A": 0.5, "B": 0.5},
        "coordinates": "Upstream Cartesian x/y, y up, float64 parameters",
        "components": [
            {"class": name, "weight": float(w), "mean": m.tolist(), "covariance": c.tolist()}
            for name, (weights, means, covariances) in zip("AB", classes)
            for w, m, c in zip(weights, means, covariances)
        ],
    }
