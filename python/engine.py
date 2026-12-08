"""Exact GMM mixture moments and EDM Heun integration in noise-standard-deviation time."""
import ctypes
import hashlib
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import logsumexp

SIGMA_MAX = 1.0
SIGMA_MIN = 0.002
RHO = 7


def load_kernel():
    source = Path(__file__).with_name("kernel.cpp")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    build = source.parents[1] / ".cache"
    build.mkdir(exist_ok=True)
    binary = build / f"gmm-{digest}.so"
    if not binary.exists():
        subprocess.run(["g++", "-O3", "-march=native", "-fopenmp", "-fPIC", "-shared",
                        "-fno-math-errno", "-funsafe-math-optimizations", "-fno-trapping-math",
                        "-ffinite-math-only", str(source), "-o", str(binary)], check=True)
    library = ctypes.CDLL(str(binary))
    pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    library.gmm.argtypes = [pointer, ctypes.c_int, ctypes.c_int, pointer, pointer,
                            ctypes.c_int, ctypes.c_int]
    library.gmm.restype = None
    return library.gmm


class Mixture:
    def __init__(self, components, threads=4):
        self.classes = components
        self.kernel = load_kernel()
        self.threads = threads
        self.cache = {}

    def parameters(self, label, sigma):
        key = (label, float(sigma))
        if key not in self.cache:
            weights, means, covariance = self.classes[label]
            cov = covariance + np.eye(2) * sigma**2
            inv = np.linalg.inv(cov)
            constants = np.log(weights) - np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(cov)[1]
            self.cache[key] = np.ascontiguousarray([
                means[:, 0], means[:, 1], inv[:, 0, 0], inv[:, 0, 1], inv[:, 1, 1], constants,
            ])
        return self.cache[key]

    def evaluate(self, label, points, sigma, derivatives=False):
        params = self.parameters(label, sigma)
        points = np.ascontiguousarray(points, dtype=np.float64)
        out = np.empty((len(points), 4 if derivatives else 3))
        threads = min(self.threads, max(1, len(points) // 32))
        self.kernel(points, len(points), params.shape[1], params, out, derivatives, threads)
        return out

    def reference(self, label, points, sigma):
        weights, means, cov = self.classes[label]
        cov = cov + np.eye(2) * sigma**2
        inv = np.linalg.inv(cov)
        delta = means[None] - np.asarray(points)[:, None]
        v = np.einsum("kij,nkj->nki", inv, delta)
        log_terms = (np.log(weights) - np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(cov)[1]
                     - 0.5 * np.sum(delta * v, axis=-1))
        log_p = logsumexp(log_terms, axis=-1)
        r = np.exp(log_terms - log_p[:, None])
        scores = np.einsum("nk,nki->ni", r, v)
        d = np.sum(r * (np.sum(v * v, axis=-1) - np.trace(inv, axis1=1, axis2=2)), axis=1)
        return np.column_stack((log_p, scores, d))

    @staticmethod
    def combine(c, other):
        log_sum = np.logaddexp(c[:, 0], other[:, 0])
        post_other = np.exp(other[:, 0] - log_sum)
        post_target = np.exp(c[:, 0] - log_sum)
        mixture = post_target[:, None] * c[:, 1:] + post_other[:, None] * other[:, 1:]
        g = post_other[:, None] * (c[:, 1:3] - other[:, 1:3])
        return log_sum - np.log(2), mixture, g

    def fields(self, points, sigma, target, derivatives=False):
        c = self.evaluate(target, points, sigma, derivatives)
        other = self.evaluate(1 - target, points, sigma, derivatives)
        u, moments, g = self.combine(c, other)
        return c, u, moments, g

    def cfg_score(self, points, sigma, target, w):
        if w == 1:
            return self.evaluate(target, points, sigma)[:, 1:3]
        c, _, u, g = self.fields(points, sigma, target)
        return u[:, :2] if w == 0 else c[:, 1:3] + (w - 1) * g

    def sample(self, rng, n, sigma, label):
        if label is None:
            choose = rng.random(n) < 0.5
            points = np.empty((n, 2))
            points[choose] = self.sample(rng, int(choose.sum()), sigma, 0)
            points[~choose] = self.sample(rng, int((~choose).sum()), sigma, 1)
            return points
        weights, means, cov = self.classes[label]
        ids = rng.choice(len(weights), n, p=weights)
        factor = np.linalg.cholesky(cov + np.eye(2) * sigma**2)
        return means[ids] + np.einsum("nij,nj->ni", factor[ids], rng.standard_normal((n, 2)))

    def matched(self, rng, n, sigma, target, w):
        if w in (0, 1):
            return self.sample(rng, n, sigma, None if w == 0 else target), 1.0
        batches = []
        accepted = proposed = 0
        while accepted < n:
            batch = self.sample(rng, n, sigma, target if w >= 1 else None)
            c, u, _, _ = self.fields(batch, sigma, target)
            log_accept = (w - 1 if w >= 1 else w) * np.minimum(0, c[:, 0] - u - np.log(2))
            passing = batch[np.log(rng.random(n)) <= log_accept]
            batches.append(passing)
            accepted += len(passing)
            proposed += n
        return np.concatenate(batches)[:n], accepted / proposed


def schedule(steps, sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN, rho=RHO):
    return np.r_[np.linspace(sigma_max ** (1 / rho), sigma_min ** (1 / rho), steps)**rho, 0.0]


def solve(gmm, initial, sigmas, target, w, save, *, target_sigma=0):
    """Integrate in diffusion sigma with optional fixed smoothing of the target."""
    points = initial
    score_sigmas = np.hypot(sigmas, target_sigma) if target_sigma else sigmas
    if 0 in save:
        yield 0, points
    for index, (sigma, next_sigma) in enumerate(zip(sigmas, sigmas[1:]), 1):
        h = next_sigma - sigma
        f = -sigma * gmm.cfg_score(points, score_sigmas[index - 1], target, w)
        prediction = points + h * f
        if next_sigma > 0:
            correction = -next_sigma * gmm.cfg_score(prediction, score_sigmas[index], target, w)
            points = points + 0.5 * h * (f + correction)
        else:
            points = prediction
        if index in save:
            yield index, points
