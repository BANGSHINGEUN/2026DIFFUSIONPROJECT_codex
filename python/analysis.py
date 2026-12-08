"""Shared spatial quadrature, histogram and lecture-residual calculations."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import logsumexp, rel_entr

from engine import Mixture


def grid(n, bound):
    step = 2 * bound / n
    centers = -bound + step * (np.arange(n) + 0.5)
    return np.column_stack([axis.ravel() for axis in np.meshgrid(centers, centers)]), step


def grid_fields(gmm, sigma, n, bound):
    points, step = grid(n, bound)
    return [gmm.evaluate(label, points, sigma, True).reshape(n, n, 4) for label in range(2)], step


def target_fields(classes, target):
    n = classes[0].shape[0]
    c = classes[target].reshape(-1, 4)
    other = classes[1 - target].reshape(-1, 4)
    log_u, u, guidance = Mixture.combine(c, other)
    return c.reshape(n, n, 4), log_u.reshape(n, n), u.reshape(n, n, 3), guidance.reshape(n, n, 2)


def tilt(c, u, w, step):
    log_raw = c + (w - 1) * (c - u) if w else u
    log_z = float(logsumexp(log_raw) + 2 * np.log(step))
    return np.exp(log_raw - log_z), log_z


def residual(c, log_u, u, g, w, step):
    density, log_z = tilt(c[..., 0], log_u, w, step)
    mass = density * step**2
    magnitude = np.sum(g * g, axis=-1)
    mean = float(np.sum(mass * magnitude))
    coefficient = 0.5 * w * (1 - w)
    r = coefficient * (magnitude - mean)
    return density, magnitude, r, {
        "meanM": mean, "fp": float(np.sum(mass * np.abs(r))),
        "signed": float(np.sum(mass * r)), "logZ": log_z,
    }


def direct(c, u, g, w, mass):
    """Evaluate each slide-16 term using variance derivatives and Laplacians."""
    s_c, s_u = c[..., 1:3], u[..., :2]
    a_c, a_u = 0.5 * c[..., 3], 0.5 * u[..., 2]
    b_c = c[..., 3] - np.sum(s_c * s_c, axis=-1)
    b_u = u[..., 2] - np.sum(s_u * s_u, axis=-1)
    log_z_derivative = np.sum(mass * (w * a_c + (1 - w) * a_u))
    return (w * (a_c - a_u) - w * np.sum(s_u * g, axis=-1) - w / 2 * (b_c - b_u)
            - w**2 / 2 * np.sum(g * g, axis=-1) - log_z_derivative), float(log_z_derivative)


def reduce_cells(values, factor):
    if factor == 1:
        return values
    n = len(values) // factor
    return values.reshape(n, factor, n, factor).sum(axis=(1, 3))


def histogram(points, bound, n):
    return np.histogram2d(points[:, 1], points[:, 0], bins=n,
                          range=[(-bound, bound)] * 2)[0] / len(points)


def js_distance(reference, estimate):
    p = np.r_[reference.ravel(), max(0.0, 1 - reference.sum())]
    q = np.r_[estimate.ravel(), max(0.0, 1 - estimate.sum())]
    # Work with 2M to avoid underflow when halving a subnormal cell mass.
    total = p + q
    return float(0.5 * (rel_entr(p, total).sum() + rel_entr(q, total).sum()
                        + np.log(2) * total.sum()))


def smooth_display(values):
    return gaussian_filter(values, 1.0, mode="reflect")


def tail_bound(classes, sigma, bound, target, w, log_z):
    """Upper bound using Gaussian union tails and p_c/p_u <= 2."""
    from scipy.special import ndtr
    labels = (0, 1) if w < 1 else (target,)
    tail = 0.0
    for label in labels:
        weights, means, cov = classes[label]
        sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2) + sigma**2)
        component_bound = np.sum(ndtr((-bound - means) / sd) + ndtr((means - bound) / sd), axis=1)
        tail += weights @ component_bound / len(labels)
    return float(tail * np.exp((w if w < 1 else w - 1) * np.log(2) - log_z))
