from typing import Optional, Tuple

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.contrib.hsgp.laplacian import eigenfunctions, sqrt_eigenvalues


def _hsgp_basis(coords, ell, gp_sd, gp_l):
    """Return the eigenfunctions and their scales for a squared exponential GP."""
    dim = 1 if coords.ndim == 1 else coords.shape[-1]
    m = 20  # basis functions per dimension
    phi = eigenfunctions(coords, ell, m)
    frequencies = sqrt_eigenvalues(ell, m, dim)
    # Take the square root of the spectral density analytically. Differentiating
    # sqrt(exp(...)) gives NaNs when the high frequencies underflow to zero.
    scale = gp_sd * (jnp.sqrt(2 * jnp.pi) * gp_l) ** (dim / 2)
    return phi, scale * jnp.exp(-0.25 * gp_l**2 * (frequencies**2).sum(axis=0))


def prepare_nngp(coords: np.ndarray, n_neighbors: int = 15, c: float = 1.5):
    """Find each site's nearest predecessors for nearest-neighbor GP simulation.

    Pass coordinates of shape ``(n_sites, n_dimensions)``. Returns the neighbor indices,
    squared distances, coordinates and a suggested HSGP domain half-width. Only the
    first ``min(i, n_neighbors)`` indices for site ``i`` are valid.
    """
    n_sites = coords.shape[0]
    dists_sq = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=-1)
    neighbor_idx = np.zeros((n_sites, n_neighbors), dtype=int)
    for i in range(1, n_sites):
        idx = np.argsort(dists_sq[i, :i])[: min(n_neighbors, i)]
        if len(idx) > 0:
            neighbor_idx[i, : len(idx)] = idx

    ell = c * np.max(np.abs(coords)).item()

    return neighbor_idx, dists_sq, coords, ell


def sample_spatial_effects(
    coords: jnp.ndarray,
    ell: float = 1.0,
    prior_gp_sd: dist.Distribution = dist.HalfNormal(1.0),
    prior_gp_length: dist.Distribution = dist.HalfNormal(1.0),
) -> jnp.ndarray:
    """Sample site effects with a non-centered Hilbert space GP (HSGP).

    The approximation uses 20 basis functions per dimension on ``[-ell, ell]``. The
    squared exponential kernel has standard deviation ``gp_sd``. Its length scale
    ``gp_l`` has the same units as the coordinates.
    """
    gp_sd = numpyro.sample("gp_sd", prior_gp_sd)
    gp_l = numpyro.sample("gp_l", prior_gp_length)
    phi, scales = _hsgp_basis(coords, ell, gp_sd, gp_l)
    with numpyro.plate("gp_basis", phi.shape[-1]):
        beta = numpyro.sample("gp_beta", dist.Normal())
    return phi @ (scales * beta)


def simulate_spatial_effects(
    coords: np.ndarray,
    n_neighbors: Optional[int] = None,
    gp_sd: float = 1.0,
    gp_l: float = 0.2,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, float]:
    """Simulate site effects using the same HSGP approximation as the models.

    Setting ``n_neighbors`` selects a nearest-neighbor GP (NNGP) for simulation only.
    For one-dimensional NNGP inputs, pass ``coords`` with shape ``(n_sites, 1)``.

    At distance ``d``, both approximate ``gp_sd**2 * exp(-0.5 * (d / gp_l)**2)``.

    Returns the site effects and the HSGP domain half-width ``ell``. The NNGP returns
    this width for use in fitting and does not use it to draw effects.
    """
    if rng is None:
        rng = np.random.default_rng()
    if n_neighbors is None:
        ell = 1.5 * np.max(np.abs(coords)).item() or 1.0
        phi, scales = _hsgp_basis(coords, ell, gp_sd, gp_l)
        beta = rng.normal(size=phi.shape[-1])
        return np.asarray(phi) @ (np.asarray(scales) * beta), ell

    neighbor_idx, dists_sq, coords, ell = prepare_nngp(coords, n_neighbors)

    def cov(d):
        return gp_sd**2 * np.exp(-0.5 * d / gp_l**2)

    w = np.zeros(coords.shape[0])
    for i in range(coords.shape[0]):
        idx = neighbor_idx[i, : min(i, n_neighbors)]
        if idx.size == 0:
            w[i] = rng.normal(scale=gp_sd)
        else:
            C_SS = cov(dists_sq[idx[:, None], idx]) + 1e-6 * np.eye(len(idx))
            C_iS = cov(dists_sq[i, idx])
            A = np.linalg.solve(C_SS, C_iS)
            mu = A.dot(w[idx])
            var = gp_sd**2 - A.dot(C_iS)
            w[i] = rng.normal(mu, np.sqrt(max(var, 0.0)))
    return w, ell


def test_spatial_effects():
    import jax
    from numpyro.handlers import substitute

    sd, length = 1.7, 0.25
    coords = np.array([[0.0, 0.0], [length, 0.0], [0.0, 1.0]])
    simulated, ell = simulate_spatial_effects(
        coords, gp_sd=sd, gp_l=length, rng=np.random.default_rng(0)
    )
    phi, scales = _hsgp_basis(coords, ell, sd, length)
    basis = phi * scales
    distances = np.linalg.norm(coords - coords[0], axis=1)
    expected = sd**2 * np.exp(-0.5 * (distances / length) ** 2)
    assert np.allclose(basis[0] @ basis.T, expected, atol=1e-4)

    beta = np.random.default_rng(0).normal(size=phi.shape[-1])

    def field(length):
        with substitute(data=dict(gp_sd=sd, gp_l=length, gp_beta=beta)):
            return sample_spatial_effects(coords, ell)

    assert np.allclose(simulated, field(length), atol=1e-5)
    assert np.isfinite(jax.grad(lambda l: field(l).sum())(1.0))


def test_nngp_initial_neighbors():
    # Coincident sites should agree even before there are n_neighbors predecessors.
    coords = np.ones((3, 2))
    w, _ = simulate_spatial_effects(coords, n_neighbors=2, rng=np.random.default_rng(0))
    assert np.allclose(w, w[0], atol=0.005)
