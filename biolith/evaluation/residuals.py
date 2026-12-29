from typing import Callable

import jax
import jax.numpy as jnp
from numpyro.infer import MCMC, Predictive

from biolith.utils.data import prepare_data


def sample_latent_states(
    model_fn: Callable,
    mcmc: MCMC,
    *,
    obs: jax.Array,
    random_seed: int = 0,
    **kwargs,
) -> dict[str, jax.Array]:
    """Sample occupancy states conditional on the original detection histories.

    Pass the fitted model, ``results.mcmc`` and the model arguments used for fitting,
    including the four-dimensional ``obs`` array. The returned dictionary pairs each
    posterior draw with one draw of ``z`` in (draw, period, site, species) order.
    """
    if obs is None or obs.ndim != 4:
        raise ValueError("Expected obs with shape (species, site, period, replicate).")

    samples = mcmc.get_samples()
    if "psi" not in samples:
        raise ValueError("Expected an occupancy model with posterior draws of psi.")
    n_species, n_sites, n_periods, _ = obs.shape
    if samples["psi"].shape[1:] != (n_sites, n_species):
        raise ValueError("The sites and species in obs must match the fitted model.")

    # Keep obs in the model so inference conditions z on every observed visit.
    conditional = Predictive(
        model_fn, posterior_samples=samples, infer_discrete=True, return_sites=("z",)
    )
    z = conditional(jax.random.PRNGKey(random_seed), obs=obs, **kwargs)["z"]

    # NumPyro can drop singleton plate dimensions during discrete inference.
    z = z.reshape(samples["psi"].shape[0], n_periods, n_sites, n_species)
    return {**samples, "z": z}


def residuals(
    model_fn: Callable,
    mcmc: MCMC,
    *,
    site_covs,
    obs_covs,
    obs,
    random_seed: int = 0,
    **kwargs,
) -> tuple[jax.Array, jax.Array]:
    r"""Calculate occupancy and detection residuals for a Bernoulli occupancy fit.

    For each posterior draw, sample the occupancy state conditional on the observed history. Following Wright et al. (2019), the residuals are

    .. math::
        o_i^{(q)} = z_i^{(q)} - \psi_i^{(q)}

    .. math::
        d_{ij}^{(q)} = y_{ij} - p_{ij}^{(q)} \quad \text{conditional on} \quad z_i^{(q)} = 1.

    Here :math:`p_{ij}^{(q)}` is the probability of an observed detection at an occupied site, including any constant false-positive probability.

    Parameters
    ----------
    model_fn : callable
        The fitted Bernoulli occupancy model, e.g. ``occu``.
    mcmc : MCMC
        The sampler returned as ``results.mcmc`` by ``fit``.
    site_covs, obs_covs, obs : array-like
        Original covariates and observations in the same order used for fitting.
    random_seed : int
        Seed for the conditional occupancy draws.
    **kwargs
        Pass the same model options used for fitting, including any spatial,
        random-effect and false-positive settings.

    Returns
    -------
    occupancy_residuals : jax.Array
        Shape (draw, period, site, species).
    detection_residuals : jax.Array
        Shape (draw, species, site, period, replicate). Unoccupied draws and
        visits excluded from the fit have NaN residuals.

    References
    ----------
    Wright, W. J., K. M. Irvine, and M. D. Higgs. 2019. Identifying occupancy
    model inadequacies: can residuals separately assess detection and presence?
    Ecology 100(6):e02703. 10.1002/ecy.2703

    Examples
    --------
    >>> from biolith.models import simulate, occu
    >>> from biolith.utils import fit
    >>> from biolith.evaluation import residuals
    >>> data, _ = simulate()
    >>> results = fit(occu, **data)
    >>> occ_res, det_res = residuals(occu, results.mcmc, **data)
    """
    site_covs, obs_covs, obs, *_ = prepare_data(site_covs, obs_covs, obs)
    if site_covs is None or obs_covs is None or obs is None:
        raise ValueError("Residuals require the original site_covs, obs_covs and obs.")
    samples = sample_latent_states(
        model_fn,
        mcmc,
        site_covs=site_covs,
        obs_covs=obs_covs,
        obs=obs,
        random_seed=random_seed,
        **kwargs,
    )
    if "prob_detection" not in samples:
        raise ValueError("Expected a Bernoulli occupancy fit with prob_detection.")

    z = samples["z"]
    # psi is shared across periods. Keep the draw axis aligned with z.
    occupancy_residuals = z - samples["psi"][:, None, :, :]

    p = samples["prob_detection"]
    if p.shape[1:] != obs.shape[::-1]:
        raise ValueError("The observation dimensions must match the fitted model.")
    if "prob_fp_constant" in samples:
        fp = samples["prob_fp_constant"][:, None, None, None, None]
        p = p + (1 - p) * fp

    # Exclude the same visits as the occupancy model.
    obs_mask = (
        jnp.isnan(obs_covs).any(axis=-1)
        | jnp.isnan(site_covs).any(axis=-1)[:, None, None]
    )
    y = jnp.where(obs_mask[None, ...], jnp.nan, obs).transpose(3, 2, 1, 0)
    detection_residuals = jnp.where(
        (z[:, None, ...] == 1) & jnp.isfinite(y), y - p, jnp.nan
    )
    return occupancy_residuals, detection_residuals.transpose(0, 4, 3, 2, 1)


def test_residuals():
    from biolith.models import occu
    from biolith.utils import fit

    data = dict(
        site_covs=jnp.array([[0.0], [0.0], [jnp.nan], [0.0]]),
        obs_covs=jnp.zeros((4, 1, 3, 1)).at[3, 0, 0, 0].set(jnp.nan),
        obs=jnp.array([[[[1, 0, jnp.nan]], [[0, 0, 0]], [[1, 0, 0]], [[1, 0, 0]]]]),
    )
    n = 2048
    results = fit(occu, **data, num_chains=1, num_warmup=100, num_samples=n)
    occ, det = residuals(occu, results.mcmc, random_seed=7, **data)
    assert occ.shape == (n, 1, 4, 1)
    assert det.shape == (n, 1, 4, 1, 3)

    psi = results.samples["psi"][:, :, 0]
    p = results.samples["prob_detection"][:, 0, 0, :, 0]
    z = occ[:, 0, :, 0] + psi
    assert jnp.all(z[:, 0] == 1)

    q = (1 - p[:, 1:]) ** jnp.array([3, 0, 2])
    expected = psi[:, 1:] * q / (1 - psi[:, 1:] + psi[:, 1:] * q)
    assert jnp.allclose(z[:, 1:].mean(0), expected.mean(0), atol=0.05)

    assert jnp.allclose(det[:, 0, 0, 0, :2], jnp.array([1, 0]) - p[:, 0, None])
    assert jnp.isnan(det[:, 0, 0, 0, 2]).all()
    assert jnp.array_equal(jnp.isfinite(det[:, 0, 1, 0, 0]), z[:, 1] == 1)
    assert jnp.isnan(det[:, 0, 2]).all()
    assert jnp.isnan(det[:, 0, 3, 0, 0]).all()
