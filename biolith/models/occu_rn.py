from typing import Optional, Type

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.distributions.util import log1mexp
from numpyro.util import not_jax_tracer

from biolith.regression import AbstractRegression, LinearRegression
from biolith.utils.distributions import RightTruncatedPoisson
from biolith.utils.modeling import flatten_covariates, reshape_predictions
from biolith.utils.spatial import sample_spatial_effects, simulate_spatial_effects


def occu_rn(
    site_covs: jnp.ndarray,
    obs_covs: jnp.ndarray,
    coords: Optional[jnp.ndarray] = None,
    ell: float = 1.0,
    false_positives_constant: bool = False,
    max_abundance: int = 100,
    obs: Optional[jnp.ndarray] = None,
    n_species: int = 1,
    prior_beta: dist.Distribution = dist.Normal(),
    prior_alpha: dist.Distribution = dist.Normal(),
    regressor_abu: Type[AbstractRegression] = LinearRegression,
    regressor_det: Type[AbstractRegression] = LinearRegression,
    prior_prob_fp_constant: dist.Distribution = dist.Beta(2, 5),
    prior_gp_sd: dist.Distribution = dist.HalfNormal(1.0),
    prior_gp_length: dist.Distribution = dist.HalfNormal(1.0),
    site_random_effects: bool = False,
    obs_random_effects: bool = False,
    prior_site_re_sd: dist.Distribution = dist.HalfNormal(1.0),
    prior_obs_re_sd: dist.Distribution = dist.HalfNormal(1.0),
) -> None:
    """Occupancy model inspired by Royle and Nichols (2003), relating observations to
    the number of individuals present at a site.

    References
    ----------
        - Royle, J. A. and Nichols, J. D. (2003) Estimating Abundance from Repeated Presence-Absence Data or Point Counts. Ecology, 84(3) pp. 777–790.

    Parameters
    ----------
    site_covs : jnp.ndarray
        An array of site-level covariates of shape (n_sites, n_site_covs).
    obs_covs : jnp.ndarray
        An array of observation-level covariates of shape
        (n_sites, n_periods, n_replicates, n_obs_covs).
    coords : jnp.ndarray, optional
        Site coordinates for the spatial effect, typically of shape (n_sites, 2).
    ell : float
        Half-width of the spatial approximation domain, which must contain coords.
    false_positives_constant : bool
        Flag indicating whether to model a constant false positive rate.
    max_abundance : int
        Maximum abundance cutoff for the Poisson distribution.
    obs : jnp.ndarray, optional
        Observation matrix of shape (n_species, n_sites, n_periods, n_replicates) or None.
    n_species : int
        Number of species. Used when ``obs`` is None.
    prior_beta : numpyro.distributions.Distribution
        Prior distribution for the site-level regression coefficients.
    prior_alpha : numpyro.distributions.Distribution
        Prior distribution for the observation-level regression coefficients.
    regressor_abu : Type[AbstractRegression]
        Class for the abundance regression model, defaults to LinearRegression.
    regressor_det : Type[AbstractRegression]
        Class for the detection regression model, defaults to LinearRegression.
    prior_prob_fp_constant : numpyro.distributions.Distribution
        Prior distribution for the constant false positive rate.
    prior_gp_sd : numpyro.distributions.Distribution
        Prior distribution for the spatial standard deviation.
    prior_gp_length : numpyro.distributions.Distribution
        Prior distribution for the spatial kernel length scale.
    site_random_effects : bool
        Flag indicating whether to include site-level random effects.
    obs_random_effects : bool
        Flag indicating whether to include observation-level random effects.
    prior_site_re_sd : dist.Distribution
        Prior distribution for the site-level random effect standard deviation.
    prior_obs_re_sd : dist.Distribution
        Prior distribution for the observation-level random effect standard deviation.

    Examples
    --------
    >>> from biolith.models import occu_rn, simulate_rn
    >>> from biolith.utils import fit
    >>> data, _ = simulate_rn()
    >>> results = fit(occu_rn, **data)
    >>> print(results.samples['abundance'].mean())
    """

    # Check input data
    assert (
        obs is None or obs.ndim == 4
    ), "obs must be None or of shape (n_species, n_sites, n_periods, n_replicates)"
    assert site_covs.ndim == 2, "site_covs must be (n_sites, n_site_covs)"
    assert (
        obs_covs.ndim == 4
    ), "obs_covs must be (n_sites, n_periods, n_replicates, n_obs_covs)"

    n_sites = site_covs.shape[0]
    n_periods = obs_covs.shape[1]
    n_replicates = obs_covs.shape[2]
    n_site_covs = site_covs.shape[1]
    n_obs_covs = obs_covs.shape[3]
    if obs is not None:
        n_species = obs.shape[0]

    # Mask observations where covariates are missing
    obs_mask = (
        jnp.isnan(obs_covs).any(axis=-1)
        | jnp.isnan(site_covs).any(axis=-1)[:, None, None]
    )
    obs = jnp.where(obs_mask[None, ...], jnp.nan, obs) if obs is not None else None
    obs_covs = jnp.nan_to_num(obs_covs)
    site_covs = jnp.nan_to_num(site_covs)

    # Priors
    # Model false positive rate for both occupied and unoccupied sites
    prob_fp_constant = (
        numpyro.sample("prob_fp_constant", prior_prob_fp_constant)
        if false_positives_constant
        else 0
    )

    if coords is not None:
        w = sample_spatial_effects(
            coords,
            ell=ell,
            prior_gp_sd=prior_gp_sd,
            prior_gp_length=prior_gp_length,
        )
    else:
        w = jnp.zeros(n_sites)

    # Random effects standard deviations (sampled before plates)
    if site_random_effects:
        site_re_sd = numpyro.sample("site_re_sd", prior_site_re_sd)
    if obs_random_effects:
        obs_re_sd = numpyro.sample("obs_re_sd", prior_obs_re_sd)

    # Transpose in order to fit NumPyro's plate structure
    site_covs = site_covs.transpose((1, 0))
    obs_covs = obs_covs.transpose((3, 2, 1, 0))
    # Categorical requires integer indices. Keep the original mask for both
    # NumPyro and the history scorer before replacing missing values with zero.
    observed = True
    if obs is not None:
        obs = obs.transpose((3, 2, 1, 0))
        observed = jnp.isfinite(obs)
        obs = jnp.where(observed, obs, 0)
        if not_jax_tracer(obs) and not jnp.all((obs == 0) | (obs == 1)):
            raise ValueError("Detections must be 0, 1 or missing.")
        obs = obs.astype(jnp.int32)
    site_covs_flat, site_shape = flatten_covariates(site_covs)
    obs_covs_flat, obs_shape = flatten_covariates(obs_covs)

    with numpyro.plate("species", n_species, dim=-1):

        # Abundance and detection regression models
        reg_abu = regressor_abu("beta", n_site_covs, prior=prior_beta)
        reg_det = regressor_det("alpha", n_obs_covs, prior=prior_alpha)

        with numpyro.plate("site", n_sites, dim=-2):

            # Site-level random effects
            if site_random_effects:
                site_re_abu = numpyro.sample("site_re_abu", dist.Normal(0, site_re_sd))  # type: ignore
                site_re_det = numpyro.sample("site_re_det", dist.Normal(0, site_re_sd))  # type: ignore
            else:
                site_re_abu = 0.0
                site_re_det = 0.0

            abu_linear = (
                reshape_predictions(reg_abu(site_covs_flat), site_shape)
                + w[:, None]
                + site_re_abu
            )

            with numpyro.plate("period", n_periods, dim=-3):

                # Abundance process (note: this model uses abundance instead of occupancy)
                abundance = numpyro.deterministic("abundance", jnp.exp(abu_linear))

                N_i = numpyro.sample(
                    "N_i",
                    RightTruncatedPoisson(abundance, max_cutoff=max_abundance),  # type: ignore
                    infer={"enumerate": "parallel"},
                )

                with numpyro.plate("replicate", n_replicates, dim=-4):

                    # Observation-level random effects
                    if obs_random_effects:
                        obs_re = numpyro.sample("obs_re", dist.Normal(0, obs_re_sd))  # type: ignore
                    else:
                        obs_re = 0.0

                    # Detection process
                    det_linear = (
                        reshape_predictions(reg_det(obs_covs_flat), obs_shape)
                        + site_re_det
                        + obs_re
                    )
                    numpyro.deterministic("prob_detection", jax.nn.sigmoid(det_linear))

                    log_miss = N_i * jax.nn.log_sigmoid(-det_linear) + jnp.log1p(
                        jnp.negative(prob_fp_constant)
                    )
                    # Avoid the singular derivative of log1mexp at zero.
                    # With N=0 and no false positives, log(N) gives -inf.
                    # If r underflows, P(detection) is N * r to working precision.
                    zero = log_miss == 0
                    log_hit = jnp.where(
                        zero,
                        jnp.log(N_i) + jax.nn.log_sigmoid(det_linear),
                        log1mexp(jnp.where(zero, -1.0, log_miss)),
                    )
                    logits = jnp.stack((log_miss, log_hit), axis=-1)

                    with numpyro.handlers.mask(mask=observed):
                        numpyro.sample(
                            "y",
                            # An impossible detection requires a -inf logit.
                            dist.CategoricalLogits(logits, validate_args=False),
                            obs=obs,
                            infer={"observed_mask": observed},
                        )


def simulate_rn(
    n_site_covs: int = 1,
    n_obs_covs: int = 1,
    n_sites: int = 100,
    n_periods: int = 1,
    n_species: int = 1,
    deployment_days_per_site: int = 365,
    session_duration: int = 7,
    prob_fp: float = 0.0,
    simulate_missing: bool = False,
    min_occupancy: float = 0.25,
    max_occupancy: float = 0.75,
    min_observation_rate: float = 0.1,
    max_observation_rate: float = 0.5,
    random_seed: int = 0,
    spatial: bool = False,
    gp_sd: float = 1.0,
    gp_l: float = 0.2,
) -> tuple[dict, dict]:
    """Simulate data for :func:`occu_rn`.

    Returns ``(data, true_params)`` for :func:`fit`.

    Examples
    --------
    >>> from biolith.models import simulate_rn
    >>> data, params = simulate_rn()
    >>> sorted(data.keys())
    ['coords', 'ell', 'obs', 'obs_covs', 'site_covs']
    """

    # Initialize random number generator
    rng = np.random.default_rng(random_seed)
    if spatial:
        coords = rng.uniform(0, 1, size=(n_sites, 2))
    else:
        coords = None

    # Make sure occupancy and detection are not too close to 0 or 1
    N_i = None
    while (
        N_i is None
        or (N_i > 0).mean() < min_occupancy
        or (N_i > 0).mean() > max_occupancy
        or np.mean(obs[np.isfinite(obs)]) < min_observation_rate
        or np.mean(obs[np.isfinite(obs)]) > max_observation_rate
    ):

        # Generate intercept and slopes
        beta = rng.normal(
            size=(n_species, n_site_covs + 1)
        )  # intercept and slopes for occupancy logistic regression
        alpha = rng.normal(
            size=(n_species, n_obs_covs + 1)
        )  # intercept and slopes for detection logistic regression

        # Generate occupancy and site-level covariates
        site_covs = rng.normal(size=(n_sites, n_site_covs))

        if spatial and coords is not None:
            w, ell = simulate_spatial_effects(coords, gp_sd=gp_sd, gp_l=gp_l, rng=rng)
        else:
            w, ell = np.zeros(n_sites), 0.0
        abundance = np.exp(
            beta[:, 0][:, None]
            + np.tensordot(beta[:, 1:], site_covs, axes=([1], [1]))
            + w[None, :]
        )
        N_i = rng.poisson(
            abundance[:, None, :], size=(n_species, n_periods, n_sites)
        )  # matrix of latent abundance for each site and period

        # Generate detection data
        n_replicates = round(deployment_days_per_site / session_duration)

        # Create matrix of detection covariates
        obs_covs = rng.normal(size=(n_sites, n_periods, n_replicates, n_obs_covs))
        r_it = 1 / (
            1
            + np.exp(
                -(
                    alpha[:, 0][:, None, None, None]
                    + np.tensordot(alpha[:, 1:], obs_covs, axes=([1], [3]))
                )
            )
        )

        # Create matrix of detections
        obs = np.zeros((n_species, n_sites, n_periods, n_replicates))

        # According to the Royle model in unmarked, false positives are generated only if the site is unoccupied
        # Note this is different than how we think about false positives being a random occurrence per image.
        # For now, this is generating positive/negative per time period, which is different than per image.
        N_i_site = N_i.transpose(0, 2, 1)
        p_it = 1.0 - (1.0 - r_it) ** N_i_site[..., None]
        obs = rng.binomial(
            n=1,
            p=1 - (1 - p_it) * (1 - prob_fp),
            size=(n_species, n_sites, n_periods, n_replicates),
        )

        # Convert counts into observed occupancy
        obs = (obs >= 1) * 1.0

        if simulate_missing:
            # Simulate missing data:
            obs[rng.choice([True, False], size=obs.shape, p=[0.2, 0.8])] = np.nan
            obs_covs[rng.choice([True, False], size=obs_covs.shape, p=[0.05, 0.95])] = (
                np.nan
            )
            site_covs[
                rng.choice([True, False], size=site_covs.shape, p=[0.05, 0.95])
            ] = np.nan

    print(f"True occupancy: {np.mean(N_i > 0):.4f}")
    print(f"True abundance: {np.mean(abundance):.4f}")
    print(
        f"Proportion of timesteps with observation: {np.mean(obs[np.isfinite(obs)]):.4f}"
    )

    return dict(
        site_covs=site_covs,
        obs_covs=obs_covs,
        obs=obs,
        coords=coords,
        ell=ell,
    ), dict(
        abundance=abundance,
        beta=beta,
        alpha=alpha,
        w=w,
        gp_sd=gp_sd,
        gp_l=gp_l,
    )


def test_occu():
    data, true_params = simulate_rn(simulate_missing=True)

    from biolith.utils import fit

    results = fit(occu_rn, **data, timeout=600)

    assert np.allclose(
        results.samples["abundance"].mean(),
        true_params["abundance"].mean(),
        rtol=0.1,
    )
    assert np.allclose(
        [
            results.samples[k].mean()
            for k in [f"cov_state_{i}" for i in range(true_params["beta"].shape[1])]
        ],
        true_params["beta"].mean(axis=0),
        atol=0.5,
    )
    assert np.allclose(
        [
            results.samples[k].mean()
            for k in [f"cov_det_{i}" for i in range(true_params["alpha"].shape[1])]
        ],
        true_params["alpha"].mean(axis=0),
        atol=0.5,
    )


def test_occu_multi_season():
    data, true_params = simulate_rn(simulate_missing=True, n_periods=3)

    from biolith.utils import fit

    results = fit(
        occu_rn,
        **data,
        num_chains=1,
        num_samples=300,
        num_warmup=300,
        timeout=600,
    )

    assert np.allclose(
        results.samples["abundance"].mean(),
        true_params["abundance"].mean(),
        rtol=0.2,
    )


def test_occu_multi_species():
    data, _ = simulate_rn(simulate_missing=True, n_species=2, n_sites=30)

    from biolith.utils import fit

    results = fit(occu_rn, **data, num_chains=1, num_samples=200, timeout=600)

    assert results.samples["abundance"].shape[-1] == 2


def test_occu_spatial():
    from numpyro.infer.initialization import init_to_mean

    from biolith.utils import fit

    # Spread the 52 visits across four independent abundance draws per site.
    # Moderate spatial variation keeps high-count sites from dominating the mean.
    data, true_params = simulate_rn(
        simulate_missing=True,
        spatial=True,
        gp_sd=0.5,
        n_periods=4,
        deployment_days_per_site=91,
    )
    # Keep enumeration small while covering the upper tail of every site's count.
    max_abundance = 20
    peak = true_params["abundance"].max()
    assert peak + 5 * np.sqrt(peak) < max_abundance
    results = fit(
        occu_rn,
        **data,
        max_abundance=max_abundance,
        # Put 95% of length scales within the width of the simulated unit square.
        prior_gp_length=dist.HalfNormal(0.5),
        num_chains=1,
        num_warmup=200,
        num_samples=200,
        init_strategy=init_to_mean,
        timeout=600,
    )

    assert np.allclose(
        results.samples["abundance"].mean(),
        true_params["abundance"].mean(),
        rtol=0.1,
    )
    assert np.allclose(results.samples["gp_sd"].mean(), true_params["gp_sd"], atol=1.0)
    assert np.allclose(results.samples["gp_l"].mean(), true_params["gp_l"], atol=0.5)


def test_site_random_effects():
    data, true_params = simulate_rn(simulate_missing=True)

    from biolith.utils import fit

    results = fit(
        occu_rn,
        **data,
        site_random_effects=True,
        num_chains=1,
        num_samples=500,
        timeout=600,
    )

    assert "site_re_sd" in results.samples
    assert "site_re_abu" in results.samples
    assert "site_re_det" in results.samples
    assert results.samples["site_re_sd"].mean() > 0
    assert np.allclose(
        results.samples["abundance"].mean(),
        true_params["abundance"].mean(),
        rtol=0.2,
    )


def test_obs_random_effects():
    data, true_params = simulate_rn(simulate_missing=True)

    from biolith.utils import fit

    results = fit(
        occu_rn,
        **data,
        obs_random_effects=True,
        num_chains=1,
        num_samples=500,
        timeout=600,
    )

    assert "obs_re_sd" in results.samples
    assert "obs_re" in results.samples
    assert results.samples["obs_re_sd"].mean() > 0
    assert np.allclose(
        results.samples["abundance"].mean(),
        true_params["abundance"].mean(),
        rtol=0.2,
    )


def test_combined_random_effects():
    data, _ = simulate_rn(simulate_missing=True)

    from biolith.utils import fit

    # this is relatively slow, so we use fewer samples and don't test recovering the true params
    results = fit(
        occu_rn,
        **data,
        site_random_effects=True,
        obs_random_effects=True,
        num_chains=1,
        num_warmup=10,
        num_samples=10,
        timeout=600,
    )

    assert "site_re_sd" in results.samples
    assert "site_re_abu" in results.samples
    assert "site_re_det" in results.samples
    assert "obs_re_sd" in results.samples
    assert "obs_re" in results.samples
