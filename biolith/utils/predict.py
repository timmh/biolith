from contextlib import nullcontext
from typing import Callable

import jax
from numpyro.handlers import uncondition
from numpyro.infer import Predictive

from .data import prepare_data, rename_samples
from .misc import time_limit
from .modeling import prediction_mode


def predict(
    model_fn: Callable,
    mcmc,
    site_covs=None,
    obs_covs=None,
    obs=None,
    session_duration=None,
    num_samples: int = 1000,
    random_seed: int = 0,
    infer_discrete: bool = False,
    timeout: int | None = None,
    **kwargs,
) -> dict:
    """Generate posterior predictive samples using a fitted model.

    Parameters
    ----------
    model_fn:
        The model function used for inference.
    mcmc:
        An ``MCMC`` object returned by :func:`fit`.
    site_covs:
        Array or Pandas DataFrame containing site-level covariates.
    obs_covs:
        Array or Pandas DataFrame containing observation-level covariates.
    obs:
        Array or Pandas DataFrame containing the observed data. Only used for inferring shapes for inference.
    session_duration:
        Array or Pandas DataFrame containing the session duration for each observation.
    num_samples:
        Number of predictive draws to generate.
    random_seed:
        Seed used for the random number generator.
    infer_discrete:
        Whether to return only discrete variables. The abundance models draw ``N_i`` from the full Poisson distribution even when a cutoff was used for fitting.
    timeout:
        Optional timeout (in seconds) for the prediction step.
    **kwargs:
        Additional keyword arguments passed to ``model_fn``.

    Returns
    -------
    dict
        Dictionary of posterior predictive samples.

    Examples
    --------
    >>> from biolith.models import simulate, occu
    >>> from biolith.utils import fit, predict
    >>> data, _ = simulate()
    >>> results = fit(occu, **data, num_samples=10, num_warmup=10, num_chains=1)
    >>> preds = predict(occu, results.mcmc, **data, num_samples=10)
    """

    site_covs, obs_covs, obs, session_duration, site_covs_names, obs_covs_names = (
        prepare_data(site_covs, obs_covs, obs, session_duration)
    )

    return_sites = None
    if infer_discrete:
        from biolith.models import nmixture, occu, occu_comb, occu_cop, occu_cs, occu_rn

        # Filter forward draws for all built-in models. Enumeration would
        # retain missing-visit masks and cannot handle unbounded counts.
        return_sites = {
            occu: ("z", "y"),
            nmixture: ("N_i", "y"),
            occu_rn: ("N_i", "y"),
            occu_cop: ("z", "y"),
            occu_cs: ("z", "f"),
            occu_comb: ("z", "y_pc", "y_aru"),
        }.get(model_fn)
        if return_sites is not None:
            infer_discrete = False

    predictive = Predictive(
        uncondition(model_fn),
        posterior_samples=mcmc.get_samples(),
        num_samples=num_samples,
        infer_discrete=infer_discrete,
        return_sites=return_sites,
    )
    arguments = dict(
        site_covs=site_covs,
        obs_covs=obs_covs,
        obs=obs,
        session_duration=session_duration,
    )
    valid_arguments = {k: v for k, v in arguments.items() if v is not None}
    rng_key = jax.random.PRNGKey(random_seed)

    deadline = time_limit(timeout) if timeout is not None else nullcontext()
    with prediction_mode(True), deadline:
        samples = predictive(rng_key, **valid_arguments, **kwargs)

    samples = rename_samples(samples, site_covs_names, obs_covs_names)

    return samples
