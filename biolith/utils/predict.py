from contextlib import nullcontext
from typing import Callable

import jax
from numpyro.handlers import block, infer_config, uncondition
from numpyro.infer import MCMC, Predictive

from .data import prepare_model_args, rename_samples
from .misc import time_limit
from .modeling import inspect_model, prediction_mode, select_samples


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

    This simulates a new survey. To reconstruct latent states conditional on the original observations, use :func:`sample_latent_states`.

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

    arguments, site_covs_names, obs_covs_names = prepare_model_args(
        site_covs=site_covs,
        obs_covs=obs_covs,
        obs=obs,
        session_duration=session_duration,
        **kwargs,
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
    rng_key = jax.random.PRNGKey(random_seed)

    deadline = time_limit(timeout) if timeout is not None else nullcontext()
    with prediction_mode(True), deadline:
        samples = predictive(rng_key, **arguments)

    samples = rename_samples(samples, site_covs_names, obs_covs_names)

    return samples


def sample_latent_states(
    model_fn: Callable,
    mcmc: MCMC,
    *,
    random_seed: int = 0,
    **kwargs,
) -> dict[str, jax.Array]:
    """Draw discrete states conditional on the observed survey for each MCMC draw.

    Pass the fitted model, ``results.mcmc`` and the original model arguments, including all observations and the abundance cutoff used for fitting. Returns the raw posterior samples with the enumerated states restored.

    Examples
    --------
    >>> from biolith.models import occu, simulate
    >>> from biolith.utils import fit, sample_latent_states
    >>> data, _ = simulate()
    >>> results = fit(occu, **data)
    >>> draws = sample_latent_states(occu, results.mcmc, **data)
    """
    samples = mcmc.get_samples()
    num_draws = len(next(iter(samples.values()))) if samples else 0
    if not num_draws:
        raise ValueError("At least one posterior draw is required.")
    arguments, *_ = prepare_model_args(**kwargs)
    with block(), prediction_mode(False):
        sites = inspect_model(model_fn, **arguments)
        # Some MCMC kernels already return the discrete states.
        known = sites.states & samples.keys()
        conditioned = select_samples(samples, sites.parameters | known)
        for name in samples.keys() & sites.shapes.keys():
            actual = samples[name].shape[1:]
            expected = sites.shapes[name]
            # Derived quantities can carry leading enumeration dimensions.
            if name not in conditioned and len(actual) > len(expected):
                actual = actual[len(actual) - len(expected) :]
            if actual != expected:
                raise ValueError(
                    f"Expected {name} shape {expected} per draw, got {actual}. "
                    "Pass the original survey data and model arguments."
                )

        missing = sites.states - known
        if not missing:
            return dict(samples)

        # NumPyro can enumerate a discrete site even after substituting its posterior draw. Keep supplied states fixed while inferring the rest.
        def config(site):
            return {"enumerate": None} if site["name"] in conditioned else {}

        conditional = Predictive(
            infer_config(model_fn, config_fn=config),
            posterior_samples=conditioned,
            num_samples=num_draws,
            infer_discrete=True,
            return_sites=sorted(missing),
        )
        states = conditional(jax.random.PRNGKey(random_seed), **arguments)

    # NumPyro can drop singleton plate dimensions during discrete inference.
    restored = {
        name: states[name].reshape(num_draws, *sites.shapes[name]) for name in missing
    }
    return {**samples, **restored}
