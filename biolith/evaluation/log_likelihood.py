from typing import Callable

import jax
import jax.numpy as jnp
from numpyro import handlers
from numpyro.infer import log_likelihood as numpyro_log_likelihood

from biolith.utils.data import prepare_model_args
from biolith.utils.modeling import inspect_model, prediction_mode, select_samples


def log_likelihood(
    model_fn: Callable,
    posterior_samples: dict[str, jax.Array],
    **kwargs,
) -> dict[str, jax.Array]:
    r"""Calculate the log likelihood conditional on the supplied latent states.

    Parameters
    ----------
        model_fn: The model function used to fit the data.
        posterior_samples: Raw parameter draws and all discrete states, as returned by ``sample_latent_states``. Use ``marginal_log_likelihood`` to integrate out the discrete states instead.
        **kwargs: Model arguments including the observations to score.
    Returns
    -------
        dict[str, jax.Array]: Per-draw log likelihoods keyed by observed sample site.

    Examples
    --------
    >>> from biolith.models import simulate, occu
    >>> from biolith.utils import fit, sample_latent_states
    >>> from biolith.evaluation import log_likelihood
    >>> data, _ = simulate()
    >>> results = fit(occu, **data)
    >>> draws = sample_latent_states(occu, results.mcmc, **data)
    >>> log_lik = log_likelihood(occu, draws, **data)
    """

    parallel = kwargs.pop("parallel", False)
    batch_ndims = kwargs.pop("batch_ndims", 1)
    arguments, *_ = prepare_model_args(**kwargs)
    with handlers.block(), prediction_mode(False):
        sites = inspect_model(model_fn, **arguments)
        # NumPyro substitutes by name, even at observed and deterministic sites.
        samples = select_samples(posterior_samples, sites.parameters | sites.states)
        log_lik = numpyro_log_likelihood(
            model_fn, samples, parallel=parallel, batch_ndims=batch_ndims, **arguments
        )
    return {name: log_lik[name] for name in sites.observations}


def test_log_likelihood():
    from biolith.models import occu

    data = dict(
        site_covs=jnp.zeros((1, 1)),
        obs_covs=jnp.zeros((1, 1, 3, 1)),
        obs=jnp.array([[[[1, 0, jnp.nan]]]]),
    )
    # Both draws have an occupied site, with detection probabilities 0.5 and 0.75.
    draws = dict(
        beta=jnp.zeros((2, 1, 2)),
        alpha=jnp.array([[[0.0, 0.0]], [[jnp.log(3.0), 0.0]]]),
        z=jnp.ones((2, 1, 1, 1)),
        y=jnp.zeros((2, 3, 1, 1, 1)),  # Predictions must not override observations.
    )
    log_lik = log_likelihood(occu, draws, **data)["y"]
    # Each row gives log(p), log(1 - p), and zero for the missing visit.
    expected = jnp.array(
        [[-0.69314718, -0.69314718, 0.0], [-0.28768207, -1.38629436, 0.0]]
    )
    assert log_lik.shape == (2, 3, 1, 1, 1)
    assert jnp.allclose(log_lik[:, :, 0, 0, 0], expected)
