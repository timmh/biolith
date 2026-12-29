from typing import Callable, Dict

import jax
import jax.numpy as jnp
import numpyro
from numpyro.infer import log_likelihood as numpyro_log_likelihood


def log_likelihood(
    model_fn: Callable,
    posterior_samples: Dict[str, jnp.ndarray],
    observation_keys: set = {"y", "s", "y_pc", "y_aru", "scores"},
    **kwargs,
) -> dict[str, jnp.ndarray]:
    r"""Calculate the log likelihood conditional on the supplied latent states.

    Parameters
    ----------
        model_fn: The model function used to fit the data.
        posterior_samples: A dictionary containing posterior samples from a fitted model.
        observation_keys: A set of keys that represent the observed data in the posterior samples.
        **kwargs: Additional keyword arguments passed to the log_likelihood or model function.
    Returns
    -------
        dict[str, jnp.ndarray]: The log likelihood for each sample and observation.

    Examples
    --------
    >>> from biolith.models import simulate, occu
    >>> from biolith.utils import fit
    >>> from biolith.evaluation.residuals import sample_latent_states
    >>> data, _ = simulate()
    >>> results = fit(occu, **data)
    >>> draws = sample_latent_states(occu, results.mcmc, **data)
    >>> log_lik = log_likelihood(occu, draws, **data)
    """

    # Ensure posterior_samples does not contain observed samples,
    # because otherwise NumPyro will compute the likelihood for
    # the sampled values
    posterior_samples = {
        k: v for k, v in posterior_samples.items() if k not in observation_keys
    }

    with (
        numpyro.handlers.block(),
        numpyro.handlers.seed(rng_seed=jax.random.PRNGKey(0)),
    ):
        log_lik = numpyro_log_likelihood(model_fn, posterior_samples, **kwargs)

    return log_lik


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
