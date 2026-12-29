import math
from contextlib import contextmanager
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
from numpyro import handlers

# Context manager for marking when models are being run during inference, useful for latent abundance models
prediction_mode = jax.make_user_context(default_value=False)


class ModelSites(NamedTuple):
    """Static site metadata for conditioning and marginalizing the same model."""

    parameters: set[str]
    states: set[str]
    observations: tuple[str, ...]
    shapes: dict[str, tuple[int, ...]]
    first_available_dim: int


def inspect_model(model_fn: Callable, **kwargs) -> ModelSites:
    """Identify fitted parameters, enumerated states and observed responses."""
    with handlers.block():
        prototype = handlers.trace(handlers.seed(model_fn, 0)).get_trace(**kwargs)

    parameters, states = set(), set()
    observations = []
    shapes = {}
    first_available_dim = -1
    for name, site in prototype.items():
        if site["type"] in ("sample", "deterministic"):
            shapes[name] = jnp.shape(site["value"])
        if site["type"] != "sample":
            continue
        for frame in site["cond_indep_stack"]:
            first_available_dim = min(first_available_dim, frame.dim - 1)
        if site["is_observed"]:
            # numpyro.factor contributes to marginalization, not to the
            # observation likelihood conditional on the latent states.
            if not site["infer"].get("is_auxiliary"):
                observations.append(name)
        elif site["infer"].get("enumerate") == "parallel":
            states.add(name)
        else:
            parameters.add(name)

    if not observations:
        raise ValueError("The model must have observed data.")
    return ModelSites(
        parameters, states, tuple(observations), shapes, first_available_dim
    )


def select_samples(samples: dict, names: set[str]) -> dict:
    """Substitute only requested latent sites and never fill gaps from the prior."""
    missing = names - samples.keys()
    if len(missing) > 0:
        raise ValueError(
            f"Missing posterior samples for {sorted(missing)}. "
            "Use raw MCMC samples and sample_latent_states() for enumerated states."
        )
    return {name: samples[name] for name in names}


@contextmanager
def mask_missing_obs(obs=None):
    """Context manager to mask missing observations (NaNs) in numpyro models.

    Args:
        obs: Observation array with possible NaNs representing missing data.
    """
    if obs is not None:
        with handlers.mask(mask=jnp.isfinite(obs)):
            yield
    else:
        yield


def flatten_covariates(covs: jnp.ndarray) -> tuple[jnp.ndarray, tuple[int, ...]]:
    """Flatten covariates from (n_covs, *obs_shape) to (n_obs, n_covs)."""
    if covs.ndim < 2:
        raise ValueError(f"Covariates must be at least 2D, got shape {covs.shape}.")
    obs_shape = covs.shape[1:]
    covs_flat = covs.reshape(covs.shape[0], -1).T
    return covs_flat, obs_shape


def reshape_predictions(preds: jnp.ndarray, obs_shape: tuple[int, ...]) -> jnp.ndarray:
    """Reshape predictions from (n_obs, *batch_shape) back to (*obs_shape,
    *batch_shape)."""
    batch_shape = preds.shape[1:] if preds.ndim > 1 else ()
    if preds.shape[0] != math.prod(obs_shape):
        raise ValueError(
            f"Prediction length {preds.shape[0]} does not match obs_shape {obs_shape}."
        )
    return preds.reshape(obs_shape + batch_shape)
