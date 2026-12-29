import warnings
from numbers import Integral

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jax.core import Tracer
from jax.scipy.special import logsumexp
from jax.typing import ArrayLike

DEFAULT_MAX_ABUNDANCE = 100


def RightTruncatedPoisson(
    rate: ArrayLike, max_cutoff: int = DEFAULT_MAX_ABUNDANCE, factor: float | None = 3
):
    """Return a Poisson distribution conditioned on N <= max_cutoff.

    For concrete rates, ``factor`` controls the optional standard-deviation warning. The
    abundance models check the fitted Poisson tails separately.
    """
    rate = jnp.asarray(rate)
    if factor is not None:
        recommended = jnp.ceil(rate + factor * jnp.sqrt(rate)).max()
        if not isinstance(recommended, Tracer) and recommended.item() > max_cutoff:
            warnings.warn(
                f"max_cutoff={max_cutoff} may be too small for these rates. "
                f"Consider at least {recommended.item():g}.",
                stacklevel=2,
            )
    support = jnp.arange(max_cutoff + 1)
    logits = dist.Poisson(rate[..., None]).log_prob(support)
    return dist.CategoricalLogits(logits)


def sample_abundance(
    abundance: ArrayLike,
    max_abundance: int,
    observed: jnp.ndarray | None,
) -> jnp.ndarray:
    """Sum over Poisson abundances 0 through max_abundance during inference.

    The visit mask has shape (replicate, period, site, species). Forward prediction
    without observations can draw directly from the full Poisson.
    """
    if observed is None:
        return jnp.asarray(numpyro.sample("N_i", dist.Poisson(abundance)))

    proposal = RightTruncatedPoisson(abundance, max_abundance, factor=None)
    # Categorical normalizes over the finite support. Restore the original
    # Poisson mass once per observed history. An empty history integrates to 1.
    log_mass = logsumexp(proposal.logits, axis=-1)
    numpyro.factor("N_i_trunc_norm", jnp.where(observed.any(axis=0), log_mass, 0.0))
    return jnp.asarray(numpyro.sample("N_i", proposal, infer={"enumerate": "parallel"}))


def validate_max_abundance(
    max_abundance: int, counts: jnp.ndarray | None = None
) -> None:
    """Check the enumeration bound against retained N-mixture counts."""
    if (
        isinstance(max_abundance, bool)
        or not isinstance(max_abundance, Integral)
        or max_abundance < 1
    ):
        raise ValueError("max_abundance must be a positive integer.")

    if counts is None or isinstance(counts, Tracer):
        return
    peak = jnp.max(jnp.where(jnp.isfinite(counts), counts, 0), initial=0).item()
    if peak > max_abundance:
        raise ValueError(
            f"max_abundance={max_abundance} is below the largest retained "
            f"count ({peak:g}). Increase it to allow for undetected individuals."
        )
    if peak >= 0.9 * max_abundance:
        warnings.warn(
            f"The largest retained count ({peak:g}) is within 10% of "
            f"max_abundance={max_abundance}. Check sensitivity to a larger cutoff.",
            stacklevel=2,
        )
