from operator import attrgetter

import jax.numpy as jnp
import numpy as np
from numpyro.diagnostics import summary
from numpyro.infer import MCMC
from scipy.stats import poisson

from biolith.utils.distributions import DEFAULT_MAX_ABUNDANCE, validate_max_abundance


def abundance_diagnostics(
    abundance, max_abundance: int, *, tail_tolerance: float = 1e-6
):
    """Check the Poisson mass excluded by abundance enumeration.

    Pass ``results.samples["abundance"]`` and the cutoff used for fitting. For each
    draw, site and species, we then compute P(N > max_abundance | lambda) and report the
    maximum tail probability, the fraction above ``tail_tolerance``, and a cutoff
    covering the largest sampled rate at that tolerance.
    """
    validate_max_abundance(max_abundance)
    if not 0 < tail_tolerance < 1 or 1 - tail_tolerance == 1:
        raise ValueError(
            "tail_tolerance must give a quantile strictly between 0 and 1."
        )
    rates = np.asarray(abundance, dtype=float)
    if rates.size == 0 or not np.all(np.isfinite(rates) & (rates >= 0)):
        raise ValueError("Expected nonempty, finite, nonnegative Poisson rates.")

    tails = poisson.sf(max_abundance, rates)
    # The upper quantile increases monotonically with the rate.
    suggested = int(poisson.isf(tail_tolerance, rates.max()))
    return dict(
        max_abundance=max_abundance,
        tail_tolerance=tail_tolerance,
        max_tail_probability=float(tails.max()),
        fraction_above_tolerance=float(np.mean(tails > tail_tolerance)),
        suggested_max_abundance=max(max_abundance, suggested),
    )


def diagnostics(
    mcmc: MCMC, exclude_deterministic=True, *, tail_tolerance: float = 1e-6
):
    """Summarize MCMC convergence and, for abundance fits, cutoff sensitivity.

    For ``nmixture`` and ``occu_rn``, the result includes the fields from
    :func:`abundance_diagnostics` even when deterministic sites are excluded from
    convergence summaries. The cutoff is taken from the keyword arguments passed to
    ``fit``, falling back to the model default.
    """
    sites = mcmc._states[mcmc._sample_field]  # type: ignore
    if isinstance(sites, dict) and exclude_deterministic:

        state_sample_field = attrgetter(mcmc._sample_field)(mcmc._last_state)
        # adapted from NumPyro's summary code
        if isinstance(state_sample_field, dict):
            sites = {
                k: v
                for k, v in mcmc._states[mcmc._sample_field].items()  # type: ignore
                if k in state_sample_field
            }

    # Compute summary statistics (includes mean, std, quantiles, R-hat, and ESS)
    summary_dict = summary(sites)

    mean_r_hat = sum([v["r_hat"].mean().item() for v in summary_dict.values()]) / len(
        summary_dict
    )
    mean_frac_eff = (
        sum([v["n_eff"].mean().item() for v in summary_dict.values()])
        / len(summary_dict)
        / (mcmc.num_samples * mcmc.num_chains)
    )

    diagnostics = mcmc.get_extra_fields()

    if diagnostics is not None and "diverging" in diagnostics:
        frac_diverging = jnp.sum(diagnostics["diverging"]).item() / (
            mcmc.num_samples * mcmc.num_chains
        )
    else:
        frac_diverging = float("nan")

    try:
        mean_beta_sd = (
            summary_dict["beta"]["std"].mean().item()
            if "beta" in summary_dict
            else float("nan")
        )
    except KeyError:
        mean_beta_sd = float("nan")
    try:
        mean_alpha_sd = (
            summary_dict["alpha"]["std"].mean().item()
            if "alpha" in summary_dict
            else float("nan")
        )
    except KeyError:
        mean_alpha_sd = float("nan")

    result = dict(
        mean_r_hat=mean_r_hat,
        mean_frac_eff=mean_frac_eff,
        frac_diverging=frac_diverging,
        mean_beta_sd=mean_beta_sd,
        mean_alpha_sd=mean_alpha_sd,
    )
    abundance = mcmc.get_samples().get("abundance")
    if abundance is not None:
        result.update(
            abundance_diagnostics(
                abundance,
                mcmc._kwargs.get("max_abundance", DEFAULT_MAX_ABUNDANCE),
                tail_tolerance=tail_tolerance,
            )
        )
    return result
