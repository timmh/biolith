from typing import Callable

import funsor
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from funsor.sum_product import sum_product
from jax.scipy.special import logsumexp
from numpyro import handlers
from numpyro.contrib.funsor import enum, plate_to_enum_plate, trace


def _pack(value, dims):
    # NumPyro omits all size-one axes from the dimension map.
    return funsor.to_funsor(value if dims else value.squeeze(), funsor.Real, dims)


def _log_prob(site):
    fn, value = site["fn"], site["value"]
    log_prob = fn.log_prob(value)
    if isinstance(getattr(fn, "base_dist", fn), dist.Poisson):
        # At rate zero NumPyro may evaluate 0 * log(0). Preserve masked entries.
        point_mass = jnp.where(value == fn.mean, 0.0, -jnp.inf)
        log_prob = jnp.where((fn.variance == 0) & (log_prob != 0), point_mass, log_prob)
    if site["scale"] is not None:
        log_prob = log_prob * site["scale"]
    return log_prob


def _marginalize(model_trace, parameters, pointwise_plates):
    """Contract observation and discrete latent factors, keeping history plates."""
    factors = []
    observations = []
    latent = set()
    auxiliary_plates = set()
    sizes = {}
    for name, site in model_trace.items():
        if site["type"] != "sample" or name in parameters:
            continue
        dims = site["infer"]["dim_to_name"]
        if not site["is_observed"]:
            latent.add(name)
        elif site["infer"].get("is_auxiliary"):
            auxiliary_plates.update(frame.name for frame in site["cond_indep_stack"])
        else:
            # Biolith masks missing observations and covariates with NaN.Integer observations use the mask explicitly.
            observed = site["infer"].get("observed_mask", jnp.isfinite(site["value"]))
            observations.append(_pack(observed, dims))

        for frame in site["cond_indep_stack"]:
            sizes[frame.name] = frame.size
        factors.append(_pack(_log_prob(site), dims))

    if not observations:
        raise ValueError("The model must have observed data.")
    plates = frozenset(sizes)
    if unknown := set(pointwise_plates) - plates:
        raise ValueError(f"Unknown pointwise plates {sorted(unknown)}.")
    # Keep local normalizers until empty histories have been masked, even
    # when several histories will be scored together (e.g. per site).
    extra = auxiliary_plates.difference(pointwise_plates)
    keep = (*pointwise_plates, *sorted(extra))
    reduce_plates = plates.difference(keep)

    # Plate membership determines the order of summing independent log
    # likelihoods (add) and marginalizing discrete states (logaddexp).
    result = sum_product(
        funsor.ops.logaddexp,
        funsor.ops.add,
        factors,
        eliminate=frozenset(latent) | reduce_plates,
        plates=plates,
    )
    counts = sum_product(
        funsor.ops.add,
        funsor.ops.add,
        observations,
        eliminate=reduce_plates,
        plates=plates,
    )

    def unpack(factor):
        # Restore singleton dimensions in the requested order.
        order = tuple(p for p in keep if p in factor.inputs)
        shape = tuple(sizes[p] for p in keep)
        return factor.align(order).data.reshape(shape)

    history = jnp.where(unpack(counts) > 0, unpack(result), 0.0)
    return history.sum(axis=tuple(range(len(pointwise_plates), len(keep))))


def marginal_log_likelihood(
    model_fn: Callable,
    posterior_samples: dict[str, jax.Array],
    *,
    pointwise_plates: tuple[str, ...] | None = ("species", "site", "period"),
    **kwargs,
) -> jax.Array:
    """Compute each history's log likelihood with discrete states integrated out.

    Pass raw draws from ``results.mcmc.get_samples()`` and the model arguments including
    observations. The model recomputes deterministic quantities and integrates out sites
    marked ``infer={"enumerate": "parallel"}``. All other sampled parameters (including
    random effects) are held at their posterior draws. Observations and
    ``numpyro.factor`` terms contribute to the likelihood.

    The result has shape ``(draw, species, site, period)`` by default. Set
    ``pointwise_plates=("site",)`` to score all species and periods at a site jointly.
    Set ``pointwise_plates=None`` to score individual visits and flatten all observation
    streams into a single axis. Missing observations contribute zero.
    """

    def score_draw(draw):
        # Only static metadata from this prototype is used during JAX tracing.
        prototype = handlers.trace(handlers.seed(model_fn, 0)).get_trace(**kwargs)
        plate_dims = [
            frame.dim
            for site in prototype.values()
            if site["type"] == "sample"
            for frame in site["cond_indep_stack"]
        ]
        parameters = {
            name
            for name, site in prototype.items()
            if site["type"] == "sample"
            and not site["is_observed"]
            and site["infer"].get("enumerate") != "parallel"
        }
        if missing := parameters - draw.keys():
            raise ValueError(
                f"Missing posterior parameters {sorted(missing)}. "
                "Pass results.mcmc.get_samples() and the observed data."
            )
        model = handlers.substitute(model_fn, {name: draw[name] for name in parameters})
        with plate_to_enum_plate():
            enumerated = enum(model, first_available_dim=min(plate_dims, default=0) - 1)
            model_trace = trace(enumerated).get_trace(**kwargs)
        if pointwise_plates is not None:
            return _marginalize(model_trace, parameters, pointwise_plates)

        # Each stream can have its own replicate plate. Marginalize each
        # separately so observations from different streams are never paired.
        observations = {
            name: site
            for name, site in model_trace.items()
            if site["type"] == "sample"
            and site["is_observed"]
            and not site["infer"].get("is_auxiliary")
        }
        if not observations:
            raise ValueError("The model must have observed data.")
        shared = {k: v for k, v in model_trace.items() if k not in observations}
        visits = []
        for name, site in observations.items():
            plates = tuple(f.name for f in reversed(site["cond_indep_stack"]))
            log_lik = _marginalize({**shared, name: site}, parameters, plates)
            visits.append(log_lik.ravel())
        return jnp.concatenate(visits)

    if not posterior_samples or not len(next(iter(posterior_samples.values()))):
        raise ValueError("At least one posterior draw is required.")

    # Bound memory even for large enumerated supports such as abundance.
    with handlers.block():
        return jax.lax.map(score_draw, posterior_samples)


def _lppd_from_log_likelihood(log_lik: jax.Array) -> float:
    """Sum log posterior mean likelihoods over detection histories."""
    return (logsumexp(log_lik, axis=0) - jnp.log(log_lik.shape[0])).sum().item()


def lppd(
    model_fn: Callable, posterior_samples: dict[str, jax.Array], **kwargs
) -> float:
    r"""Calculates the log pointwise predictive density (lppd) for a fitted model.

    The lppd is calculated as:

    .. math::
        \text{lppd} = \sum_{i=1}^{n} \log\left(\frac{1}{Q} \sum_{q=1}^{Q} p(y_i | \theta^{(q)})\right)

    where :math:`n` is the number of detection histories, :math:`Q` is the number of posterior samples,
    :math:`y_i` is the observed detection history across :math:`J_i` visits,
    and :math:`\theta^{(q)}` represents the model parameters in posterior sample :math:`q`.

    Each species, site and period contributes one detection
    history by default. :func:`marginal_log_likelihood` integrates out the
    discrete states marked for enumeration in the model before averaging
    the history likelihoods over posterior draws.

    Parameters
    ----------
        model_fn: The model function used to fit the data.
        posterior_samples: Raw parameter draws from ``results.mcmc.get_samples()``.
        **kwargs: Model arguments including observations. Pass ``pointwise_plates``
            to change which observations are scored together.
    Returns
    -------
        float: The log pointwise predictive density (lppd) value.

    Examples
    --------
    >>> from biolith.models import simulate, occu
    >>> from biolith.utils import fit
    >>> from biolith.evaluation import lppd
    >>> data, _ = simulate()
    >>> results = fit(occu, **data)
    >>> score = lppd(occu, results.mcmc.get_samples(), **data)
    """

    log_lik = marginal_log_likelihood(model_fn, posterior_samples, **kwargs)
    return _lppd_from_log_likelihood(log_lik)


def test_lppd():
    from biolith.models import occu

    data = dict(
        site_covs=jnp.zeros((2, 1)),
        obs_covs=jnp.zeros((2, 2, 2, 1)).at[1, 1].set(jnp.nan),
        obs=jnp.array([[[[1, 0], [0, jnp.nan]], [[0, 0], [1, 1]]]]),
    )
    beta = jnp.array([[[0.0, 0.0]], [[jnp.log(3.0), 0.0]]])
    # Cached states, predictions and deterministic quantities must be ignored.
    draws = dict(beta=beta, alpha=-beta, z=jnp.zeros(2), y=jnp.ones(2), psi=jnp.ones(2))
    psi = jnp.array([0.5, 0.75])
    p = jnp.array([0.5, 0.25])
    expected = jnp.stack(
        [
            psi * p * (1 - p),
            1 - psi + psi * (1 - p),
            1 - psi + psi * (1 - p) ** 2,
            jnp.ones(2),
        ],
        axis=-1,
    ).reshape(2, 1, 2, 2)
    actual = marginal_log_likelihood(occu, draws, **data)
    assert actual.shape == expected.shape
    assert jnp.allclose(actual, jnp.log(expected))
    assert jnp.allclose(lppd(occu, draws, **data), jnp.log(expected.mean(axis=0)).sum())


def test_long_history():
    from biolith.models import occu

    # Even one detection rules out absence, however unlikely the other visits.
    draws = dict(beta=jnp.zeros((1, 1, 2)), alpha=jnp.zeros((1, 1, 2)))
    score = lppd(
        occu,
        draws,
        site_covs=jnp.zeros((1, 1)),
        obs_covs=jnp.zeros((1, 1, 365, 1)),
        obs=jnp.zeros((1, 1, 1, 365)).at[..., 0].set(1),
    )
    assert jnp.allclose(score, 366 * jnp.log(0.5))


def test_other_likelihoods():
    from biolith.models import nmixture, occu_cop, occu_cs, occu_rn

    data = dict(
        site_covs=jnp.zeros((1, 1)),
        obs_covs=jnp.zeros((1, 2, 2, 1)),
        obs=jnp.array([[[[0.0, 0.0], [jnp.nan, jnp.nan]]]]),
    )
    draws = dict(beta=jnp.zeros((1, 1, 2)), alpha=jnp.zeros((1, 1, 2)))
    assert jnp.allclose(lppd(occu_cop, draws, **data), jnp.log((1 + jnp.exp(-2)) / 2))

    # The N-mixture model restores the Poisson mass via numpyro.factor.
    rn = lppd(occu_rn, draws, max_abundance=1, **data)
    nm = lppd(nmixture, draws, max_abundance=1, **data)
    assert jnp.allclose(rn, jnp.log((1 + 0.5**2) / 2))
    assert jnp.allclose(nm, jnp.log(1 + 0.5**2) - 1)
    assert jnp.allclose(
        lppd(nmixture, draws, max_abundance=1, pointwise_plates=("site",), **data), nm
    )

    # Integrate detection per visit, then occupancy across both visits.
    one = jnp.ones(1)
    scores = dict(draws, mu0=-one, mu1=one, sigma0=one, sigma1=one)
    data["obs"] = data["obs"].at[..., 0, :].set(-1)
    low = 1 / jnp.sqrt(2 * jnp.pi)
    high = low * jnp.exp(-2)
    expected = 0.5 * low**2 + 0.5 * ((low + high) / 2) ** 2
    assert jnp.allclose(lppd(occu_cs, scores, **data), jnp.log(expected))


def test_combined_observations():
    from biolith.models import occu_comb

    # One point-count detection fixes occupancy for all three data sources.
    beta = jnp.zeros((1, 1, 2))
    one = jnp.ones((1, 1))
    draws = dict(
        beta=beta,
        alpha_PC=beta,
        alpha_ARU=beta,
        ARU_prob_fp_constant=0.2 * one,
        ARU_fp_unoccupied=0.1 * one,
        mu0=-one,
        mu1=one,
        sigma0=one,
        sigma1=one,
    )
    score = lppd(
        occu_comb,
        draws,
        site_covs=jnp.zeros((1, 1)),
        PC_obs_covs=jnp.zeros((1, 1, 1, 1)),
        ARU_obs_covs=jnp.zeros((1, 1, 2, 1)),
        PC_obs=jnp.ones((1, 1, 1, 1)),
        ARU_obs=jnp.zeros((1, 1, 1, 2)),
        scores_obs=jnp.ones((1, 1, 1, 3)),
    )
    expected = 0.5 * 0.5 * 0.4**2 * (2 * jnp.pi) ** -1.5
    assert jnp.allclose(score, jnp.log(expected))


def test_vs_spoccupancy():
    import pytest

    try:
        import rpy2.robjects as ro
        from rpy2.robjects import numpy2ri
        from rpy2.robjects.packages import importr
    except ImportError:
        pytest.skip("rpy2 is not installed.")

    from biolith.models import occu, simulate

    data, _ = simulate(n_sites=20, deployment_days_per_site=28)

    x = numpy2ri.py2rpy(data["site_covs"][:, 0])
    w = numpy2ri.py2rpy(data["obs_covs"][:, 0, :, 0])
    sp = importr("spOccupancy")
    importr("base").set_seed(0)
    fit = sp.PGOcc(
        occ_formula=ro.Formula("~ x"),
        det_formula=ro.Formula("~ w"),
        data=ro.ListVector(
            {
                "y": numpy2ri.py2rpy(data["obs"][0, :, 0, :]),
                "occ.covs": ro.DataFrame({"x": x}),
                "det.covs": ro.ListVector({"w": w}),
            }
        ),
        n_samples=100,
        verbose=False,
    )
    # Use the same draws in both implementations, adding Biolith's species axis.
    draws = {
        name: numpy2ri.rpy2py(fit.rx2(f"{name}.samples"))[:, None, :]
        for name in ("beta", "alpha")
    }
    reference = sp.waicOcc(fit)
    elpd = reference.rx2("elpd")[0]
    assert lppd(occu, draws, **data) == pytest.approx(elpd, rel=1e-6)
