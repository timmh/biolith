from typing import Callable, Dict

import jax.numpy as jnp

from biolith.evaluation.lppd import _lppd_from_log_likelihood, marginal_log_likelihood


def waic(
    model_fn: Callable,
    posterior_samples: Dict[str, jnp.ndarray],
    **kwargs,
) -> Dict[str, float]:
    r"""Calculates the Watanabe-Akaike Information Criterion (WAIC) for a fitted model.

    WAIC is calculated as:

    .. math::
        \text{WAIC} = -2(\text{lppd} - p_{\text{WAIC}})

    where the log pointwise predictive density (lppd) is:

    .. math::
        \text{lppd} = \sum_{i=1}^{n} \log\left(\frac{1}{Q} \sum_{q=1}^{Q} p(y_i | \theta^{(q)})\right)

    and the effective number of parameters :math:`p_{\text{WAIC}}` is:

    .. math::
        p_{\text{WAIC}} = \sum_{i=1}^{n} \text{Var}_q(\log p(y_i | \theta^{(q)}))

    where :math:`n` is the number of detection histories, :math:`Q` is the number of posterior samples,
    :math:`y_i` is the observed detection history across :math:`J_i` visits,
    and :math:`\theta^{(q)}` represents the model parameters in posterior sample :math:`q`.

    As in :func:`lppd`, each species, site and period contributes one detection
    history by default. Both terms use the same history likelihoods with
    enumerated discrete states integrated out.

    Parameters
    ----------
    model_fn: The model function used to fit the data.
    posterior_samples: Raw parameter draws from ``results.mcmc.get_samples()``.
    **kwargs: Model arguments including observations. Pass ``pointwise_plates``
        to change which observations are scored together.

    Returns
    -------
    Dict[str, float]: A dictionary containing 'waic', 'p_waic', and 'lppd' values.

    Examples
    --------
    >>> from biolith.models import simulate, occu
    >>> from biolith.utils import fit
    >>> from biolith.evaluation import waic
    >>> data, _ = simulate()
    >>> results = fit(occu, **data)
    >>> waic_result = waic(occu, results.mcmc.get_samples(), **data)
    >>> print(f"WAIC: {waic_result['waic']:.2f}")
    """

    log_lik = marginal_log_likelihood(model_fn, posterior_samples, **kwargs)
    lppd = _lppd_from_log_likelihood(log_lik)
    p_waic = jnp.var(log_lik, axis=0, ddof=1).sum().item()
    return {"waic": -2 * (lppd - p_waic), "p_waic": p_waic, "lppd": lppd}


def test_waic():
    from biolith.evaluation import lppd
    from biolith.models import occu

    data = dict(
        site_covs=jnp.zeros((1, 1)),
        obs_covs=jnp.zeros((1, 2, 2, 1)),
        obs=jnp.array([[[[1, 0], [0, jnp.nan]]]]),
    )
    beta = jnp.array([[[0.0, 0.0]], [[jnp.log(3.0), 0.0]]])
    draws = dict(beta=beta, alpha=jnp.zeros_like(beta))
    # Occupancy probabilities are 0.5 and 0.75, with detection fixed at 0.5.
    likelihood = jnp.array([[0.125, 0.75], [0.1875, 0.625]])
    result = waic(occu, draws, **data)
    expected_lppd = jnp.log(likelihood.mean(axis=0)).sum()
    expected_penalty = jnp.log(likelihood).var(axis=0, ddof=1).sum()
    assert result["lppd"] == lppd(occu, draws, **data)
    assert jnp.allclose(result["lppd"], expected_lppd)
    assert jnp.allclose(result["p_waic"], expected_penalty)
    assert jnp.allclose(result["waic"], -2 * (expected_lppd - expected_penalty))

    grouped = waic(occu, draws, pointwise_plates=("site",), **data)
    joint = likelihood.prod(axis=1)
    assert jnp.allclose(grouped["lppd"], jnp.log(joint.mean()))
    assert jnp.allclose(grouped["p_waic"], jnp.log(joint).var(ddof=1))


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
    # Give half the sites one fewer visit.
    data["obs"][0, ::2, 0, -1] = jnp.nan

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
    result = waic(occu, draws, **data)
    assert result["lppd"] == pytest.approx(reference.rx2("elpd")[0], rel=1e-6)
    assert result["p_waic"] == pytest.approx(reference.rx2("pD")[0], rel=1e-6)
    assert result["waic"] == pytest.approx(reference.rx2("WAIC")[0], rel=1e-6)
