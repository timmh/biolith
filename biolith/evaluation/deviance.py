from typing import Callable, Dict

import jax.numpy as jnp

from biolith.evaluation.lppd import lppd


def deviance(
    model_fn: Callable,
    posterior_samples: Dict[str, jnp.ndarray],
    **kwargs,
) -> float:
    r"""Calculates deviance as a scoring rule following spOccupancy and Hooten and Hobbs
    (2015).

    Each observed visit in each data source is scored separately, integrating
    out enumerated discrete states before averaging over posterior draws.

    .. math::
        D = -2 \sum_{i=1}^{n} \sum_{j=1}^{J_i} \log\left(
            \frac{1}{Q} \sum_{q=1}^{Q} p(y_{ij} \mid \theta^{(q)})\right)

    Here :math:`i` indexes species, site and period combinations, :math:`j`
    indexes visits, and :math:`Q` is the number of posterior draws. For
    cross-validation, fit on the training sites and sum the deviance scores
    of the held-out folds.

    References
    ----------
        - Hooten, M.B. and Hobbs, N.T. (2015), A guide to Bayesian model selection for ecologists. Ecological Monographs, 85: 3-28.

    Parameters
    ----------
        model_fn: The model function used to fit the data.
        posterior_samples: Raw parameter draws from ``results.mcmc.get_samples()``.
        **kwargs: Model arguments including the observations to score.

    Returns
    -------
        float: The deviance value as a scalar.

    Examples
    --------
    >>> from biolith.models import simulate, occu
    >>> from biolith.utils import fit
    >>> from biolith.evaluation import deviance
    >>> data, _ = simulate()
    >>> results = fit(occu, **data)
    >>> dev = deviance(occu, results.mcmc.get_samples(), **data)
    """
    return -2 * lppd(model_fn, posterior_samples, pointwise_plates=None, **kwargs)


def test_deviance():
    from biolith.models import nmixture, occu

    data = dict(
        site_covs=jnp.zeros((1, 1)),
        obs_covs=jnp.zeros((1, 2, 2, 1)),
        obs=jnp.array([[[[1, 0], [0, jnp.nan]]]]),
    )
    beta = jnp.array([[[0.0, 0.0]], [[jnp.log(3.0), 0.0]]])
    draws = dict(beta=beta, alpha=-beta)
    # One detection and two non-detections, with visit probabilities psi * p.
    prob = (0.5 * 0.5 + 0.75 * 0.25) / 2
    expected = -2 * (jnp.log(prob) + 2 * jnp.log1p(-prob))
    assert jnp.allclose(deviance(occu, draws, **data), expected)

    # A count of one must not exclude zero abundance when scoring another visit.
    draws = dict(beta=jnp.zeros_like(beta), alpha=jnp.zeros_like(beta))
    score = deviance(nmixture, draws, max_abundance=1, **data)
    expected = -2 * (jnp.log(0.5) + 2 * jnp.log(1.5) - 3)
    assert jnp.allclose(score, expected)


def test_vs_spoccupancy():
    import numpy as np
    import pytest

    try:
        import rpy2.robjects as ro
        from rpy2.robjects import numpy2ri
        from rpy2.robjects.packages import importr
    except ImportError:
        pytest.skip("rpy2 is not installed.")

    from biolith.models import occu, simulate

    data, _ = simulate(n_sites=24, deployment_days_per_site=28)
    train, test = slice(None, 20), slice(20, None)
    x = data["site_covs"][:, 0]
    w = data["obs_covs"][:, 0, :, 0]
    y = data["obs"][0, :, 0, :]
    sp = importr("spOccupancy")
    importr("base").set_seed(0)
    fit = sp.PGOcc(
        occ_formula=ro.Formula("~ x"),
        det_formula=ro.Formula("~ w"),
        data=ro.ListVector(
            {
                "y": numpy2ri.py2rpy(y[train]),
                "occ.covs": ro.DataFrame({"x": numpy2ri.py2rpy(x[train])}),
                "det.covs": ro.ListVector({"w": numpy2ri.py2rpy(w[train])}),
            }
        ),
        n_samples=100,
        verbose=False,
    )
    draws = {
        name: numpy2ri.rpy2py(fit.rx2(f"{name}.samples"))[:, None, :]
        for name in ("beta", "alpha")
    }
    score = deviance(
        occu,
        draws,
        site_covs=data["site_covs"][test],
        obs_covs=data["obs_covs"][test],
        obs=data["obs"][:, test],
    )

    # Apply PGOcc's held-out scoring rule using psi in place of sampled z.
    predict = importr("stats").predict
    X = numpy2ri.py2rpy(np.column_stack((np.ones_like(x[test]), x[test])))
    visits = w[test].ravel()
    W = numpy2ri.py2rpy(np.column_stack((np.ones_like(visits), visits)))
    psi = numpy2ri.rpy2py(predict(fit, X).rx2("psi.0.samples"))
    p = numpy2ri.rpy2py(predict(fit, W, type="detection").rx2("p.0.samples"))
    prob = (psi[..., None] * p.reshape(-1, *y[test].shape)).mean(axis=0)
    reference = -2 * np.log(np.where(y[test], prob, 1 - prob)).sum()
    assert score == pytest.approx(reference, rel=1e-6)
