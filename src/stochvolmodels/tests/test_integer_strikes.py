"""Integer and float32 strikes must give the same prices as float64 strikes."""

import numpy as np
import pytest

import stochvolmodels as svm

TTM = 1.0 / 12.0
LOGSV_PARAMS = svm.LogSvParams(sigma0=0.2, theta=0.2, kappa1=5.0, kappa2=5.0, beta=-0.5, volvol=1.0)
HESTON_PARAMS = svm.HestonParams(v0=0.04, theta=0.04, kappa=4.0, rho=-0.5, volvol=0.4)
GMM_PARAMS = svm.GmmParams(gmm_weights=np.array([0.5, 0.5]), gmm_mus=np.array([0.0, 0.0]),
                           gmm_vols=np.array([0.15, 0.25]), ttm=TTM)
TDIST_PARAMS = svm.TdistParams(drift=0.0, vol=0.2, nu=4.5, ttm=TTM)


def make_chain(dtype: type) -> svm.OptionChain:
    """One-month chain around a forward of 100."""
    return svm.OptionChain.get_uniform_chain(
        ttms=np.array([TTM]), ids=np.array(["1m"]), forwards=np.array([100.0]),
        strikes=np.array([90, 95, 100, 105, 110], dtype=dtype),
    )


def test_mc_payoff_with_integer_strikes_matches_hand_calculation() -> None:
    """Terminal spots of 99 and 101 give call payoffs of 0 and 1 at a strike of 100."""
    zeros = np.zeros(2)
    prices, errors = svm.compute_mc_vars_payoff(
        x0=np.log(np.array([0.99, 1.01])), sigma0=zeros, qvar0=zeros, ttm=1.0, forward=100.0,
        strikes_ttm=np.array([100]), optiontypes_ttm=np.array(["C"]),
    )
    np.testing.assert_allclose(prices, [0.5], rtol=1e-12)
    np.testing.assert_allclose(errors, [0.5 / np.sqrt(2.0)], rtol=1e-12)


@pytest.mark.parametrize("pricer, params", [
    (svm.LogSVPricer(), LOGSV_PARAMS),
    (svm.HestonPricer(), HESTON_PARAMS),
    (svm.GmmPricer(), GMM_PARAMS),
    (svm.TdistPricer(), TDIST_PARAMS),
], ids=["logsv", "heston", "gmm", "tdist"])
def test_analytic_prices_do_not_depend_on_strike_dtype(pricer, params) -> None:
    """Analytic chain prices agree for integer and float strikes."""
    expected = pricer.price_chain(option_chain=make_chain(float), params=params)
    actual = pricer.price_chain(option_chain=make_chain(int), params=params)
    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-12)


def test_heston_prices_single_precision_chain() -> None:
    """A float32 forward with float32 strikes prices like the same chain in float64.

    slice_to_chain keeps the forward in float32, while get_uniform_chain does not. The
    tolerance is the relative float32 precision times the forward of 100.
    """
    prices = {}
    for dtype in (np.float32, np.float64):
        chain = svm.OptionChain.slice_to_chain(
            ttm=TTM, forward=dtype(100.0), strikes=np.array([90, 100, 110], dtype=dtype),
            optiontypes=np.array(["P", "C", "C"]),
        )
        assert chain.forwards.dtype == dtype
        prices[dtype] = svm.HestonPricer().price_chain(option_chain=chain, params=HESTON_PARAMS)[0]
    assert np.all(np.isfinite(prices[np.float32]))
    np.testing.assert_allclose(prices[np.float32], prices[np.float64], rtol=0.0,
                               atol=100.0 * np.finfo(np.float32).eps)


@pytest.mark.parametrize("pricer, params", [
    (svm.LogSVPricer(), LOGSV_PARAMS),
    (svm.HestonPricer(), HESTON_PARAMS),
], ids=["logsv", "heston"])
def test_mc_prices_do_not_depend_on_strike_dtype(pricer, params) -> None:
    """With one seed, both strike types see the same paths, so prices must be equal.

    The analytic price is the independent check. The seed is 123 and the largest allowed
    distance is five standard errors, which leaves room for the time-step bias.
    """
    results = []
    for dtype in (int, float):
        svm.set_seed(123)
        results.append(pricer.model_mc_price_chain(
            option_chain=make_chain(dtype), params=params, nb_path=20000))
    (prices, errors), (expected_prices, expected_errors) = results
    np.testing.assert_allclose(prices[0], expected_prices[0], rtol=1e-12)
    np.testing.assert_allclose(errors[0], expected_errors[0], rtol=1e-12)

    analytic = pricer.price_chain(option_chain=make_chain(float), params=params)
    assert np.all(np.abs(prices[0] - analytic[0]) < 5.0 * errors[0])
