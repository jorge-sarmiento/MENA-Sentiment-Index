"""
regime_detector.py
------------------
Regime detection layer for the MENA Sentiment Index using
Gaussian Hidden Markov Models.

Identifies latent economic sentiment regimes (risk-on / risk-off)
from the observed sentiment index series. The model assigns to
each observation a posterior probability of belonging to each
regime, enabling conditional analysis and signal generation.

The regime-switching framework follows Hamilton (1989), who
introduced HMMs for economic time series to capture the
observation that macroeconomic variables exhibit distinct
statistical behaviour across business cycle phases. The
application to sentiment indices is motivated by Guidolin &
Timmermann (2007, 2008), who demonstrate that asset allocation
decisions conditioned on detected regimes outperform
unconditional strategies.

Model specification:
    - Two Gaussian states: risk-on (higher mean, lower variance)
      and risk-off (lower mean, higher variance).
    - Transition probabilities are estimated via Expectation-
      Maximisation (Baum-Welch algorithm).
    - The number of states (K=2) is a modelling choice motivated
      by parsimony and economic interpretability. The BIC
      criterion is reported for K=2,3 to support this choice.

References:
    Hamilton, J.D. (1989). A New Approach to the Economic
    Analysis of Nonstationary Time Series and the Business
    Cycle. Econometrica, 57(2), 357-384.

    Guidolin, M. & Timmermann, A. (2007). Asset Allocation
    under Multivariate Regime Switching. Journal of Economic
    Dynamics and Control, 31(11), 3503-3544.

    Guidolin, M. & Timmermann, A. (2008). International Asset
    Allocation under Regime Switching, Skew, and Kurtosis
    Preferences. Review of Financial Studies, 21(2), 889-935.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)


def fit_regime_model(
    sentiment_series: pd.Series,
    n_states: int = 2,
    n_iter: int = 100,
    random_state: int = 42,
) -> Optional[Dict]:
    """
    Fit a Gaussian HMM to the sentiment index series.

    Parameters
    ----------
    sentiment_series : pd.Series
        Monthly or daily sentiment index (EMA-smoothed, rescaled).
        Should be the 'index_level' column from the index builder.
    n_states : int
        Number of hidden states (default: 2 for risk-on/risk-off).
    n_iter : int
        Maximum EM iterations.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    dict or None
        Keys:
            model: fitted HMM object
            states: pd.Series of most likely state at each date
            probabilities: pd.DataFrame of state probabilities
            state_means: array of state means
            state_vars: array of state variances
            transition_matrix: state transition probability matrix
            bic: Bayesian Information Criterion
            regime_labels: dict mapping state index to 'risk_on'/'risk_off'

        Returns None if hmmlearn is not installed or fitting fails.
    """
    try:
        from hmmlearn.hmm import GaussianHMM
    except ImportError:
        logger.error(
            "hmmlearn not installed. Run: pip install hmmlearn\n"
            "Required for regime detection (Hamilton, 1989)."
        )
        return None

    # prepare data
    clean = sentiment_series.dropna()
    if len(clean) < 30:
        logger.warning("Insufficient data for regime detection (<30 obs)")
        return None

    X = clean.values.reshape(-1, 1)

    # fit model
    model = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=n_iter,
        random_state=random_state,
    )

    try:
        model.fit(X)
    except Exception as e:
        logger.error(f"HMM fitting failed: {e}")
        return None

    # Check EM convergence (Hamilton, 1989 — Baum-Welch algorithm)
    if not model.monitor_.converged:
        logger.warning(
            f"HMM did not converge after {n_iter} EM iterations. "
            f"Regime labels may be unstable. Consider increasing n_iter "
            f"or inspecting the sentiment series for structural breaks."
        )

    # decode states (Viterbi)
    states = model.predict(X)
    probs = model.predict_proba(X)

    # Identify risk-on vs risk-off by mean level.
    # risk-on  = state with HIGHEST mean sentiment (argmax)
    # risk-off = state with LOWEST mean sentiment  (argmin)
    # Using argmax/argmin supports any n_states — fixes the
    # "1 - risk_on_state" bug that silently broke for n_states > 2.
    state_means = model.means_.flatten()
    state_vars  = model.covars_.flatten()

    risk_on_state  = int(np.argmax(state_means))
    risk_off_state = int(np.argmin(state_means))

    # Build labels; intermediate states (n_states > 2) get ranked names
    sorted_states = np.argsort(state_means)
    regime_labels = {}
    for rank, s in enumerate(sorted_states):
        if s == risk_on_state:
            regime_labels[s] = "risk_on"
        elif s == risk_off_state:
            regime_labels[s] = "risk_off"
        else:
            regime_labels[s] = f"neutral_{rank}"

    # construct output series
    state_series = pd.Series(
        [regime_labels[s] for s in states],
        index=clean.index,
        name="regime",
    )

    prob_df = pd.DataFrame(
        probs,
        index=clean.index,
        columns=[f"prob_state_{i}" for i in range(n_states)],
    )
    prob_df["prob_risk_on"] = probs[:, risk_on_state]
    prob_df["prob_risk_off"] = probs[:, risk_off_state]

    # BIC for model selection
    # BIC = -2 * log_likelihood + k * ln(n)
    # k = n_states^2 + 2*n_states - 1 (transitions + means + variances)
    log_likelihood = model.score(X) * len(X)
    k = n_states ** 2 + 2 * n_states - 1
    n = len(X)
    bic = -2 * log_likelihood + k * np.log(n)

    # summary statistics
    logger.info(f"  HMM regime detection ({n_states} states):")
    for i in range(n_states):
        label = regime_labels[i]
        pct = 100 * (states == i).sum() / len(states)
        logger.info(
            f"    {label}: mean={state_means[i]:.1f}, "
            f"var={state_vars[i]:.1f}, "
            f"frequency={pct:.1f}%"
        )
    logger.info(f"  BIC: {bic:.1f}")
    logger.info(f"  Transition matrix:\n{model.transmat_.round(3)}")

    return {
        "model":             model,
        "states":            state_series,
        "probabilities":     prob_df,
        "state_means":       state_means,
        "state_vars":        state_vars,
        "transition_matrix": model.transmat_,
        "bic":               bic,
        "regime_labels":     regime_labels,
    }


def compare_n_states(
    sentiment_series: pd.Series,
    max_states: int = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Compare HMM models with different numbers of states using BIC.

    Fits models with K=2,3,...,max_states and reports BIC for
    each. Lower BIC indicates better fit-complexity tradeoff
    (Schwarz, 1978).

    Parameters
    ----------
    sentiment_series : pd.Series
        Sentiment index series.
    max_states : int
        Maximum number of states to test.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: n_states, bic, log_likelihood.
    """
    results = []

    for k in range(2, max_states + 1):
        result = fit_regime_model(
            sentiment_series,
            n_states=k,
            random_state=random_state,
        )
        if result is not None:
            results.append({
                "n_states":       k,
                "bic":            result["bic"],
            })
            logger.info(f"  K={k}: BIC={result['bic']:.1f}")

    return pd.DataFrame(results)


def compute_regime_statistics(
    sentiment_series: pd.Series,
    regime_states: pd.Series,
    benchmark: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Compute summary statistics conditioned on detected regimes.

    If a benchmark series is provided, reports the benchmark's
    conditional behaviour in each regime. This is useful for
    assessing whether regime labels carry economic meaning
    (Guidolin & Timmermann, 2007, §4).

    Parameters
    ----------
    sentiment_series : pd.Series
        Sentiment index.
    regime_states : pd.Series
        Regime labels from fit_regime_model.
    benchmark : pd.Series, optional
        A benchmark series (e.g., equity returns) aligned with
        the sentiment series.

    Returns
    -------
    pd.DataFrame
        Summary statistics by regime.
    """
    aligned = pd.DataFrame({
        "sentiment": sentiment_series,
        "regime":    regime_states,
    }).dropna()

    if benchmark is not None:
        aligned["benchmark"] = benchmark.reindex(aligned.index)

    stats = []
    for regime in aligned["regime"].unique():
        mask = aligned["regime"] == regime
        subset = aligned.loc[mask]

        row = {
            "regime":          regime,
            "n_obs":           len(subset),
            "pct_time":        round(100 * len(subset) / len(aligned), 1),
            "sentiment_mean":  round(subset["sentiment"].mean(), 2),
            "sentiment_std":   round(subset["sentiment"].std(), 2),
        }

        if "benchmark" in subset.columns:
            bench = subset["benchmark"].dropna()
            if len(bench) > 0:
                row["benchmark_mean"] = round(bench.mean(), 4)
                row["benchmark_std"] = round(bench.std(), 4)

        stats.append(row)

    return pd.DataFrame(stats)
