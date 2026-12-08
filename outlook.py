# [AI-GENERATED, TEAM-REVIEWED]
"""Forward-looking helpers: GARCH volatility, Monte Carlo simulation, analyst view and the
alignment verdict. (News sentiment lives in sentiment.py.) NOTHING here changes the recommendation."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from arch import arch_model

TRADING_DAYS = 252


# [AI-GENERATED, TEAM-REVIEWED]
def blume_beta(raw_beta):
    """Betas drift back toward 1 over time, so adjust the raw beta for forecasting."""
    return 0.67 * raw_beta + 0.33 * 1.0


# [AI-GENERATED, TEAM-REVIEWED & ANNOTATED]
def rolling_beta_check(df, freq):
    """Re-estimate beta on rolling windows to see whether it is stable over time."""
    window = {"Daily": 126, "Weekly": 52, "Monthly": 36}[freq] # about 6 months, 1 year, 3 years
    if len(df) < window + 12: # needs a little more data than one window to see any movement
        return {"message": "Not enough data for a rolling-beta check.", "stable": None}
    # beta = covarariance(stock, market) / variance(market), recalculated on a moving window
    covariance = df["stock_excess"].rolling(window).cov(df["market_excess"])
    variance = df["market_excess"].rolling(window).var()
    rolling = (covariance / variance).dropna()
    low, high = float(rolling.min()), float(rolling.max())
    if high - low > 1.0: # beta swung by more than 1, so a single beta is a shaky summary
        return {"message": f"Beta is unstable: it ranged from {low:.2f} to {high:.2f}, so treat it with caution.",
                "stable": False}
    return {"message": f"Beta is fairly stable: it ranged from {low:.2f} to {high:.2f}.", "stable": True}


# [AI-GENERATED, TEAM-REVIEWED & ANNOATED]
def garch_daily_vols(daily_returns, n_days):
    """GARCH(1,1) forecasts tomorrow's volatility from recent shocks and recent volatility,
    so it captures 'calm periods and stormy periods'. Returns one volatility per future day."""
    try:
        # x100 puts returns in percent, which helps the optimizer, GARCH(1,1): tomorrow's variance depends on
        # a long-run level (omega), yesterday's shock (alpha) and yesterday's variance (beta). Not CAPM's alpha/beta
        model = arch_model(daily_returns * 100, mean="Constant", vol="GARCH", p=1, q=1)  # x100 helps the optimizer
        fit = model.fit(disp="off") # estimate the parameters (disp="off" = no printout)
        # forecast the variance for each of the next n_days; iloc[-1] = the forecast made from the latest day
        variance = fit.forecast(horizon=n_days).variance.iloc[-1].values   # percent squared, per day
        return np.sqrt(variance) / 100, "GARCH(1,1) forecast" # sqrt = volatility; /100 back to decimals
    except Exception:
        # if the model can't be fitted, use plain historical volatility for every day
        return np.full(n_days, daily_returns.std()), "GARCH did not fit, so historical volatility was used"


# [AI-GENERATED, TEAM-REVIEWED]
def simulate_prices(start_price, annual_return, daily_vols, n_sims=5000):
    """Monte Carlo: simulate thousands of possible price paths.
    Each day: log return = drift - half the variance + volatility * random shock.
    Subtracting half the variance makes the AVERAGE outcome match the annual return we chose."""
    n_days = len(daily_vols)
    # converts the yearly return to a daily log return. max(...) stops the log from breaking on a return below -100%
    daily_drift = np.log(1 + max(annual_return, -0.99)) / TRADING_DAYS
    rng = np.random.default_rng(42)                      # fixed seed so results do not change on every click
    shocks = rng.standard_normal((n_days, n_sims)) # random normal numbers: one per day per simulated path
    vols = daily_vols.reshape(-1, 1) # one volatility per day, as a column so it multiplies each path
    # daily log return = drift - half the variance + volatility * shock
    # the -0.5*variance term makes the average outcome match the return we chose (prices are lognormal)
    log_returns = daily_drift - 0.5 * vols ** 2 + vols * shocks
    # cumsum adds up daily log returns along each path; exp turns them back into prices
    return start_price * np.exp(np.cumsum(log_returns, axis=0))   # shape: (days, simulations)


# [AI-GENERATED, TEAM-REVIEWED & ANNOTATED]
def run_forecast(prices, capm, n_days):
    """Build the forward view for one stock. `prices` = daily closes (about the last 5 years)."""
    prices = prices.dropna()
    daily_returns = prices.pct_change().dropna().iloc[-1260:] # at most the last 5 years of data
    if len(daily_returns) < 250: # under about a year of data, not enough to forecast
        return None                                      # under about a year of data: skip the forecast

    start_price = float(prices.iloc[-1]) # the simulation starts from the latest closing price
    adj_beta = blume_beta(capm["beta"]) # pull beta towards 1 for forecasting
    # Scenario 1: CAPM drift only (no alpha). Used for the fan chart, risk-free odds and Value-at-Risk.
    forward_return = capm["rf_annual"] + adj_beta * capm["market_premium"]
    # Scenario 2: CAPM drift PLUS the historical alpha. "What if the past alpha continues?"
    alpha_return = forward_return + capm["alpha_annual"]

    vols, vol_note = garch_daily_vols(daily_returns, n_days) # day by day volatility forecast
    paths = simulate_prices(start_price, forward_return, vols) # 5000 price paths, scenario 1
    alpha_paths = simulate_prices(start_price, alpha_return, vols) # 5000 price paths, scenario 2 (same random shocks)

    years = n_days / TRADING_DAYS
    rf_target = (1 + capm["rf_annual"]) ** years - 1       # what cash/t-bills would earn over the horizon
    capm_target = (1 + forward_return) ** years - 1        # what CAPM says the stock should earn
    final = paths[-1] / start_price - 1                    # last row = the end of every path, as a return
    alpha_final = alpha_paths[-1] / start_price - 1
    prob_beat_rf = float(np.mean(final > rf_target))       # share of paths that beat cash

    # Forecast view: a simple label used by the alignment verdict
    if prob_beat_rf >= 0.60:
        view = "Favorable"
    elif prob_beat_rf < 0.50:
        view = "Unfavorable"
    else:
        view = "Mixed" # 50% to 60%: too close to call

    return {
        "view": view,
        "adj_beta": adj_beta,
        "forward_return": forward_return,
        "start_price": start_price,
        "paths": paths,
        "vol_note": vol_note,
        "forecast_vol": float(np.sqrt(np.mean(vols ** 2) * TRADING_DAYS)), # average daily variance, annualized
        "prob_beat_rf": prob_beat_rf,
        "prob_beat_capm_if_alpha": float(np.mean(alpha_final > capm_target)),
        "var5": float(np.percentile(final, 5)),          # return at the 5th percentile = 5% Value-at-Risk
        "median": float(np.median(final)),
    }


# [AI-GENERATED, TEAM-REVIEWED & ANNOTATED]
def fan_chart(paths, start_price, n_days, ticker):
    """Plot the simulated paths as bands: 5-95%, 25-75% and the median."""
    months = np.arange(n_days + 1) / 21 # x-axis in months (about 21 trading days each)

    def band(percentile):
        # for each day, the price below which 'percentile' of the simulated paths fail; day 0 is today's price
        return np.r_[start_price, np.percentile(paths, percentile, axis=1)]

    fig = go.Figure()
    # a shaded band is drawn by plotting its top edge, then its bottom edge filled up to it
    fig.add_trace(go.Scatter(x=months, y=band(95), line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=months, y=band(5), line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(37,99,235,0.15)", name="5%-95% of outcomes")) # wide band
    fig.add_trace(go.Scatter(x=months, y=band(75), line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=months, y=band(25), line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(37,99,235,0.30)", name="25%-75% of outcomes")) # narrow band
    fig.add_trace(go.Scatter(x=months, y=band(50), line=dict(color="#1d4ed8", width=3), name="Median path"))
    fig.update_layout(title=f"{ticker}: simulated price range ({n_days // 21} months)",
                      xaxis_title="Months from today", yaxis_title="Price ($)",
                      legend=dict(orientation="h", y=-0.25), margin=dict(t=60))
    return fig


# [AI-GENERATED, TEAM-REVIEWED]
@st.cache_data(ttl=3600, show_spinner=False)
def get_analyst_view(ticker):
    """Analyst mean price target from Yahoo Finance, turned into an implied return. None if missing."""
    try:
        info = yf.Ticker(ticker).info
        target = info.get("targetMeanPrice")
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if not target or not price:
            return None
        return {"target": float(target), "price": float(price),
                "implied_return": float(target) / float(price) - 1,
                "analysts": info.get("numberOfAnalystOpinions")}
    except Exception:
        return None


# [AI-GENERATED, TEAM-REVIEWED]
def alignment_verdict(signal, forecast_view, news_flag, strong_negative=False):
    """Compare the three layers and return (message type, explanation).
    Advisory only: this text never changes the BUY/SELL/HOLD label."""
    # BUY: checks the warnings first (negative news, then weak forecasts) then the best case, then "partly confirmed"
    if signal == "BUY":
        if news_flag == "Negative":
            return "error", ("Conflict: the numbers say BUY, but recent headlines are negative. The history looks strong "
                             "while current news is a warning sign, so investigate before buying. An investor who already "
                             "holds the stock may consider selling; one who does not may hold off buying.")
        if forecast_view == "Unfavorable":
            return "warning", ("Caution: the numbers say BUY, but the forward simulation gives the stock less than a 50% "
                               "chance of beating the risk-free rate, so past alpha may not persist.")
        if forecast_view == "Favorable" and news_flag == "Positive":
            return "success", ("Strong alignment: the historical signal, the forward simulation and recent news all point "
                               "the same way (BUY, favorable forecast, positive news).")
        return "info", ("Partly confirmed: the BUY signal is not contradicted, but it is not fully backed up either "
                        f"(forecast: {forecast_view.lower()}, news: {news_flag.lower()}).")

    # SELL: conflict if the forecast and news are both positive, alignment if either backs it up
    if signal == "SELL":
        if news_flag == "Positive" and forecast_view == "Favorable":
            return "warning", ("Conflict: the numbers say SELL, but the forecast and recent news are positive. Check "
                               "whether the weakness is temporary before acting.")
        if news_flag == "Negative" or forecast_view == "Unfavorable":
            return "error", ("Alignment: the SELL signal is backed up by the forward view or recent news "
                             f"(forecast: {forecast_view.lower()}, news: {news_flag.lower()}).")
        return "info", ("The SELL signal is not contradicted, but the forecast and news do not clearly confirm it "
                        f"(forecast: {forecast_view.lower()}, news: {news_flag.lower()}).")

    # HOLD: no statistical edge, so only flag strongly negative news
    if strong_negative:
        return "warning", ("Watch: there is no statistical edge (HOLD), but recent headlines are strongly negative. "
                           "Keep an eye on this stock.")
    return "info", ("No statistical edge (HOLD). "
                    f"Forecast: {forecast_view.lower()}. News: {news_flag.lower()}.")
