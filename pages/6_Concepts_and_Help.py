# [AI-GENERATED]  (change to [AI-GENERATED, TEAM-REVIEWED] once your team has reviewed it,
#                  or to [TEAM-WRITTEN] for code you rewrite yourselves)
"""Page 6: key finance concepts used in the app + hints for using the app."""

import streamlit as st

from helpers import DISCLAIMER

st.set_page_config(page_title="Concepts & Help", page_icon="💡", layout="wide")
st.title("💡 Concepts & Help")

tab1, tab2 = st.tabs(["Key concepts", "How to use the app"])

# Each concept is (title, explanation). Add or edit concepts here.
CONCEPTS = [
    ("Return and excess return",
     "A **return** is the percentage change in price over a period. An **excess return** subtracts the risk-free "
     "rate, so it measures what you earned for taking risk.\n\n"
     "**In the app:** every regression uses the excess return of the stock and of the S&P 500."),
    ("Risk-free rate",
     "The return on an investment with practically no risk. We use the yield on the 13-week U.S. Treasury bill "
     "(^IRX) as a stand-in.\n\n**In the app:** it is subtracted from returns, and it is the starting point of the "
     "CAPM expected return."),
    ("Market benchmark (S&P 500)",
     "CAPM compares a stock with 'the market'. We use the S&P 500 (^GSPC) as a practical proxy for the market "
     "portfolio.\n\n**In the app:** beta measures how the stock moves relative to the S&P 500."),
    ("CAPM (Capital Asset Pricing Model)",
     "A model saying a stock's expected return depends on its exposure to market risk: "
     "**expected return = risk-free rate + beta × (market return − risk-free rate)**.\n\n"
     "**In the app:** we estimate it with a regression, then compare what the stock should have earned with what it "
     "actually earned."),
    ("Beta (β)",
     "The slope of the regression: how much the stock's excess return moves when the market's moves. "
     "**Above 1** = amplifies market moves (aggressive). **Below 1** = dampens them (defensive).\n\n"
     "**In the app:** shown on the Home page, with a label such as 'High beta (aggressive)'. A beta above 1.5 with "
     "no excess return can trigger a SELL."),
    ("Alpha (α)",
     "The intercept of the regression: the average return the market does not explain. Positive alpha means the "
     "stock earned more than its risk predicted.\n\n**In the app:** shown as an annual percentage. It only counts "
     "if it is statistically significant."),
    ("R² (goodness of fit)",
     "The share of the stock's movement explained by the market, from 0 to 1. The rest is company-specific. "
     "A low R² means beta is not a reliable description of the stock.\n\n"
     "**In the app:** a BUY requires R² at or above the minimum you set in the sidebar."),
    ("Standard error, t-statistic and p-value",
     "The **standard error** shows how uncertain an estimate is. The **t-statistic** is the estimate divided by its "
     "standard error. The **p-value** is the chance of seeing an estimate this far from zero if the true value were "
     "zero.\n\n**In the app:** alpha is treated as 'real' only if its p-value is below your significance level "
     "(1%, 5% or 10%). The Model Diagnostics page shows the full table."),
    ("OLS regression and residuals",
     "Ordinary Least Squares draws the straight line that minimizes the squared distances between the points and "
     "the line. **Residuals** are the leftover distances.\n\n**In the app:** the scatter plot shows the line, and the "
     "Diagnostics page plots the residuals. They should look random."),
    ("Systematic vs company-specific risk",
     "**Systematic (market) risk** affects all stocks and cannot be diversified away. **Company-specific risk** "
     "can be reduced by holding many stocks. CAPM rewards only systematic risk.\n\n"
     "**In the app:** beta measures systematic risk, and 1 − R² is roughly the company-specific part."),
    ("Security Market Line and Capital Market Line",
     "The **SML** plots return against beta and applies to any asset: stocks above the line earned positive alpha. "
     "The **CML** plots return against total volatility and applies to efficient portfolios, so single stocks "
     "usually sit below it.\n\n**In the app:** both are tabs on the Peer Risk Comparison page."),
    ("Volatility and annualizing",
     "Volatility is the standard deviation of returns. To compare periods, returns are multiplied by the number of "
     "periods per year (12, 52 or 252), and volatility by its square root.\n\n"
     "**In the app:** all returns and volatilities are shown per year."),
    ("Blume-adjusted beta",
     "Betas tend to drift toward 1 over time, so for forecasting we use 0.67 × raw beta + 0.33 × 1.\n\n"
     "**In the app:** used only in the forecast, not in the Buy/Sell/Hold signal."),
    ("GARCH(1,1) volatility forecast",
     "A model where volatility changes over time: it rises after big moves and calms down afterward.\n\n"
     "**In the app:** forecasts daily volatility for the horizon you choose on the Home page."),
    ("Monte Carlo simulation",
     "Generating thousands of possible futures from random shocks and reading statistics from them. It shows a "
     "**range of outcomes**, not a prediction.\n\n**In the app:** 5,000 simulated price paths drawn as a fan chart, "
     "plus the chance of beating the risk-free rate."),
    ("Value-at-Risk (VaR)",
     "A measure of downside: the return at a chosen percentile of outcomes.\n\n**In the app:** the 5% VaR is the "
     "return in the 5th percentile of the simulation, meaning 'in the worst 5% of outcomes, you do this badly or "
     "worse'."),
    ("P/E ratio and relative valuation",
     "**P/E = share price ÷ earnings per share**: how much investors pay per dollar of earnings. A P/E only means "
     "something compared with similar companies.\n\n**In the app:** we compare the stock's P/E with the median P/E "
     "of its industry competitors. Above 1.30× the median is 'Expensive', below 0.80× is 'Cheap'. The check can only "
     "downgrade the CAPM signal."),
    ("Sentiment analysis (FinBERT and VADER)",
     "Scoring text as positive or negative. **FinBERT** is a language model trained on financial text and reads "
     "context well. **VADER** is a simpler word-list scorer used as a fallback.\n\n"
     "**In the app:** recent headlines get a score from −1 to +1 and an overall Positive / Neutral / Negative flag. "
     "It is context only."),
    ("Walk-forward backtest, forward alpha and hit rate",
     "A **walk-forward backtest** fits the model on past data, then checks the next period it has never seen, and "
     "repeats. **Forward alpha** is the actual return minus what CAPM said the stock should have earned. A "
     "**hit** is a BUY with positive forward alpha or a SELL with negative forward alpha.\n\n"
     "**In the app:** the Backtest page. Remember survivorship bias: we test stocks that exist today."),
]

with tab1:
    st.header("Key financial concepts used in the app")
    st.markdown("Open any concept to see what it means and where it appears in the app.")
    st.latex(r"R_i - R_f = \alpha_i + \beta_i (R_M - R_f) + \varepsilon_i")
    st.latex(r"\text{P/E} = \frac{\text{share price}}{\text{earnings per share}}")
    for title, text in CONCEPTS:
        with st.expander(title):
            st.markdown(text)

with tab2:
    st.header("Hints for using the app")

    st.subheader("Quick start")
    st.markdown("""
1. Open the **Home** page and type a stock ticker in the sidebar (for example AAPL, MSFT or JPM).
2. Keep the defaults (last 5 years, monthly returns) or move the date slider or change the frequency.
3. Read the cards: live price, alpha, beta, R² and the **final recommendation**. The colored banner explains the reasons in plain English.
4. Scroll down for the regression chart, the **P/E check against competitors**, and the **Forward-Looking Outlook** (forecast, news and verdict).
5. Use the other pages to compare stocks, see the full regression table, and run the backtest.
6. Change the significance level or minimum R² in the sidebar and watch how the signal reacts.
""")

    st.subheader("Sidebar controls")
    st.markdown("""
| Control | What it does | Tip |
|---|---|---|
| Stock ticker | Which stock to analyze | Any Yahoo Finance symbol |
| Date range | Window used for the regression | Longer is steadier, shorter is more current |
| Return frequency | Daily, weekly or monthly returns | Monthly over about 5 years is the textbook choice |
| Significance level for alpha | How strict the test for alpha is (1%, 5%, 10%) | Stricter means fewer BUY and SELL signals |
| Minimum R² | How well the market must explain the stock for a BUY | Raise it to be more cautious |
| Competitors for the P/E check (Home only) | Your own list of competitors, comma-separated | Leave blank to use Yahoo Finance's industry list |
| News sentiment engine (Home only) | FinBERT with VADER fallback, or VADER only | Choose VADER only if FinBERT is slow |

Your sidebar choices stay when you switch pages.
""")

    st.subheader("What each page is for")
    st.markdown("""
| Page | Use it to |
|---|---|
| Home | Get the recommendation, see the valuation check, forecast and news |
| Peer Risk Comparison | Compare several stocks on beta, R², P/E and the market lines |
| Model Diagnostics | See the full regression table and residual plots |
| Backtest | Test the CAPM signal on data the model has not seen (click **Run backtest**) |
| How It Works & AI Use | Read the method, limitations, sources, AI use and source code |
| Concepts & Help | Look up a concept or get help (this page) |
""")

    st.subheader("Reading the results")
    st.markdown("""
- **HOLD is common.** Alpha is noisy, so it is often not statistically significant. That is normal.
- **Low R²** means beta is not very informative for that stock, so the app is cautious about a BUY.
- **The P/E check can only downgrade** a signal: BUY plus Expensive becomes HOLD, SELL plus Cheap becomes HOLD.
- **Forecast and news are context only.** They never change the recommendation.
- **The fan chart is a range of outcomes**, not a prediction.
- **Hover over the small (?) icons** next to metrics and controls for short explanations.
""")

    st.subheader("If something looks wrong")
    st.markdown("""
| What you see | What it means | What to do |
|---|---|---|
| No price data found for the ticker | The symbol is wrong or has no data | Check the symbol and the date range |
| Only N observations (need 24) | The window is too short | Widen the date range or use a higher frequency |
| Valuation check not used | The stock has no meaningful P/E, or fewer than 3 competitors had one | Type your own competitors in the sidebar |
| Insufficient news | Fewer than 3 recent headlines were found | Nothing is wrong, no sentiment flag is given |
| FinBERT could not be loaded, VADER used | The large model could not run in this environment | The app keeps working with VADER |
| Not enough daily price history | The forecast needs about a year of daily data | Try a stock with a longer history |
| First load is slow | The app was asleep, or FinBERT is loading | Wait a minute, or choose VADER only |
""")

st.caption(DISCLAIMER)
