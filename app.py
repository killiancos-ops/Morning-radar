"""
Morning Radar - Streamlit app.
Reads the files written by pipeline.py in ./data
Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="Morning Radar", page_icon="📡", layout="wide")


@st.cache_data(ttl=3600)
def load():
    with open(DATA / "alerts.json") as f:
        alerts = json.load(f)
    with open(DATA / "meta.json") as f:
        meta = json.load(f)
    d = {"alerts": alerts, "meta": meta,
         "events": pd.read_parquet(DATA / "events.parquet"),
         "prices": pd.read_parquet(DATA / "prices.parquet")}
    for name in ["metrics", "strategy_summary", "calibration", "importance", "detection"]:
        p = DATA / f"{name}.csv"
        d[name] = pd.read_csv(p) if p.exists() else pd.DataFrame()
    p = DATA / "strategy.csv"
    d["strategy"] = pd.read_csv(p, index_col=0, parse_dates=True) if p.exists() else pd.DataFrame()
    return d


if not (DATA / "alerts.json").exists():
    st.error("No data yet. Run `python pipeline.py` first.")
    st.stop()

D = load()
meta, alerts = D["meta"], D["alerts"]["alerts"]

st.sidebar.title("📡 Morning Radar")
page = st.sidebar.radio("Page", ["Today's radar", "Stock view", "Model performance", "About"])
st.sidebar.caption(f"Data as of the close of {meta['as_of']}\n\nUpdated {meta['updated_utc']} UTC")


def price_chart(ticker, days=130, events=None):
    s = D["prices"][ticker].dropna().iloc[-days:] if ticker in D["prices"] else pd.Series(dtype=float)
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines", name=ticker, line=dict(width=2)))
    if events is not None and len(events):
        ev = events[events["date"] >= s.index.min()] if len(s) else events
        for label, color, mask in [("Continued", "#16a34a", ev["outcome"] == "Continued"),
                                   ("Reversed", "#dc2626", ev["outcome"] == "Reversed"),
                                   ("Pending", "#6b7280", ev["outcome"] == "Pending")]:
            e = ev[mask]
            y = s.reindex(e["date"]).values if len(s) else []
            fig.add_trace(go.Scatter(x=e["date"], y=y, mode="markers", name=label,
                                     marker=dict(size=11, color=color, line=dict(width=1, color="white"))))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=events is not None,
                      legend=dict(orientation="h", y=1.1))
    return fig


# ---------------------------------------------------------------- page 1
if page == "Today's radar":
    st.title("Today's radar")
    st.caption("The S&P 500 stocks that moved the most abnormally yesterday, once the market and the sector "
               "are taken out, and what usually happens next.")
    c = st.columns(4)
    c[0].metric("Abnormal moves", meta["events_today"])
    c[1].metric("With earnings", meta["earnings_today"])
    c[2].metric("S&P 500", f"{meta['spy_ret_today']:+.2%}")
    c[3].metric("VIX", f"{meta['vix_today']:.1f}")

    if not alerts:
        st.info("No abnormal move today.")
        st.stop()

    tab = pd.DataFrame([{
        "Ticker": a["ticker"], "Name": a["name"], "Sector": a["sector"],
        "Move": a["ret"], "vs sector (sigma)": a["z"], "Volume x": a["rel_vol"],
        "Earnings": "Yes" if a["earnings"] else "", "P(continue 5d)": a["p_cont"], "Signal": a["signal"],
    } for a in alerts])
    st.dataframe(tab, hide_index=True, width="stretch", column_config={
        "Move": st.column_config.NumberColumn(format="percent"),
        "vs sector (sigma)": st.column_config.NumberColumn(format="%+.1f"),
        "Volume x": st.column_config.NumberColumn(format="%.1f"),
        "P(continue 5d)": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
    })

    st.subheader("Details")
    for a in alerts:
        icon = {"Continuation": "🟢", "Reversal": "🔴"}.get(a["signal"], "⚪")
        with st.expander(f"{icon} {a['ticker']} · {a['name']} · {a['ret']:+.1%} · {a['signal']} "
                         f"({a['p_cont']:.0%} continuation)"):
            left, right = st.columns([3, 2])
            left.plotly_chart(price_chart(a["ticker"]), width="stretch")
            right.markdown("**Why**")
            for r in a["reasons"]:
                right.markdown(f"- {r['text']} → pushes toward *{r['pushes']}*")
            if a["earnings"]:
                s = f" (EPS surprise {a['surprise']:+.0f}%)" if a["surprise"] is not None else ""
                right.markdown(f"**Earnings** released{s}")
            if a["next_earnings"]:
                right.markdown(f"**Next earnings** {a['next_earnings']}")
            right.markdown("**News**")
            if a["news"]:
                for n in a["news"]:
                    right.markdown(f"- [{n['title']}]({n['url']}) · {n['publisher']} {n['date']}")
            else:
                right.caption("No recent headline found.")

# ---------------------------------------------------------------- page 2
elif page == "Stock view":
    st.title("Stock view")
    tickers = sorted(D["prices"].columns)
    default = alerts[0]["ticker"] if alerts else tickers[0]
    t = st.selectbox("Stock", tickers, index=tickers.index(default) if default in tickers else 0)
    ev = D["events"][D["events"]["ticker"] == t].copy()
    ev["outcome"] = "Pending"
    ok = ev["fwd_5"].notna()
    ev.loc[ok, "outcome"] = (ev.loc[ok, "fwd_5"] * ev.loc[ok, "direction"] > 0).map(
        {True: "Continued", False: "Reversed"})
    st.plotly_chart(price_chart(t, days=500, events=ev), width="stretch")
    st.caption("Dots are past abnormal moves. Green: the stock kept going the same way over 5 days "
               "(vs its sector). Red: it came back.")
    st.markdown(f"**{len(ev)} abnormal moves since 2015**, "
                f"{(ev['outcome'] == 'Continued').sum()} continued, {(ev['outcome'] == 'Reversed').sum()} reversed.")
    show = ev.sort_values("date", ascending=False)[["date", "ret", "z", "rel_vol", "earnings", "p_lgb",
                                                   "fwd_5", "outcome"]]
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "date": st.column_config.DateColumn("Date"),
        "ret": st.column_config.NumberColumn("Move", format="percent"),
        "z": st.column_config.NumberColumn("Sigma", format="%+.1f"),
        "rel_vol": st.column_config.NumberColumn("Volume x", format="%.1f"),
        "p_lgb": st.column_config.NumberColumn("P(continue)", format="percent"),
        "fwd_5": st.column_config.NumberColumn("Next 5d vs sector", format="percent"),
    })

# ---------------------------------------------------------------- page 3
elif page == "Model performance":
    st.title("Model performance")
    st.caption("Out-of-sample only. Each year the models are trained on the past and tested on that year.")

    m = D["metrics"]
    if len(m):
        st.subheader("Can we predict continuation vs reversal?")
        h = st.radio("Horizon (days)", sorted(m["horizon"].unique()), index=1, horizontal=True)
        mh = m[m["horizon"] == h]
        fig = px.bar(mh, x="year", y="auc", color="model", barmode="group", text_auto=".3f")
        fig.add_hline(y=0.5, line_dash="dash", annotation_text="coin flip")
        fig.update_layout(height=330, yaxis_range=[0.4, max(0.65, mh["auc"].max() + 0.02)],
                          margin=dict(t=20, b=10))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(mh.pivot(index="year", columns="model", values=["auc", "accuracy"]).round(3),
                     width="stretch")
        st.caption(f"Base rate (share of moves that continued): {mh['base_rate'].mean():.1%}")

    s = D["strategy"]
    if len(s):
        st.subheader("Simple backtest (5 days, vs sector, 10 bp cost)")
        st.plotly_chart(px.line(s, labels={"value": "Cumulative return per trade", "date": ""}).update_layout(
            height=330, margin=dict(t=20, b=10)), width="stretch")
        st.dataframe(D["strategy_summary"].round(3), hide_index=True, width="stretch")
        st.caption("Trades overlap (5-day holding), so this is an average return per trade, not a fund.")

    c1, c2 = st.columns(2)
    if len(D["calibration"]):
        cal = D["calibration"]
        fig = px.scatter(cal, x="predicted", y="realized", size="n", hover_data=["bucket", "n"])
        fig.add_trace(go.Scatter(x=[0.3, 0.7], y=[0.3, 0.7], mode="lines", name="perfect",
                                 line=dict(dash="dash")))
        fig.update_layout(height=320, margin=dict(t=30, b=10), title="Calibration")
        c1.plotly_chart(fig, width="stretch")
    if len(D["importance"]):
        imp = D["importance"].sort_values("mean_abs_shap")
        fig = px.bar(imp, x="mean_abs_shap", y="feature", orientation="h", title="What drives the model (SHAP)")
        fig.update_layout(height=320, margin=dict(t=30, b=10))
        c2.plotly_chart(fig, width="stretch")

    if len(D["detection"]):
        st.subheader("Isolation Forest vs 3-sigma rule")
        st.dataframe(D["detection"].round(3), hide_index=True, width="stretch")

# ---------------------------------------------------------------- page 4
else:
    st.title("About")
    st.markdown(f"""
**Morning Radar** is a student project (Machine Learning for Finance, emlyon business school).

**Data** Yahoo Finance via yfinance, {meta['stocks']} S&P 500 stocks since 2015, sector ETFs, VIX,
earnings dates and news.

**Detection** For each stock and day, the move is measured against its sector and its usual volatility,
together with volume, opening gap and intraday range. An Isolation Forest flags the top 1% most unusual
days. It is compared with a simple 3-sigma rule.

**Prediction** For each flagged move, LightGBM and a logistic regression estimate the probability that the
stock keeps going the same way over 1, 5 and 10 days. Walk-forward test from 2023, retrained every year.
SHAP turns each prediction into plain reasons.

**Limits** Today's index members only (survivorship bias), daily data only, free data is not always clean,
news history is short on Yahoo.
""")
