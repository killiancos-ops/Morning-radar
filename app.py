"""
Morning Radar - Streamlit app (terminal style).
Reads the files written by pipeline.py in ./data
Run locally:  streamlit run app.py
"""
import html
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="Morning Radar", page_icon=":material/radar:", layout="wide",
                   initial_sidebar_state="collapsed")

AMBER, GREEN, RED, BLUE, GREY = "#ffa028", "#00d26a", "#ff4d4d", "#4da3ff", "#6f6f6f"

# ---------------------------------------------------------------- style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root { --amber:#ffa028; --green:#00d26a; --red:#ff4d4d; --line:#1f1f1f; --muted:#7a7a7a; --panel:#0c0c0c; }
html, body, [class*="css"], .stMarkdown, p, li, label, input { font-family:'IBM Plex Mono', monospace !important; }
.stApp { background:#050505; }
header[data-testid="stHeader"] { background:transparent; height:0; }
#MainMenu, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none !important; }
.block-container { padding-top:1.2rem; padding-bottom:3rem; max-width:1440px; }
h1, h2, h3 { font-family:'IBM Plex Mono', monospace !important; letter-spacing:.02em; }

/* top bar */
.mr-top { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--amber);
          padding:0 0 10px 0; margin-bottom:0; gap:24px; flex-wrap:wrap; }
.mr-brand { font-weight:700; font-size:26px; color:var(--amber); letter-spacing:.04em; }
.mr-brand .go { background:var(--amber); color:#000; font-size:13px; padding:2px 6px; margin-left:10px;
                vertical-align:middle; letter-spacing:.08em; }
.mr-sub { color:var(--muted); font-size:12px; letter-spacing:.12em; margin-top:2px; }
.mr-status { font-size:12px; color:#bdbdbd; text-align:right; line-height:1.7; letter-spacing:.06em; }
.mr-status b { color:#fff; font-weight:600; }
.up { color:var(--green) !important; } .dn { color:var(--red) !important; } .am { color:var(--amber) !important; }
.mu { color:var(--muted) !important; }

/* ticker tape */
.tape { overflow:hidden; white-space:nowrap; border-bottom:1px solid var(--line); background:#000;
        padding:7px 0; margin-bottom:18px; }
.tape-inner { display:inline-block; animation:scroll 60s linear infinite; }
.tape span.it { margin-right:42px; font-size:13px; letter-spacing:.05em; color:#cfcfcf; }
.tape span.tk { color:var(--amber); font-weight:600; margin-right:8px; }
@keyframes scroll { from { transform:translateX(0); } to { transform:translateX(-50%); } }

/* kpi tiles */
.kpis { display:grid; grid-template-columns:repeat(5, 1fr); gap:1px; background:var(--line);
        border:1px solid var(--line); margin-bottom:22px; }
.kpi { background:var(--panel); padding:12px 16px; }
.kpi .l { font-size:11px; color:var(--muted); letter-spacing:.14em; }
.kpi .v { font-size:26px; font-weight:600; color:#f2f2f2; margin-top:2px; }
@media (max-width:800px) { .kpis { grid-template-columns:repeat(2, 1fr); } }

/* section title */
.sec { font-size:12px; letter-spacing:.18em; color:var(--amber); border-bottom:1px solid var(--line);
       padding-bottom:6px; margin:26px 0 10px 0; font-weight:600; }

/* radar table */
.tbl-wrap { overflow-x:auto; border:1px solid var(--line); }
table.rt { width:100%; border-collapse:collapse; font-size:13.5px; }
table.rt th { text-align:right; color:var(--muted); font-weight:500; font-size:11px; letter-spacing:.12em;
              padding:9px 12px; border-bottom:1px solid #2a2a2a; background:#0a0a0a; white-space:nowrap; }
table.rt td { text-align:right; padding:9px 12px; border-bottom:1px solid #151515; white-space:nowrap; color:#e6e6e6; }
table.rt th.l, table.rt td.l { text-align:left; }
table.rt tr:hover td { background:#111a26; }
table.rt td.tk { color:var(--amber); font-weight:600; }
table.rt td.nm { font-family:'IBM Plex Sans', sans-serif !important; color:#d0d0d0; }
.tag { font-size:11px; padding:2px 6px; border:1px solid currentColor; letter-spacing:.08em; }
.bar { display:inline-block; width:70px; height:6px; background:#1d1d1d; vertical-align:middle; margin-left:8px; }
.bar i { display:block; height:6px; background:var(--amber); }

/* panels inside details */
.pn-h { font-size:11px; letter-spacing:.16em; color:var(--muted); margin:4px 0 6px 0; }
.drv { font-size:13px; padding:6px 0; border-bottom:1px solid #151515; display:flex; justify-content:space-between; gap:12px; }
.news a { color:#e6e6e6 !important; text-decoration:none; font-family:'IBM Plex Sans', sans-serif !important; font-size:13.5px; }
.news a:hover { color:var(--amber) !important; }
.news div { padding:6px 0; border-bottom:1px solid #151515; }
.news small { color:var(--muted); font-size:11px; }

/* streamlit widgets */
[data-testid="stExpander"] details { border:1px solid var(--line) !important; border-radius:0 !important; background:var(--panel); }
[data-testid="stExpander"] summary { font-size:13.5px; }
[data-testid="stExpander"] summary:hover { color:var(--amber); }
.stTabs [role="tablist"] { gap:0 !important; border-bottom:1px solid var(--line); }
.stTabs [role="tab"] { padding:8px 22px !important; border-radius:0 !important; margin:0 !important; }
.stTabs [role="tab"] p { font-family:'IBM Plex Mono', monospace; letter-spacing:.12em; font-size:13px; }
.stTabs [role="tab"][aria-selected="true"] { background:var(--amber) !important; }
.stTabs [role="tab"][aria-selected="true"] p { color:#000 !important; font-weight:600; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
[data-testid="stDataFrame"] { border:1px solid var(--line); }
.about { font-family:'IBM Plex Sans', sans-serif !important; max-width:820px; line-height:1.7; color:#cfcfcf; font-size:15px; }
.about b { color:var(--amber); font-family:'IBM Plex Mono', monospace; letter-spacing:.06em; font-size:13px; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data
@st.cache_data(ttl=1800)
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
e = html.escape


# ---------------------------------------------------------------- helpers
def cls(x):
    return "up" if x > 0 else "dn" if x < 0 else "mu"


def pct(x, d=1):
    return f"{x:+.{d}%}"


def call(a):
    """Expected next move: continuation keeps the direction, reversal flips it."""
    up = a["ret"] > 0
    if a["signal"] == "Continuation":
        return ("CONT ▲", "up") if up else ("CONT ▼", "dn")
    if a["signal"] == "Reversal":
        return ("REV ▼", "dn") if up else ("REV ▲", "up")
    return ("NO CALL", "mu")


def style(fig, h=320):
    fig.update_layout(
        height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#080808",
        font=dict(family="IBM Plex Mono, monospace", size=12, color="#bdbdbd"),
        margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
        legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#111", font_family="IBM Plex Mono"),
    )
    fig.update_xaxes(gridcolor="#161616", zeroline=False, linecolor="#2a2a2a", showspikes=True,
                     spikecolor="#444", spikethickness=1)
    fig.update_yaxes(gridcolor="#161616", zeroline=False, linecolor="#2a2a2a", side="right")
    return fig


def price_chart(ticker, days=130, events=None, h=300):
    s = D["prices"][ticker].dropna().iloc[-days:] if ticker in D["prices"] else pd.Series(dtype=float)
    color = GREEN if len(s) > 1 and s.iloc[-1] >= s.iloc[0] else RED
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines", name=ticker,
                               line=dict(width=1.8, color=AMBER), fill="tozeroy",
                               fillcolor="rgba(255,160,40,0.06)"))
    if len(s):
        fig.update_yaxes(range=[s.min() * 0.97, s.max() * 1.03])
        fig.add_hline(y=s.iloc[-1], line=dict(color=color, width=1, dash="dot"))
    if events is not None and len(events):
        ev = events[events["date"] >= s.index.min()] if len(s) else events
        for label, c in [("Continued", GREEN), ("Reversed", RED), ("Pending", GREY)]:
            x = ev[ev["outcome"] == label]
            fig.add_trace(go.Scatter(x=x["date"], y=s.reindex(x["date"]).values if len(s) else [],
                                     mode="markers", name=label,
                                     marker=dict(size=9, color=c, symbol="diamond",
                                                 line=dict(width=1, color="#000"))))
    fig.update_layout(showlegend=events is not None)
    return style(fig, h)


# ---------------------------------------------------------------- header
try:
    as_of = datetime.strptime(meta["as_of"], "%Y-%m-%d").strftime("%d-%b-%y").upper()
except Exception:
    as_of = meta["as_of"]
spx, vix = meta["spy_ret_today"], meta["vix_today"]
st.markdown(f"""
<div class="mr-top">
  <div><div class="mr-brand">MORNING RADAR<span class="go">&lt;GO&gt;</span></div>
       <div class="mr-sub">S&amp;P 500 ABNORMAL MOVE MONITOR · SALES DESK</div></div>
  <div class="mr-status">CLOSE <b>{as_of}</b> &nbsp;|&nbsp; SPX <b class="{cls(spx)}">{pct(spx, 2)}</b>
       &nbsp;|&nbsp; VIX <b>{vix:.2f}</b><br>
       <span class="mu">UPDATED {e(meta['updated_utc'])} UTC · {meta['stocks']} STOCKS SCANNED</span></div>
</div>
""", unsafe_allow_html=True)

if alerts:
    items = "".join(
        f'<span class="it"><span class="tk">{e(a["ticker"])}</span>'
        f'<span class="{cls(a["ret"])}">{pct(a["ret"])} {"▲" if a["ret"] > 0 else "▼"}</span>'
        f'<span class="mu"> &nbsp;{a["rel_vol"]:.1f}x VOL</span></span>' for a in alerts)
    st.markdown(f'<div class="tape"><div class="tape-inner">{items}{items}</div></div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["1 RADAR", "2 STOCK", "3 MODEL", "4 ABOUT"])

# ---------------------------------------------------------------- radar
with tab1:
    n_cont = sum(a["signal"] == "Continuation" for a in alerts)
    n_rev = sum(a["signal"] == "Reversal" for a in alerts)
    st.markdown(f"""
    <div class="kpis">
      <div class="kpi"><div class="l">ABNORMAL MOVES</div><div class="v am">{meta['events_today']}</div></div>
      <div class="kpi"><div class="l">WITH EARNINGS</div><div class="v">{meta['earnings_today']}</div></div>
      <div class="kpi"><div class="l">CONT / REV CALLS</div><div class="v"><span class="up">{n_cont}</span>
           <span class="mu">/</span> <span class="dn">{n_rev}</span></div></div>
      <div class="kpi"><div class="l">S&amp;P 500</div><div class="v {cls(spx)}">{pct(spx, 2)}</div></div>
      <div class="kpi"><div class="l">VIX</div><div class="v">{vix:.2f}</div></div>
    </div>""", unsafe_allow_html=True)

    if not alerts:
        st.info("No abnormal move today.")
    else:
        rows = ""
        for i, a in enumerate(alerts, 1):
            c, cc = call(a)
            earn = '<span class="tag am">EARN</span>' if a["earnings"] else '<span class="mu">·</span>'
            rows += f"""<tr>
              <td class="l mu">{i:02d}</td><td class="l tk">{e(a['ticker'])}</td>
              <td class="l nm">{e(str(a['name']))}</td><td class="l mu">{e(str(a['sector'])).upper()}</td>
              <td class="{cls(a['ret'])}">{pct(a['ret'])}</td>
              <td class="{cls(a['z'])}">{a['z']:+.1f}σ</td>
              <td>{a['rel_vol']:.1f}x</td><td>{earn}</td>
              <td>{a['p_cont']:.0%}<span class="bar"><i style="width:{a['p_cont'] * 100:.0f}%"></i></span></td>
              <td><span class="tag {cc}">{c}</span></td></tr>"""
        rows = " ".join(rows.split())
        st.markdown(f"""
        <div class="sec">TOP {len(alerts)} ABNORMAL MOVES · RANKED BY ANOMALY SCORE</div>
        <div class="tbl-wrap"><table class="rt">
          <tr><th class="l">#</th><th class="l">TICKER</th><th class="l">NAME</th><th class="l">SECTOR</th>
              <th>CHG</th><th>VS SECTOR</th><th>VOLUME</th><th>EARN</th><th>P(CONT 5D)</th><th>CALL</th></tr>
          {rows}</table></div>""", unsafe_allow_html=True)

        st.markdown('<div class="sec">DETAIL · CLICK A LINE</div>', unsafe_allow_html=True)
        for a in alerts:
            c, cc = call(a)
            color = "green" if a["ret"] > 0 else "red"
            ccol = {"up": "green", "dn": "red"}.get(cc, "gray")
            with st.expander(f"**:orange[{a['ticker']}]** {a['name']}  :{color}[{pct(a['ret'])}]  "
                             f":{ccol}[{c}]  {a['p_cont']:.0%}"):
                left, right = st.columns([3, 2], gap="large")
                with left:
                    st.plotly_chart(price_chart(a["ticker"]), width="stretch",
                                    config={"displayModeBar": False})
                with right:
                    drv = "".join(
                        f'<div class="drv"><span>{e(r["text"])}</span>'
                        f'<span class="{"am" if r["pushes"] == "continuation" else "mu"}">'
                        f'{"→ CONT" if r["pushes"] == "continuation" else "→ REV"}</span></div>'
                        for r in a["reasons"])
                    info = []
                    if a["earnings"]:
                        s = f" · SURPRISE {a['surprise']:+.0f}%" if a["surprise"] is not None else ""
                        info.append(f'<span class="am">EARNINGS RELEASED{s}</span>')
                    if a["next_earnings"]:
                        info.append(f'NEXT EARNINGS <b>{e(a["next_earnings"])}</b>')
                    news = "".join(
                        f'<div><a href="{e(n["url"] or "#")}" target="_blank">{e(n["title"])}</a><br>'
                        f'<small>{e(n["publisher"] or "")} {e(n["date"] or "")}</small></div>'
                        for n in a["news"]) or '<div class="mu">No recent headline.</div>'
                    st.markdown(f"""
                    <div class="pn-h">MODEL DRIVERS (SHAP)</div>{drv}
                    <div class="pn-h" style="margin-top:16px">CALENDAR</div>
                    <div style="font-size:13px">{"<br>".join(info) or '<span class="mu">No earnings date found.</span>'}</div>
                    <div class="pn-h" style="margin-top:16px">NEWS</div><div class="news">{news}</div>
                    """, unsafe_allow_html=True)

# ---------------------------------------------------------------- stock
with tab2:
    tickers = sorted(D["prices"].columns)
    default = alerts[0]["ticker"] if alerts else tickers[0]
    t = st.selectbox("TICKER", tickers, index=tickers.index(default) if default in tickers else 0)
    ev = D["events"][D["events"]["ticker"] == t].copy()
    ev["outcome"] = "Pending"
    ok = ev["fwd_5"].notna()
    ev.loc[ok, "outcome"] = (ev.loc[ok, "fwd_5"] * ev.loc[ok, "direction"] > 0).map(
        {True: "Continued", False: "Reversed"})
    s = D["prices"][t].dropna()
    n_c, n_r = (ev["outcome"] == "Continued").sum(), (ev["outcome"] == "Reversed").sum()
    last_ret = s.iloc[-1] / s.iloc[-2] - 1 if len(s) > 1 else 0
    st.markdown(f"""
    <div class="kpis">
      <div class="kpi"><div class="l">LAST</div><div class="v">{s.iloc[-1]:.2f}</div></div>
      <div class="kpi"><div class="l">1D</div><div class="v {cls(last_ret)}">{pct(last_ret, 2)}</div></div>
      <div class="kpi"><div class="l">ABNORMAL MOVES SINCE 2015</div><div class="v am">{len(ev)}</div></div>
      <div class="kpi"><div class="l">CONTINUED</div><div class="v up">{n_c}</div></div>
      <div class="kpi"><div class="l">REVERSED</div><div class="v dn">{n_r}</div></div>
    </div>""", unsafe_allow_html=True)
    st.plotly_chart(price_chart(t, days=500, events=ev, h=420), width="stretch",
                    config={"displayModeBar": False})
    st.caption("◆ past abnormal moves · green = kept going the same way over 5 days vs its sector · red = came back")
    show = ev.sort_values("date", ascending=False)[["date", "ret", "z", "rel_vol", "earnings", "p_lgb",
                                                   "fwd_5", "outcome"]]
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "date": st.column_config.DateColumn("DATE"),
        "ret": st.column_config.NumberColumn("CHG", format="percent"),
        "z": st.column_config.NumberColumn("SIGMA", format="%+.1f"),
        "rel_vol": st.column_config.NumberColumn("VOL X", format="%.1f"),
        "earnings": st.column_config.CheckboxColumn("EARN"),
        "p_lgb": st.column_config.NumberColumn("P(CONT)", format="percent"),
        "fwd_5": st.column_config.NumberColumn("NEXT 5D VS SECTOR", format="percent"),
        "outcome": st.column_config.TextColumn("OUTCOME"),
    })

# ---------------------------------------------------------------- model
with tab3:
    m = D["metrics"]
    if len(m):
        h = st.radio("HORIZON (DAYS)", sorted(m["horizon"].unique()), index=1, horizontal=True)
        mh = m[m["horizon"] == h]
        avg = mh.groupby("model")["auc"].mean()
        st.markdown(f"""
        <div class="kpis">
          <div class="kpi"><div class="l">AVG AUC · LIGHTGBM</div><div class="v am">{avg.get('LightGBM', float('nan')):.3f}</div></div>
          <div class="kpi"><div class="l">AVG AUC · LOGISTIC</div><div class="v">{avg.get('Logistic', float('nan')):.3f}</div></div>
          <div class="kpi"><div class="l">COIN FLIP</div><div class="v mu">0.500</div></div>
          <div class="kpi"><div class="l">MOVES THAT CONTINUED</div><div class="v">{mh['base_rate'].mean():.1%}</div></div>
          <div class="kpi"><div class="l">TEST MOVES</div><div class="v">{int(mh.groupby('year')['n'].first().sum()):,}</div></div>
        </div>
        <div class="sec">OUT-OF-SAMPLE AUC BY YEAR · TRAINED ON THE PAST, TESTED ON EACH YEAR</div>
        """, unsafe_allow_html=True)
        fig = go.Figure()
        for name, c in [("LightGBM", AMBER), ("Logistic", "#5a5a5a")]:
            x = mh[mh["model"] == name]
            fig.add_trace(go.Bar(x=x["year"].astype(str), y=x["auc"], name=name, marker_color=c,
                                 text=x["auc"].map("{:.3f}".format), textposition="outside"))
        fig.add_hline(y=0.5, line=dict(color="#888", dash="dash", width=1), annotation_text="COIN FLIP",
                      annotation_font_color="#888")
        fig.update_layout(barmode="group", yaxis_range=[min(0.4, mh["auc"].min() - 0.03), max(0.65, mh["auc"].max() + 0.03)], hovermode=False)
        st.plotly_chart(style(fig, 340), width="stretch", config={"displayModeBar": False})

    s = D["strategy"]
    if len(s):
        st.markdown('<div class="sec">BACKTEST · 5-DAY HOLD VS SECTOR · 10 BP COST · CUMULATIVE RETURN PER TRADE</div>',
                    unsafe_allow_html=True)
        fig = go.Figure()
        for col, c in zip(s.columns, [AMBER, BLUE, GREY]):
            fig.add_trace(go.Scatter(x=s.index, y=s[col], name=col, mode="lines", line=dict(color=c, width=1.6)))
        fig.add_hline(y=0, line=dict(color="#333", width=1))
        st.plotly_chart(style(fig, 340), width="stretch", config={"displayModeBar": False})
        summ = D["strategy_summary"]
        rows = "".join(f"""<tr><td class="l tk">{e(r.strategy).upper()}</td><td>{r.trades:,}</td>
            <td class="{cls(r.avg_return_bp)}">{r.avg_return_bp:+.1f} bp</td><td>{r.hit_rate:.1%}</td></tr>"""
                       for r in summ.itertuples())
        st.markdown(f"""<div class="tbl-wrap"><table class="rt"><tr><th class="l">STRATEGY</th><th>TRADES</th>
            <th>AVG / TRADE</th><th>HIT RATE</th></tr>{rows}</table></div>
            <div class="mu" style="font-size:11px;margin-top:6px">Trades overlap (5-day hold), so this is an
            average per trade, not a fund track record.</div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    if len(D["calibration"]):
        cal = D["calibration"]
        with c1:
            st.markdown('<div class="sec">CALIBRATION · PREDICTED VS REALIZED</div>', unsafe_allow_html=True)
            fig = go.Figure(go.Scatter(x=[0.3, 0.7], y=[0.3, 0.7], mode="lines", name="perfect",
                                       line=dict(color="#444", dash="dash")))
            fig.add_trace(go.Scatter(x=cal["predicted"], y=cal["realized"], mode="markers+lines", name="model",
                                     marker=dict(size=(cal["n"] / cal["n"].max() * 22 + 6), color=AMBER),
                                     line=dict(color=AMBER, width=1), text=cal["n"],
                                     hovertemplate="pred %{x:.2f} · real %{y:.2f} · n %{text}<extra></extra>"))
            fig.update_layout(hovermode="closest", showlegend=False)
            st.plotly_chart(style(fig, 320), width="stretch", config={"displayModeBar": False})
    if len(D["importance"]):
        imp = D["importance"].sort_values("mean_abs_shap")
        with c2:
            st.markdown('<div class="sec">WHAT DRIVES THE MODEL · MEAN |SHAP|</div>', unsafe_allow_html=True)
            fig = go.Figure(go.Bar(x=imp["mean_abs_shap"], y=imp["feature"].str.upper(), orientation="h",
                                   marker_color=AMBER))
            fig.update_layout(hovermode=False)
            fig.update_yaxes(side="left")
            st.plotly_chart(style(fig, 320), width="stretch", config={"displayModeBar": False})

    if len(D["detection"]):
        det = D["detection"]
        rows = "".join(f"""<tr><td class="l am">{int(r.year)}</td><td>{int(r.if_events)}</td><td>{int(r._3)}</td>
            <td>{r.overlap_share:.0%}</td><td>{r.if_earnings_share:.0%}</td><td>{r._6:.0%}</td>
            <td>{r.if_abs_move_next5d:.1%}</td><td>{r._8:.1%}</td></tr>""" for r in det.itertuples())
        st.markdown(f"""<div class="sec">DETECTION · ISOLATION FOREST VS 3-SIGMA RULE</div>
            <div class="tbl-wrap"><table class="rt"><tr><th class="l">YEAR</th><th>IF MOVES</th><th>3σ MOVES</th>
            <th>OVERLAP</th><th>IF EARN</th><th>3σ EARN</th><th>IF |NEXT 5D|</th><th>3σ |NEXT 5D|</th></tr>
            {rows}</table></div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- about
with tab4:
    st.markdown(f"""
    <div class="about">
    <p><b>WHAT</b><br>Every evening, Morning Radar scans the S&amp;P 500, finds the stocks that moved abnormally
    once the market and the sector are taken out, and estimates whether the move will continue or reverse.
    Built for a sales desk morning call. Student project, Machine Learning for Finance, emlyon business school.</p>
    <p><b>DATA</b><br>Yahoo Finance via yfinance. {meta['stocks']} stocks since 2015, the 11 sector ETFs, VIX,
    earnings dates with EPS surprise, and news.</p>
    <p><b>DETECTION</b><br>Each day, the move of a stock is measured against its sector and its usual volatility,
    with volume, opening gap and intraday range. An Isolation Forest flags the 1% most unusual days. It is
    compared with a simple 3-sigma rule.</p>
    <p><b>PREDICTION</b><br>For each flagged move, LightGBM and a logistic regression estimate the probability that
    the stock keeps going the same way over 1, 5 and 10 days. Walk-forward test from 2023, retrained every
    year. SHAP turns each prediction into plain reasons.</p>
    <p><b>LIMITS</b><br>Today's index members only (survivorship bias). Daily data only. Free data is not always
    clean. Yahoo keeps only recent news.</p>
    </div>""", unsafe_allow_html=True)
