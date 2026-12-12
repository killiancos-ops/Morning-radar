"""
Morning Radar - data and model pipeline.

Runs every evening after the US close (GitHub Actions) or by hand:
    python pipeline.py

Steps
  1. S&P 500 universe (Wikipedia) + daily prices (yfinance) since 2015
  2. Earnings dates and EPS surprise (yfinance)
  3. Features: move vs sector, z-score, relative volume, gap, range, trend
  4. Detection: Isolation Forest vs a simple 3-sigma rule
  5. Prediction: will the move continue or reverse over 1, 5, 10 days?
     LightGBM vs logistic regression, walk-forward test 2023 -> today
  6. Explanation with SHAP + news for today's alerts
Everything the app needs is written in ./data
"""
import json
import time
import warnings
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
import shap
import yfinance as yf
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- settings
DATA = Path(__file__).parent / "data"
DATA.mkdir(exist_ok=True)

START = "2015-01-01"
FIRST_TEST_YEAR = 2023      # walk-forward test starts here
HORIZONS = [1, 5, 10]       # days after the move
MAIN_H = 5                  # horizon shown in the app
IF_QUANTILE = 0.99          # top 1% most unusual days = event
MIN_ABS_Z = 1.5             # and the stock must really have moved
TOP_N = 10                  # alerts shown each morning
COST = 0.001                # 10 bp per trade in the backtest
EARNINGS_REFRESH_DAYS = 7   # earnings dates are slow to download

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SECTOR_ETF = {
    "Information Technology": "XLK", "Financials": "XLF", "Health Care": "XLV",
    "Consumer Discretionary": "XLY", "Consumer Staples": "XLP", "Energy": "XLE",
    "Industrials": "XLI", "Materials": "XLB", "Utilities": "XLU",
    "Real Estate": "XLRE", "Communication Services": "XLC",
}

DET_FEATS = ["abs_z", "log_rel_vol", "abs_gap_z", "log_range"]
PRED_FEATS = ["abs_z", "rel_vol", "gap_dir", "range_ratio", "earnings", "surprise_dir",
              "mom_dir", "mkt_dir", "sec_dir", "vix", "anomaly", "sector_code"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------- 1. data
def get_universe():
    """Current S&P 500 members with name and sector."""
    cache = DATA / "universe.csv"
    try:
        html = requests.get(WIKI_URL, headers={"User-Agent": "Mozilla/5.0 (MorningRadar student project)"},
                            timeout=30).text
        t = pd.read_html(StringIO(html), attrs={"id": "constituents"})[0]
        uni = pd.DataFrame({
            "ticker": t["Symbol"].str.replace(".", "-", regex=False),  # BRK.B -> BRK-B for Yahoo
            "name": t["Security"],
            "sector": t["GICS Sector"],
        })
        uni.to_csv(cache, index=False)
    except Exception as e:
        log(f"Wikipedia failed ({e}), using cached universe")
        uni = pd.read_csv(cache)
    return uni


def download_prices(tickers, start=START):
    """Daily OHLCV, adjusted for splits and dividends. Returns a dict of wide frames."""
    frames = []
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        df = yf.download(chunk, start=start, auto_adjust=True, progress=False,
                         threads=True, group_by="column", multi_level_index=True)
        if df is not None and not df.empty:
            frames.append(df)
        time.sleep(1)
    raw = pd.concat(frames, axis=1).sort_index()
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    out = {f: raw[f].astype("float64") for f in ["Open", "High", "Low", "Close", "Volume"]}
    return out


def get_earnings(tickers):
    """Past and upcoming earnings dates with EPS surprise. Cached for a week."""
    cache = DATA / "earnings.csv"
    if cache.exists():
        age = (time.time() - cache.stat().st_mtime) / 86400
        old = pd.read_csv(cache, parse_dates=["date"])
        if age < EARNINGS_REFRESH_DAYS and old["ticker"].nunique() > 0.8 * len(tickers):
            return old
    rows, fails = [], 0
    for t in tickers:
        try:
            ed = yf.Ticker(t).get_earnings_dates(limit=60)
            fails = 0
        except Exception:
            ed, fails = None, fails + 1
        if fails >= 25:
            log("Too many earnings failures in a row (Yahoo rate limit?), stopping here")
            break
        if ed is None or ed.empty:
            continue
        ed = ed.reset_index()
        dates = pd.to_datetime(ed.iloc[:, 0], utc=True).dt.tz_convert("America/New_York")
        rows.append(pd.DataFrame({
            "ticker": t,
            "date": dates.dt.tz_localize(None).dt.normalize(),
            "surprise": pd.to_numeric(ed.get("Surprise(%)"), errors="coerce"),
            "reported": pd.to_numeric(ed.get("Reported EPS"), errors="coerce").notna(),
        }))
        time.sleep(0.3)
    if not rows:
        log("No earnings dates downloaded")
        return pd.read_csv(cache, parse_dates=["date"]) if cache.exists() else \
            pd.DataFrame(columns=["ticker", "date", "surprise", "reported"])
    earn = pd.concat(rows, ignore_index=True).drop_duplicates(["ticker", "date"])
    earn.to_csv(cache, index=False)
    return earn


def get_news(ticker, n=3):
    """Latest headlines for one ticker (Yahoo only keeps recent news)."""
    out = []
    try:
        items = yf.Ticker(ticker).get_news(count=n)
    except Exception:
        return out
    for it in items[:n]:
        c = it.get("content", it) or {}
        url = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") \
            or c.get("link")
        out.append({
            "title": c.get("title", ""),
            "publisher": (c.get("provider") or {}).get("displayName") or c.get("publisher", ""),
            "date": (c.get("pubDate") or "")[:10],
            "url": url,
        })
    return [x for x in out if x["title"]]


# ---------------------------------------------------------------- 2. features
def build_panel(px, etf, uni, earn):
    """One row per stock and day with all the features."""
    close, open_, high, low, vol = px["Close"], px["Open"], px["High"], px["Low"], px["Volume"]
    idx = close.index
    tickers = list(close.columns)
    sector_of = uni.set_index("ticker")["sector"].to_dict()

    ret = close.pct_change(fill_method=None)
    spy_ret = etf["Close"]["SPY"].reindex(idx).pct_change(fill_method=None)
    vix = etf["Close"]["^VIX"].reindex(idx).ffill()

    # sector return (SPY before the sector ETF existed, e.g. XLC in 2018)
    etf_ret = {e: etf["Close"][e].reindex(idx).pct_change(fill_method=None).combine_first(spy_ret)
               for e in SECTOR_ETF.values() if e in etf["Close"]}
    sec_ret = pd.DataFrame({t: etf_ret.get(SECTOR_ETF.get(sector_of.get(t)), spy_ret) for t in tickers},
                           index=idx)

    # beta to the sector on the last 120 days (known the day before -> no look-ahead)
    w, mp = 120, 60
    mx, my = ret.rolling(w, min_periods=mp).mean(), sec_ret.rolling(w, min_periods=mp).mean()
    cov = (ret * sec_ret).rolling(w, min_periods=mp).mean() - mx * my
    var = (sec_ret ** 2).rolling(w, min_periods=mp).mean() - my ** 2
    beta = (cov / var).shift(1).clip(-1, 3)

    resid = ret - beta * sec_ret                                  # move that is specific to the stock
    sigma = resid.rolling(60, min_periods=40).std().shift(1)      # its usual size
    z = resid / sigma
    rel_vol = vol / vol.rolling(20, min_periods=15).mean().shift(1)
    gap_z = (open_ / close.shift(1) - 1) / sigma
    hl = (high - low) / close
    range_ratio = hl / hl.rolling(20, min_periods=15).mean().shift(1)
    mom20 = close.shift(1) / close.shift(21) - 1                  # trend before the day

    # what happens next: return vs sector over h days
    sec_idx = (1 + sec_ret.fillna(0)).cumprod()
    fwd = {h: close.shift(-h) / close - sec_idx.shift(-h) / sec_idx for h in HORIZONS}

    wide = {"ret": ret, "sec_ret": sec_ret, "resid": resid, "z": z, "rel_vol": rel_vol,
            "gap_z": gap_z, "range_ratio": range_ratio, "mom20": mom20, "close": close}
    wide.update({f"fwd_{h}": f for h, f in fwd.items()})
    panel = pd.concat({k: v.stack() for k, v in wide.items()}, axis=1)
    panel.index.names = ["date", "ticker"]
    panel = panel.reset_index().dropna(subset=["z", "rel_vol", "gap_z", "range_ratio"])
    panel = panel[(panel["close"] > 1) & np.isfinite(panel["z"])]

    panel["spy_ret"] = panel["date"].map(spy_ret)
    panel["vix"] = panel["date"].map(vix)
    panel["sector"] = panel["ticker"].map(sector_of)
    panel["sector_code"] = panel["sector"].map({s: i for i, s in enumerate(sorted(SECTOR_ETF))}).fillna(-1)
    panel["name"] = panel["ticker"].map(uni.set_index("ticker")["name"])

    # earnings: results before the open move the stock the same day, after the close the next day,
    # so a day counts as "earnings" if results came out that day or the trading day before
    panel["earnings"], panel["surprise"] = 0, np.nan
    if len(earn):
        e = earn[earn["date"] <= idx[-1]].copy()
        pos = idx.searchsorted(e["date"])
        e = e[pos < len(idx)]
        pos = pos[pos < len(idx)]
        d0 = pd.DataFrame({"ticker": e["ticker"].values, "date": idx[pos], "surprise": e["surprise"].values})
        d1 = d0.copy()
        d1["date"] = idx[np.minimum(pos + 1, len(idx) - 1)]
        flags = pd.concat([d0, d1]).drop_duplicates(["ticker", "date"])
        flags["earnings"] = 1
        panel = panel.drop(columns=["earnings", "surprise"]).merge(flags, on=["ticker", "date"], how="left")
        panel["earnings"] = panel["earnings"].fillna(0).astype(int)

    # clean versions used by the models
    panel["abs_z"] = panel["z"].abs()
    panel["log_rel_vol"] = np.log(panel["rel_vol"].clip(0.05, 50))
    panel["abs_gap_z"] = panel["gap_z"].abs()
    panel["log_range"] = np.log(panel["range_ratio"].clip(0.05, 50))
    panel["direction"] = np.sign(panel["z"])
    panel["gap_dir"] = panel["gap_z"] * panel["direction"]       # > 0: the move started at the open
    panel["mom_dir"] = panel["mom20"] * panel["direction"]       # > 0: the move follows the trend
    panel["mkt_dir"] = panel["spy_ret"] * panel["direction"]
    panel["sec_dir"] = panel["sec_ret"] * panel["direction"]
    panel["surprise_dir"] = panel["surprise"] * panel["direction"]
    for h in HORIZONS:
        lab = (panel[f"fwd_{h}"] * panel["direction"] > 0).astype(float)
        panel[f"cont_{h}"] = lab.where(panel[f"fwd_{h}"].notna())
    return panel.replace([np.inf, -np.inf], np.nan).dropna(subset=DET_FEATS).reset_index(drop=True)


# ---------------------------------------------------------------- 3. detection
def detect(panel):
    """Isolation Forest fitted before the test period, compared with a 3-sigma rule."""
    train = panel[panel["date"].dt.year < FIRST_TEST_YEAR]
    sample = train.sample(min(len(train), 200_000), random_state=42)
    iso = IsolationForest(n_estimators=200, max_samples=512, random_state=42, n_jobs=-1)
    iso.fit(sample[DET_FEATS])
    panel["anomaly"] = -iso.score_samples(panel[DET_FEATS])      # higher = more unusual
    thr = float(np.quantile(-iso.score_samples(sample[DET_FEATS]), IF_QUANTILE))
    panel["is_event"] = (panel["anomaly"] > thr) & (panel["abs_z"] >= MIN_ABS_Z)
    panel["is_3sigma"] = panel["abs_z"] >= 3

    rows = []
    for y, g in panel.groupby(panel["date"].dt.year):
        a, b = g[g["is_event"]], g[g["is_3sigma"]]
        both = (g["is_event"] & g["is_3sigma"]).sum()
        rows.append({
            "year": y, "if_events": len(a), "3sigma_events": len(b),
            "overlap_share": both / max(len(a), 1),
            "if_earnings_share": a["earnings"].mean(), "3sigma_earnings_share": b["earnings"].mean(),
            "if_abs_move_next5d": a[f"fwd_{MAIN_H}"].abs().mean(),
            "3sigma_abs_move_next5d": b[f"fwd_{MAIN_H}"].abs().mean(),
        })
    pd.DataFrame(rows).to_csv(DATA / "detection.csv", index=False)
    return panel, thr


# ---------------------------------------------------------------- 4. prediction
def lgb_model():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=42, verbose=-1)


def logit_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def X_logit(df):
    return df[PRED_FEATS].fillna(0)   # logistic regression cannot handle missing values


def walk_forward(events):
    """Train on the past only, test year by year, retrain every year."""
    last_year = events["date"].dt.year.max()
    metrics, imp = [], None
    for h in HORIZONS:
        y_col = f"cont_{h}"
        for year in range(FIRST_TEST_YEAR, last_year + 1):
            start = pd.Timestamp(year, 1, 1)
            # gap of 20 days so the training labels never look into the test year
            tr = events[(events["date"] < start - pd.Timedelta(days=20)) & events[y_col].notna()]
            te_mask = (events["date"].dt.year == year) & events[y_col].notna()
            te = events[te_mask]
            if len(te) < 50 or tr[y_col].nunique() < 2:
                continue
            m1, m2 = lgb_model(), logit_model()
            m1.fit(tr[PRED_FEATS], tr[y_col])
            m2.fit(X_logit(tr), tr[y_col])
            p1, p2 = m1.predict_proba(te[PRED_FEATS])[:, 1], m2.predict_proba(X_logit(te))[:, 1]
            for name, p in [("LightGBM", p1), ("Logistic", p2)]:
                metrics.append({"horizon": h, "year": year, "model": name, "n": len(te),
                                "auc": roc_auc_score(te[y_col], p), "accuracy": accuracy_score(te[y_col], p > 0.5),
                                "base_rate": te[y_col].mean()})
            if h == MAIN_H:
                events.loc[te.index, "p_lgb"] = p1
                events.loc[te.index, "p_logit"] = p2
                if year == last_year or imp is None:
                    sv = shap.TreeExplainer(m1).shap_values(te[PRED_FEATS])
                    sv = sv[1] if isinstance(sv, list) else sv
                    imp = pd.DataFrame({"feature": PRED_FEATS, "mean_abs_shap": np.abs(sv).mean(0)})
    pd.DataFrame(metrics).to_csv(DATA / "metrics.csv", index=False)
    if imp is not None:
        imp.sort_values("mean_abs_shap", ascending=False).to_csv(DATA / "importance.csv", index=False)
    return events


def backtest(events):
    """Simple test: at the close of the move, follow or fade it for 5 days, vs its sector."""
    bt = events.dropna(subset=["p_lgb", f"fwd_{MAIN_H}"]).copy()
    move = bt["direction"] * bt[f"fwd_{MAIN_H}"]
    bt["Model"] = np.where(bt["p_lgb"] >= 0.5, 1, -1) * move - COST
    bt["Always follow"] = move - COST
    bt["Always fade"] = -move - COST
    strat = ["Model", "Always follow", "Always fade"]
    daily = bt.groupby("date")[strat].mean().cumsum()
    daily.to_csv(DATA / "strategy.csv")
    summ = pd.DataFrame({
        "strategy": strat,
        "trades": len(bt),
        "avg_return_bp": [bt[s].mean() * 1e4 for s in strat],
        "hit_rate": [(bt[s] > 0).mean() for s in strat],
    })
    summ.to_csv(DATA / "strategy_summary.csv", index=False)
    bt["bucket"] = pd.cut(bt["p_lgb"], [0, .4, .45, .5, .55, .6, 1])
    cal = bt.groupby("bucket", observed=True).agg(predicted=("p_lgb", "mean"),
                                                  realized=(f"cont_{MAIN_H}", "mean"), n=("p_lgb", "size"))
    cal.reset_index().astype({"bucket": str}).to_csv(DATA / "calibration.csv", index=False)


# ---------------------------------------------------------------- 5. today's alerts
def reason(feat, row):
    """Turn a feature into a sentence a sales person can say to a client."""
    d = row["direction"]
    if feat == "abs_z":
        return f"Move of {row['z']:+.1f} sigma vs its sector"
    if feat == "rel_vol":
        return f"Volume {row['rel_vol']:.1f}x its 20-day average"
    if feat == "earnings":
        return "Earnings just released" if row["earnings"] else "No earnings behind the move"
    if feat == "surprise_dir":
        return f"EPS surprise of {row['surprise']:+.0f}%" if pd.notna(row["surprise"]) else "No EPS surprise data"
    if feat == "gap_dir":
        return "Most of the move came at the open" if row["gap_dir"] > 1 else "The move built up during the session"
    if feat == "mom_dir":
        return "Goes with the 20-day trend" if row["mom_dir"] > 0 else "Goes against the 20-day trend"
    if feat == "mkt_dir":
        return f"S&P 500 {row['spy_ret']:+.1%} on the day"
    if feat == "sec_dir":
        return f"Sector {row['sec_ret']:+.1%} on the day"
    if feat == "vix":
        return f"VIX at {row['vix']:.0f}"
    if feat == "anomaly":
        return "Very unusual day overall (price, volume and range together)"
    if feat == "range_ratio":
        return f"Intraday range {row['range_ratio']:.1f}x usual"
    if feat == "sector_code":
        return f"Sector effect ({row['sector']})"
    return feat


def todays_alerts(panel, events, earn):
    last = panel["date"].max()
    today = panel[(panel["date"] == last) & (panel["abs_z"] >= MIN_ABS_Z)]
    today = today.sort_values("anomaly", ascending=False).head(TOP_N).copy()

    train = events.dropna(subset=[f"cont_{MAIN_H}"])
    model = lgb_model().fit(train[PRED_FEATS], train[f"cont_{MAIN_H}"])
    today["p_cont"] = model.predict_proba(today[PRED_FEATS])[:, 1]
    sv = shap.TreeExplainer(model).shap_values(today[PRED_FEATS])
    sv = sv[1] if isinstance(sv, list) else sv

    upcoming = earn[earn["date"] > last].sort_values("date").groupby("ticker")["date"].first() if len(earn) else {}
    alerts = []
    for i, (_, r) in enumerate(today.iterrows()):
        order = np.argsort(-np.abs(sv[i]))[:3]
        reasons = [{"text": reason(PRED_FEATS[j], r),
                    "pushes": "continuation" if sv[i][j] > 0 else "reversal"} for j in order]
        p = float(r["p_cont"])
        nxt = upcoming.get(r["ticker"]) if len(upcoming) else None
        alerts.append({
            "ticker": r["ticker"], "name": r["name"], "sector": r["sector"],
            "ret": r["ret"], "sec_ret": r["sec_ret"], "z": r["z"], "rel_vol": r["rel_vol"],
            "earnings": int(r["earnings"]), "surprise": None if pd.isna(r["surprise"]) else r["surprise"],
            "anomaly": r["anomaly"], "is_event": bool(r["is_event"]), "p_cont": p,
            "signal": "Continuation" if p >= 0.55 else "Reversal" if p <= 0.45 else "Unclear",
            "reasons": reasons,
            "next_earnings": None if nxt is None or pd.isna(nxt) else str(pd.Timestamp(nxt).date()),
            "news": get_news(r["ticker"]),
        })
    return last, alerts


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    log("Universe")
    uni = get_universe()
    tickers = uni["ticker"].tolist()

    log(f"Prices for {len(tickers)} stocks")
    px = download_prices(tickers)
    keep = px["Close"].columns[px["Close"].notna().sum() > 250]
    px = {k: v[keep] for k, v in px.items()}
    etf = download_prices(["SPY", "^VIX"] + list(SECTOR_ETF.values()))

    log("Earnings dates")
    earn = get_earnings(list(keep))

    log("Features")
    panel = build_panel(px, etf, uni, earn)
    log(f"{len(panel):,} stock-days")

    log("Detection")
    panel, thr = detect(panel)

    log("Prediction (walk-forward)")
    events = panel[panel["is_event"]].copy()
    events["p_lgb"], events["p_logit"] = np.nan, np.nan
    events = walk_forward(events)
    backtest(events)

    log("Today's alerts")
    as_of, alerts = todays_alerts(panel, events, earn)

    # files for the app (kept small because GitHub stores every version)
    cols = ["date", "ticker", "name", "sector", "ret", "z", "rel_vol", "earnings", "surprise", "direction",
            "anomaly", "p_lgb", "p_logit"] + [f"fwd_{h}" for h in HORIZONS]
    events[cols].to_parquet(DATA / "events.parquet", index=False)
    px["Close"].iloc[-500:].round(2).to_parquet(DATA / "prices.parquet")
    with open(DATA / "alerts.json", "w") as f:
        json.dump({"as_of": str(as_of.date()), "alerts": alerts}, f, indent=1, default=float)
    day = panel[panel["date"] == as_of]
    meta = {
        "as_of": str(as_of.date()), "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "stocks": int(panel["ticker"].nunique()), "stock_days": int(len(panel)), "events": int(len(events)),
        "if_threshold": thr, "events_today": int(day["is_event"].sum()),
        "earnings_today": int(day["earnings"].sum()),
        "spy_ret_today": float(day["spy_ret"].iloc[0]), "vix_today": float(day["vix"].iloc[0]),
        "runtime_min": round((time.time() - t0) / 60, 1),
    }
    with open(DATA / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    log(f"Done in {meta['runtime_min']} min, {meta['events']} events, as of {meta['as_of']}")


if __name__ == "__main__":
    main()
