"""FSBI Insights: small-business data -> inflation forecasts, economic signals and trading strategies.

Reads only the files written by the notebook's last cell (Data/processed/dashboard/). Run:
    pip install streamlit plotly
    streamlit run app.py
A running dashboard reloads automatically on the next page refresh after the notebook is rerun.
Set FSBI_DASH_DATA (or use Settings > Advanced in the sidebar) if the data folder is somewhere else.
"""
import json
import os
import re
from math import erf, erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

st.set_page_config(page_title="FSBI Insights", layout="wide", initial_sidebar_state="expanded")
HERE = Path(__file__).resolve().parent
_cands = [os.environ.get("FSBI_DASH_DATA"), os.environ.get("FSBI_DASH_DIR"), HERE / "Data" / "processed" / "dashboard", HERE.parent / "Data" / "processed" / "dashboard",
          HERE / "processed" / "dashboard", HERE / "data" / "processed" / "dashboard", HERE / "data" / "dashboard", HERE.parent / "data" / "processed" / "dashboard", HERE.parent / "processed" / "dashboard"]
DEFAULT = next((Path(p) for p in _cands if p and (Path(p) / "fsbi.csv").exists()), HERE / "Data" / "processed" / "dashboard")
_ver = tuple(int(x) for x in st.__version__.split(".")[:2])
WIDE = {"width": "stretch"} if _ver >= (1, 50) else {"use_container_width": True}
Z = {80: 1.2816, 90: 1.6449, 95: 1.9600}
ncdf = np.vectorize(lambda x: 0.5 * (1 + erf(x / sqrt(2))))

# ------------------------------------------------------------------ one visual language for every chart
INK, MUTED, GRID = "#1f2933", "#6b7280", "#e5e7eb"
ORANGE, NAVY, TEAL, PURPLE, AMBER, GREY, RED, GREEN = "#f26b1d", "#1f4e79", "#2a9d8f", "#7b5ea7", "#e9b949", "#9ca3af", "#c2410c", "#2f855a"
SERIES_COLOR = {"published": INK, "First print (history)": INK, "Online-selected (with FSBI)": ORANGE, "Online-selected (no FSBI)": "#f6ad7b", "Cleveland nowcast": NAVY, "Kalshi median": TEAL}
BLOCK_COLOR = {"own lags": GREY, "macro / market": NAVY, "FSBI national": ORANGE, "FSBI sector": "#f6ad7b", "FSBI region": AMBER, "Kalshi": TEAL}
pio.templates["fsbi"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=13, color=INK), title=dict(font=dict(size=15), x=0, xanchor="left", y=0.97),
    colorway=[ORANGE, NAVY, TEAL, PURPLE, AMBER, "#4c9be8", RED, GREY, "#8c564b", "#17becf"], paper_bgcolor="white", plot_bgcolor="white",
    xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, ticks="outside", tickcolor=GRID), yaxis=dict(gridcolor=GRID, zerolinecolor="#cbd2d9", linecolor=GRID),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text="", font=dict(size=12)),
    margin=dict(l=10, r=10, t=64, b=10), hoverlabel=dict(font_size=12), colorscale=dict(diverging="RdBu")))
pio.templates.default = "plotly_white+fsbi"
st.markdown("""<style>
  .block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px;}
  h1 {font-size: 1.9rem !important; margin-bottom: 0 !important;}
  h2 {font-size: 1.35rem !important; margin-top: 1.2rem !important;}
  h3 {font-size: 1.1rem !important;}
  [data-testid="stMetricLabel"] p {font-size: 0.85rem; color: #4b5563;}
  [data-testid="stMetricValue"] {font-size: 1.55rem;}
  .subtitle {color: #6b7280; font-size: 1.0rem; margin: 0.15rem 0 1.0rem 0;}
  .pill {display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; margin-right: 4px;}
  .pill-soon {background: #fff1e6; color: #c2410c;} .pill-later {background: #eef2f7; color: #1f4e79;} .pill-late {background: #fde8e8; color: #9b1c1c;}
  .card-title {font-weight: 700; font-size: 1.05rem;} .small {color: #6b7280; font-size: 0.85rem;}
  .signal-row {padding: 6px 0; border-bottom: 1px solid #eef0f3;}
  .tag {display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; margin-right: 4px;}
  .tag-sig {background: #e6f4ea; color: #2f855a;} .tag-desc {background: #eef2f7; color: #1f4e79;} .tag-none {background: #f3f4f6; color: #6b7280;}
  .notes-rule {border-top: 1px solid #e5e7eb; margin: 1.6rem 0 0.3rem 0; padding-top: 0.3rem; color: #6b7280; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.04em;}
</style>""", unsafe_allow_html=True)

GLOSSARY = {
    "FSBI": "Fiserv Small Business Index: monthly card-spending sales, transaction counts and ticket (sales ÷ transactions) at small businesses, by sector, sub-sector and state.",
    "MoM / YoY": "Month-on-month and year-on-year percentage change.",
    "pp": "Percentage points: the difference between two percentages (0.30% vs 0.25% is 0.05 pp).",
    "Nowcast": "The Cleveland Fed's free, model-based forecast of this month's inflation; the benchmark to beat.",
    "Kalshi median": "The inflation print a prediction market prices as 50/50, read from its ladder of 'above K' contracts.",
    "RMSE ratio": "A model's typical error divided by the nowcast's. Below 1 means the model was more accurate.",
    "R²": "1 − (squared errors ÷ variance of the actuals). 1 is perfect; below 0 means worse than always predicting the average.",
    "Clark-West p": "Tests whether adding FSBI to a model genuinely improves its forecasts. Small (below 0.10) means yes.",
    "Sharpe ratio": "Average return per unit of risk, per year. Above 1 is strong; 0 means no reward for the risk.",
    "Drawdown": "Fall from the previous peak of a strategy's value.",
    "Adjusted p (Holm)": "The p-value after allowing for every strategy tried. Below 0.10 means unlikely to be luck.",
    "Design vs live period": "Models and strategies were chosen using months before the design end; later months are an honest live track record.",
    "Luck Sharpe": "The best Sharpe ratio expected by chance from about 18 independent strategies with no skill (1.29 in the presented run).",
    "CRPS": "Continuous ranked probability score: the error of a whole forecast distribution against the outcome, in the units of the forecast. Lower is better; for a point forecast it equals the absolute error.",
    "VaR / CVaR": "Value at risk: the loss exceeded in the worst 5% of simulated months. Expected shortfall (CVaR): the average loss within that worst 5%.",
    "IC": "Information coefficient: the rank correlation between a signal and the next period's returns across assets.",
}
PAGE_LABEL = {"0. Overview": "Overview", "1. FSBI Data Explorer": "FSBI Data Explorer", "2. Inflation Forecasts": "Inflation Forecasts",
              "3. Trading Strategies": "Trading Strategies", "4. Signal Lab": "Signal Lab"}
HIST, NOWCAST, KALSHI, SELECTED = "First print (history)", "Cleveland nowcast", "Kalshi median", "Online-selected (with FSBI)"
TARGETS = ["CPI", "core CPI", "PCE", "core PCE"]; KEY_OF = {"CPI": "cpi", "core CPI": "core_cpi", "PCE": "pce", "core PCE": "core_pce"}


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading the latest results...")
def load(folder, stamp):
    """`stamp` is the modification time of meta.json, so a new notebook run reloads the data on the next refresh."""
    p = Path(folder)
    def rd(n, dates=("date",)):
        f = p / n
        if not f.exists() or f.stat().st_size < 5:
            return pd.DataFrame()
        try:
            d = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
        for c in dates:
            if c in d:
                d[c] = pd.to_datetime(d[c])
        return d
    names = {"fsbi": "fsbi.csv", "inf": "inflation.csv", "strat": "strategies_monthly.csv", "trades": "strategies_trades.csv", "daily": "strategies_daily.csv", "lb": "leaderboard.csv",
             "sig": "signals.csv", "ssig": "strategy_signals.csv", "wret": "window_returns.csv", "xs": "sector_signals.csv", "port": "portfolios.csv", "regime": "regime.csv",
             "imp": "feature_importance.csv", "ladder": "ladder.csv"}
    d = {k: rd(v) for k, v in names.items()}
    for k, v in {"ablation": "ablation.csv", "anchor": "anchor_test.csv", "comp": "component_tests.csv", "regtest": "region_tests.csv", "econ_nat": "econ_national.csv",
                 "econ_sec": "econ_sector_sales.csv", "econ_state": "econ_state.csv", "econ_map": "econ_state_map.csv", "sc_ic": "smallcap_ic.csv", "fi_grid": "fixed_income_grid.csv",
                 "rev": "reversals.csv", "port_live": "portfolios_live.csv"}.items():
        d[k] = rd(v, dates=())
    for k, v in {"mc_strat": "mc_strategy_months.csv", "mc_ov": "mc_overlays.csv", "mc_now": "mc_deploy_now.csv"}.items():
        d[k] = rd(v, dates=("month",))
    d["meta"] = json.loads((p / "meta.json").read_text())
    if len(d["fsbi"]):
        d["fsbi"]["region"] = d["fsbi"]["region"].fillna("")
    return d


# ------------------------------------------------------------------ helpers
def with_measure(df, col, measure):
    df = df.sort_values("date").copy(); g = df.groupby(["level", "name", "region"], dropna=False)[col]
    df["value"] = (g.pct_change(fill_method=None) * 100 if measure == "MoM %" else g.pct_change(12, fill_method=None) * 100 if measure == "YoY %"
                   else ((1 + g.pct_change(3, fill_method=None)) ** 4 - 1) * 100 if measure.startswith("3-month") else df[col])
    return df


def metrics(r):
    r = pd.Series(r, dtype=float).dropna()
    if len(r) < 2 or r.std() == 0:
        return {"months": len(r)}
    c = (1 + r.clip(lower=-1.0)).cumprod()                                        # a month at or below -100% wipes the capital out
    wealth = pd.concat([pd.Series([1.0]), c.reset_index(drop=True)])               # start from $1, so a first-month loss counts as drawdown
    downside = float(np.sqrt((np.minimum(r, 0.0) ** 2).mean()))                    # downside deviation below a 0% target (standard Sortino)
    ann = c.iloc[-1] ** (12 / len(r)) - 1 if c.iloc[-1] > 0 else -1.0
    return {"months": len(r), "Sharpe": r.mean() / r.std() * np.sqrt(12), "Sortino": r.mean() / downside * np.sqrt(12) if downside > 0 else np.nan,
            "win rate": (r[r != 0] > 0).mean() if (r != 0).any() else np.nan, "ROI %": 100 * (c.iloc[-1] - 1), "ann. return %": 100 * ann,
            "ann. vol %": 100 * r.std() * np.sqrt(12), "max drawdown %": 100 * (wealth / wealth.cummax() - 1).min(), "t-stat": r.mean() / r.std() * np.sqrt(len(r))}


def period_months(daily, strategy, period, stat_end):
    """Monthly returns of one strategy for 'design' (up to the last design-period trade, as in the notebook's leaderboard) or 'live' (after it).
    Rebuilt from the daily export the way the notebook's to_monthly does: idle months inside the active span count as zero, untraded COVID months are dropped."""
    d = daily[daily.strategy == strategy].set_index("date").ret.sort_index()
    d = d[d.index <= stat_end] if period == "design" else d[d.index > stat_end]
    if d.empty:
        return pd.Series(dtype=float)
    m = (1 + d).groupby(d.index.to_period("M")).prod() - 1; m.index = m.index.to_timestamp()
    m = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="MS"), fill_value=0.0)
    c0, c1 = (pd.Timestamp(x) for x in meta.get("covid", ("2020-03-01", "2021-06-01")))      # the notebook's COVID window
    return m[~((m == 0) & (m.index >= c0) & (m.index <= c1))]


def kupiec_p(x, n, p=0.05):
    """Kupiec test that VaR breaches occur at rate p (chi-square, 1 df)."""
    if n == 0:
        return float("nan")
    ph = x / n; ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = (n - x) * np.log(1 - ph) + x * np.log(ph) if 0 < x < n else 0.0
    return float(erfc(sqrt(max(0.0, -2 * (ll0 - ll1)) / 2)))


def mc_overlay(g, thresh=0.0, sized=False):
    """Trade returns under the Monte Carlo deployment rule (deploy if E[r] > thresh) and optional risk budgeting."""
    g = g.sort_values("month")
    if g.empty:
        return pd.Series(dtype=float)
    risk = g["CVaR 5%"].abs().clip(lower=1e-4)
    size = (risk.expanding().median().shift(1).fillna(risk.iloc[0]) / risk).clip(0.25, 1.5) if sized else 1.0
    return pd.Series(np.where(g["E[r]"] > thresh, size * g.realized, 0.0), index=g.month.values)


kid = lambda name: re.sub(r"\W+", "_", name)[:48]
has = lambda df, n=1: df is not None and len(df) >= n
piv = lambda df, index, columns, values: df.pivot_table(index=index, columns=columns, values=values, aggfunc="first")
fnum = lambda v, f="{:.2f}", na="–": na if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v)


def empty_note(msg="Nothing to show for this selection. Widen the timeline in the sidebar or change the filters."):
    st.caption(msg)


def header(title, subtitle):
    st.title(title); st.markdown(f"<div class='subtitle'>{subtitle}</div>", unsafe_allow_html=True)


class Notes:
    """Numbered footnotes. `mark` puts a superscript in a chart title or table label and queues the text; `render` prints the queue at the foot of the section."""
    def __init__(self):
        self.n, self.pending = 0, []

    def mark(self, text):
        self.n += 1; self.pending.append((self.n, text))
        return f"<sup>{self.n}</sup>"

    def label(self, text, note=None, where=st, mark=None):
        """A bold table label carrying a footnote marker (a new note, or an existing marker)."""
        where.markdown(f"**{text}**" + (mark or (self.mark(note) if note else "")), unsafe_allow_html=True)

    def render(self, where=st):
        if self.pending:
            where.markdown("<div class='notes-rule'>NOTES</div>", unsafe_allow_html=True)
            for n, t in self.pending:
                where.caption(f"<sup>{n}</sup> {t}", unsafe_allow_html=True)
            self.pending = []


NOTES = Notes()


_N = [0]
def show(fig, where=st, height=None, **layout):
    """Plot with an explicit key (two identical charts may be on screen at once) and the house layout."""
    fig.update_layout(**({"height": height} if height else {}), **{"legend_title_text": "", **layout})
    _N[0] += 1
    where.plotly_chart(fig, key=f"chart_{_N[0]}", config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}, **WIDE)


def time_axes(fig):
    fig.update_layout(hovermode="x unified"); fig.update_xaxes(title_text="")
    return fig


def xs_weights(row, frac, min_n=4, long_only=False):
    s = row.dropna()
    if len(s) < min_n:
        return {}
    n = max(1, int(round(len(s) * frac))); o = s.sort_values(kind="stable")
    if long_only:
        return {**{a: 1.0 / n for a in o.index[-n:]}, **{a: -1.0 / len(s) for a in s.index}} if n < len(s) else {}
    return {**{a: 0.5 / n for a in o.index[-n:]}, **{a: -0.5 / n for a in o.index[:n]}}


def verdict(row):
    """Plain-language verdict for a leaderboard row."""
    if pd.notna(row.get("Holm p")) and row["Holm p"] < 0.10:
        return "Significant"
    if pd.notna(row.get("bootstrap p")) and row["bootstrap p"] < 0.10 and row.get("Sharpe", 0) > 0:
        return "Promising"
    return "Inconclusive" if row.get("Sharpe", 0) > 0 else "Negative"


asset_name = lambda a: a.replace("basket:", "").replace("spread:", "").replace("banks:", "banks ")


# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("## FSBI Insights")
st.sidebar.caption("Fiserv small-business data → inflation, the economy and markets")
page = st.sidebar.radio("Go to", list(PAGE_LABEL), format_func=PAGE_LABEL.get, key="page", label_visibility="collapsed")
st.sidebar.divider()
with st.sidebar.expander("Data Folder"):
    folder = st.text_input("Folder written by the notebook", str(DEFAULT), key="folder")
if not (Path(folder) / "fsbi.csv").exists() or not (Path(folder) / "meta.json").exists():
    st.error(f"No dashboard data found in `{folder}`. Run the notebook through its export cell (section 7), or set the folder under **Data folder** in the sidebar.")
    st.stop()
D = load(folder, (Path(folder) / "meta.json").stat().st_mtime); meta = D["meta"]
TODAY = pd.Timestamp.now().normalize()
LIVE_M = pd.Timestamp(meta.get("live_month", meta["fsbi_last_month"])); DESIGN_END = pd.Timestamp(meta.get("design_end", meta.get("holdout_start")))
POOLED = bool(meta.get("holdout_used", False))                                   # RUN_HOLDOUT = True: every month fed the design statistics, so no live period exists
PER_WORD = "full-sample" if POOLED else "design-period"
SCHED = meta.get("schedule", {}); PREV = pd.DataFrame(meta.get("previous", [])); CUR = pd.DataFrame(meta.get("current", [])); SPECS = meta.get("strategy_specs", {})


SANE_DAYS = 120                                  # no monthly release is scheduled further ahead than this; a larger gap is an estimation error in the export


WAITING = "waiting for release schedule"


def days_to(date_str):
    if not date_str:
        return None
    n = (pd.Timestamp(date_str) - TODAY).days
    return None if n > SANE_DAYS else n


def countdown(date_str, fsbi=False):
    n = days_to(date_str)
    if n is None:
        return WAITING if date_str else ""
    if n < 0:
        return f"{-n} day{'s' if n != -1 else ''} ago · " + ("add the new CSVs and rerun" if fsbi else "rerun to add the print")
    return "today" if n == 0 else f"in {n} day{'s' if n != 1 else ''}"


def pill(date_str, fsbi=False):
    n = days_to(date_str)
    cls = "pill-late" if n is not None and n < 0 else "pill-soon" if n is not None and n <= 7 else "pill-later"
    return f"<span class='pill {cls}'>{countdown(date_str, fsbi)}</span>"


def release_rows():
    order = ["fsbi", "cpi", "core_cpi", "pce", "core_pce", "retail_sales"]; out = []
    for key in [k for k in order if k in SCHED] + [k for k in SCHED if k not in order]:
        s_ = SCHED[key]
        n_ = None if WAITING in str(s_.get("source", "")) else days_to(s_["release date"])     # agency has not posted the date yet: the notebook keeps an estimate for internal use only
        out.append({"Release": s_["series"], "For": pd.Timestamp(s_["next month"]).strftime("%b %Y"), "Date": pd.Timestamp(s_["release date"]).strftime("%a %d %b %Y") if n_ is not None else WAITING,
                    "Days left": n_, "When": countdown(s_['release date'], fsbi=key == 'fsbi') if n_ is not None else WAITING, "Source": s_.get("source", "")})
    return pd.DataFrame(out)


months = sorted(D["fsbi"].date.dt.strftime("%Y-%m").unique())
st.sidebar.markdown(f"**Latest FSBI month:** {LIVE_M:%B %Y}")
if SCHED:
    upcoming = sorted(((days_to(v["release date"]), v["series"], v["release date"]) for k, v in SCHED.items() if k not in ("core_cpi", "core_pce") and WAITING not in str(v.get("source", "")) and days_to(v["release date"]) is not None), key=lambda x: (x[0] < 0, abs(x[0])))
    if upcoming:
        n_, s_, d_ = upcoming[0]
        st.sidebar.markdown(f"**Next release:** {s_} {pill(d_, fsbi=s_.startswith('Fiserv'))}", unsafe_allow_html=True)
st.sidebar.divider()
start_m, end_m = st.sidebar.select_slider("Timeline", options=months, value=(months[max(0, len(months) - 61)], months[-1]), key="timeline",
                                          help="Limits every time chart and every statistic computed in the dashboard to these months.")
t0, t1 = pd.Timestamp(start_m), pd.Timestamp(end_m)
POSITION = st.sidebar.number_input("Position size ($)", value=10000, step=1000, min_value=0, key="position", help="Used to express strategy results in dollars.")
with st.sidebar.expander("Glossary"):
    for k_, v_ in GLOSSARY.items():
        st.markdown(f"**{k_}** · {v_}")
if meta.get("stale_downloads"):
    st.sidebar.warning(f"{len(meta['stale_downloads'])} downloads could not be refreshed on the last run and use older copies: {', '.join(meta['stale_downloads'][:6])}")
st.sidebar.caption(f"Notebook run {meta['updated']} · {meta.get('fsbi_file', 'FSBI file')} dated {meta.get('fsbi_file_modified', '?')} · "
                   + (f"design period ends {DESIGN_END:%b %Y}. " if not POOLED else "all months pooled (RUN_HOLDOUT = True). ") + "Research tool, not investment advice.")
if POOLED:
    st.sidebar.warning(f"This export pools every month into the design statistics (RUN_HOLDOUT = True). Months since {pd.Timestamp(meta.get('holdout_start')):%b %Y} "
                       "helped choose models and thresholds, so nothing here is an out-of-sample track record.")


def shade_live(fig, end=None):
    """Mark the live track record (months after the design period) on a time chart."""
    if POOLED:
        return fig
    fig.add_vrect(x0=DESIGN_END, x1=end or TODAY, fillcolor=PURPLE, opacity=0.06, line_width=0, annotation_text="live period", annotation_position="top left",
                  annotation_font=dict(size=11, color=PURPLE))
    return fig


def forecast_card(r, where, compact=False):
    """One target's live forecast: number, comparison with the benchmarks, release countdown and last month's miss."""
    sch = SCHED.get(KEY_OF.get(r.target, ""), {}); pv = PREV[PREV.target == r.target] if len(PREV) else pd.DataFrame()
    with where.container(border=True):
        status = str(r.get("status", ""))
        if sch and sch.get("next month") == r.month and WAITING in str(sch.get("source", "")):
            rel = f"<span class='small'>release: {WAITING}</span>"
        elif sch and sch.get("next month") == r.month:
            rel = f"<span class='small'>release</span> {pd.Timestamp(sch['release date']):%a %d %b} {pill(sch['release date'])}"
        elif status.startswith("published"):
            rel = f"<span class='small'>already published: <b>{status.split()[-1]}%</b></span>"
        else:
            rel = f"<span class='small'>{status}</span>"
        st.markdown(f"<span class='card-title'>{r.target}</span><br>{rel}", unsafe_allow_html=True)
        st.metric(f"Forecast for {pd.Timestamp(r.month):%b %Y}, MoM", f"{r['forecast']:.2f}%", f"{r['forecast'] - r['Cleveland nowcast']:+.2f} pp vs nowcast", delta_color="off",
                  help=f"Selected model: {r.get('selected model', '')}. Nowcast {r['Cleveland nowcast']:.2f}%" + (f", Kalshi {r['Kalshi']:.2f}%" if pd.notna(r.get('Kalshi')) else "") + ".")
        if not compact and pd.notna(r.get("forecast YoY")):
            st.markdown(f"<span class='small'>Year on year</span> **{r['forecast YoY']:.2f}%**", unsafe_allow_html=True)
        if len(pv):
            p_ = pv.iloc[0]; miss = p_["miss (print - forecast)"]
            st.markdown(f"<span class='small'>Last month ({pd.Timestamp(p_['month']):%b}): printed <b>{p_['first print']:.2f}%</b> vs forecast {p_['forecast']:.2f}%, miss "
                        f"<b style='color:{RED if miss > 0 else NAVY}'>{miss:+.2f} pp</b></span>", unsafe_allow_html=True)


def ratio_chart(tab, title, where=st, height=None):
    """Error with FSBI ÷ error without, one bar per target; dark green = the gain passes the Clark-West test."""
    t_ = tab.dropna(subset=["ratio"]).sort_values("ratio", ascending=False)
    if len(t_):
        col = np.where((t_.ratio < 1) & (t_["CW p"] < 0.10), "more accurate (significant)", np.where(t_.ratio < 1, "more accurate", "no improvement"))
        show(px.bar(t_, x="ratio", y="target", orientation="h", color=col, color_discrete_map={"more accurate (significant)": GREEN, "more accurate": "#9fd8c5", "no improvement": GREY},
                    title=title, labels={"ratio": "error with FSBI ÷ error without", "target": ""}).add_vline(x=1, line_dash="dash", line_color=INK), where, height=height or 140 + 30 * len(t_))


CW_REF = "Clark, T. E. & West, K. D. (2007), Approximately normal tests for equal predictive accuracy in nested models, *Journal of Econometrics* 138(1)."


# ================================================================== 0. overview
if page == "0. Overview":
    header("Overview", f"FSBI release for {LIVE_M:%B %Y}: headline readings, inflation forecasts, release calendar and current signals.")
    F = D["fsbi"]; METRIC = {"Sales": "sales_index", "Transactions": "txn_index", "Ticket": "ticket_index"}
    cols = st.columns(3)
    for c, (lbl, col) in zip(cols, METRIC.items()):
        s = with_measure(F[F.level == "National"], col, "MoM %").dropna(subset=["value"])
        if len(s) >= 2:
            c.metric(f"Small-Business {lbl}, Month on Month", f"{s.value.iloc[-1]:+.2f}%", f"{s.value.iloc[-1] - s.value.iloc[-2]:+.2f} pp vs previous month",
                     help={"Sales": "Card sales at small businesses.", "Transactions": "Number of card transactions: a volume measure.", "Ticket": "Sales ÷ transactions: the average purchase, a price-like measure."}[lbl])
    st.caption(f"National FSBI, {LIVE_M:%B %Y} against the month before (seasonally adjusted index).")
    st.subheader("Inflation Forecasts")
    if len(CUR):
        cols = st.columns(len(CUR))
        for c, (_, r) in zip(cols, CUR.iterrows()):
            forecast_card(r, c)
    else:
        empty_note("No live forecast in this export.")
    st.subheader("Release Calendar")
    if SCHED:
        rr = release_rows()
        st.dataframe(rr[["Release", "For", "Date", "Days left", "When"]], hide_index=True, key="release_table", **WIDE,
                     column_config={"Release": st.column_config.TextColumn(width="medium"), "Days left": st.column_config.NumberColumn(format="%d", width="small"),
                                    "When": st.column_config.TextColumn(width="large")})
        st.caption("Dates from FRED's release calendar where available; the FSBI date is an estimate. A negative day count means the release is out and the notebook has not been rerun. "
                   "'Waiting for release schedule' means the agency has not yet posted the date (for example, next year's CPI calendar).")
    c2, c3 = st.columns([1, 1.25])
    with c2:
        st.subheader("Current Signals")
        LS = meta.get("latest_signals", {})
        if LS:
            for name, v in LS.items():
                if v is None:
                    continue
                arrow, tone = ("▲", ORANGE) if v > 0.5 else ("▼", NAVY) if v < -0.5 else ("●", MUTED)
                word = "well above normal" if v > 1 else "above normal" if v > 0.5 else "well below normal" if v < -1 else "below normal" if v < -0.5 else "close to normal"
                st.markdown(f"<div class='signal-row'><b style='color:{tone}'>{arrow}</b> {name.replace(' (z)', '')}: <b>{word}</b> <span class='small'>({v:+.1f} sd)</span></div>", unsafe_allow_html=True)
            st.caption(f"Signal month {meta.get('latest_signal_month', '')}. sd: standard deviations from the series' own history.")
    LBD = D["lb"]
    if has(LBD):
        with c3:
            st.subheader("Top Strategies by Sharpe")
            for _, r in LBD.sort_values("Sharpe", ascending=False).head(4).iterrows():
                live = f" · live {r['Sharpe (holdout)']:.2f}" if "Sharpe (holdout)" in r and pd.notna(r["Sharpe (holdout)"]) else ""
                st.markdown(f"<div class='signal-row'><b>{r.strategy}</b><br><span class='small'>{r.family} · Sharpe {r.Sharpe:.2f}{live} · {verdict(r)}</span></div>", unsafe_allow_html=True)
            st.caption(f"{PER_WORD.capitalize()} Sharpe. Significant: survives the Holm adjustment across all strategies.")

# ================================================================== 1. economic signals (FSBI trends + economic signals)
elif page == "1. FSBI Data Explorer":
    header("FSBI Data Explorer", "FSBI trends by sector, region and state, and FSBI as an early read on official activity, state economies and small-cap stocks.")
    tab_tr, tab_ec = st.tabs(["FSBI Trends", "Economic Signals"])
    with tab_tr:
        F = D["fsbi"]; METRIC = {"Sales": "sales_index", "Transactions": "txn_index", "Ticket (sales per transaction)": "ticket_index"}
        MEASURE_LABEL = {"Index": "Index level", "MoM %": "Month on month %", "YoY %": "Year on year %", "3-month annualised %": "3-month annualised %"}
        regions = list(meta["regions"]); sectors = sorted(F.loc[F.level == "Sector", "name"].unique()); subsectors = sorted(F.loc[F.level == "Subsector", "name"].unique())
        levels = [l for l in ["National", "Sector", "Subsector", "Region", "State", "Region x sector"] if (F.level == l).any()]
        with st.container(border=True):
            c1, c2, c3 = st.columns([1, 1.3, 2])
            level = c1.selectbox("Level", levels, index=levels.index("Sector") if "Sector" in levels else 0, key="p1_level")
            metric = c2.radio("Metric", list(METRIC), key="p1_metric", help="Sales = spending; transactions = volume; ticket = average purchase (price-like). Applies to every chart on this tab.")
            measure = c3.radio("Measure", list(MEASURE_LABEL), format_func=MEASURE_LABEL.get, index=2, horizontal=True, key="p1_measure")
            c1, c2, c3 = st.columns(3)
            sel_regions = c1.multiselect("Regions", regions, default=regions, key="p1_regions", disabled=level not in ("Region", "State", "Region x sector"))
            sel_sectors = c2.multiselect("Sectors", sectors, default=sectors[:5], key="p1_sectors", disabled=level not in ("Sector", "Region x sector"))
            sel_subs = c3.multiselect("Sub-sectors", subsectors, default=subsectors[:6], key="p1_subsectors", disabled=level != "Subsector")
        # trends
        sub = F[F.level == level]
        if level in ("Sector", "Region x sector"):
            sub = sub[sub.name.isin(sel_sectors)]
        if level == "Subsector":
            sub = sub[sub.name.isin(sel_subs)]
        if level in ("Region", "State", "Region x sector"):
            sub = sub[sub.region.isin(sel_regions)]
        sub = with_measure(sub, METRIC[metric], measure); sub = sub[(sub.date >= t0) & (sub.date <= t1)].dropna(subset=["value"])
        sub["series"] = np.where(sub.level == "Region x sector", sub.region + " · " + sub.name, sub.name)
        if level == "State" and sub.series.nunique() > 12:
            top = sub.groupby("series").value.last().abs().sort_values(ascending=False).index[:12]; sub = sub[sub.series.isin(top)]
            st.caption("Showing the 12 states with the largest latest values; narrow the regions to see others.")
        if len(sub):
            fig = time_axes(px.line(sub, x="date", y="value", color="series", labels={"value": MEASURE_LABEL[measure]}, title=f"{metric}: {MEASURE_LABEL[measure].lower()}, by {level.lower()}"))
            if measure != "Index":
                fig.add_hline(y=0, line_color="#9ca3af", line_width=1)
            show(fig, height=460)
        else:
            empty_note()
        st.divider()
        # states and sectors
        c1, c2 = st.columns([1, 2])
        bm = c1.radio("Measure (map and rankings)", ["YoY %", "MoM %"], format_func=MEASURE_LABEL.get, horizontal=True, key="p1_bmeasure")
        mlist = [m for m in months if pd.Timestamp(m) >= pd.Timestamp(months[0]) + pd.DateOffset(months=12 if bm == "YoY %" else 1)]
        pick = c2.select_slider("Month", options=mlist, value=mlist[-1], key=f"p1_month_{bm}")
        c1, c2 = st.columns([1.3, 1])
        stt = with_measure(F[F.level == "State"], METRIC[metric], bm); stt = stt[stt.date == pd.Timestamp(pick)].dropna(subset=["value"])
        if len(stt):
            lim = float(np.nanpercentile(np.abs(stt.value), 95)) or 1.0
            show(px.choropleth(stt, locations="name", locationmode="USA-states", color="value", scope="usa", color_continuous_scale="RdBu", range_color=(-lim, lim), hover_data={"region": True},
                               labels={"value": bm}, title=f"{metric.split(' (')[0]} by state, {MEASURE_LABEL[bm].lower()}, {pd.Timestamp(pick):%b %Y}"), c1, height=430)
        sec = with_measure(F[F.level == "Sector"], METRIC[metric], bm); sec = sec[sec.date == pd.Timestamp(pick)].dropna(subset=["value"]).sort_values("value")
        if len(sec):
            show(px.bar(sec, x="value", y="name", orientation="h", color=np.where(sec.value >= 0, "up", "down"), color_discrete_map={"up": TEAL, "down": RED}, labels={"value": bm, "name": ""},
                        title=f"Sectors ranked, {pd.Timestamp(pick):%b %Y}"), c2, height=430, showlegend=False)
        hm = with_measure(F[F.level == "Sector"], METRIC[metric], bm); hm = hm[(hm.date >= t0) & (hm.date <= t1)].dropna(subset=["value"])
        if len(hm):
            hm = hm.pivot_table(index="name", columns=hm.date.dt.strftime("%Y-%m"), values="value"); lim = float(np.nanpercentile(np.abs(hm.values), 95)) or 1.0
            show(px.imshow(hm, color_continuous_scale="RdBu", zmin=-lim, zmax=lim, aspect="auto", labels={"color": bm, "x": "", "y": ""}, title=f"{metric.split(' (')[0]} by sector and month ({MEASURE_LABEL[bm].lower()})"), height=420)
        else:
            empty_note("Year-on-year needs 12 months of history before the first month shown.")
        st.divider()
        # inflation regime
        R = D["regime"]
        r = R[(R.date >= t0) & (R.date <= t1)].dropna(subset=["demand_pull", "supply_squeeze"], how="all") if has(R) else pd.DataFrame()
        if len(r):
            m_ = NOTES.mark("Each month every FSBI sector is classified by whether its **ticket** (price-like) and **transactions** (volume) are above or below their own recent trend. "
                            "Price and volume rising together signals demand-driven inflation; price up with volume down signals supply-driven inflation. Ticket is sales ÷ transactions, so noise "
                            "in transaction counts biases readings toward supply-squeeze: compare each line with its own history rather than with the other. "
                            "Method after Shapiro, A. H. (2022), *Decomposing Supply- and Demand-Driven Inflation*, Federal Reserve Bank of San Francisco Working Paper 2022-18.")
            fig = go.Figure([go.Scatter(x=r.date, y=100 * r.demand_pull, name="Demand-pull: price and volume both above trend", line=dict(color=TEAL, width=2.5)),
                             go.Scatter(x=r.date, y=100 * r.supply_squeeze, name="Supply-squeeze: price above trend, volume below", line=dict(color=ORANGE, width=2.5))])
            show(time_axes(fig), height=380, yaxis_title="share of sectors (%)", title=f"Which kind of inflation are small businesses seeing?{m_}")
        else:
            empty_note("No regime data in this export.")
        if meta.get("sector_map"):
            NOTES.label("How FSBI sub-sectors map to ETFs and CPI components", "The mapping used by the sector-rotation strategies (family C) and the CPI-component forecasts on the Inflation Forecasts page.")
            st.dataframe(pd.DataFrame(meta["sector_map"]), hide_index=True, **WIDE)
        NOTES.render()
    with tab_ec:
        N, S, P, MP, IC = D["econ_nat"], D["econ_sec"], D["econ_state"], D["econ_map"], D["sc_ic"]
        st.subheader("Retail Sales by Store Type")
        if has(S):
            m_ = NOTES.mark("Each FSBI sub-sector's sales against the Census advance retail-trade series for the same kind of store. A bar left of the dashed line means adding FSBI made the "
                            "nowcast of the Census number more accurate; dark green means the gain passes the Clark-West test. FSBI for a month is out about ten days before the Census release. " + CW_REF)
            c1, c2 = st.columns([1.2, 1]); ratio_chart(S, f"FSBI sub-sector sales as a nowcast of the Census series for the same store type{m_}", c1)
            c2.dataframe(S.round(3), hide_index=True, **WIDE)
        else:
            empty_note("No store-type tests in this export.")
        st.subheader("Nowcasting Official Activity")
        if has(N):
            m_ = NOTES.mark("Each row compares a public forecast (the series' own past) with the same forecast plus FSBI, month by month out of sample. A bar left of the dashed line means FSBI made it "
                            "more accurate; dark green means the gain passes the Clark-West test. *Nowcast* rows forecast a month whose official number comes out after FSBI; *lead* rows forecast the "
                            "following month. " + CW_REF)
            c1, c2 = st.columns([1.2, 1]); ratio_chart(N, f"Does adding FSBI make the forecast more accurate?{m_}", c1)
            c2.dataframe(N.round(3), hide_index=True, **WIDE)
        else:
            empty_note("No national activity tests in this export.")
        st.subheader("State Economies")
        if has(P):
            c1, c2 = st.columns([1, 1.2])
            NOTES.label("State tests", "A pooled panel of all states: does a state's FSBI help nowcast its unemployment-rate change and its Philadelphia Fed coincident index? 'Relative to the national "
                        "average' asks whether a state's FSBI explains how that state differs from the nation, which is local information no national series carries.", where=c1)
            c1.dataframe(P.round(3), hide_index=True, **WIDE)
            if has(MP) and MP["corr"].notna().any():
                show(px.choropleth(MP.dropna(), locations="state", locationmode="USA-states", color="corr", scope="usa", color_continuous_scale="RdBu", range_color=(-0.6, 0.6),
                                   title="How closely each state's FSBI tracks its economy (correlation)"), c2, height=400)
        else:
            empty_note("No state tests in this export.")
        st.subheader("Small-Cap Stocks")
        if has(IC):
            m_ = NOTES.mark("FSBI classifies small businesses by industry. Each month the seven FSBI sector signals are compared with the next months' returns of the matching **small-cap** sector funds, "
                            "the **large-cap** funds for the same sectors, and the **small-minus-large** spread. A positive IC means sectors where small businesses did better went on to outperform. "
                            "If FSBI's information reaches small firms' prices later, the small-cap and spread bars should be higher than the large-cap ones. |t| above 2 is the usual bar for a reliable "
                            "effect; t-statistics use Newey, W. K. & West, K. D. (1987), A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix, "
                            "*Econometrica* 55(3). The strategies built on this are family K on the Trading Strategies page.")
            ic = IC.copy(); ic["label"] = ic["returns"].str.replace(" sector funds", "").str.replace("small-minus-large spreads", "small minus large")
            fig = px.bar(ic, x="horizon", y="mean IC", color="label", barmode="group", text=ic["t-stat (Newey-West)"].map(lambda v: f"t={v:.1f}"),
                         color_discrete_map={"small-cap": ORANGE, "large-cap": NAVY, "small minus large": TEAL}, title=f"Does FSBI's sector signal predict the next months' sector returns?{m_}")
            fig.add_hline(y=0, line_color=INK, line_width=1)
            c1, c2 = st.columns([1.4, 1])
            show(fig, c1, height=380, yaxis_title="average rank correlation (IC)", xaxis_title="")
            c2.dataframe(IC.round(3), hide_index=True, **WIDE)
        else:
            empty_note("No small-cap tests in this export (notebook section 5.K).")
        NOTES.render()

# ================================================================== 2. inflation forecasts
elif page == "2. Inflation Forecasts":
    header("Inflation Forecasts", "First-print CPI, core CPI, PCE and core PCE forecasts against the Cleveland Fed nowcast and Kalshi.")
    I = D["inf"]; oos = I[I.model != HIST] if has(I) else pd.DataFrame()
    if oos.empty or not {"forecast", "actual"} <= set(oos.columns):
        empty_note("No out-of-sample forecasts in this export. Rerun the notebook through section 7."); st.stop()
    c1, c2, c3 = st.columns([2, 1, 1.4])
    target = c1.radio("Target", TARGETS, horizontal=True, key="p2_target"); freq2 = c2.radio("Measure", ["MoM", "YoY"], horizontal=True, key="p2_freq", help="Month on month or year on year.")
    fcol, acol = ("forecast", "actual") if freq2 == "MoM" else ("forecast_yoy", "actual_yoy")
    with c3.popover("Uncertainty settings"):
        unc_opts = sorted(oos.model.unique()); unc_default = next((m for m in (SELECTED, "Ridge") if m in unc_opts), unc_opts[0])
        unc_model = st.selectbox("Intervals use the past errors of", unc_opts, index=unc_opts.index(unc_default), key="p2_unc")
        level = st.select_slider("Interval width", options=[80, 90, 95], value=90, key="p2_level", format_func=lambda v: f"{v}%")
    zq = Z[level]
    def errors(tg, freq, model=None):
        g = oos[(oos.target == tg) & (oos.model == (model or unc_model))]
        return (g.actual - g.forecast).dropna() if freq == "MoM" else (g.actual_yoy - g.forecast_yoy).dropna()
    tab_now, tab_hist, tab_drv, tab_fsbi = st.tabs(["Live Forecast", "Track Record", "Feature Importance", "FSBI vs. Inflation"])
    with tab_now:
        if len(CUR):
            cols = st.columns(len(CUR))
            for c, (_, r) in zip(cols, CUR.iterrows()):
                forecast_card(r, c)
            st.markdown(f"#### Will {target} Come in Above a Given Level?")
            row = CUR[CUR.target == target].iloc[0] if (CUR.target == target).any() else CUR.iloc[0]
            c1, c2 = st.columns([1, 3])
            freq = c1.radio("Measure", ["MoM", "YoY"], horizontal=True, key="ou_freq")
            point = row["forecast"] if freq == "MoM" else row.get("forecast YoY"); e = errors(row.target, freq)
            if point is None or pd.isna(point) or len(e) < 5 or not np.isfinite(e.std()) or e.std() <= 0:
                empty_note("The uncertainty estimate is unavailable: it needs at least five past forecast errors with a non-zero spread for this target, measure and model "
                           "(change the model under Uncertainty settings).")
            else:
                m_ = NOTES.mark(f"The forecast distribution is normal, centred on the live forecast, with the standard deviation of the past out-of-sample errors of the model chosen under "
                                f"*Uncertainty settings* ({unc_model}). 'Using past errors' adds each past error to today's forecast instead, with no normal assumption. The ladder matches "
                                "Kalshi's 'above K' contracts: compare it with market prices to see where the model and the market disagree.")
                sd = e.std(); thr = c1.number_input("Level K (%)", value=float(round(point, 1)), step=0.1, format="%.2f", key=f"ou_thr_{row.target}_{freq}")
                p_norm = 1 - float(ncdf((thr - point) / sd)); p_emp = float(((point + e.values) > thr).mean())
                c1.metric(f"Chance {row.target} {freq} > {thr:.2f}%", f"{p_norm:.0%}"); c1.caption(f"{p_emp:.0%} using the {len(e)} past forecast errors directly.")
                xs = np.linspace(point - 4 * sd, point + 4 * sd, 300); dens = np.exp(-0.5 * ((xs - point) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
                fig = go.Figure(go.Scatter(x=xs, y=dens, line=dict(color=NAVY, width=2), name="forecast distribution", hoverinfo="skip"))
                if (xs > thr).any():
                    fig.add_trace(go.Scatter(x=xs[xs > thr], y=dens[xs > thr], fill="tozeroy", line=dict(width=0), fillcolor="rgba(242,107,29,0.40)", name=f"above {thr:.2f}%"))
                fig.add_vline(x=point, line_dash="dash", line_color=INK, annotation_text=f"forecast {point:.2f}%")
                with c2:
                    cc1, cc2 = st.columns([1.35, 1])
                    show(fig, cc1, height=300, title=f"{row.target} {freq}: range of likely outcomes{m_}", xaxis_title="%", yaxis_visible=False)
                    ks = np.round(np.arange(np.floor((point - 3 * sd) * 10) / 10, point + 3 * sd, 0.1), 1)
                    ladder = pd.DataFrame({"Above": ks, "Chance": 1 - ncdf((ks - point) / sd), "Past errors": [((point + e.values) > k).mean() for k in ks]})
                    cc2.dataframe(ladder, height=300, hide_index=True, **WIDE, column_config={"Above": st.column_config.NumberColumn(format="%.1f%%", width="small"),
                                  "Chance": st.column_config.ProgressColumn("Chance (model)", format="percent", min_value=0, max_value=1), "Past errors": st.column_config.NumberColumn("Using past errors", format="percent", width="small")})
            if len(PREV):
                st.markdown("#### Last Month: Every Forecast Against the First Print")
                st.dataframe(PREV.set_index("target").round(3), **WIDE)
        else:
            empty_note("No live forecast in this export.")
        NOTES.render()
    with tab_hist:
        c1, c2 = st.columns([1.3, 2])
        per = c1.radio("Score which months?", ["All"] if POOLED else ["Design period", "Live track record", "All"], horizontal=True, key="p2_period",
                       help=f"Design period: months before {DESIGN_END:%b %Y}, used to choose the models. Live: real-time forecasts since then, never used for any choice.")
        so = oos if per == "All" or "period" not in oos else oos[oos.period == ("design" if per == "Design period" else "live")]
        sc_rows = {}; ref_ = so[(so.target == target) & (so.model == NOWCAST)]; e0 = (ref_[acol] - ref_[fcol]).dropna()
        for m, g in so[so.target == target].groupby("model"):
            e_ = (g[acol] - g[fcol]).dropna()
            if len(e_) < 5:
                continue
            a_ = g.loc[e_.index, acol]; sst = ((a_ - a_.mean()) ** 2).sum()
            d_e, d_0 = g.loc[e_.index, "date"], ref_.set_index("date").reindex(g.loc[e_.index, "date"])          # the nowcast's errors on this model's own months
            e0_ = (d_0[acol] - d_0[fcol]).dropna(); e_m = e_[d_e.isin(e0_.index).values]
            sc_rows[m] = {"months": len(e_), "RMSE": np.sqrt((e_ ** 2).mean()), "MAE": e_.abs().mean(), "R2": 1 - (e_ ** 2).sum() / sst if sst > 0 else np.nan,
                          "RMSE / nowcast": np.sqrt((e_m ** 2).mean()) / np.sqrt((e0_ ** 2).mean()) if len(e0_) >= 5 else np.nan, "hits 0.1 bucket": (g.loc[e_.index, fcol].round(1) == a_.round(1)).mean()}
        sc = pd.DataFrame(sc_rows).T.sort_values("RMSE") if sc_rows else pd.DataFrame()
        avail = sorted(oos[oos.target == target].model.unique())
        default = [m for m in [SELECTED, NOWCAST, KALSHI] if m in avail]
        chosen = c2.multiselect("Forecasts to show (the first gets an uncertainty band)", avail, default=default, key="p2_models")
        d = oos[(oos.target == target) & oos.model.isin(chosen) & (oos.date >= t0) & (oos.date <= t1)].dropna(subset=[fcol])
        hist = I[(I.target == target) & (I.model == HIST) & (I.date >= t0) & (I.date <= t1)].dropna(subset=[acol])
        if not st.toggle("Show the full history of published prints", value=False, key="p2_hist") and len(d):
            hist = hist[hist.date.between(d.date.min(), d.date.max())]
        if len(hist) or len(d):
            m_band = NOTES.mark(f"The shaded band is a {level}% interval: the forecast ± {zq:.2f} × the standard deviation of the first-listed model's past out-of-sample errors. "
                                "The purple shading marks the live period, after the design was fixed.")
            fig = go.Figure()
            if chosen and len(d):
                g0 = d[d.model == chosen[0]].sort_values("date"); a0 = oos[(oos.target == target) & (oos.model == chosen[0])]; s0 = (a0[acol] - a0[fcol]).std()
                if len(g0) and np.isfinite(s0):
                    fig.add_trace(go.Scatter(x=np.r_[g0.date, g0.date[::-1]], y=np.r_[g0[fcol] + zq * s0, (g0[fcol] - zq * s0)[::-1]], fill="toself", fillcolor="rgba(242,107,29,0.12)",
                                             line=dict(width=0), name=f"{level}% band", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=hist.date, y=hist[acol], mode="lines+markers", name="Published (first print)", line=dict(color=INK, width=2.5), marker=dict(size=5)))
            for m, g in d.groupby("model"):
                fig.add_trace(go.Scatter(x=g.date, y=g[fcol], mode="lines+markers", name=m, marker=dict(size=4), line=dict(color=SERIES_COLOR.get(m), dash="dot" if m in (NOWCAST, KALSHI) else "solid", width=2)))
            shade_live(fig, end=max(d.date.max() if len(d) else t1, hist.date.max() if len(hist) else t1) + pd.offsets.MonthEnd(0))
            show(time_axes(fig), height=440, title=f"{target} {freq2}: published vs forecast (the last point is the live forecast){m_band}", yaxis_title="%")
        else:
            empty_note()
        if len(sc):
            m_sc = NOTES.mark("**Typical error** is the root-mean-square forecast error in percentage points. **Error vs nowcast** below 1 means the model beat the Cleveland Fed's free forecast. "
                              "**R²** = 1 − SSE/SST: 1 is perfect, 0 matches always forecasting the average print, and negative is worse than that. Negative R² is common for monthly inflation, "
                              "which is very noisy; whether a model is useful is the comparison with the nowcast, not R². **Exact to 0.1** is the share of months where the forecast rounds to the "
                              "published print, the precision Kalshi contracts settle on.")
            c1, c2 = st.columns([1.35, 1])
            NOTES.label("Model scores", where=c1, mark=m_sc)
            c1.dataframe(sc.reset_index().rename(columns={"index": "model"}), height=380, hide_index=True, **WIDE, column_config={
                "RMSE": st.column_config.NumberColumn("Typical error (RMSE, pp)", format="%.3f"), "MAE": st.column_config.NumberColumn("MAE (pp)", format="%.3f"),
                "R2": st.column_config.NumberColumn("R²", format="%.2f"), "RMSE / nowcast": st.column_config.NumberColumn("Error vs nowcast", format="%.2f", help="Below 1 = more accurate than the nowcast."),
                "hits 0.1 bucket": st.column_config.NumberColumn("Exact to 0.1", format="percent"), "months": st.column_config.NumberColumn("Months", format="%d")})
            top = sc.head(12).reset_index().rename(columns={"index": "model"}).iloc[::-1]
            fig = px.bar(top, x="RMSE / nowcast", y="model", orientation="h", color=np.where(top["RMSE / nowcast"] < 1, "beats the nowcast", "does not"),
                         color_discrete_map={"beats the nowcast": TEAL, "does not": GREY}, title=f"Error relative to the nowcast (below 1 beats it){m_sc}")
            fig.add_vline(x=1, line_dash="dash", line_color=INK); show(fig, c2, height=400, yaxis_title="", xaxis_title="RMSE ÷ nowcast RMSE")
        if len(d):
            show(time_axes(px.bar(d.assign(error=d[acol] - d[fcol]), x="date", y="error", color="model", barmode="group", color_discrete_map=SERIES_COLOR,
                                  title="Forecast misses (published minus forecast, pp)")), height=320, yaxis_title="pp")
        NOTES.render()
    with tab_drv:
        L = D["ladder"]
        c1, c2 = st.columns([1.15, 1])
        if has(L):
            with c1:
                lm = st.radio("Model", list(L.model.unique()), horizontal=True, key="p2_ladder_model")
                m_ = NOTES.mark("The feature-set ladder: each row adds one block of inputs (own lags, then macro and market data, then FSBI national, sector and regional series, then Kalshi) and "
                                "reports the walk-forward RMSE divided by the nowcast's. Green cells beat the nowcast; a row that turns greener than the one above shows the added block helped.")
                Mx = L[L.model == lm].pivot(index="set", columns="target", values="ratio").reindex(index=list(dict.fromkeys(L["set"])))
                show(px.imshow(Mx, text_auto=".2f", color_continuous_scale="RdYlGn_r", zmin=0.7, zmax=1.3, aspect="auto"), height=390, title=f"Error vs nowcast as information is added (green beats it){m_}",
                     coloraxis_showscale=False, xaxis_title="", yaxis_title="")
        with c2:
            m_cw = None
            for title, key in (("Does removing FSBI hurt? (Clark-West p below 0.10 = FSBI helps)", "ablation"), ("With vs without FSBI, by benchmark", "anchor")):
                if has(D[key]):
                    if m_cw is None:
                        m_cw = NOTES.mark("Both tables refit each model without the FSBI inputs and compare out-of-sample errors. The Clark-West test adjusts for the extra noise a larger nested "
                                          "model carries, so a p-value below 0.10 means FSBI genuinely improves the forecast. 'By benchmark' anchors the models on the nowcast or Kalshi and asks "
                                          "whether FSBI adds to the surprise over that benchmark. " + CW_REF)
                    t_ = D[key][D[key].target == target] if "target" in D[key] else D[key]
                    NOTES.label(title, mark=m_cw); st.dataframe(t_.round(3), hide_index=True, **WIDE)
        IM = D["imp"][D["imp"].target == target] if has(D["imp"]) else pd.DataFrame()
        st.markdown(f"#### Which Inputs the Models Rely On: {target}")
        if IM.empty:
            empty_note("No feature importance in this export.")
        else:
            m_pi = NOTES.mark("Permutation importance, **in sample**: each model is fitted on the design period and scored on those same months, so this shows what a fitted model leans on, "
                              "and flexible models can overstate an input's role. It is not evidence that an input improves forecasts; out-of-sample evidence is the ladder and the "
                              "Clark-West test above. Breiman, L. (2001), Random forests, *Machine Learning* 45(1); Fisher, A., Rudin, C. & Dominici, F. (2019), "
                              "All models are wrong, but many are useful, *Journal of Machine Learning Research* 20(177).")
            views = list(IM["view"].unique()); head = [v for v in ("Overall (mean of models)", "Online-selected forecast") if v in views]; views = head + [v for v in views if v not in head]
            c1, c2, c3 = st.columns([1.2, 1.2, 1])
            view_a = c1.selectbox("View", views, index=0, key="imp_view"); view_b = c2.selectbox("Compare with", ["(none)"] + views, index=min(2, len(views)), key="imp_compare")
            top_n = c3.slider("Top inputs", 5, 30, 12, key="imp_n")
            blocks = st.multiselect("Input groups", list(BLOCK_COLOR), default=list(BLOCK_COLOR), key="imp_blocks")
            cols = st.columns(2 if view_b != "(none)" else 1)
            for col, v in zip(cols, [view_a] + ([view_b] if view_b != "(none)" else [])):
                x = IM[(IM["view"] == v) & IM.block.isin(blocks) & (IM.share > 0)].sort_values("share", ascending=False).head(top_n).iloc[::-1]
                if x.empty:
                    col.info(f"{v}: no inputs selected (the model predicts the benchmark plus a constant).")
                else:
                    show(px.bar(x.assign(pct=100 * x.share), x="pct", y="feature", orientation="h", color="block", color_discrete_map=BLOCK_COLOR, category_orders={"feature": list(x.feature[::-1])}),
                         col, height=150 + 24 * len(x), title=f"{v}{m_pi}", xaxis_title="share of importance (%)", yaxis_title="")
            share = IM.groupby(["view", "block"]).share.sum().unstack().reindex(index=views[::-1], columns=list(BLOCK_COLOR)).fillna(0) * 100
            if share.values.sum() > 0:
                show(go.Figure([go.Bar(y=share.index, x=share[b], name=b, orientation="h", marker_color=c) for b, c in BLOCK_COLOR.items()]), height=420, barmode="stack",
                     title=f"Where each model's signal comes from (%){m_pi}", xaxis_title="share of importance (%)")
        NOTES.render()
    with tab_fsbi:
        F = D["fsbi"]; c1, c2, c3, c4 = st.columns(4)
        lvl = c1.selectbox("FSBI level", [l for l in ["National", "Sector", "Subsector", "Region"] if (F.level == l).any()], key="p2_lvl"); names = sorted(F.loc[F.level == lvl, "name"].unique())
        nm = c2.selectbox("Series", names, key="p2_name"); met = c3.selectbox("FSBI metric", ["ticket_index", "txn_index", "sales_index"], format_func=lambda x: {"ticket_index": "Ticket", "txn_index": "Transactions", "sales_index": "Sales"}[x], key="p2_met")
        lag = c4.slider("FSBI leads by (months)", 0, 3, 0, key="p2_lag")
        fs_all = with_measure(F[(F.level == lvl) & (F.name == nm)], met, "MoM %" if freq2 == "MoM" else "YoY %").set_index("date")["value"]
        tg_all = I[(I.target == target) & (I.model == HIST)].set_index("date")[acol]
        both = pd.concat([fs_all.shift(lag).rename("fsbi"), tg_all.rename("target")], axis=1).dropna(); both = both[(both.index >= t0) & (both.index <= t1)]
        if len(both) > 5:
            fig = go.Figure(); fig.add_trace(go.Scatter(x=both.index, y=both.target, name=f"{target} {freq2} (left)", line=dict(color=INK, width=2.5)))
            fig.add_trace(go.Scatter(x=both.index, y=both.fsbi, name=f"FSBI {nm} {met.split('_')[0]}, {lag}m earlier (right)", yaxis="y2", line=dict(color=ORANGE, width=2)))
            c1, c2 = st.columns([2.2, 1])
            show(time_axes(fig), c1, height=390, yaxis2=dict(overlaying="y", side="right", title=f"FSBI {freq2} %", showgrid=False), yaxis_title=f"{target} {freq2} %",
                 title=f"Correlation {both.corr().iloc[0, 1]:+.2f} over {len(both)} months")
            lc = pd.DataFrame({"lead": range(4), "r": [pd.concat([fs_all.shift(l), tg_all], axis=1).dropna().loc[t0:t1].corr().iloc[0, 1] for l in range(4)]})
            show(px.bar(lc, x="lead", y="r", range_y=(-1, 1), color_discrete_sequence=[ORANGE]), c2, height=390, title="Correlation by lead", xaxis_title="FSBI leads by (months)", yaxis_title="correlation")
        else:
            empty_note("Too few overlapping months for this FSBI series and target in the timeline.")
        st.divider()
        m_gr = None
        for title, key in (("CPI Components from Matched FSBI Sub-Sector Tickets", "comp"), ("Regional CPI from Regional FSBI", "regtest")):
            if has(D[key]):
                if m_gr is None:
                    m_gr = NOTES.mark("Granular models. Each CPI component (or Census region's CPI) is forecast from public information, then again with the matched FSBI sub-sector ticket "
                                      "(or that region's FSBI) added, month by month out of sample. A bar left of the dashed line means FSBI made the forecast more accurate; dark green means "
                                      "the gain passes the Clark-West test. " + CW_REF)
                st.markdown(f"#### {title}")
                t_ = D[key].rename(columns={D[key].columns[0]: "target"})
                c1, c2 = st.columns([1.2, 1])
                if {"ratio", "CW p"} <= set(t_.columns):
                    ratio_chart(t_, f"Error with FSBI ÷ error without{m_gr}", c1)
                c2.dataframe(t_.round(3), hide_index=True, **WIDE)
        NOTES.render()

# ================================================================== 3. trading strategies
elif page == "3. Trading Strategies":
    header("Trading Strategies", "All FSBI strategies on one set of costs and significance tests.")
    T, TR, LBD, WRET = D["strat"], D["trades"], D["lb"], D["wret"]
    if T.empty:
        empty_note("No strategies in this export."); st.stop()
    tab_res, tab_cmb, tab_mc = st.tabs(["Strategy Results", "Combinations & Reversals", "Monte Carlo Risk"])
    with tab_res:
        if len(LBD):
            LBD = LBD.assign(Verdict=LBD.apply(verdict, axis=1))
            n_sig = int((LBD["Holm p"] < 0.10).sum()); n_prom = int((LBD.Verdict == "Promising").sum())
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Strategies tested", len(LBD)); m2.metric("Significant after correction", n_sig, help="Holm-adjusted p below 0.10.")
            m3.metric("Promising (raw p < 0.10)", n_prom); m4.metric(f"Best {PER_WORD} Sharpe", f"{LBD.Sharpe.max():.2f}")
            st.subheader("Leaderboard")
            c1, c3, c4 = st.columns([1.2, 1.2, 1.4])
            RANK_LABEL = {"Sharpe": "Sharpe ratio", "Sortino": "Sortino ratio", "Calmar": "Calmar ratio", "ann. return (%)": "Return per year", "max DD (%)": "Max drawdown (smallest first)",
                          "profit factor": "Profit factor", "trade win rate": "Win rate"}
            rank_opts = [RANK_LABEL[m] for m in RANK_LABEL if m in LBD]
            rank_by = {v: k for k, v in RANK_LABEL.items()}[c1.selectbox("Rank by", rank_opts, key="lb_rank")]
            fams_all = sorted(LBD.family.dropna().unique())
            fam_sel = st.pills("Families", fams_all, selection_mode="multi", default=fams_all, key="lb_src") if hasattr(st, "pills") else st.multiselect("Families", fams_all, default=fams_all, key="lb_src")
            sig_only = c3.checkbox("Significant only", value=False, key="lb_sig", help="Only strategies whose Holm-adjusted p-value is below 0.10.")
            topn = c4.slider("Show top", 3, max(4, min(45, len(LBD))), min(12, len(LBD)), key="lb_n")
            L = LBD[LBD.family.isin(fam_sel or fams_all)]
            if sig_only:
                L = L[L["Holm p"] < 0.10]
            L = L.dropna(subset=[rank_by]).sort_values(rank_by, ascending=False).head(topn).reset_index(drop=True)
            if len(L):
                m_lb = NOTES.mark("**Verdicts.** *Significant*: survives the Holm correction for the number of strategies tried (Holm, S. (1979), A simple sequentially rejective multiple test "
                                  "procedure, *Scandinavian Journal of Statistics* 6(2)). *Promising*: positive with a raw p-value below 0.10, but not after the correction. *Inconclusive*: positive but "
                                  "indistinguishable from luck. *Negative*: lost money in the design period. **Extra tests** (toggle *Show every statistic*): the *reality-check p* asks how often the "
                                  "best strategy on a board with no real edge would look this good (White, H. (2000), A reality check for data snooping, *Econometrica* 68(5)); the *placebo p* shuffles "
                                  "the signal to check that the signal, not the instruments, earned the return; *Sharpe if 1 day late* tests sensitivity to execution timing. "
                                  + (f"Statistics cover the design period (before {DESIGN_END:%b %Y}); Live Sharpe is the record since. " if not POOLED else "Statistics pool every month (RUN_HOLDOUT = True). ")
                                  + "**Research basis by family:** "
                                  + "; ".join(f"{k}: {v}" for k, v in meta.get("references", {}).items()))
                all_cols = st.toggle("Show every statistic", value=False, key="lb_all")
                base_cols = ["strategy", "Verdict", "Sharpe", "ann. return (%)", "max DD (%)", "trade win rate", "Holm p", "Sharpe (holdout)"]
                extra_cols = ["family", "trades", "Sortino", "Calmar", "profit factor", "bootstrap p", "reality-check p", "placebo p", "Sharpe, 1-day delay", "beta to SPY", "months (holdout)"]
                tb = L[[c for c in base_cols + (extra_cols if all_cols else []) if c in L]].copy(); tb.insert(0, "#", range(1, len(tb) + 1))
                if "trade win rate" in tb:
                    tb["trade win rate"] = 100 * tb["trade win rate"]
                ccfg = {"strategy": st.column_config.TextColumn("Strategy", width="large"), "Sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
                        "ann. return (%)": st.column_config.NumberColumn("Return / yr", format="%.1f%%"), "max DD (%)": st.column_config.NumberColumn("Max drawdown", format="%.1f%%"),
                        "trade win rate": st.column_config.NumberColumn("Win rate (trades)", format="%.0f%%"), "Holm p": st.column_config.NumberColumn("Adjusted p", format="%.3f", help="Holm-adjusted for every strategy tried."),
                        "Sharpe (holdout)": st.column_config.NumberColumn("Live Sharpe", format="%.2f", help=f"Since {DESIGN_END:%b %Y}, never used to choose anything."),
                        "bootstrap p": st.column_config.NumberColumn("Raw p", format="%.3f"), "reality-check p": st.column_config.NumberColumn("Reality-check p", format="%.3f"),
                        "placebo p": st.column_config.NumberColumn("Placebo p", format="%.3f"), "Sharpe, 1-day delay": st.column_config.NumberColumn("Sharpe if 1 day late", format="%.2f"),
                        "Sortino": st.column_config.NumberColumn(format="%.2f"), "Calmar": st.column_config.NumberColumn(format="%.2f"), "profit factor": st.column_config.NumberColumn("Profit factor", format="%.2f"),
                        "beta to SPY": st.column_config.NumberColumn("Beta to SPY", format="%.2f")}
                NOTES.label("Strategies ranked (select a row for its detail below)", mark=m_lb)
                ev = st.dataframe(tb, hide_index=True, on_select="rerun", selection_mode="single-row", key="lb_table", column_config=ccfg, height=min(36 * len(tb) + 40, 560), **WIDE)
                bar = L.iloc[::-1].assign(label=[f"{n[:60]}" for n in L.iloc[::-1].strategy])
                fig = px.bar(bar, x=rank_by, y="label", orientation="h", color="Verdict", color_discrete_map={"Significant": GREEN, "Promising": AMBER, "Inconclusive": GREY, "Negative": RED},
                             title=f"Top {len(L)} by {RANK_LABEL[rank_by][0].lower() + RANK_LABEL[rank_by][1:] if rank_by not in ('Sharpe', 'Sortino', 'Calmar') else RANK_LABEL[rank_by]}{m_lb}")
                show(fig, height=max(330, 30 * len(L) + 140), yaxis_title="", xaxis_title=RANK_LABEL[rank_by])
                rows_sel = list(getattr(getattr(ev, "selection", None), "rows", []) or [])
                if rows_sel and st.session_state.get("lb_applied") != L.at[rows_sel[0], "strategy"]:
                    chosen = L.at[rows_sel[0], "strategy"]; fam_c = T.loc[T.strategy == chosen, "family"]
                    if len(fam_c):
                        st.session_state["p3_family"], st.session_state["p3_strategy"] = fam_c.iloc[0], chosen
                    st.session_state["lb_applied"] = chosen
            else:
                empty_note("No strategy matches these filters.")
        st.subheader("Strategy Detail")
        c1, c2 = st.columns([1, 2.2])
        fams = sorted(T.family.unique())
        if st.session_state.get("p3_family") not in fams:
            st.session_state.pop("p3_family", None)
        fam = c1.selectbox("Family", fams, key="p3_family", **({} if "p3_family" in st.session_state else {"index": fams.index("C. Sector rotation") if "C. Sector rotation" in fams else 0}))
        pool = T[T.family == fam]
        _lbs = LBD.set_index("strategy").Sharpe if len(LBD) else pd.Series(dtype=float)              # design-period Sharpe: the one the leaderboard, ranks and verdicts use
        rk = pd.Series({n: (_lbs[n] if n in _lbs and pd.notna(_lbs[n]) else (lambda r: r.mean() / r.std() * np.sqrt(12) if r.std() > 0 else np.nan)(g.ret))
                        for n, g in pool.groupby("strategy")}).sort_values(ascending=False, na_position="last")
        if st.session_state.get("p3_strategy") not in list(rk.index):
            st.session_state.pop("p3_strategy", None)
        strat = c2.selectbox("Strategy (best first)", list(rk.index), format_func=lambda n: f"{n}   ({'full-sample' if POOLED else 'design'} Sharpe {rk[n]:.2f})" if pd.notna(rk[n]) else n, key="p3_strategy")
        S0 = pool[pool.strategy == strat].set_index("date").sort_index(); r_all = S0.ret; r_win = r_all[(r_all.index >= t0) & (r_all.index <= t1 + pd.offsets.MonthEnd(1))]
        spec = SPECS.get(strat, {"type": "fixed"}); k_ = kid(strat)
        instr = (", ".join(f"{'long' if w > 0 else 'short'} {asset_name(a)}" for a, w in spec.get("legs", {}).items()) if spec.get("legs")
                 else ("rank the assets, long the top group and short the bottom group" if spec["type"] == "xs" else "see the notebook"))
        STAT_END = pd.Timestamp(meta.get("stat_end_day", DESIGN_END))
        with st.container(border=True):
            st.markdown(f"#### {strat}")
            st.markdown(meta.get("family_about", {}).get(fam, ""))
            per_opts = ({"All months (pooled)": "design", "Timeline selection": "window"} if POOLED else
                        {f"Design period (signals before {DESIGN_END:%b %Y})": "design", f"Live (signals from {DESIGN_END:%b %Y})": "live", "Timeline selection": "window"})
            per_lab = st.radio("Figures for", list(per_opts), horizontal=True, key=f"p3_period_{k_}",
                               help="Design period: the months every ranking, verdict and adjusted p-value on this page uses. Live: the months since, never used to choose anything. "
                                    "Timeline selection: the months in the sidebar's timeline, design and live together.")
            per_ = per_opts[per_lab]
            has_daily = has(D["daily"]) and (D["daily"].strategy == strat).any()
            r_card = period_months(D["daily"], strat, per_, STAT_END) if per_ != "window" and has_daily else r_win
            m = metrics(r_card)
            if per_ != "window" and has(TR) and (TR.strategy == strat).any():          # per-trade win rate, as the leaderboard defines it (trades dated by signal month)
                tr_ = TR[TR.strategy == strat].set_index("date").ret
                tr_ = tr_[(tr_.index < DESIGN_END) if per_ == "design" else (tr_.index >= DESIGN_END)]; tr_ = tr_[tr_ != 0]
                m["win rate"] = float((tr_ > 0).mean()) if len(tr_) else np.nan; win_lab = "Win rate (trades)"
            else:
                win_lab = "Win rate (months)"
            st.markdown(f"**Trade:** {instr} when the signal is positive (reversed when negative) · **Held:** {spec.get('window', 'see the notebook')} · "
                        f"**Months in these figures:** {len(r_card)} of {len(r_all)} ({per_lab.split(' (')[0].lower()})")
            mc = st.columns(6)
            for c, (k, v, hlp) in zip(mc, [("Sharpe" + ((" (all months)" if POOLED else " (design)") if per_ == "design" else " (live)" if per_ == "live" else " (timeline)"), fnum(m.get("Sharpe")), GLOSSARY["Sharpe ratio"]), ("Return / yr", fnum(m.get("ann. return %"), "{:+.1f}%"), None),
                                           (win_lab, fnum(m.get("win rate"), "{:.0%}"), None), ("Total return", fnum(m.get("ROI %"), "{:+.1f}%"), None),
                                           ("Volatility / yr", fnum(m.get("ann. vol %"), "{:.1f}%"), None), ("Max drawdown", fnum(m.get("max drawdown %"), "{:.1f}%"), GLOSSARY["Drawdown"])]):
                c.metric(k, v, help=hlp)
            if len(LBD) and (LBD.strategy == strat).any():
                lr = LBD[LBD.strategy == strat].iloc[0]; rank_ = int((LBD.Sharpe > lr.Sharpe).sum()) + 1
                plain = {"Significant": "its result is unlikely to be luck even after allowing for every strategy tried.",
                         "Promising": "its result looks real on its own, but not after allowing for every strategy tried.",
                         "Inconclusive": "it made money, but no more than luck would explain.", "Negative": f"it lost money over the {'full sample' if POOLED else 'design period'}."}[lr.Verdict]
                live = f" Since {DESIGN_END:%b %Y} (live) its Sharpe is {lr['Sharpe (holdout)']:.2f}." if "Sharpe (holdout)" in lr and pd.notna(lr["Sharpe (holdout)"]) else ""
                st.info(f"**{lr.Verdict}** · rank {rank_} of {len(LBD)} by {PER_WORD} Sharpe ({lr.Sharpe:.2f}, {int(lr.trades)} trades, adjusted p = {lr['Holm p']:.3f}): {plain}{live}")
        if (fam.startswith("L.") or "fixed income" in fam.lower()) and has(D["fi_grid"]):
            st.markdown("#### Fixed Income Prototype Grid")
            fg = D["fi_grid"]; gp = fg.pivot_table(index="pair", columns="signal type", values="Sharpe", aggfunc="first")
            m_fi = NOTES.mark(f"Every fixed-income pair crossed with every FSBI signal type before family L was registered (notebook 5.L): {len(fg)} backtests, {int((fg.p < 0.10).sum())} at raw "
                              f"p < 0.10, {int((fg['Holm p'] < 0.10).sum())} after the Holm adjustment. Sharpe ratios are gross of costs over the design period. The grid's pairs are not "
                              "duration-matched; the registered family L strategies are.")
            c1, c2 = st.columns([1, 1.2])
            show(px.imshow(gp, color_continuous_scale="RdBu_r", zmin=-2, zmax=2, aspect="auto", text_auto=".2f", labels={"x": "", "y": "", "color": "Sharpe"}), c1, height=160 + 24 * len(gp),
                 title=f"Annualised Sharpe by pair and signal type (gross, design period){m_fi}")
            c2.dataframe(fg.sort_values("Sharpe", ascending=False).round(3), hide_index=True, **WIDE)
        tab_bt, tab_lab, tab_risk = st.tabs(["Backtest", "Sensitivity", "Next-Month Risk (Monte Carlo)"])
        lab = {"ret": None, "pos": None, "now_pos": None, "now_text": None, "bench": None, "pos_label": None}
        base = TR[TR.strategy == strat].set_index("date").ret.sort_index() if has(TR) else pd.Series(dtype=float)
        with tab_bt:
            compare = st.multiselect("Compare with other strategies", [s for s in T.strategy.unique() if s != strat], key=f"cmp_{k_}")
            cmp = T[T.strategy.isin([strat] + compare) & (T.date >= t0) & (T.date <= t1 + pd.offsets.MonthEnd(1))].sort_values("date")
            if len(cmp):
                cmp = cmp.assign(growth=cmp.groupby("strategy").ret.transform(lambda r: (1 + r).cumprod()))
                start_ = cmp.groupby("strategy", as_index=False).date.min().assign(date=lambda x: x.date - pd.offsets.MonthBegin(1), ret=0.0, growth=1.0)
                cmp = pd.concat([start_, cmp], ignore_index=True).sort_values(["strategy", "date"]); c1, c2 = st.columns(2)   # every curve starts at $1
                show(shade_live(time_axes(px.line(cmp, x="date", y="growth", color="strategy", title="Growth of $1, net of costs")).add_hline(y=1, line_color=GREY), cmp.date.max()), c1, height=380, yaxis_title="")
                dd = cmp.assign(drawdown=cmp.groupby("strategy").growth.transform(lambda c: 100 * (c / c.cummax() - 1)))
                show(time_axes(px.area(dd, x="date", y="drawdown", color="strategy", title="Drawdown from the previous peak (%)")).update_traces(stackgroup=None, fill="tozeroy"), c2, height=380, yaxis_title="%")
                if len(r_win):
                    show(time_axes(px.bar(x=r_win.index, y=r_win.values * 100, color=np.where(r_win.values > 0, "gain", "loss"), color_discrete_map={"gain": TEAL, "loss": RED}, labels={"y": "%"},
                                          title="Result each month (%)")), height=300, showlegend=False)
            else:
                empty_note()
            DDy = D["daily"]
            if has(DDy) and (DDy.strategy == strat).any():
                dd_ = DDy[(DDy.strategy == strat) & (DDy.date >= t0) & (DDy.date <= t1 + pd.offsets.MonthEnd(1))].sort_values("date")
                if len(dd_) > 3:
                    show(time_axes(px.line(dd_.assign(pnl=((1 + dd_.ret).cumprod() - 1) * POSITION), x="date", y="pnl", title=f"Day by day: cumulative P&L on ${POSITION:,.0f} invested once, gains reinvested",
                                           color_discrete_sequence=[ORANGE])).add_hline(y=0, line_color=GREY), height=300, yaxis_title="$")
        with tab_lab:
            if spec["type"] == "timing" and has(D["ssig"]) and has(WRET):
                s_all = D["ssig"][D["ssig"].strategy == strat].set_index("date").value.sort_index(); legs = spec["legs"]; W = piv(WRET[WRET.window == spec["window"]], "date", "ticker", "ret")
                if set(legs) <= set(W.columns) and len(s_all):
                    c1, c2, c3, c4 = st.columns(4)
                    hi = float(max(0.02, round(s_all.abs().quantile(0.9), 2)))
                    thr = c1.slider("Only trade when the signal is stronger than", 0.0, hi, float(min(hi, spec.get("deadband", 0.0))), 0.01, key=f"thr_{k_}")
                    sizing = c2.radio("Position size", ["Sign (+1 / -1)", "Proportional (capped at 2 sd)"], key=f"size_{k_}",
                                      help="Sign: full position every trade, whatever the signal's strength. "
                                           "Proportional: position grows with the signal's strength (1 sd = half, 2 sd or more = full), using its sd from earlier months only.")
                    cost = c3.slider("Cost per side (bp)", 0.0, 20.0, float(1e4 * meta.get("cost_per_side", 0.0005)), 0.5, key=f"cost_{k_}") / 1e4
                    flip = c4.checkbox("Reverse the trade", value=False, key=f"flip_{k_}")
                    unit = (W[list(legs)] * pd.Series(legs)).sum(axis=1, min_count=len(legs)); gross = sum(abs(v) for v in legs.values())
                    d_ = pd.concat([s_all.rename("s"), unit.rename("u")], axis=1).dropna()
                    sd_past = s_all.expanding(6).std().shift(1).reindex(d_.index)                # signal sd known before each month (no look-ahead)
                    size = np.sign(d_.s) if sizing.startswith("Sign") else (d_.s / sd_past).clip(-2, 2).fillna(0.0) / 2
                    pos = size.where(d_.s.abs() > thr, 0.0) * (-1 if flip else 1)
                    lab.update(ret=pos * d_.u - 2 * cost * gross * pos.abs(), pos=np.sign(pos), bench=(d_.u - 2 * cost * gross).rename("always hold the trade"),
                               pos_label={1.0: "hold the trade" + (" (signal negative)" if flip else ""), 0.0: "flat", -1.0: "reversed" + (" (signal positive)" if flip else "")})   # sign of pos = direction of the legs
                    s_now = s_all.dropna()
                    if len(s_now):
                        now = float(s_now.iloc[-1]); lab["now_pos"] = float(np.sign(now) * (abs(now) > thr) * (-1 if flip else 1))
                        lab["now_text"] = f"Latest signal ({s_now.index[-1]:%b %Y}): **{now:+.2f}** (trades when its size exceeds {thr:.2f})"
            elif spec["type"] == "xs" and has(D["xs"]) and has(WRET):
                S = piv(D["xs"][D["xs"].signal == strat], "date", "asset", "value"); R = piv(WRET[WRET.window == spec["window"]], "date", "ticker", "ret"); S = S[[c for c in S if c in R]]
                if S.shape[1] >= 4:
                    c1, c2, c3 = st.columns(3)
                    mode = c1.selectbox("Construction", ["long-short", "long-only vs equal-weight universe"], key=f"mode_{k_}")
                    frac = c2.slider("Share of assets in each leg", 0.1, 0.5, 1 / 3, 0.01, key=f"frac_{k_}")
                    cost = c3.slider("Cost per side (bp)", 0.0, 20.0, float(1e4 * meta.get("cost_per_side", 0.0005)), 0.5, key=f"cost_{k_}") / 1e4
                    out = {}
                    for t in S.index.intersection(R.index):
                        row = S.loc[t][R.loc[t].reindex(S.columns).notna()]; w = xs_weights(row, frac, spec.get("min_n", 4), mode != "long-short")
                        if w:
                            out[t] = sum(R.at[t, a] * x for a, x in w.items()) - 2 * cost * (1 if mode == "long-short" else 2)
                    lab["ret"] = pd.Series(out, dtype=float)
                    last = S.dropna(how="all").iloc[-1].dropna()
                    if len(last) >= spec.get("min_n", 4):
                        w = xs_weights(last, frac, spec.get("min_n", 4))
                        lab["now_text"] = (f"Positions from the latest FSBI month ({S.dropna(how='all').index[-1]:%b %Y}): long **{', '.join(asset_name(a) for a, x in w.items() if x > 0)}**"
                                           + ("" if mode != "long-short" else f"; short **{', '.join(asset_name(a) for a, x in w.items() if x < 0)}**"))
            if lab["ret"] is None:
                st.caption("This strategy is priced inside the notebook (Kalshi contracts, modelled options, multi-leg books), so these controls adjust its results directly.")
                c1, c2, c3, c4, c5 = st.columns(5)
                flip = c1.checkbox("Reverse the trade", value=False, key=f"gflip_{k_}"); scale = c2.slider("Position size (x)", 0.25, 3.0, 1.0, 0.25, key=f"gscale_{k_}")
                extra = c3.slider("Extra cost per trade (bp)", 0.0, 50.0, 0.0, 1.0, key=f"gcost_{k_}"); vt = c4.slider("Volatility target (% / yr, 0 = off)", 0, 30, 0, 1, key=f"gvt_{k_}")
                cap = c5.slider("Loss cap per trade (%, 0 = off)", 0, 20, 0, 1, key=f"gcap_{k_}")
                src = base if len(base) else r_all
                r = src * (-1 if flip else 1) * scale - (extra / 1e4) * (src != 0)
                if vt:
                    trail = src.rolling(12, min_periods=6).std().shift(1) * np.sqrt(12); r = r * (vt / 100 / trail).clip(upper=3).fillna(1.0)
                if cap:
                    r = r.clip(lower=-cap / 100); st.caption("The loss cap assumes a stop could have been filled at that level (an approximation).")
                lab["ret"] = r
            if lab["now_text"]:
                st.markdown(lab["now_text"])
            if lab["now_pos"] is not None and lab["pos_label"]:
                st.markdown(f"Position implied **now** with your settings: **{lab['pos_label'].get(lab['now_pos'], lab['now_pos'])}**")
            ret = lab["ret"].dropna(); ret = ret[(ret.index >= t0) & (ret.index <= t1)]
            if len(ret) < 3:
                st.warning("Too few months in the timeline for this setting.")
            else:
                curve = pd.DataFrame({"your version": (1 + ret).cumprod()})
                if len(base):
                    curve["as backtested"] = (1 + base.reindex(ret.index).fillna(0)).cumprod()
                if lab["bench"] is not None:
                    curve[lab["bench"].name] = (1 + lab["bench"].reindex(ret.index).fillna(0)).cumprod()
                c1, c2 = st.columns([1.6, 1])
                show(time_axes(px.line(curve, title="Your version vs the original", labels={"value": "growth of $1", "variable": ""},
                                       color_discrete_sequence=[ORANGE, INK, GREY])).add_hline(y=1, line_color=GREY), c1, height=380)
                mt = pd.DataFrame({"your version": metrics(ret), **({"as backtested": metrics(base.reindex(ret.index).fillna(0))} if len(base) else {}),
                                   **({lab["bench"].name: metrics(lab["bench"].reindex(ret.index))} if lab["bench"] is not None else {})}).T
                c2.dataframe(mt.round(2), **WIDE)
                c2.metric(f"Your version on ${POSITION:,.0f} per trade", f"${POSITION * ((1 + ret).prod() - 1):+,.0f}", f"{int((ret != 0).sum())} trades", delta_color="off")
                if lab["pos"] is not None and lab["pos_label"]:
                    pdf = pd.DataFrame({"date": lab["pos"].index, "position": lab["pos"].map(lab["pos_label"])}).dropna(); pdf = pdf[(pdf.date >= t0) & (pdf.date <= t1)]
                    if len(pdf):
                        show(px.scatter(pdf, x="date", y="position", color="position", title="Position each month", color_discrete_sequence=[ORANGE, GREY, NAVY]), height=240, showlegend=False, xaxis_title="", yaxis_title="")
        with tab_risk:
            MS = D["mc_strat"]; ms = MS[MS.strategy == strat].sort_values("month") if has(MS) else pd.DataFrame()
            MN = D["mc_now"]; mn = MN[MN.strategy == strat] if has(MN) else pd.DataFrame()
            if len(mn):
                r_ = mn.iloc[0]; cm = st.columns(5)
                cm[0].metric("Coming month: expected", f"{100 * r_['E[r]']:+.2f}%"); cm[1].metric("Chance of profit", f"{r_['P(profit)']:.0%}")
                cm[2].metric("VaR 5%", f"{100 * r_['VaR 5%']:.1f}%", f"${POSITION * r_['VaR 5%']:+,.0f} on ${POSITION:,.0f}", delta_color="off", help=GLOSSARY["VaR / CVaR"])
                cm[3].metric("Expected shortfall 5%", f"{100 * r_['CVaR 5%']:.1f}%", help=GLOSSARY["VaR / CVaR"]); cm[4].metric("Verdict", r_.verdict.capitalize())
                st.caption(f"Position from the {r_['signal month']} signal, entered {r_['entered']}: {r_['book']}.")
            mv = ms[(ms.month >= t0) & (ms.month <= t1)] if len(ms) else ms
            if not len(ms):
                empty_note("No Monte Carlo history for this strategy (it needs at least 8 earlier trades), or rerun the notebook (section 5.5).")
            elif mv.empty:
                empty_note("No Monte Carlo months for this strategy in the timeline. Widen the timeline in the sidebar.")
            else:
                m_ = NOTES.mark("How the Monte Carlo works is in the notes on the *Monte Carlo Risk* tab. The threshold and sizing here are chosen after the fact, so treat any gain as a hypothesis; "
                                "the notebook's rule fixes the threshold at zero.")
                fig = go.Figure()
                fig.add_trace(go.Bar(x=mv.month, y=100 * mv.realized, name="realized trade return", marker_color=np.where(mv.realized < mv["VaR 5%"], ORANGE, "#9fb3c8")))
                fig.add_trace(go.Scatter(x=mv.month, y=100 * mv["E[r]"], name="simulated expected return", line=dict(color=TEAL, width=2)))
                fig.add_trace(go.Scatter(x=mv.month, y=100 * mv["VaR 5%"], name="simulated VaR 5%", line=dict(color=ORANGE, width=1.5, dash="dash")))
                if not POOLED:
                    fig.add_vline(x=DESIGN_END, line_dash="dot", line_color=MUTED)
                show(time_axes(fig), height=380, yaxis_title="return per trade (%)", title=f"Each month: what the simulation expected, the risk it saw, and what happened (orange bars broke the VaR){m_}")
                c1, c2, c3 = st.columns(3)
                thr = c1.slider("Deploy only if expected return exceeds (bp)", -50, 100, 0, 5, key=f"mc_thr_{k_}")
                sized = c2.checkbox("Size by simulated tail risk", value=False, key=f"mc_sized_{k_}")
                ov = mc_overlay(ms, thr / 1e4, sized); ov = ov[(ov.index >= t0) & (ov.index <= t1)]       # sizing uses the whole history in order, then the timeline is applied
                base_ = mv.set_index("month").realized
                tab_ = pd.DataFrame({"every month": metrics(base_), "with the rule": metrics(ov)}).T.reindex(columns=["months", "Sharpe", "win rate", "ROI %", "max drawdown %"])   # a rule that never deploys has no Sharpe
                c3.metric("Months deployed", f"{int((mv['E[r]'] > thr / 1e4).sum())} of {len(mv)}")
                st.dataframe(tab_.round(2), **WIDE)
                st.caption(f"VaR breaches: {int((mv.realized < mv['VaR 5%']).sum())} of {len(mv)} months ({(mv.realized < mv['VaR 5%']).mean():.0%}; a calibrated model gives about 5%).")
        NOTES.render()
    with tab_cmb:
        P = D["port"]
        st.subheader("Combined Portfolios")
        if has(P):
            pp = P[(P.date >= t0) & (P.date <= t1)].set_index("date").dropna(how="all")
            if len(pp):
                m_p = NOTES.mark("Each combined portfolio sets its weights from information available before the month it trades (walk-forward), so the curves are not fitted to their own results. "
                                 "The family-balanced portfolio is the single pre-specified test of whether FSBI, used every way here, makes money. Hierarchical risk parity follows "
                                 "López de Prado, M. (2016), Building diversified portfolios that outperform out of sample, *Journal of Portfolio Management* 42(4).")
                c1, c2 = st.columns([1.4, 1])
                gp_ = pd.concat([pd.DataFrame(1.0, index=[pp.index[0] - pd.offsets.MonthBegin(1)], columns=pp.columns), (1 + pp.fillna(0)).cumprod()])   # every curve starts at $1
                show(time_axes(px.line(gp_, labels={"value": "growth of $1", "variable": ""}, title=f"Combined portfolios (weights set in advance){m_p}")).add_hline(y=1, line_color=GREY), c1, height=360)
                NOTES.label("Portfolio statistics, timeline shown", where=c2, mark=m_p)
                c2.dataframe(pd.DataFrame({c: metrics(pp[c]) for c in pp}).T.round(2), **WIDE)
            if has(D["port_live"]):
                NOTES.label("Portfolios in the live period" if not POOLED else f"Portfolios since {pd.Timestamp(meta.get('holdout_start')):%b %Y}",
                            f"Since {DESIGN_END:%b %Y}: weights refit walk-forward and never used to choose anything." if not POOLED else
                            "RUN_HOLDOUT = True: these months also set the thresholds and choices, so this is not an out-of-sample record.")
                st.dataframe(D["port_live"].round(2), hide_index=True, **WIDE)
        else:
            empty_note("No combined portfolios in this export.")
        Rm = piv(T[(T.date >= t0) & (T.date <= t1)], "date", "strategy", "ret")
        if Rm.shape[1] > 2 and len(Rm) > 8:
            st.subheader("How Strategies Move Together")
            C = Rm.corr(min_periods=8); ids = {}
            for n in C.index:
                lab_ = n.split(".")[0] if "." in n[:4] else n[:22]
                while lab_ in ids.values():
                    lab_ += "'"
                ids[n] = lab_
            show(px.imshow(C.rename(index=ids, columns=ids), color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto"), height=560, title="Correlation of monthly returns (strategy IDs)")
        st.subheader("Inverse Strategies")
        if has(D["rev"]):
            rv = D["rev"].copy(); cols_ = [c for c in ["strategy", "Sharpe", "reversed Sharpe", "reversed bootstrap p", "reversed Holm p", "reversed Sharpe (live)", "months (live)", "diagnosis"] if c in rv]
            NOTES.label("What if the losing rules were run in reverse?", f"{len(rv)} strategies had a negative design-period Sharpe. Flipping a losing rule after seeing its results is itself a "
                        "selection step, so a reversed rule counts only if it is registered before new data arrive; the live column is the honest check.")
            st.dataframe(rv.sort_values("Sharpe")[cols_].round(2), hide_index=True, **WIDE, column_config={"strategy": st.column_config.TextColumn("Strategy", width="large"),
                         "Sharpe": st.column_config.NumberColumn("Sharpe (design)", format="%.2f"), "diagnosis": st.column_config.TextColumn("Diagnosis", width="large")})
        else:
            empty_note("No inverse-strategy table in this export.")
        NOTES.render()
    with tab_mc:
        MS = D["mc_strat"]; MN = D["mc_now"]
        if not has(MS):
            empty_note("No Monte Carlo results in this export (notebook section 5.5).")
        else:
            m_mc = NOTES.mark("Each month's trade is simulated before entry: the strategy's legs are resampled in blocks from their own past daily moves, rescaled to the volatility at entry "
                              "(filtered historical simulation; Barone-Adesi, G., Giannopoulos, K. & Vosper, L. (1999), VaR without correlations for portfolios of derivative securities, "
                              "*Journal of Futures Markets* 19(5)), compounded to the exit date and centred on the strategy's own past net return, shrunk toward 'no edge, pay costs'. The result is "
                              "a distribution for the coming month: expected return, chance of profit, VaR and expected shortfall. Notebook section 5.5.")
            if has(MN):
                st.subheader("Deploy Now")
                st.markdown(f"{int((MN.verdict == 'deploy').sum())} of {len(MN)} open positions have a positive simulated expected return over their coming month.")
                mn = MN.sort_values("reward / tail risk", ascending=False).copy()
                for c in ("E[r]", "VaR 5%", "CVaR 5%"):
                    mn[c] = 100 * mn[c]
                NOTES.label("Open positions, simulated over their coming month", where=st, mark=m_mc)
                st.dataframe(mn, hide_index=True, **WIDE, column_config={"strategy": st.column_config.TextColumn("Strategy", width="large"),
                             "E[r]": st.column_config.NumberColumn("Expected (%)", format="%+.2f"), "P(profit)": st.column_config.NumberColumn("Chance of profit", format="%.2f"),
                             "VaR 5%": st.column_config.NumberColumn("VaR 5% (%)", format="%.2f"), "CVaR 5%": st.column_config.NumberColumn("CVaR 5% (%)", format="%.2f"),
                             "reward / tail risk": st.column_config.NumberColumn("Reward / tail risk", format="%.2f")})
            st.subheader("Calibration and the Deployment Rule")
            c1, c2 = st.columns(2)
            cal = MS.groupby(["period", "engine"]).apply(lambda g: pd.Series({"strategy-months": len(g), "breach rate (target 5%)": float((g.realized < g["VaR 5%"]).mean()),
                  "Kupiec p": kupiec_p(int((g.realized < g["VaR 5%"]).sum()), len(g)), "mean PIT (target 0.5)": g.pit.mean()}), include_groups=False).reset_index()
            NOTES.label("Is the risk estimate right? (pooled over strategies)", "Pooled over strategies, this table is descriptive: strategy-months share instruments and calendar months, so "
                        "they are not independent observations and the pooled p-values overstate the evidence. The per-strategy table below tests each strategy on its own months. "
                        "Realized losses should break the 5% VaR about 5% of the time; the Kupiec p-value tests that rate (Kupiec, P. H. (1995), Techniques for "
                        "verifying the accuracy of risk measurement models, *Journal of Derivatives* 3(2)). The PIT is where each realized return fell within its simulated distribution; "
                        "a calibrated model averages 0.5 (Diebold, F. X., Gunther, T. A. & Tay, A. S. (1998), Evaluating density forecasts, *International Economic Review* 39(4)).", where=c1)
            c1.dataframe(cal.round(3), hide_index=True, **WIDE)
            per_s = MS.groupby(["strategy", "period"]).apply(lambda g: pd.Series({"months": len(g), "breaches": int((g.realized < g["VaR 5%"]).sum()),
                    "breach rate": float((g.realized < g["VaR 5%"]).mean()), "Kupiec p": kupiec_p(int((g.realized < g["VaR 5%"]).sum()), len(g))}), include_groups=False).reset_index()
            per_s = per_s[per_s.months >= 12]
            if len(per_s):
                n_rej = int((per_s["Kupiec p"] < 0.05).sum())
                NOTES.label("Calibration strategy by strategy", f"Each strategy and period with at least 12 simulated months, tested on its own months. {n_rej} of {len(per_s)} cells reject a "
                            f"5% breach rate at the 5% level; about {0.05 * len(per_s):.0f} would by chance. Twelve to sixty months give a test with little power, so a pass is weak "
                            "evidence of calibration and a rejection is the informative result.", where=c1)
                c1.dataframe(per_s.sort_values("Kupiec p").round(3), hide_index=True, height=260, **WIDE,
                             column_config={"strategy": st.column_config.TextColumn("Strategy", width="large"), "breach rate": st.column_config.NumberColumn("Breach rate (target 5%)", format="percent")})
            thr = c2.slider("Deploy only if expected return exceeds (bp)", -50, 100, 0, 5, key="p3_mc_thr")
            sized = c2.checkbox("Also size by simulated tail risk (risk budgeting)", value=False, key="p3_mc_sized")
            rows_ = []
            for (nm_, per_), g in MS.assign(period=np.where(MS.month < DESIGN_END, "design", "live")).groupby(["strategy", "period"]):
                if len(g) >= 3:
                    a_, b_ = g.set_index("month").realized, mc_overlay(g, thr / 1e4, sized)
                    sh_ = lambda x: x.mean() / x.std() * np.sqrt(12) if x.std() > 0 else np.nan
                    rows_.append({"period": per_, "change": sh_(b_) - sh_(a_)})
            if rows_:
                ch = pd.DataFrame(rows_).dropna().groupby("period").change.agg(strategies="size", improved=lambda x: int((x > 0).sum()), median_change="median").reset_index()
                ch = ch.rename(columns={"improved": "Sharpe improved", "median_change": "median change in Sharpe"})
                NOTES.label("Does the rule raise Sharpe?", "Strategies whose trade-level Sharpe improves when they trade only months the simulation expects to be profitable (above the threshold), "
                            "against trading every month. A threshold other than zero is chosen after the fact.", where=c2)
                c2.dataframe(ch.round(3), hide_index=True, **WIDE)
            mvall = MS[(MS.month >= t0) & (MS.month <= t1)]
            if len(mvall):
                st.subheader("Simulated vs Realized, Every Strategy-Month")
                fig = px.scatter(mvall.assign(**{"expected (%)": 100 * mvall["E[r]"], "realized (%)": 100 * mvall.realized}), x="expected (%)", y="realized (%)", color="period",
                                 hover_data={"strategy": True}, opacity=0.55, color_discrete_map={"design": NAVY, "live": ORANGE},
                                 title=f"Expected return before entry vs the trade's realized return{m_mc}")
                fig.add_hline(y=0, line_color=GREY); fig.add_vline(x=0, line_color=GREY)
                show(fig, height=420)
        NOTES.render()

# ================================================================== 4. signal lab
elif page == "4. Signal Lab":
    header("Signal Lab", "Ad hoc tests of FSBI signals: timing a single asset, ranking sectors, and trading the inflation release.")
    SIG, WRET, XS = D["sig"], D["wret"], D["xs"]
    st.markdown("#### Trading Assumptions")
    with st.container(border=True):
        c1, c2 = st.columns([1, 2])
        COST = c1.number_input("Trading cost per side (bp)", value=float(1e4 * meta.get("cost_per_side", 0.0005)), step=1.0, min_value=0.0, key="cost_bp") / 1e4
        c2.caption(f"Applied to every test on this page. P&L is shown on the sidebar's position size (${POSITION:,.0f}). Results here are exploratory: each combination tried is a further "
                   "test and is not adjusted for multiple comparisons.")
    if SIG.empty or WRET.empty:
        empty_note("No signals or returns in this export."); st.stop()
    tab_lab, tab_xs, tab_rel = st.tabs(["Timing: Signal vs. Asset", "Cross-Section: Sector Rotation", "Event: Inflation Release Trade"])
    with tab_lab:
        st.caption("One FSBI signal decides whether to hold an asset (or a long-short pair) over a holding period: the template for the timing strategies (for example families E and I).")
        sig_names = [c for c in SIG.columns if c != "date"]; tickers = sorted(WRET.ticker.unique())
        c1, c2, c3, c4 = st.columns([2.2, 1.6, 1, 1])
        s_name = c1.selectbox("Signal", sig_names, key="lab_signal"); window = c2.selectbox("Holding period", list(WRET.window.unique()), key="lab_window")
        long = c3.selectbox("Buy", tickers, index=tickers.index("XLY") if "XLY" in tickers else 0, key="lab_long", format_func=asset_name)
        short = c4.selectbox("Against (sell)", ["(none)"] + tickers, index=(tickers.index("XLP") + 1) if "XLP" in tickers else 0, key="lab_short", format_func=lambda a: a if a == "(none)" else asset_name(a))
        s_all = SIG.set_index("date")[s_name].dropna(); W = piv(WRET[WRET.window == window], "date", "ticker", "ret")
        c1, c2, c3 = st.columns(3)
        thr = c1.slider("Only trade when the signal is stronger than", 0.0, float(max(0.02, round(s_all.abs().quantile(0.9), 2))), 0.0, 0.01, key="lab_thr")
        direction = c2.radio("Direction", ["Follow the signal", "Fade the signal"], horizontal=True, key="lab_dir",
                             help="Follow: trade the way the signal points (positive = buy the asset; negative = sell it). "
                                  "Fade: take the opposite position every month, a contrarian bet that the signal reverses.")
        sizing = c3.radio("Position size", ["Sign (+1 / -1)", "Proportional (capped at 2 sd)"], horizontal=True, key="lab_size",
                          help="Sign: full position every trade, whatever the signal's strength. "
                               "Proportional: position grows with the signal's strength (1 sd = half, 2 sd or more = full), using its sd from earlier months only.")
        u = ((W[long] - W[short]) / 2 if short != "(none)" and short in W else W[long]) if long in W else pd.Series(dtype=float)
        d = pd.concat([s_all.rename("signal"), u.rename("unit")], axis=1).dropna(); d = d[(d.index >= t0) & (d.index <= t1)]
        if len(d) < 6:
            empty_note("Fewer than six months with both the signal and the return.")
        else:
            sd_past = s_all.expanding(6).std().shift(1).reindex(d.index)                     # signal sd known before each month (no look-ahead)
            pos = (np.sign(d.signal) if sizing.startswith("Sign") else (d.signal / sd_past).clip(-2, 2).fillna(0.0) / 2).where(d.signal.abs() > thr, 0.0) * (1 if direction.startswith("Follow") else -1)
            r = pos * d.unit - 2 * COST * pos.abs(); tr = r[pos != 0]; mm = metrics(r)
            cs = st.columns(6)
            for c, (k, v) in zip(cs, [("Trades", f"{int((pos != 0).sum())}"), ("Average per trade", f"{1e4 * tr.mean():+.1f} bp" if len(tr) else "–"), ("Win rate", f"{(tr > 0).mean():.0%}" if len(tr) else "–"),
                                      ("t-statistic", f"{tr.mean() / tr.std() * np.sqrt(len(tr)):.2f}" if len(tr) > 2 and tr.std() > 0 else "–"), ("Sharpe", fnum(mm.get("Sharpe"))), ("Signal-return correlation", f"{d.signal.corr(d.unit):+.2f}")]):
                c.metric(k, v)
            c1, c2 = st.columns(2)
            show(time_axes(px.line(((1 + r).cumprod() - 1) * POSITION, labels={"value": "$"}, title=f"Cumulative P&L on ${POSITION:,.0f} invested once, gains reinvested", color_discrete_sequence=[ORANGE])).update_traces(showlegend=False), c1, height=360)
            fig = px.scatter(d.assign(ret=100 * d.unit), x="signal", y="ret", color_discrete_sequence=[NAVY]); b = np.polyfit(d.signal, 100 * d.unit, 1); xs_ = np.linspace(d.signal.min(), d.signal.max(), 20)
            fig.add_scatter(x=xs_, y=b[0] * xs_ + b[1], mode="lines", line=dict(color=ORANGE, dash="dash"))
            show(fig, c2, height=360, title="Signal vs the return that followed", xaxis_title=s_name, yaxis_title="return over the holding period (%)", showlegend=False)
            st.markdown("**Return by signal strength**")
            q = pd.qcut(d.signal, 3, duplicates="drop")
            if q.cat.categories.size < 2:
                st.caption("The signal takes too few distinct values in this timeline to split into groups.")
            else:
                q = q.cat.rename_categories((["weak signal", "strong signal"] if q.cat.categories.size == 2 else ["weak signal", "middle", "strong signal"]))
                st.dataframe((100 * d.unit).groupby(q, observed=True).agg(["count", "mean", "median", "std"]).round(2).rename(columns={"count": "months", "mean": "average return (%)", "median": "median (%)", "std": "spread (sd, %)"}), **WIDE)
    with tab_xs:
        st.caption("FSBI ranks a set of assets each month; hold the strongest and sell the weakest until the next FSBI day: the template for the cross-sectional strategies (for example families C and D).")
        if XS.empty:
            empty_note("No sector rotation signals in this export.")
        else:
            c1, c2, c3 = st.columns([2.2, 1, 1])
            name = c1.selectbox("Rotation strategy", list(XS.signal.unique()), key="xs_signal"); frac = c2.slider("Share held long and short", 0.1, 0.5, 0.33, 0.01, key="xs_frac")
            S = piv(XS[XS.signal == name], "date", "asset", "value").sort_index(); R = piv(WRET[WRET.window == "FSBI day to next FSBI day"], "date", "ticker", "ret")
            S = S[[c for c in S if c in R]]; mths = [d_ for d_ in S.index if d_ in R.index and S.loc[d_].notna().sum() >= 4 and t0 <= d_ <= t1]
            if not mths:
                empty_note("No month with at least four assets for this signal in the timeline.")
            else:
                month = c3.select_slider("Month", options=[d_.strftime("%Y-%m") for d_ in mths], value=mths[-1].strftime("%Y-%m"), key=f"xs_month_{kid(name)}")
                t = pd.Timestamp(month); w = xs_weights(S.loc[t], frac)
                snap = pd.DataFrame({"signal": S.loc[t], "return (%)": 100 * R.loc[t].reindex(S.columns)}).dropna(subset=["signal"]).sort_values("signal")
                snap["side"] = ["long" if w.get(a, 0) > 0 else "short" if w.get(a, 0) < 0 else "not held" for a in snap.index]; snap["asset"] = [asset_name(a) for a in snap.index]
                cm = {"long": TEAL, "short": RED, "not held": "#d1d5db"}; c1, c2 = st.columns(2)
                show(px.bar(snap, x="signal", y="asset", orientation="h", color="side", color_discrete_map=cm), c1, height=130 + 26 * len(snap), title=f"Ranking on FSBI day, {t:%b %Y}", yaxis_title="")
                if snap["return (%)"].notna().any():
                    show(px.bar(snap.dropna(subset=["return (%)"]), x="return (%)", y="asset", orientation="h", color="side", color_discrete_map=cm), c2, height=130 + 26 * len(snap), title="What happened by the next FSBI day (%)", yaxis_title="")
                ls = pd.Series({d_: sum(R.at[d_, a] * x for a, x in xs_weights(S.loc[d_], frac).items() if pd.notna(R.at[d_, a])) - 2 * COST for d_ in mths})
                icx = pd.Series({d_: S.loc[d_].corr(R.loc[d_].reindex(S.columns), method="spearman") for d_ in mths}); mm = metrics(ls); cs = st.columns(5)
                for c, (k, v) in zip(cs, [("Months", f"{len(ls)}"), ("Average month", f"{1e4 * ls.mean():+.1f} bp"), ("Win rate", f"{(ls > 0).mean():.0%}"), ("Sharpe", fnum(mm.get("Sharpe"))), ("Average IC", f"{icx.mean():+.3f}")]):
                    c.metric(k, v)
                show(time_axes(px.line(((1 + ls).cumprod() - 1) * POSITION, labels={"value": "$"}, title=f"Long-short cumulative P&L on ${POSITION:,.0f} invested once, gains reinvested", color_discrete_sequence=[ORANGE])).update_traces(showlegend=False), height=320)
    with tab_rel:
        st.caption("Trades the predicted inflation surprise from the close before the release to the release-day close: the template for the announcement strategies (families A and G). "
                   "'Actual surprise' uses the print itself: the best any forecast could do, not an achievable result.")
        legs_all = {k: v for k, v in meta.get("announcement_legs", {}).items() if not k.startswith("Basket")}
        c0, c1, c2, c3 = st.columns([1, 1.4, 2, 1.2])
        tg = c0.radio("Release", [t for t in TARGETS if f"{t}: predicted surprise, with FSBI (pp)" in SIG], key="rel_target")
        source = c1.radio("Signal", ["Model with FSBI", "Model without FSBI", "Actual surprise (look-ahead upper bound)"], key="rel_source")
        leg_pick = c2.multiselect("Trades (taken as shown if inflation is predicted HOT, reversed if COOL)", list(legs_all), default=list(legs_all), key="rel_legs")
        THRESH = c3.slider("Minimum predicted surprise (pp)", 0.0, 0.30, float(meta.get("deadband", 0.01)), 0.01, key="thresh")
        col = {"Model with FSBI": f"{tg}: predicted surprise, with FSBI (pp)", "Model without FSBI": f"{tg}: predicted surprise, no FSBI (pp)", "Actual surprise (look-ahead upper bound)": f"{tg}: actual surprise, look-ahead (pp)"}[source]
        window = f"Day before {tg} to {tg} release"; W = piv(WRET[WRET.window == window], "date", "ticker", "ret")
        book = {}
        for lg in leg_pick:
            for a, w in legs_all[lg].items():
                book[a] = book.get(a, 0.0) + w / len(leg_pick)
        if col not in SIG or not book or not set(book) <= set(W.columns):
            empty_note("Signal or returns not available for this selection.")
        else:
            s = SIG.set_index("date")[col].dropna(); s = s[(s.index >= t0) & (s.index <= t1)]
            unit = (W[list(book)] * pd.Series(book)).sum(axis=1, min_count=len(book)); d = pd.concat([s.rename("s"), unit.rename("u")], axis=1).dropna()
            pos = np.sign(d.s).where(d.s.abs() > THRESH, 0.0); pnl = (pos * d.u - 2 * COST * sum(abs(v) for v in book.values()) * pos.abs()) * POSITION; tr = pnl[pos != 0]
            cs = st.columns(6)
            for c, (k, v) in zip(cs, [("Releases", f"{len(d)}"), ("Trades", f"{int((pos != 0).sum())}"), ("Hot / cool calls", f"{int((pos > 0).sum())} / {int((pos < 0).sum())}"), ("Total P&L", f"${pnl.sum():+,.0f}"),
                                      ("Win rate", f"{(tr > 0).mean():.0%}" if len(tr) else "–"), ("Average per trade", f"${tr.mean():+,.0f}" if len(tr) else "–")]):
                c.metric(k, v)
            if len(d):
                fig = go.Figure([go.Bar(x=d.index, y=pnl, name="P&L per release", marker_color=np.where(pnl >= 0, TEAL, RED)), go.Scatter(x=d.index, y=pnl.cumsum(), name="cumulative", line=dict(color=INK, width=2))])
                show(time_axes(fig), height=400, title=f"{tg}: {source.lower()}, a fixed ${POSITION:,.0f} on every trade (not compounded)", yaxis_title="$")
                with st.expander("Release by release"):
                    st.dataframe(pd.DataFrame({"predicted surprise (pp)": d.s, "call": pos.map({1.0: "HOT", -1.0: "COOL", 0.0: "no trade"}), "trade return (%)": 100 * d.u, "P&L ($)": pnl}).round(3), **WIDE)
