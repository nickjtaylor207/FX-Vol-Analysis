from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import zscore
from xbbg import blp
import warnings
warnings.filterwarnings('ignore')



TENOR_TO_YEARS = {
    "1W": 7 / 365,
    "2W": 14 / 365,
    "3W": 21 / 365,
    "1M": 1 / 12,
    "2M": 2 / 12,
    "3M": 3 / 12,
    "6M": 6 / 12,
    "9M": 9 / 12,
    "1Y": 1.0,
}


def plot_single(df, col, figsize=(14, 5), title=None, color='steelblue'):
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(df.index, df[col], color=color, linewidth=1.2, label=col)
    ax.set_ylabel(col)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax.legend(loc='upper left', fontsize=9)
    ax.set_title(title or col)
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    fig.tight_layout()
    plt.show()



def plot_dual(df, col1, col2, figsize=(14, 5), title=None):
    fig, ax1 = plt.subplots(figsize=figsize)
    ax2 = ax1.twinx()
    ax1.plot(df.index, df[col1], color='steelblue', linewidth=1.2, label=col1)
    ax2.plot(df.index, df[col2], color='darkorange', linewidth=1.2, label=col2)
    ax1.set_ylabel(col1, color='steelblue')
    ax2.set_ylabel(col2, color='darkorange')
    ax1.tick_params(axis='y', labelcolor='steelblue')
    ax2.tick_params(axis='y', labelcolor='darkorange')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9)
    ax1.set_title(title or f'{col1}  vs  {col2}')
    ax1.grid(axis='x', linestyle='--', alpha=0.4)
    fig.tight_layout()
    plt.show()



# ── Single Bloomberg pull ──────────────────────────────────────────────
def pull_all_data(ccys, tenors, delta, days):
    start = (datetime.today() - timedelta(days=days)).strftime('%Y-%m-%d')
    end   = datetime.today().strftime('%Y-%m-%d')
    tickers = []
    for ccy in ccys:
        tickers.append(f'{ccy} BGN Curncy')
        for t in tenors:
            tickers += [
                f'{ccy}V{t} BGN Curncy',
                f'{ccy}{delta}R{t} BGN Curncy',
                f'{ccy}{delta}B{t} BGN Curncy',
            ]
    raw = blp.bdh(tickers=tickers, flds='PX_LAST',
                  start_date=start, end_date=end)
    raw.columns = raw.columns.get_level_values(0)
    raw.index   = pd.to_datetime(raw.index)
    return raw



def safe_divide(a, b):
    return a / b.replace(0, np.nan)


def build_all_series(
    raw, ccys, tenors,
    delta="25",
    rolling_windows=(5, 10, 20),
    use_log_spot_returns=True,
    volvol_scale_constant=1.0,
    corr_scale_constant=1.0,
):

    series = {}

    for ccy in ccys:
        spot_col = f"{ccy} BGN Curncy"
        if spot_col not in raw.columns:
            print(f"SKIP {ccy} — no spot data")
            continue

        spot = raw[spot_col].copy()

        if use_log_spot_returns:
            spot_ret = np.log(spot / spot.shift(1))
        else:
            spot_ret = spot.pct_change()

        for t in tenors:
            tau = TENOR_TO_YEARS.get(t)
            if tau is None:
                print(f"SKIP {ccy} {t} — tenor not in TENOR_TO_YEARS")
                continue

            atm_col = f"{ccy}V{t} BGN Curncy"
            rr_col  = f"{ccy}{delta}R{t} BGN Curncy"
            bf_col  = f"{ccy}{delta}B{t} BGN Curncy"

            needed = [atm_col, rr_col, bf_col]
            missing = [c for c in needed if c not in raw.columns]
            if missing:
                print(f"SKIP {ccy} {t} — missing: {missing}")
                continue

            atm = raw[atm_col].copy()
            rr  = raw[rr_col].copy()
            bf  = raw[bf_col].copy()

            atm_d = atm / 100.0
            rr_d  = rr  / 100.0
            bf_d  = bf  / 100.0

            # ---------------- Realized inputs ----------------
            atm_vol_ret = atm_d.pct_change()
            atm_vol_chg = atm_d.diff()
            bf_chg      = bf_d.diff()

            realized_df = pd.DataFrame({
                "spot_ret": spot_ret,
                "atm_vol_ret": atm_vol_ret,
                "atm_vol_chg": atm_vol_chg,
                "bf_chg": bf_chg,
            }).dropna()

            sr = realized_df["spot_ret"]
            vr = realized_df["atm_vol_ret"]
            vc = realized_df["atm_vol_chg"]
            bf_move = realized_df["bf_chg"]

            # Rolling correlation / covariance
            for w in rolling_windows:
                series[f"{ccy}_{t}_spot_atmvol_corr_{w}d"] = sr.rolling(w).corr(vr)
                series[f"{ccy}_{t}_spot_atmvol_cov_{w}d"]  = sr.rolling(w).cov(vr)

            # Realized skew term
            series[f"{ccy}_{t}_realized_skew_term"] = sr * vr

            # ---------------- Implied smile proxies ----------------
            # BF-based vol-of-vol proxy
            volvol_proxy = volvol_scale_constant * np.sqrt(
                safe_divide(bf_d.clip(lower=0), tau * atm_d)
            )

            # RR/BF-based implied spot-vol correlation proxy
            rho_proxy = corr_scale_constant * safe_divide(
                safe_divide(rr_d, atm_d),
                volvol_proxy
            )

            # Implied skew proxy
            implied_skew_proxy = rho_proxy * volvol_proxy * atm_d

            # ---------------- Realized vol-of-vol / wings ----------------
            # Realized vol-of-vol: rolling std of ATM vol returns
            for w in rolling_windows:
                series[f"{ccy}_{t}_realized_volvol_{w}d"] = vr.rolling(w).std()

            # Realized BF volatility: rolling std of BF changes
            for w in rolling_windows:
                series[f"{ccy}_{t}_realized_bfvol_{w}d"] = bf_move.rolling(w).std()

            # ---------------- Store implied / raw ----------------
            series[f"{ccy}_{t}_volvol_proxy"]       = volvol_proxy
            series[f"{ccy}_{t}_rho_proxy"]          = rho_proxy
            series[f"{ccy}_{t}_implied_skew_proxy"] = implied_skew_proxy

            series[f"{ccy}_{t}_RR"]   = rr
            series[f"{ccy}_{t}_BF"]   = bf
            series[f"{ccy}_{t}_ATM"]  = atm
            series[f"{ccy}_{t}_spot"] = spot

            # Gaps / premiums
            series[f"{ccy}_{t}_skew_gap"] = (
                series[f"{ccy}_{t}_realized_skew_term"] -
                series[f"{ccy}_{t}_implied_skew_proxy"]
            )

            # Wing premium:
            # implied vol-of-vol proxy minus realized vol-of-vol
            # use the longest window in rolling_windows as the main comparison
            main_w = max(rolling_windows)
            series[f"{ccy}_{t}_wing_premium"] = (
                series[f"{ccy}_{t}_volvol_proxy"] -
                series[f"{ccy}_{t}_realized_volvol_{main_w}d"]
            )

    out = pd.DataFrame(series)
    out.index = pd.to_datetime(out.index)
    return out.sort_index().sort_index(axis=1)






def compute_screener_signals(
    df_metrics: pd.DataFrame,
    ccys: list,
    tenors: list,
    lookback: int = 252,
    matched_windows: dict = None,) -> pd.DataFrame:
    _default_windows = {
        "1W": 5,  "2W": 10, "3W": 15,
        "1M": 21, "2M": 42, "3M": 63,
        "6M": 126, "9M": 189, "1Y": 252}
    windows = {**_default_windows, **(matched_windows or {})}
    def rolling_z(series: pd.Series, lb: int) -> pd.Series:
        mu  = series.rolling(lb, min_periods=21).mean()
        std = series.rolling(lb, min_periods=21).std()
        return (series - mu) / std.replace(0, np.nan)
    out = {}
    for ccy in ccys:
        for tenor in tenors:
            w = windows.get(tenor)
            if w is None:
                continue
            prefix = f"{ccy}_{tenor}"
            cols = {
                "realized_skew" : f"{prefix}_realized_skew_term",
                "implied_skew"  : f"{prefix}_implied_skew_proxy",
                "rho_proxy"     : f"{prefix}_rho_proxy",
                "volvol_proxy"  : f"{prefix}_volvol_proxy",}
            missing = [v for v in cols.values() if v not in df_metrics.columns]
            if missing:
                print(f"SKIP {ccy} {tenor} — missing: {missing}")
                continue
            skew_Realized     = df_metrics[cols["realized_skew"]].rolling(w, min_periods=1).mean()
            skew_Implied      = df_metrics[cols["implied_skew"]]
            skew_premium   = skew_Implied - skew_Realized
            out[f"{prefix}_skew_Realized"]   = skew_Realized
            out[f"{prefix}_skew_Realized_z"] = rolling_z(skew_Realized, lookback)  
            out[f"{prefix}_skew_Implied"]    = skew_Implied
            out[f"{prefix}_skew_Implied_z"]  = rolling_z(skew_Implied,  lookback)  
            out[f"{prefix}_skew_premium"]    = skew_premium
            out[f"{prefix}_skew_premium_z"]  = rolling_z(skew_premium,  lookback)
            out[f"{prefix}_rho_z"]           = rolling_z(df_metrics[cols["rho_proxy"]],    lookback)
            out[f"{prefix}_volvol_z"]        = rolling_z(df_metrics[cols["volvol_proxy"]], lookback)
    return pd.DataFrame(out)




















# ccys = ['AUDUSD']
# tenors = ['1M']
# delta = "25"
# rolling_windows = (5, 10, 20)


# raw = pull_all_data(ccys=ccys, tenors=tenors, delta=delta, days=365 * 5)

# df_metrics = build_all_series(
#     raw=raw,
#     ccys=ccys,
#     tenors=tenors,
#     delta=delta,
#     rolling_windows=rolling_windows)



# screener = compute_screener_signals(df_metrics, ccys, tenors)

# print(screener.tail(1).T)



# plot_single(screener, 'EURUSD_1M_skew_premium_z')


# plot_dual(
#     screener,
#     col1='EURUSD_1M_skew_premium_z',
#     col2='EURUSD_1M_skew_Implied',
# )























