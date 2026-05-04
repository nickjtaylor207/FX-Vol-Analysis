from datetime import datetime, timedelta
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from xbbg import blp

warnings.filterwarnings("ignore")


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

TENOR_TO_DAYS = {
    "1W": 5,
    "2W": 10,
    "3W": 15,
    "1M": 21,
    "2M": 42,
    "3M": 63,
    "6M": 126,
    "9M": 189,
    "1Y": 252,
}


def safe_divide(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def rolling_z(series: pd.Series, lookback: int, min_periods: int = 21) -> pd.Series:
    mu = series.rolling(lookback, min_periods=min_periods).mean()
    sd = series.rolling(lookback, min_periods=min_periods).std()
    return (series - mu) / sd.replace(0, np.nan)


def plot_single(df, col, figsize=(14, 5), title=None, color="steelblue"):
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(df.index, df[col], linewidth=1.2, label=col, color=color)
    ax.set_ylabel(col)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(title or col)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    plt.show()


def plot_dual(df, col1, col2, figsize=(14, 5), title=None):
    fig, ax1 = plt.subplots(figsize=figsize)
    ax2 = ax1.twinx()

    ax1.plot(df.index, df[col1], linewidth=1.2, label=col1, color="steelblue")
    ax2.plot(df.index, df[col2], linewidth=1.2, label=col2, color="darkorange")

    ax1.set_ylabel(col1, color="steelblue")
    ax2.set_ylabel(col2, color="darkorange")
    ax1.tick_params(axis="y", labelcolor="steelblue")
    ax2.tick_params(axis="y", labelcolor="darkorange")

    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha="right")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    ax1.set_title(title or f"{col1} vs {col2}")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    plt.show()


def pull_all_data(ccys, tenors, delta="25", days=365 * 5):
    start = (datetime.today() - timedelta(days=days)).strftime("%Y-%m-%d")
    end = datetime.today().strftime("%Y-%m-%d")

    tickers = []
    for ccy in ccys:
        tickers.append(f"{ccy} BGN Curncy")
        for tenor in tenors:
            tickers.extend([
                f"{ccy}V{tenor} BGN Curncy",
                f"{ccy}{delta}R{tenor} BGN Curncy",
                f"{ccy}{delta}B{tenor} BGN Curncy",
            ])

    raw = blp.bdh(
        tickers=tickers,
        flds="PX_LAST",
        start_date=start,
        end_date=end,
    )

    raw.columns = raw.columns.get_level_values(0)
    raw.index = pd.to_datetime(raw.index)
    return raw.sort_index()


def build_surface_metrics(
    raw: pd.DataFrame,
    ccys: list,
    tenors: list,
    delta: str = "25",
    extra_windows=(5, 10, 20),
    use_log_returns: bool = True,
) -> pd.DataFrame:
    """
    Build cleaner, more interpretable FX vol-surface metrics.

    Key principles:
    - Use log spot returns for spot.
    - Use absolute ATM vol changes (vol points in decimal form), not vol returns.
    - Treat RR as a proxy for spot/vol slope / skew pressure.
    - Treat BF as a proxy for wing richness / vol-of-vol.
    """

    matched_windows = {t: TENOR_TO_DAYS[t] for t in tenors if t in TENOR_TO_DAYS}
    all_windows = sorted(set(extra_windows) | set(matched_windows.values()))

    output = {}

    for ccy in ccys:
        spot_col = f"{ccy} BGN Curncy"
        if spot_col not in raw.columns:
            print(f"SKIP {ccy}: missing spot column {spot_col}")
            continue

        spot = raw[spot_col].copy()

        if use_log_returns:
            spot_ret = np.log(spot / spot.shift(1))
        else:
            spot_ret = spot.pct_change()

        for tenor in tenors:
            tau = TENOR_TO_YEARS.get(tenor)
            if tau is None:
                print(f"SKIP {ccy} {tenor}: tenor not mapped")
                continue

            atm_col = f"{ccy}V{tenor} BGN Curncy"
            rr_col = f"{ccy}{delta}R{tenor} BGN Curncy"
            bf_col = f"{ccy}{delta}B{tenor} BGN Curncy"

            needed = [atm_col, rr_col, bf_col]
            missing = [c for c in needed if c not in raw.columns]
            if missing:
                print(f"SKIP {ccy} {tenor}: missing columns {missing}")
                continue

            # Bloomberg vols are typically in vol points (%), e.g. 7.25 means 7.25%
            atm = raw[atm_col].copy()
            rr = raw[rr_col].copy()
            bf = raw[bf_col].copy()

            # Decimal versions for internal calculations
            atm_dec = atm / 100.0
            rr_dec = rr / 100.0
            bf_dec = bf / 100.0

            # Realized objects: use absolute changes, not percentage changes
            atm_chg = atm_dec.diff()
            bf_chg = bf_dec.diff()

            aligned = pd.concat(
                [spot_ret.rename("spot_ret"),
                 atm_chg.rename("atm_chg"),
                 bf_chg.rename("bf_chg"),
                 atm_dec.rename("atm_dec"),
                 rr_dec.rename("rr_dec"),
                 bf_dec.rename("bf_dec")],
                axis=1
            ).dropna()

            prefix = f"{ccy}_{tenor}"

            # Store core market levels
            output[f"{prefix}_spot"] = spot
            output[f"{prefix}_ATM"] = atm
            output[f"{prefix}_RR"] = rr
            output[f"{prefix}_BF"] = bf

            # Store daily realized series
            output[f"{prefix}_spot_ret"] = aligned["spot_ret"]
            output[f"{prefix}_atm_chg"] = aligned["atm_chg"]
            output[f"{prefix}_bf_chg"] = aligned["bf_chg"]

            # Realized spot/vol interaction:
            # this is better described as leverage / spot-vol interaction, not "realized skew"
            output[f"{prefix}_spot_vol_interaction"] = aligned["spot_ret"] * aligned["atm_chg"]

            # Proxy objects
            # 1) RR normalized by ATM gives a rough slope/skew intensity proxy
            rr_over_atm = safe_divide(aligned["rr_dec"], aligned["atm_dec"])
            output[f"{prefix}_rr_over_atm"] = rr_over_atm

            # 2) BF-based wing richness / volvol proxy
            # Keep this as a heuristic, not a literal model vol-of-vol
            bf_clip = aligned["bf_dec"].clip(lower=0)
            wing_proxy = np.sqrt(safe_divide(bf_clip, tau * aligned["atm_dec"]))
            output[f"{prefix}_wing_proxy"] = wing_proxy

            # All rolling realized metrics
            for w in all_windows:
                output[f"{prefix}_spot_atm_corr_{w}d"] = aligned["spot_ret"].rolling(w).corr(aligned["atm_chg"])
                output[f"{prefix}_spot_atm_cov_{w}d"] = aligned["spot_ret"].rolling(w).cov(aligned["atm_chg"])
                output[f"{prefix}_atm_volofvol_{w}d"] = aligned["atm_chg"].rolling(w).std()
                output[f"{prefix}_bf_realized_vol_{w}d"] = aligned["bf_chg"].rolling(w).std()
                output[f"{prefix}_spot_vol_interaction_mean_{w}d"] = (
                    (aligned["spot_ret"] * aligned["atm_chg"]).rolling(w).mean()
                )

    out = pd.DataFrame(output)
    out.index = pd.to_datetime(out.index)
    return out.sort_index().sort_index(axis=1)


def compute_surface_signals(
    metrics: pd.DataFrame,
    ccys: list,
    tenors: list,
    lookback: int = 252,
    tenor_windows: dict = None,
) -> pd.DataFrame:
    """
    Build a cleaner signal table.

    Main outputs to focus on:
    - RR_z
    - BF_z
    - rr_vs_realized_corr_z
    - wing_vs_realized_volofvol_z
    """

    windows = {**TENOR_TO_DAYS, **(tenor_windows or {})}
    out = {}

    for ccy in ccys:
        for tenor in tenors:
            prefix = f"{ccy}_{tenor}"
            w = windows.get(tenor)

            if w is None:
                print(f"SKIP {ccy} {tenor}: no matched window")
                continue

            col_rr = f"{prefix}_RR"
            col_bf = f"{prefix}_BF"
            col_rr_over_atm = f"{prefix}_rr_over_atm"
            col_wing_proxy = f"{prefix}_wing_proxy"
            col_corr = f"{prefix}_spot_atm_corr_{w}d"
            col_cov = f"{prefix}_spot_atm_cov_{w}d"
            col_atm_vov = f"{prefix}_atm_volofvol_{w}d"
            col_bf_realized_vol = f"{prefix}_bf_realized_vol_{w}d"
            col_interaction = f"{prefix}_spot_vol_interaction_mean_{w}d"

            needed = [
                col_rr, col_bf, col_rr_over_atm, col_wing_proxy,
                col_corr, col_cov, col_atm_vov, col_bf_realized_vol,
                col_interaction
            ]
            missing = [c for c in needed if c not in metrics.columns]
            if missing:
                print(f"SKIP {ccy} {tenor}: missing columns {missing}")
                continue

            # Raw market richness
            out[f"{prefix}_RR"] = metrics[col_rr]
            out[f"{prefix}_RR_z"] = rolling_z(metrics[col_rr], lookback)

            out[f"{prefix}_BF"] = metrics[col_bf]
            out[f"{prefix}_BF_z"] = rolling_z(metrics[col_bf], lookback)

            # RR-related signals
            out[f"{prefix}_rr_over_atm"] = metrics[col_rr_over_atm]
            out[f"{prefix}_rr_over_atm_z"] = rolling_z(metrics[col_rr_over_atm], lookback)

            out[f"{prefix}_realized_spot_atm_corr"] = metrics[col_corr]
            out[f"{prefix}_realized_spot_atm_corr_z"] = rolling_z(metrics[col_corr], lookback)

            out[f"{prefix}_realized_spot_atm_cov"] = metrics[col_cov]
            out[f"{prefix}_realized_spot_atm_cov_z"] = rolling_z(metrics[col_cov], lookback)

            out[f"{prefix}_spot_vol_interaction"] = metrics[col_interaction]
            out[f"{prefix}_spot_vol_interaction_z"] = rolling_z(metrics[col_interaction], lookback)

            # Relative-value style RR signal:
            # rich if normalized RR is high vs realized spot/vol correlation regime
            out[f"{prefix}_rr_vs_realized_corr_z"] = (
                rolling_z(metrics[col_rr_over_atm], lookback)
                - rolling_z(metrics[col_corr], lookback)
            )

            # BF / wing signals
            out[f"{prefix}_wing_proxy"] = metrics[col_wing_proxy]
            out[f"{prefix}_wing_proxy_z"] = rolling_z(metrics[col_wing_proxy], lookback)

            out[f"{prefix}_realized_atm_volofvol"] = metrics[col_atm_vov]
            out[f"{prefix}_realized_atm_volofvol_z"] = rolling_z(metrics[col_atm_vov], lookback)

            out[f"{prefix}_realized_bf_vol"] = metrics[col_bf_realized_vol]
            out[f"{prefix}_realized_bf_vol_z"] = rolling_z(metrics[col_bf_realized_vol], lookback)

            # Relative-value style BF signal:
            # rich if BF-derived wing proxy is high vs realized ATM vol-of-vol regime
            out[f"{prefix}_wing_vs_realized_volofvol_z"] = (
                rolling_z(metrics[col_wing_proxy], lookback)
                - rolling_z(metrics[col_atm_vov], lookback)
            )

    return pd.DataFrame(out).sort_index().sort_index(axis=1)


def latest_signal_snapshot(
    signals: pd.DataFrame,
    ccys: list,
    tenors: list,
) -> pd.DataFrame:
    rows = []
    for ccy in ccys:
        for tenor in tenors:
            prefix = f"{ccy}_{tenor}"
            wanted = {
                "RR": f"{prefix}_RR",
                "RR_z": f"{prefix}_RR_z",
                "BF": f"{prefix}_BF",
                "BF_z": f"{prefix}_BF_z",
                "rr_over_atm_z": f"{prefix}_rr_over_atm_z",
                "realized_corr_z": f"{prefix}_realized_spot_atm_corr_z",
                "rr_vs_realized_corr_z": f"{prefix}_rr_vs_realized_corr_z",
                "wing_proxy_z": f"{prefix}_wing_proxy_z",
                "realized_atm_volofvol_z": f"{prefix}_realized_atm_volofvol_z",
                "wing_vs_realized_volofvol_z": f"{prefix}_wing_vs_realized_volofvol_z",
            }

            if not all(col in signals.columns for col in wanted.values()):
                continue

            last_idx = signals.index[-1]
            row = {"date": last_idx, "ccy": ccy, "tenor": tenor}
            for k, v in wanted.items():
                row[k] = signals.loc[last_idx, v]
            rows.append(row)

    return pd.DataFrame(rows)





ccys = ["EURUSD"]
tenors = ["1M"]
delta = "25"

raw = pull_all_data(
    ccys=ccys,
    tenors=tenors,
    delta=delta,
    days=365 * 5,
)

metrics = build_surface_metrics(
    raw=raw,
    ccys=ccys,
    tenors=tenors,
    delta=delta,
    extra_windows=(5, 10, 20),
    use_log_returns=True,
)

print(metrics.tail(2).T)



signals = compute_surface_signals(
    metrics=metrics,
    ccys=ccys,
    tenors=tenors,
    lookback=252,
)

print(signals.tail(1).T)










# snapshot = latest_signal_snapshot(
#     signals=signals,
#     ccys=ccys,
#     tenors=tenors,
# )
# print(snapshot.T)