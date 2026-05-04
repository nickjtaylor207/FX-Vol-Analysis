from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')
import matplotlib.dates as mdates
from xbbg import blp

from scipy.stats import zscore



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



TENOR_RVOV_LOOKBACKS = {
    "1W":  ["1W", "2W", "1M"],
    "2W":  ["1W", "2W", "1M"],
    "3W":  ["1W", "2W", "1M"],
    "1M":  ["2W", "1M", "2M"],
    "2M":  ["1M", "2M", "6M"],
    "3M":  ["1M", "3M", "6M"],
    "6M":  ["3M", "6M", "1Y"],
    "9M":  ["3M", "6M", "1Y"],
    "1Y":  ["6M", "1Y", "1Y"],
}


PERCENTILE_LOOKBACKS = {
    "3M": 63,
    "1Y": 252,
    "5Y": 252 * 5,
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



# ----------------------------------------- Data Pull -----------------------------------------



def pull_all_data(ccys, tenors, delta, days):
    start = (datetime.today() - timedelta(days=days)).strftime('%Y-%m-%d')
    end   = datetime.today().strftime('%Y-%m-%d')
    tickers = []
    rename_map = {}
    for ccy in ccys:
        spot_ticker = f'{ccy} BGN Curncy'
        tickers.append(spot_ticker)
        rename_map[spot_ticker] = f'{ccy}_Spot'
        for t in tenors:
            iv_ticker = f'{ccy}V{t} BGN Curncy'
            rr_ticker = f'{ccy}{delta}R{t} BGN Curncy'
            bf_ticker = f'{ccy}{delta}B{t} BGN Curncy'
            tickers += [iv_ticker, rr_ticker, bf_ticker]
            rename_map[iv_ticker] = f'{ccy}_{t}_IV'
            rename_map[rr_ticker] = f'{ccy}_{t}_{delta}d_RR'
            rename_map[bf_ticker] = f'{ccy}_{t}_{delta}d_BF'
    raw = blp.bdh(tickers=tickers, flds='PX_LAST',
                  start_date=start, end_date=end)
    raw.columns = raw.columns.get_level_values(0)
    raw.index   = pd.to_datetime(raw.index)
    raw = raw.rename(columns=rename_map)
    return raw




# ---------------------------------- Computing VoV ---------------------------------- 

# Implied VoV Calculations
def compute_implied_volvol(df, ccys, tenors, delta):
    result = pd.DataFrame(index=df.index)
    for ccy in ccys:
        for t in tenors:
            bf_col = f'{ccy}_{t}_{delta}d_BF'
            iv_col = f'{ccy}_{t}_IV'
            if bf_col not in df.columns or iv_col not in df.columns:
                continue
            tau        = TENOR_TO_YEARS[t]
            fly        = df[bf_col] / 100      # convert vol points to decimal
            sigma_atm  = df[iv_col] / 100      # convert vol points to decimal
            col_name = f'{ccy}_{t}_ImpVoV'
            result[col_name] = np.sqrt(fly / (tau * sigma_atm))
    return result




def compute_realized_volvol(df, ccys, tenors, weighting='equal', halflife=None):
    """
    weighting : 'equal'  -> standard rolling std (current behaviour)
                'ewm'    -> exponentially weighted std, decaying over `halflife` days
                            halflife defaults to N/2 if not specified
    halflife  : int, in trading days. Only used when weighting='ewm'.
                Smaller = faster decay (more weight on recent obs).
    """
    result = pd.DataFrame(index=df.index)
    for ccy in ccys:
        for t in tenors:
            iv_col = f'{ccy}_{t}_IV'
            if iv_col not in df.columns:
                continue
            log_returns = np.log(df[iv_col]).diff()
            lookbacks   = TENOR_RVOV_LOOKBACKS[t]
            for lb in lookbacks:
                N        = TENOR_TO_DAYS[lb]
                col_name = f'{ccy}_{t}_RVoV_{lb}'
                hl       = halflife if halflife is not None else N // 2
                if weighting == 'ewm':
                    result[col_name] = (
                        log_returns
                        .ewm(halflife=hl, min_periods=N // 2)
                        .std() * np.sqrt(252))
                else:
                    result[col_name] = (
                        log_returns
                        .rolling(N)
                        .std() * np.sqrt(252))
    return result




# __Old Realied Vol Calculation
def ___OLD_compute_realized_volvol(df, ccys, tenors):
    result = pd.DataFrame(index=df.index)
    for ccy in ccys:
        for t in tenors:
            iv_col = f'{ccy}_{t}_IV'
            if iv_col not in df.columns:
                continue
            log_returns  = np.log(df[iv_col]).diff()
            lookbacks    = TENOR_RVOV_LOOKBACKS[t]
            for lb in lookbacks:
                N        = TENOR_TO_DAYS[lb]
                col_name = f'{ccy}_{t}_RVoV_{lb}'
                result[col_name] = log_returns.rolling(N).std() * np.sqrt(252)
    return result




def get_ImpReal_VoV_df(ccys, tenors, days, delta):
    df_data = pull_all_data(ccys, tenors, delta, days)
    df_vov_imp = compute_implied_volvol(df_data, ccys, tenors, delta)
    df_vov_real = compute_realized_volvol(df_data, ccys, tenors)
    df_vov_raw = pd.concat([df_vov_imp, df_vov_real], axis=1)
    return df_vov_raw


def compute_vov_ratios(df_vov, ccys, tenors):
    result = pd.DataFrame(index=df_vov.index)
    for ccy in ccys:
        for t in tenors:
            imp_col   = f'{ccy}_{t}_ImpVoV'
            lookbacks = TENOR_RVOV_LOOKBACKS[t]
            if imp_col not in df_vov.columns:
                continue
            for lb in lookbacks:
                rvov_col = f'{ccy}_{t}_RVoV_{lb}'
                if rvov_col not in df_vov.columns:
                    continue
                col_name = f'{ccy}_{t}_VoVRatio_{lb}'
                result[col_name] = df_vov[imp_col] / df_vov[rvov_col]
    return result



# ---------------------------------- VoV Analysis ---------------------------------- 


def compute_vov_percentiles(df_vov, ccys, tenors, delta):
    records = []
    for ccy in ccys:
        for t in tenors:
            imp_col   = f'{ccy}_{t}_ImpVoV'
            lookbacks = TENOR_RVOV_LOOKBACKS[t]
            rvov_cols = [f'{ccy}_{t}_RVoV_{lb}' for lb in lookbacks]
            cols_needed  = [imp_col] + rvov_cols
            cols_present = [c for c in cols_needed if c in df_vov.columns]
            if not cols_present:
                continue
            for col in cols_present:
                series = df_vov[col].dropna()
                today  = series.iloc[-1]
                row    = {
                    'group'  : f'{ccy}_{t}',
                    'metric' : col.replace(f'{ccy}_{t}_', ''),
                    'level'  : round(today, 4)}
                for pct_label, pct_N in PERCENTILE_LOOKBACKS.items():
                    window = series.iloc[-pct_N:] if len(series) >= pct_N else series
                    pct    = round(stats.percentileofscore(window, today, kind='rank'), 1)
                    row[f'{pct_label}_pct'] = pct
                records.append(row)
    df_pct = pd.DataFrame(records).set_index(['group', 'metric'])
    return df_pct














# ccys = ['EURUSD']
# tenors = ['1M', '2M']
# days = 365 * 10
# delta = '10'




# df_vov_raw = get_ImpReal_VoV_df(ccys, tenors, days, delta)
# df_vov_pct = compute_vov_percentiles(df_vov_raw, ccys, tenors, delta)
# print(df_vov_pct)


# df_vov_raw = get_ImpReal_VoV_df(ccys, tenors, days, delta)

# df_vov_ratios = compute_vov_ratios(df_vov_raw, ccys, tenors)
# print(df_vov_ratios)











ccys = ['USDJPY']
tenors = ['1M']
days = 365 * 4
delta = '10'




df_data = pull_all_data(ccys, tenors, delta, days)
df_vov_imp = compute_implied_volvol(df_data, ccys, tenors, delta)
df_vov_real = compute_realized_volvol(df_data, ccys, tenors, weighting='ewm', halflife=10)


df_vov_raw = pd.concat([df_vov_imp, df_vov_real], axis=1)

print(df_vov_raw)



plot_dual(df_vov_raw, 'USDJPY_1M_ImpVoV', 'USDJPY_1M_RVoV_2W')


# df_vov_raw = get_ImpReal_VoV_df(ccys, tenors, days, delta)

# df_vov_real = compute_realized_volvol(df_data, ccys, tenors)

# # EWM with default halflife (N/2 per tenor window)
# df_vov_real = compute_realized_volvol(df_data, ccys, tenors, weighting='ewm')

# # EWM with explicit halflife — e.g. 10 trading days for all tenors
# df_vov_real = compute_realized_volvol(df_data, ccys, tenors, weighting='ewm', halflife=10)




































# plot_single(df_vov_raw, 'AUDUSD_1M_ImpVoV')


# plot_dual(df_vov, 'EURUSD_1M_ImpVoV', 'EURUSD_1M_RVoV_1M')


















