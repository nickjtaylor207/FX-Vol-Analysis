import pandas as pd
import numpy as np
from xbbg import blp
from datetime import datetime, timedelta
from pandas.tseries.offsets import DateOffset


def _tenor_to_days(tenor: str) -> int:
    unit  = tenor[-1].upper()
    value = int(tenor[:-1])
    return value * {"W": 7, "M": 30, "Y": 365}[unit]


def calculate_term_percentiles(ccys, spreads, normalize=True):
    required_tenors = sorted(
        set(t for pair in spreads for t in pair),
        key=_tenor_to_days)
    results = {}
    end_date   = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=365 * 5)).strftime("%Y-%m-%d")
    for ccy in ccys:
        df_vols = {}
        for tenor in required_tenors:
            ticker = f"{ccy}V{tenor} BGN Curncy"
            data   = blp.bdh(tickers=ticker, flds="PX_LAST",
                             start_date=start_date, end_date=end_date)
            if not data.empty:
                data.columns = [tenor]
                df_vols[tenor] = data
            else:
                print(f"No data for {ticker}, skipping.")
        if not df_vols:
            print(f"No vol data retrieved for {ccy}, skipping.")
            continue
        df_vols_all = pd.concat(df_vols.values(), axis=1)
        df_spreads = pd.DataFrame(index=df_vols_all.index)
        for short_t, long_t in spreads:
            if short_t not in df_vols_all.columns or long_t not in df_vols_all.columns:
                print(f"Missing tenor data for spread {short_t}-{long_t} in {ccy}, skipping.")
                continue
            name = f"{short_t}-{long_t}"
            if normalize:
                df_spreads[name] = (
                    (df_vols_all[short_t] - df_vols_all[long_t])
                    / df_vols_all[long_t]
                ) * 100
            else:
                df_spreads[name] = df_vols_all[short_t] - df_vols_all[long_t]
        last_date = df_spreads.index[-1]
        windows = {
            "3M":  df_spreads[df_spreads.index >= (last_date - DateOffset(months=3)).date()],
            "1Y":  df_spreads[df_spreads.index >= (last_date - DateOffset(years=1)).date()],
            "3Y":  df_spreads[df_spreads.index >= (last_date - DateOffset(years=3)).date()],
            "5Y":  df_spreads}
        spread_data = {}
        for (short_t, long_t) in spreads:
            name = f"{short_t}-{long_t}"
            if name not in df_spreads.columns:
                continue
            current_spread  = df_spreads[name].iloc[-1]
            current_short_v = df_vols_all[short_t].iloc[-1] if short_t in df_vols_all else np.nan
            current_long_v  = df_vols_all[long_t].iloc[-1]  if long_t  in df_vols_all else np.nan
            row = {
                "T_1": round(current_short_v, 4),
                "T_2":  round(current_long_v,  4),
                "Spread/T2":    round(current_spread,  4),}
            for label, window_df in windows.items():
                series = window_df[name].dropna()
                if series.empty:
                    row[f"{label}_Pct"] = np.nan
                    row[f"{label}_Z"] = np.nan
                    continue
                pct = np.sum(series < current_spread) / len(series) * 100
                mu  = series.mean()
                sig = series.std(ddof=1)
                z   = (current_spread - mu) / sig if sig > 0 else np.nan
                row[f"{label}_Pct"]  = round(pct, 2)
                row[f"{label}_Z"] = round(z,   2)
            spread_data[name] = row
        results[ccy] = pd.DataFrame.from_dict(spread_data, orient="index")
    combined = []
    for ccy, df_summary in results.items():
        df_summary.index.name = "Spread Pair"        
        df_summary.insert(0, "CCY", ccy)
        combined.append(df_summary.reset_index())
    if not combined:
        return pd.DataFrame()
    final_df = pd.concat(combined, ignore_index=True)
    final_df["CCY"] = pd.Categorical(final_df["CCY"], categories=ccys, ordered=True)
    final_df = (final_df
            .sort_values(["CCY", "1Y_Pct"], ascending=[True, False])
            .reset_index(drop=True))
    return final_df




# ccys = ['EURUSD', 'GBPUSD']
# spreads = [('1W','2W'),
#            ('1W','1M'),
#            ('1M','3M'), 
#            ('3M','6M'), 
#            ('3M','1Y')]


# df = calculate_term_percentiles(ccys, spreads)

# print(df)