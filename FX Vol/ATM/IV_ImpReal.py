from datetime import datetime, timedelta
import pandas as pd
import numpy as np

from typing import Dict, List, Tuple, Optional
from itertools import permutations
from scipy.stats import percentileofscore

from xbbg import blp

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors






def get_ImplRealVol(currency_list, tenors, days_back):
    start_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    end_date   = datetime.now().strftime("%Y-%m-%d")
    series_dict = {} 
    vol_types = ["H", "V"] 
    for tenor in tenors:
        for ccy in currency_list:
            for vt in vol_types:
                ticker = f"{ccy}{vt}{tenor} Curncy"
                df = blp.bdh(
                    tickers=ticker,
                    flds="PX_LAST",
                    start_date=start_date,
                    end_date=end_date)
                df.columns = df.columns.get_level_values(1)
                s = df["PX_LAST"].astype(float).dropna()
                series_dict[(vt, tenor, ccy)] = s
    out = pd.concat(series_dict, axis=1, join="outer").sort_index()
    out.columns = [f"{ccy}_{vt}{tenor}" for (vt, tenor, ccy) in out.columns]
    return out


def get_Allvol_df(ccys, tenors, days_back):
    include_iv=True; include_hv=True
    df = get_ImplRealVol(ccys, tenors, days_back)
    out = {}   
    for ccy in ccys:
        for tenor in tenors:
            vcol = f"{ccy}_V{tenor}"
            hcol = f"{ccy}_H{tenor}"
            has_v = vcol in df.columns
            has_h = hcol in df.columns
            if has_v and has_h:
                pair = df[[vcol, hcol]]
                pair = pair.dropna() 
                spread = pair[vcol].astype(float) - pair[hcol].astype(float)
                out[("VDiff", tenor, ccy)] = spread
                if include_iv and has_v:
                    iv = df[vcol].astype(float).reindex(spread.index)
                    out[("IV", tenor, ccy)] = iv
                if include_hv and has_h:
                    hv = df[hcol].astype(float).reindex(spread.index) 
                    out[("HV", tenor, ccy)] = hv
            else:
                if include_iv and has_v:
                    iv = df[vcol].astype(float)
                    iv = iv.dropna()
                    out[("IV", tenor, ccy)] = iv
    res = pd.concat(out, axis=1).sort_index()
    res.columns = [f"{ccy}_{tenor}_{metric}" for (metric, tenor, ccy) in res.columns]
    return res



def compute_percentile_tables(df, ccys, tenors):
    df = df.copy()
    df.index = pd.to_datetime(df.index)

    today = df.index.max()
    cutoffs = {
        '3M': today - pd.DateOffset(months=3),
        '1Y': today - pd.DateOffset(years=1),
        '5Y': today - pd.DateOffset(years=5)}
    def get_percentile(series, current_val, cutoff):
        window = series[series.index >= cutoff].dropna()
        if len(window) < 2:
            return np.nan
        return round(percentileofscore(window, current_val, kind='rank'), 1)
    rows = [(ccy, tenor) for ccy in ccys for tenor in tenors]
    results = {'IV': [], 'HV': [], 'VDiff': []}
    metric_map = {'IV': 'IV', 'HV': 'RV', 'VDiff': 'VDiff'}
    for ccy, tenor in rows:
        for metric, label in metric_map.items():
            col = f"{ccy}_{tenor}_{metric}"
            if col not in df.columns:
                continue
            series = df[col].dropna()
            if series.empty:
                continue
            current_val = series.iloc[-1]
            row = {
                'CCY': ccy,
                'Value Type': label,
                'Current': round(current_val, 2),
                '3M_Pct': get_percentile(series, current_val, cutoffs['3M']),
                '1Y_Pct': get_percentile(series, current_val, cutoffs['1Y']),
                '5Y_Pct': get_percentile(series, current_val, cutoffs['5Y']),
                '_sort_key': (ccys.index(ccy), tenors.index(tenor)),
                '_tenor': tenor}
            results[metric].append(row)
    tables = {}
    for metric in ['IV', 'HV', 'VDiff']:
        records = sorted(results[metric], key=lambda x: x['_sort_key'])
        table = pd.DataFrame(records).drop(columns=['_sort_key'])
        # Insert tenor as second column
        table.insert(1, 'Tenor', table.pop('_tenor'))
        tables[metric] = table.reset_index(drop=True)
    return tables['IV'], tables['HV'], tables['VDiff']




# --------------------------------------------------------------------------------------------------------

def ATM_GAMMA_IvR_Rank(ccys, tenors, days):
    df = get_Allvol_df(ccys, tenors, days)
    iv_table, hv_table, vdiff_table = compute_percentile_tables(df, ccys, tenors)
    return iv_table, hv_table, vdiff_table







# -------------------------------------------------------------------------------------------------------



def compute_gamma_scores(iv_table, hv_table, vdiff_table, lookback='1Y'):
    pct_col = f'{lookback}_Pct'
    # Merge the three tables on CCY + Tenor
    iv = iv_table[['CCY', 'Tenor', 'Current', pct_col]].rename(
        columns={'Current': 'IV', pct_col: 'IV_Pct'})
    hv = hv_table[['CCY', 'Tenor', 'Current', pct_col]].rename(
        columns={'Current': 'RV', pct_col: 'RV_Pct'})
    vd = vdiff_table[['CCY', 'Tenor', 'Current', pct_col]].rename(
        columns={'Current': 'VDiff', pct_col: 'VDiff_Pct'})
    df = iv.merge(hv, on=['CCY','Tenor']).merge(vd, on=['CCY','Tenor'])
    # Sell-gamma score: high = sell, low = buy
    # VDiff percentile is the primary signal, weighted highest
    df['Score'] = (
        0.50 * df['VDiff_Pct'] +       # IV-RV spread richness
        0.30 * df['IV_Pct'] +           # absolute IV level
        0.20 * (100 - df['RV_Pct'])     # RV low = supportive of selling
    )
    df['Signal'] = df['Score'].apply(
        lambda s: 'SELL GAMMA' if s >= 65 
                  else ('BUY GAMMA' if s <= 35 else 'NEUTRAL'))
    return df.sort_values('Score', ascending=False)




def conviction_filter(iv_table, hv_table, vdiff_table):
    results = []
    
    for _, iv_row in iv_table.iterrows():
        ccy, tenor = iv_row['CCY'], iv_row['Tenor']
        
        hv_row  = hv_table[(hv_table.CCY==ccy) & (hv_table.Tenor==tenor)].iloc[0]
        vd_row  = vdiff_table[(vdiff_table.CCY==ccy) & (vdiff_table.Tenor==tenor)].iloc[0]
        
        # Count how many lookbacks agree on direction for VDiff
        sell_votes = sum(vd_row[c] >= 65 for c in ['3M_Pct','1Y_Pct','5Y_Pct'])
        buy_votes  = sum(vd_row[c] <= 35 for c in ['3M_Pct','1Y_Pct','5Y_Pct'])
        
        conviction = 'HIGH' if (sell_votes==3 or buy_votes==3) else \
                     'MEDIUM' if (sell_votes>=2 or buy_votes>=2) else 'LOW'
        direction  = 'SELL' if sell_votes > buy_votes else \
                     'BUY' if buy_votes > sell_votes else 'NEUTRAL'
        
        results.append({
            'CCY': ccy, 'Tenor': tenor,
            'IV': iv_row['Current'], 'RV': hv_row['Current'],
            'VDiff': vd_row['Current'],
            'Direction': direction, 'Conviction': conviction,
            'VDiff_1Y': vd_row['1Y_Pct']})
    
    return pd.DataFrame(results).sort_values(['Conviction','VDiff_1Y'], 
                                              ascending=[True, False])
























# ccys   = ['EURUSD', 'USDJPY', 'AUDUSD']
# tenors = ['1W', '2W', '3W', '1M']
# days   = 365 * 5 + 30 

# iv_table, hv_table, vdiff_table = ATM_GAMMA_IvR_Rank(ccys, tenors, days)



# # df_comp = compute_gamma_scores(iv_table, hv_table, vdiff_table, lookback='1Y')


# df_conv = conviction_filter(iv_table, hv_table, vdiff_table)


# print(df_conv)
