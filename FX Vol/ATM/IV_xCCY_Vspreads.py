import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt
from pandas.plotting import table
from PIL import Image
from xbbg import blp
from datetime import datetime, timedelta
from typing import List, Optional, Tuple, Dict
from itertools import permutations
from itertools import product
from scipy.stats import percentileofscore, gaussian_kde, norm
from scipy.stats import zscore
import math
from itertools import combinations
import time
from sklearn.linear_model import LinearRegression




# ------------------------ Initial Stucture Formatting ----------------------------- 


def get_spread_fullData_Dict(ccys, tenors):
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=365*6)).strftime("%Y-%m-%d")
    base_ccy = sorted(set(ccys))  
    results_by_tenor: Dict[str, pd.DataFrame] = {}
    correlation_data: Dict[str, pd.DataFrame] = {}  # Store correlation data for each tenor
    df_all_by_tenor: Dict[str, pd.DataFrame] = {}  # Store df_all for each tenor for beta calculations
    for tenor in tenors:
        data_dict: Dict[str, pd.Series] = {}
        for ccy_pair in base_ccy:  # ccy_pair is like 'EURUSD'
            ticker_IV = f"{ccy_pair}V{tenor} BGN Curncy"
            try:
                data_IV = blp.bdh(
                    tickers=ticker_IV,
                    flds="PX_LAST",
                    start_date=start_date,
                    end_date=end_date)
                data_IV.columns = data_IV.columns.get_level_values(1)
                data_dict[ccy_pair] = data_IV['PX_LAST']
            except Exception as e:
                continue
        if not data_dict:
            continue
        df_all = pd.DataFrame(data_dict).dropna()
        if df_all.empty:
            continue
        df_all_by_tenor[tenor] = df_all
        correlation_matrix = df_all.diff().dropna().corr()
        correlation_data[tenor] = correlation_matrix
        latest_date = df_all.index[-1]

        # Matched-horizon correlation matrices 
        diffs = df_all.diff().dropna()
        corr_3m = diffs[diffs.index >= latest_date - timedelta(days=90)].corr()
        corr_1y = diffs[diffs.index >= latest_date - timedelta(days=365)].corr()
        corr_5y = diffs[diffs.index >= latest_date - timedelta(days=365*5)].corr()

        currency_pairs = list(permutations(base_ccy, 2))  # All combinations of currency pairs
        pair_results = []
        currency_volatilities: Dict[str, List[Dict[str, float]]] = {ccy_pair: [] for ccy_pair in base_ccy}
        for ccy_pair1, ccy_pair2 in currency_pairs:  # e.g., ('EURUSD', 'USDJPY')
            if ccy_pair1 not in df_all.columns or ccy_pair2 not in df_all.columns:
                continue
            current_spread = df_all.loc[latest_date, ccy_pair1] - df_all.loc[latest_date, ccy_pair2]
            historical_spreads = df_all[ccy_pair1] - df_all[ccy_pair2]
            three_months_ago = latest_date - timedelta(days=90)
            one_year_ago    = latest_date - timedelta(days=365)
            five_years_ago  = latest_date - timedelta(days=365*5)
            past_3_months_spreads = historical_spreads.loc[historical_spreads.index >= three_months_ago]
            past_year_spreads     = historical_spreads.loc[historical_spreads.index >= one_year_ago]
            past_5_years_spreads  = historical_spreads.loc[historical_spreads.index >= five_years_ago]
            # Percentiles
            if len(past_5_years_spreads) < 2:
                continue
            percentile_3_months = percentileofscore(past_3_months_spreads, current_spread)
            percentile_1_year   = percentileofscore(past_year_spreads,     current_spread)
            percentile_5_years  = percentileofscore(past_5_years_spreads,  current_spread) if len(past_5_years_spreads) > 1 else None
            # Mean/STD
            spread_volatility_3m = past_3_months_spreads.std()
            spread_volatility_1y = past_year_spreads.std()
            spread_volatility_5y = past_5_years_spreads.std() if len(past_5_years_spreads) > 1 else None
            mean_spread_3m = past_3_months_spreads.mean()
            mean_spread_1y = past_year_spreads.mean()
            mean_spread_5y = past_5_years_spreads.mean() if len(past_5_years_spreads) > 1 else None
            #Z-Score
            relative_position_3m = abs(current_spread - mean_spread_3m) / spread_volatility_3m if spread_volatility_3m and spread_volatility_3m > 0 else 0
            relative_position_1y = abs(current_spread - mean_spread_1y) / spread_volatility_1y if spread_volatility_1y and spread_volatility_1y > 0 else 0
            relative_position_5y = (abs(current_spread - mean_spread_5y) / spread_volatility_5y
                                    if (spread_volatility_5y and spread_volatility_5y > 0 and mean_spread_5y is not None) else None)
            correlation = correlation_matrix.loc[ccy_pair1, ccy_pair2] if (ccy_pair1 in correlation_matrix.index and ccy_pair2 in correlation_matrix.columns) else None
            
            def safe_corr(matrix, p1, p2):
                try:
                    return round(matrix.loc[p1, p2], 4)
                except KeyError:
                    return None
            
            pair_result = {
                'Tenor': tenor,
                'Pair': f"{ccy_pair1}-{ccy_pair2}",
                'CCY1': ccy_pair1,  # Now this is a currency pair like 'EURUSD'
                'CCY2': ccy_pair2,  # Now this is a currency pair like 'USDJPY'
                'Correlation': round(correlation, 4) if correlation is not None else None,
                'Current': round(current_spread, 4),
                '3M_Pct': round(percentile_3_months, 3) if percentile_3_months is not None else None,
                '1Y_Pct': round(percentile_1_year, 3) if percentile_1_year is not None else None,
                '5Y_Pct': round(percentile_5_years, 3) if percentile_5_years is not None else None,
                '3M_Mean': round(mean_spread_3m, 4) if mean_spread_3m is not None else None,
                '1Y_Mean': round(mean_spread_1y, 4) if mean_spread_1y is not None else None,
                '5Y_Mean': round(mean_spread_5y, 4) if mean_spread_5y is not None else None,
                '3M_STD': round(spread_volatility_3m, 4) if spread_volatility_3m is not None else None,
                '1Y_STD': round(spread_volatility_1y, 4) if spread_volatility_1y is not None else None,
                '5Y_STD': round(spread_volatility_5y, 4) if spread_volatility_5y is not None else None,
                '3M_Z': round(relative_position_3m, 4) if relative_position_3m is not None else None,
                '1Y_Z': round(relative_position_1y, 4) if relative_position_1y is not None else None,
                '5Y_Z': round(relative_position_5y, 4) if relative_position_5y is not None else None,
                'Corr_3M':  safe_corr(corr_3m, ccy_pair1, ccy_pair2),
                'Corr_1Y':  safe_corr(corr_1y, ccy_pair1, ccy_pair2),
                'Corr_5Y':  safe_corr(corr_5y, ccy_pair1, ccy_pair2),
                }
            pair_results.append(pair_result)
            results_by_tenor[tenor] = pd.DataFrame(pair_results)
    dict_full = results_by_tenor
    return dict_full


# --------------------------- Single CCY v Others Breakdown ---------------------------

def ATM_XCCY_Spread_1CCY_Pct(dict_full, ccy_int, tenor_int):
    df_tenor_group = dict_full[tenor_int]
    df_ccy_tenor_group = df_tenor_group[df_tenor_group["CCY1"] == ccy_int]
    df_Percentiles_Interest = df_ccy_tenor_group[['Pair', 'Tenor', 'Correlation', 'Current', '3M_Pct',  '1Y_Pct', '5Y_Pct']]
    return df_Percentiles_Interest

def ATM_XCCY_Spread_1CCY_ZScore(dict_full, ccy_int, tenor_int):
    df_tenor_group = dict_full[tenor_int]
    df_ccy_tenor_group = df_tenor_group[df_tenor_group["CCY1"] == ccy_int]
    df_ZScore_Interest = df_ccy_tenor_group[['Pair', 'Tenor', 'Correlation', 'Current', '3M_Z',  '1Y_Z', '5Y_Z']]
    return df_ZScore_Interest

def ATM_XCCY_Spread_1CCY_Mean(dict_full, ccy_int, tenor_int):
    df_tenor_group = dict_full[tenor_int]
    df_ccy_tenor_group = df_tenor_group[df_tenor_group["CCY1"] == ccy_int]
    df_Mean_Interest = df_ccy_tenor_group[['Pair', 'Tenor', 'Correlation', 'Current', '3M_Mean',  '1Y_Mean', '5Y_Mean']]
    return df_Mean_Interest

def ATM_XCCY_Spread_1CCY_STD(dict_full, ccy_int, tenor_int):
    df_tenor_group = dict_full[tenor_int]
    df_ccy_tenor_group = df_tenor_group[df_tenor_group["CCY1"] == ccy_int]
    df_STD_Interest = df_ccy_tenor_group[['Pair', 'Tenor', 'Correlation', 'Current', '3M_STD',  '1Y_STD', '5Y_STD']]
    return df_STD_Interest



# --------------------------- Corr Weighted Average of Percentiles ---------------------------

# All Tenors and 3m, 1y, 5y 
def ATM_XCCY_CorrWeight_PctIndex_Dict(dict_full, tenors):
    dict_Ave_percentiles = {}  
    for tenor in tenors:
        if tenor in dict_full:
            df = dict_full[tenor]
            all_currency_pairs = set(df['CCY1'].tolist() + df['CCY2'].tolist())
            currency_percentile_summary = []
        for ccy_pair in all_currency_pairs:  
            rows = df[df['CCY1'] == ccy_pair].copy()
            if rows.empty:
                continue
            def weighted_avg(pct_col, corr_col):
                valid = rows.dropna(subset=[pct_col, corr_col])
                if valid.empty:
                    return rows[pct_col].dropna().mean()
                w = valid[corr_col].abs()
                if w.sum() == 0:
                    return valid[pct_col].mean()
                return np.average(valid[pct_col], weights=w / w.sum())
            currency_percentile_summary.append({
                'Tenor':       tenor,
                'CCY':         ccy_pair,
                '3M_Pct_CorrWeight': round(weighted_avg('3M_Pct', 'Corr_3M'), 2),
                '1Y_Pct_CorrWeight': round(weighted_avg('1Y_Pct', 'Corr_1Y'), 2),
                '5Y_Pct_CorrWeight': round(weighted_avg('5Y_Pct', 'Corr_5Y'), 2)})
        dict_Ave_percentiles[tenor] = pd.DataFrame(currency_percentile_summary).sort_values('CCY').reset_index(drop=True)
    return dict_Ave_percentiles









# ccys = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD']
# tenors = ['1W', '2W']

# dict_full = get_spread_fullData_Dict(ccys, tenors)

# print(dict_full)

# df = ATM_XCCY_CorrWeight_PctIndex_Dict(dict_full, tenors)

# print(df)


# Presentation of the tenors and to the weighted corr values 
