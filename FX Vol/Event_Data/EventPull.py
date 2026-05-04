import pandas as pd
import numpy as np
from xbbg import blp
import pdblp
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from pandas.plotting import table
import re
from xbbg import blp
from datetime import datetime, timedelta
from pandas.tseries.offsets import DateOffset
from scipy.stats import percentileofscore
from typing import List, Dict, Optional, Union





class EconomicDataManager:
    FIELD_RENAME_MAP = {
        "eco_release_dt": "ReleaseDate",
        "actual_release": "Actual", 
        "bn_survey_median": "SMed",
        "forecast_standard_deviation": "ForecastSDTv"}
    
    def __init__(self, bloomberg_api, indicators_dict: Optional[Dict] = None):
        self.blp = bloomberg_api
        self.indicators = indicators_dict or {}

    def add_indicators(self, currency_code: str, indicators: List[Dict]) -> None:
        self.indicators[currency_code] = indicators

    def parse_time_period(self, period_str: str) -> int:
        if not isinstance(period_str, str):
            raise ValueError("Period must be a string")
        period_str = period_str.strip().lower()
        match = re.match(r'^(\d+)([wm])$', period_str)
        if not match:
            raise ValueError(
                f"Invalid period format: '{period_str}'. "
                f"Use format like '1w', '2W', '3m', '1M' (w=weeks, m=months)")
        number = int(match.group(1))
        unit = match.group(2)
        if unit == 'w':  
            return number * 7
        elif unit == 'm':  
            return number * 30
        else:
            raise ValueError(f"Unsupported time unit: {unit}")
        
    def _add_week_grouping(self, df: pd.DataFrame) -> pd.DataFrame:
        today = pd.Timestamp.today().normalize()
        days_out = (df["Release Date"] - today).dt.days
        df["Week"] = ((days_out - 1) // 7).clip(lower=0)
        return df

    def get_futureData(self, ticker: str, days) -> pd.DataFrame:
        startDate_dataPull = datetime.today() - timedelta(days=200)
        endDate_dataPull = datetime.today() + timedelta(days=100)
        try:
            data = self.blp.bdh(
                tickers=ticker,
                flds= ["eco_release_dt", "actual_release", "bn_survey_median",  "forecast_standard_deviation"],
                start_date=startDate_dataPull.strftime('%Y-%m-%d'),
                end_date=endDate_dataPull.strftime('%Y-%m-%d'))
            if data.empty:
                return pd.DataFrame()
            if hasattr(data.columns, 'nlevels') and data.columns.nlevels > 1:
                data.columns = data.columns.droplevel(0)
            data = data.rename(columns=self.FIELD_RENAME_MAP)
            if 'ReleaseDate' in data.columns:
                data['ReleaseDate'] = pd.to_datetime(
                    data['ReleaseDate'].astype(str).str.split('.').str[0],
                    format='%Y%m%d',
                    errors='coerce')
                today = datetime.today().date()
                target_date = today + timedelta(days=days)
                data = data[data['ReleaseDate'].dt.date <= target_date]
                data = data[data['ReleaseDate'].dt.date >= today]
                data = data.sort_values('ReleaseDate')
            return data
        except Exception as e:
            print(f"Error getting future data for {ticker}: {str(e)}")
            return pd.DataFrame()
        
    # DATE OF EVENT Functions
    def get_nextRelease(self, ticker: str, days: int = 100) -> Optional[str]:
        try:
            future_df = self.get_futureData(ticker, days)
            if future_df.empty or 'ReleaseDate' not in future_df.columns:
                return None
            return str(future_df.iloc[0]['ReleaseDate'].date())
        except Exception as e:
            print(f"Error getting next release for {ticker}: {str(e)}")
            return None
        
    # SCHEDULE OF EVENTS Functions
    def get_release_schedule(self, indicators: List[Dict], days: int = 100) -> pd.DataFrame:
        results = []
        failed_tickers = []
        for indicator in indicators:
            try:
                release_date = self.get_nextRelease(indicator["Ticker"], days)
                if release_date:  # Only add if we got a valid date
                    results.append({
                        "Country": indicator["Country"],
                        "Data": indicator["Data"], 
                        "Ticker": indicator["Ticker"],
                        "Release Date": release_date})
                else:
                    failed_tickers.append(indicator["Ticker"])
            except Exception as e:
                print(f"Warning: Could not get release date for {indicator['Ticker']}: {str(e)}")
                failed_tickers.append(indicator["Ticker"])
                continue
        if failed_tickers:
            print(f"Could not get release dates for {len(failed_tickers)} tickers: {failed_tickers[:5]}{'...' if len(failed_tickers) > 5 else ''}")
        if not results:
            print("No release dates found for any indicators")
            return pd.DataFrame(columns=["Country", "Data", "Ticker", "Release Date", "Weekday", "Week"])
        df = pd.DataFrame(results)
        print(f"Found {len(df)} release dates out of {len(indicators)} indicators")
        df["Release Date"] = pd.to_datetime(df["Release Date"], errors='coerce')
        df = df.dropna(subset=["Release Date"])
        if df.empty:
            print("No valid release dates after datetime conversion")
            return pd.DataFrame(columns=["Country", "Data", "Ticker", "Release Date", "Weekday", "Week"])
        df = df.sort_values(by="Release Date")
        df.insert(
            loc=df.columns.get_loc("Release Date") + 1,
            column="Weekday", 
            value=df["Release Date"].dt.day_name().str[:3])
        df = self._add_week_grouping(df)
        return df
    


    # UTILITY Functions
    def filter_by_date_range(self, df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        return df[(df['Release Date'] >= start) & (df['Release Date'] <= end)]
    

    def _add_week_grouping(self, df: pd.DataFrame) -> pd.DataFrame:
        today = pd.Timestamp.today().normalize()
        days_out = (df["Release Date"] - today).dt.days
        df["Week"] = ((days_out - 1) // 7).clip(lower=0)
        return df






    def test_ticker_availability(self, tickers: List[str], days: int = 30) -> Dict[str, bool]:
        """Test which tickers actually return data"""
        results = {}
        for ticker in tickers:
            try:
                data = self.get_futureData(ticker, days)
                results[ticker] = not data.empty
            except:
                results[ticker] = False
        return results
    



    # CURRENCY SPECIFIC Functions
    def get_currency_schedule(self, currency_code: str, days: int = 100) -> pd.DataFrame:
        if currency_code not in self.indicators:
            raise ValueError(f"Currency code '{currency_code}' not found in indicators")
        return self.get_release_schedule(self.indicators[currency_code], days)

    def get_all_currencies_schedule(self, days: int = 100) -> pd.DataFrame:
        all_indicators = []
        for currency_indicators in self.indicators.values():
            all_indicators.extend(currency_indicators)
        return self.get_release_schedule(all_indicators, days)
    def get_currency_pair_schedule(self, currency_pair: str, days: int = 100) -> pd.DataFrame:
        if len(currency_pair) != 6:
            raise ValueError(f"Currency pair '{currency_pair}' must be exactly 6 characters (e.g., 'EURUSD')")
        base_currency = currency_pair[:3].upper()
        quote_currency = currency_pair[3:].upper()
        missing_currencies = []
        if base_currency not in self.indicators:
            missing_currencies.append(base_currency)
        if quote_currency not in self.indicators:
            missing_currencies.append(quote_currency)
        if missing_currencies:
            available = list(self.indicators.keys())
            raise ValueError(
                f"Currency(ies) {missing_currencies} not found in indicators. "
                f"Available currencies: {available}")
        combined_indicators = []
        combined_indicators.extend(self.indicators[base_currency])
        combined_indicators.extend(self.indicators[quote_currency])
        schedule_df = self.get_release_schedule(combined_indicators, days)
        if not schedule_df.empty:
            schedule_df.insert(0, 'Currency Pair', currency_pair)
            def classify_currency(row):
                country = row['Country']
                for indicator in self.indicators[base_currency]:
                    if indicator['Country'] == country and indicator['Data'] == row['Data']:
                        return base_currency
                return quote_currency
            schedule_df.insert(1, 'Currency', schedule_df.apply(classify_currency, axis=1))
            schedule_df = schedule_df.sort_values('Release Date').reset_index(drop=True)
        return schedule_df
    
    def get_currency_pair_schedule(self, currency_pair: str, days: int = 100) -> pd.DataFrame:
        if len(currency_pair) != 6:
            raise ValueError(f"Currency pair '{currency_pair}' must be exactly 6 characters (e.g., 'EURUSD')")
        
        base_currency = currency_pair[:3].upper()
        quote_currency = currency_pair[3:].upper()
        
        missing_currencies = []
        if base_currency not in self.indicators:
            missing_currencies.append(base_currency)
        if quote_currency not in self.indicators:
            missing_currencies.append(quote_currency)
        
        if missing_currencies:
            available = list(self.indicators.keys())
            raise ValueError(
                f"Currency(ies) {missing_currencies} not found in indicators. "
                f"Available currencies: {available}")
        
        combined_indicators = []
        combined_indicators.extend(self.indicators[base_currency])
        combined_indicators.extend(self.indicators[quote_currency])
        
        schedule_df = self.get_release_schedule(combined_indicators, days)
        
        if not schedule_df.empty:
            schedule_df.insert(0, 'Currency Pair', currency_pair)
            
            def classify_currency(row):
                country = row['Country']
                for indicator in self.indicators[base_currency]:
                    if indicator['Country'] == country and indicator['Data'] == row['Data']:
                        return base_currency
                return quote_currency
            
            schedule_df.insert(1, 'Currency', schedule_df.apply(classify_currency, axis=1))
            schedule_df = schedule_df.sort_values('Release Date').reset_index(drop=True)
            
            # Convert Release Date to just date (no time)
            schedule_df['Release Date'] = schedule_df['Release Date'].dt.date
            
            # Select only the desired columns
            schedule_df = schedule_df[['Currency Pair', 'Currency', 'Data', 'Release Date', 'Weekday', 'Week']]
        
        return schedule_df




    def get_currency_pair_data_detailed(self, currency_pair: str, days: int = 100, 
                                      data_type: str = 'future') -> pd.DataFrame:
        if len(currency_pair) != 6:
            raise ValueError(f"Currency pair '{currency_pair}' must be exactly 6 characters")
        if data_type not in ['future', 'past']:
            raise ValueError("data_type must be either 'future' or 'past'")
        base_currency = currency_pair[:3].upper()
        quote_currency = currency_pair[3:].upper()
        missing_currencies = []
        if base_currency not in self.indicators:
            missing_currencies.append(base_currency)
        if quote_currency not in self.indicators:
            missing_currencies.append(quote_currency)
        if missing_currencies:
            available = list(self.indicators.keys())
            raise ValueError(
                f"Currency(ies) {missing_currencies} not found. Available: {available}")
        combined_indicators = []
        combined_indicators.extend(self.indicators[base_currency])
        combined_indicators.extend(self.indicators[quote_currency])
        detailed_results = []
        for indicator in combined_indicators:
            try:
                if data_type == 'future':
                    indicator_df = self.get_futureData(indicator["Ticker"], days)
                else:
                    indicator_df = self.get_pastData(indicator["Ticker"], days)
                if not indicator_df.empty:
                    indicator_df['Currency_Pair'] = currency_pair
                    indicator_df['Country'] = indicator['Country']
                    indicator_df['Data_Type'] = indicator['Data']
                    indicator_df['Ticker'] = indicator['Ticker']
                    if indicator in self.indicators[base_currency]:
                        indicator_df['Currency'] = base_currency
                    else:
                        indicator_df['Currency'] = quote_currency
                    detailed_results.append(indicator_df)
            except Exception as e:
                print(f"Warning: Could not retrieve data for {indicator['Ticker']}: {str(e)}")
                continue
        if detailed_results:
            final_df = pd.concat(detailed_results, ignore_index=True)
            priority_cols = ['Currency_Pair', 'Currency', 'Country', 'Data_Type', 'Ticker']
            if 'ReleaseDate' in final_df.columns:
                priority_cols.append('ReleaseDate')
            other_cols = [col for col in final_df.columns if col not in priority_cols]
            final_df = final_df[priority_cols + other_cols]
            if 'ReleaseDate' in final_df.columns:
                final_df = final_df.sort_values('ReleaseDate').reset_index(drop=True)
            return final_df
        else:
            return pd.DataFrame(columns=['Currency_Pair', 'Currency', 'Country', 'Data_Type', 'Ticker', 'ReleaseDate'])


    def parse_time_period(self, period_str: str) -> int:
        if not isinstance(period_str, str):
            raise ValueError("Period must be a string")
        period_str = period_str.strip().lower()
        match = re.match(r'^(\d+)([wm])$', period_str)
        if not match:
            raise ValueError(
                f"Invalid period format: '{period_str}'. "
                f"Use format like '1w', '2W', '3m', '1M' (w=weeks, m=months)")
        number = int(match.group(1))
        unit = match.group(2)
        if unit == 'w':  # weeks
            return number * 7
        elif unit == 'm':  # months (approximate as 30 days)
            return number * 30
        else:
            raise ValueError(f"Unsupported time unit: {unit}")

    def get_currency_schedule_by_period(self, currency_code: str, period: str) -> pd.DataFrame:
        days = self.parse_time_period(period)
        return self.get_currency_schedule(currency_code.upper(), days)


    def get_currency_pair_schedule_by_period(self, currency_pair: str, period: str) -> pd.DataFrame:
        days = self.parse_time_period(period)
        return self.get_currency_pair_schedule(currency_pair, days)

























# Factory function to set up EconomicDataManager with predefined indicators
def setup_economic_data_manager(bloomberg_api):
    # Define your indicator dictionaries here (from your original data)
    USD_indicators = [
        {"Country": "US", "Data": "CPI YoY", "Ticker": "CPI YOY Index"},
        {"Country": "US", "Data": "CPI MoM", "Ticker": "CPI CHNG Index"},
        {"Country": "US", "Data": "Core CPI YoY", "Ticker": "CPURNSA Index"},
        {"Country": "US", "Data": "Core CPI MoM", "Ticker": "CPUPXCHG Index"},

        {"Country": "US", "Data": "PPI MoM", "Ticker": "FDIDFDMO Index"},
        {"Country": "US", "Data": "PPI YoY", "Ticker": "FDIUFDYO Index"},

        {"Country": "US", "Data": "Unemployment Rate", "Ticker": "USURTOT Index"},
        {"Country": "US", "Data": "Nonfarm Payrolls (NFPs)", "Ticker": "NFP TCH Index"},
        {"Country": "US", "Data": "Initial Jobless Claims", "Ticker": "INJCJC Index"},
        {"Country": "US", "Data": "Continuing Claims", "Ticker": "INJCSP   Index"},

        {"Country": "US", "Data": "Fed Rate Decision", "Ticker": "FDTR Index"},

        {"Country": "US", "Data": "Retail Sales MoM", "Ticker": "RSTAMOM Index"},
        {"Country": "US", "Data": "Retail Sales Ex Auto MoM", "Ticker": "RSTAXMOM Index"},
        {"Country": "US", "Data": "GDP QoQ Annualized", "Ticker": "GDP CQOQ Index"},

        {"Country": "US", "Data": "Core PCE YoY", "Ticker": "PCE CYOY Index"},
        {"Country": "US", "Data": "Core PCE MoM", "Ticker": "PCE CMOM Index"},
        {"Country": "US", "Data": "University of Michigan Sentiment", "Ticker": "CONSSENT Index"},

        {"Country": "US", "Data": "ISM Manufacturing", "Ticker": "NAPMPMI Index"},
        {"Country": "US", "Data": "ISM Services", "Ticker": "NAPMNMI Index"},
        {"Country": "US", "Data": "Industrial Production MoM", "Ticker": "IPMGCHNG Index"},
        {"Country": "US", "Data": "Durable Goods Orders MoM", "Ticker": "DGNOCHNG Index"},
        {"Country": "US", "Data": "Housing Starts", "Ticker": "NHCHST Index"},
        {"Country": "US", "Data": "Building Permits", "Ticker": "NHSPATOT Index"},
        ]


    EUR_indicators = [
        {"Country": "EU", "Data": "CPI YoY", "Ticker": "ECCPEMUY Index"},
        {"Country": "EU", "Data": "Core CPI YoY", "Ticker": "CPEXEMUY Index"},
        {"Country": "EU", "Data": "CPI MoM", "Ticker": "ECCPEMUM Index"},
        
        {"Country": "EU", "Data": "GDP QoQ", "Ticker": "ECCPEMUM Index"},
        {"Country": "EU", "Data": "GDP YoY", "Ticker": "EUGNEMUY Index"},

        {"Country": "EU", "Data": "PPI MoM", "Ticker": "EUPPEMUM Index"},
        {"Country": "EU", "Data": "PPI Finished Goods", "Ticker": "EUPPEMUY Index"},
        
        {"Country": "EU", "Data": "Unemployment Rate", "Ticker": "UMRTEMU Index"},
        {"Country": "EU", "Data": "Employment YoY", "Ticker": "EMEMULYY Index"},
        {"Country": "EU", "Data": "Employment QoQ", "Ticker": "EMEMULQQ Index"},
        
        {"Country": "EU", "Data": "ECB Rate Decision", "Ticker": "EURR002W Index"},
        
        {"Country": "Germany", "Data": "IFO Gern Business Climate", "Ticker": "GRIFPBUS Index"}, 
        {"Country": "Germany", "Data": "ZEW Germ Eco Growth Expectations", "Ticker": "GRZEWI Index"}, 
        {"Country": "EU", "Data": "Consumer Confidence", "Ticker": "EUCCEMU Index"},
        {"Country": "EU", "Data": "Economic Confidence", "Ticker": "EUESEMU  Index"},
        
        {"Country": "EU", "Data": "Manufacturing PMI", "Ticker": "MPMIEZMA Index"},
        {"Country": "EU", "Data": "Services PMI", "Ticker": "MPMIEZSA Index"},
        {"Country": "EU", "Data": "Composite PMI", "Ticker": "MPMIEZCA Index"},
        
        {"Country": "EU", "Data": "Industrial Production MoM", "Ticker": "EUITEMUM Index"},
        {"Country": "EU", "Data": "Retail Sales YoY", "Ticker": "RSWAEMUY Index"},
        
        {"Country": "EU", "Data": "Trade Balance", "Ticker": "XTTBEZ Index"}
        ]


    JPY_indicators = [
        {"Country": "Japan", "Data": "CPI YoY", "Ticker": "JNCPIYOY Index"},
        {"Country": "Japan", "Data": "CPI Ex Fresh Food YoY (Core)", "Ticker": "JNCPIXFF Index"},
        {"Country": "Japan", "Data": "CPI Ex Fresh Food & Energy YoY (Core-Core)", "Ticker": "JCPTEFFE Index"},
        {"Country": "Japan", "Data": "PPI YoY", "Ticker": "JNWSDYOY Index"},

        {"Country": "Japan", "Data": "Unemployment Rate", "Ticker": "JNUE Index"},
        {"Country": "Japan", "Data": "Job-To-Applicant Ratio", "Ticker": "JBTARATE Index"},

        {"Country": "Japan", "Data": "Industrial Production YoY", "Ticker": "JNIPYOY Index"},
        {"Country": "Japan", "Data": "Tankan Large mfg Index", "Ticker": "JNTSMFG Index"},
        {"Country": "Japan", "Data": "Tankan Large mfg Outlook", "Ticker": "JPTFLMFG Index"},
        {"Country": "Japan", "Data": "S&P JPN PMI", "Ticker": "JPTFLMFG Index"},

        {"Country": "Japan", "Data": "Retail Sales MoM", "Ticker": "JNRETMOM Index"},

        {"Country": "Japan", "Data": "Trade Balance", "Ticker": "JNTBAL Index"},
        {"Country": "Japan", "Data": "Exports YoY", "Ticker": "JNTBEXPY Index"},
        {"Country": "Japan", "Data": "Imports YoY", "Ticker": "JNTBIMPY Index"},

        {"Country": "Japan", "Data": "BOJ Rate Decision", "Ticker": "BOJDTR Index"},
        {"Country": "Japan", "Data": "GDP Annualized QoQ", "Ticker": "JGDPQGDP Index"},  
        ]


    GBP_indicators = [
        {"Country": "UK", "Data": "GDP QOQ", "Ticker": "UKGRABIQ Index"},

        {"Country": "UK", "Data": "CPI YoY", "Ticker": "UKRPCJYR Index"},
        {"Country": "UK", "Data": "CPI MoM", "Ticker": "UKRPCJMR Index"},
        {"Country": "UK", "Data": "Core CPI YoY", "Ticker": "UKHCA9IQ Index"},
        {"Country": "UK", "Data": "RPI YoY", "Ticker": "UKRPYOY  Index"},

        {"Country": "UK", "Data": "Unemployment Claims", "Ticker": "UKUEMOM Index"},

        {"Country": "UK", "Data": "Retail Sales MoM", "Ticker": "UKUEMOM Index"},
        {"Country": "UK", "Data": "Industrial Production YoY", "Ticker": "UKMPIYOY Index"},
        {"Country": "UK", "Data": "Gfk Consumer Confidence", "Ticker": "UKCCI Index"},

        {"Country": "UK", "Data": "Manufacturing PMI", "Ticker": "UKCCI Index"},
        {"Country": "UK", "Data": "Service PMI", "Ticker": "MPMIGBSA Index"},
        {"Country": "UK", "Data": "Composite PMI", "Ticker": "MPMIGBCA Index"},

        {"Country": "UK", "Data": "Trade Balance", "Ticker": "MPMIGBCA Index"},

        {"Country": "UK", "Data": "BoE Rate Decision", "Ticker": "UKBRBASE Index"},
    ]


    AUD_indicators = [
        {"Country": "AU", "Data": "CPI YoY", "Ticker": "AUCPIYOY Index"},
        {"Country": "AU", "Data": "CPI QoQ", "Ticker": "AUCPICHG Index"},
        {"Country": "AU", "Data": "Trimmed Mean CPI YoY", "Ticker": "RBCPTRIY Index"},
        {"Country": "AU", "Data": "Trimmed Mean CPI QoQ", "Ticker": "RBCPTRIQ Index"},
        {"Country": "AU", "Data": "Melbrn Infl Gauge QoQ", "Ticker": "TDMIMOM Index"},
        {"Country": "AU", "Data": "Melbrn Cnsmr Confi MoM", "Ticker": "TDMIMOM Index"},
        
        {"Country": "AU", "Data": "Unemployment Rate", "Ticker": "AULFUNEM Index"},
        {"Country": "AU", "Data": "Employment Change", "Ticker": "AULFEMPC Index"},
        {"Country": "AU", "Data": "Participation Rate", "Ticker": "AULFPART Index"},
        
        {"Country": "AU", "Data": "Industrial Production YoY", "Ticker": "AUIPTYOY Index"},  # AUD PMI
        
        {"Country": "AU", "Data": "Retail Sales MoM", "Ticker": "AURSTSA Index"},
        
        {"Country": "AU", "Data": "Trade Balance", "Ticker": "AUITGSB Index"},
        {"Country": "AU", "Data": "RBA CAsh Rate", "Ticker": "RBATCTR  Index"},

        {"Country": "AU", "Data": "RBA Cash Rate Target", "Ticker": "RBATCTR Index"},
        {"Country": "AU", "Data": "GDP QoQ", "Ticker": "AUNAGDPC Index"},
        {"Country": "AU", "Data": "GDP YoY", "Ticker": "AUNAGDPY Index"},
    ]


    NZD_indicators = [
        {"Country": "NZ", "Data": "CPI YoY", "Ticker": "NZCPICHG Index"},
        {"Country": "NZ", "Data": "CPI QoQ", "Ticker": "NZCPIYOY Index"},

        {"Country": "NZ", "Data": "Unemployment Rate", "Ticker": "NZLFUNER Index"},
        {"Country": "NZ", "Data": "Employment Change QoQ", "Ticker": "NZLFQOQ  Index"},

        {"Country": "NZ", "Data": "GDP QoQ", "Ticker": "NZNTGDPC Index"},
        {"Country": "NZ", "Data": "GDP YoY", "Ticker": "NZNTGDPY Index"},

        {"Country": "NZ", "Data": "Retail Sales Ex Inflation QoQ", "Ticker": "NZRREXIN Index"},

        {"Country": "NZ", "Data": "Trade Balance", "Ticker": "NZMTBAL Index"},
        {"Country": "NZ", "Data": "Exports", "Ticker": "NZMTEXP Index"},
        {"Country": "NZ", "Data": "Imports", "Ticker": "NZMTIMP Index"},

        {"Country": "NZ", "Data": "RBNZ Official Cash Rate", "Ticker": "NZOCR Index"},

        {"Country": "NZ", "Data": "Business Mnft PMI", "Ticker": "NZPMISA Index"},
        {"Country": "NZ", "Data": "Consumer Confidence", "Ticker": "NZANCCT Index"},
    ]


    CHF_indicators = [
        {"Country": "CHF", "Data": "CPI YoY", "Ticker": "SZCPIYOY Index"},
        {"Country": "CHF", "Data": "CPI MoM", "Ticker": "SZCPIMOM Index"},

        {"Country": "CHF", "Data": "Unemployment Rate", "Ticker": "SZUE Index"},

        {"Country": "CHF", "Data": "GDP QoQ", "Ticker": "SZGDPCQQ Index"},
        {"Country": "CHF", "Data": "GDP YoY", "Ticker": "SZGRGDPY Index"},

        {"Country": "CHF", "Data": "SNB Policy Rate", "Ticker": "SZLTDEP Index"},
        {"Country": "CHF", "Data": "CB Foreign Reserves", "Ticker": "SZRAFCRC Index"},

        {"Country": "CHF", "Data": "Retail Sales YoY", "Ticker": "SZRSRYOY Index"},
        {"Country": "CHF", "Data": "PMI Manufacturing", "Ticker": "SZPUI Index"},
    ]

    manager = EconomicDataManager(bloomberg_api)
    manager.add_indicators('USD', USD_indicators)
    manager.add_indicators('EUR', EUR_indicators)
    manager.add_indicators('JPY', JPY_indicators)
    manager.add_indicators('GBP', GBP_indicators)
    manager.add_indicators('AUD', AUD_indicators)
    manager.add_indicators('NZD', NZD_indicators)
    manager.add_indicators('CHF', CHF_indicators)
    
    return manager