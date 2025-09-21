"""
Cryptocurrency Data Collection Module
Fetches historical and real-time data for top 100 cryptocurrencies
"""

import ccxt
import pandas as pd
import numpy as np
import requests
import time
from datetime import datetime, timedelta
import json
import os
from typing import List, Dict, Optional, Tuple
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CryptoDataCollector:
    def __init__(self, exchange_name: str = 'binance', sandbox: bool = True):
        """Initialize the crypto data collector"""
        self.exchange_name = exchange_name
        self.exchange = self._initialize_exchange(sandbox)
        self.data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        self._ensure_data_directory()
        
    def _initialize_exchange(self, sandbox: bool) -> ccxt.Exchange:
        """Initialize exchange connection"""
        try:
            if self.exchange_name == 'binance':
                exchange = ccxt.binance({
                    'apiKey': '',  # Add API key if needed
                    'secret': '',  # Add secret if needed
                    'sandbox': sandbox,
                    'rateLimit': 1200,
                    'enableRateLimit': True,
                })
            else:
                raise ValueError(f"Exchange {self.exchange_name} not supported")
                
            logger.info(f"Initialized {self.exchange_name} exchange")
            return exchange
            
        except Exception as e:
            logger.error(f"Failed to initialize exchange: {e}")
            raise
    
    def _ensure_data_directory(self):
        """Ensure data directory exists"""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, 'raw'), exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, 'processed'), exist_ok=True)
    
    def get_top_cryptos_by_market_cap(self, limit: int = 100) -> List[str]:
        """Get top cryptocurrencies by market cap from CoinGecko"""
        try:
            url = f"https://api.coingecko.com/api/v3/coins/markets"
            params = {
                'vs_currency': 'usd',
                'order': 'market_cap_desc',
                'per_page': limit,
                'page': 1,
                'sparkline': False
            }
            
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            # Convert to trading pairs (symbol/USDT format)
            top_cryptos = []
            for coin in data:
                symbol = coin['symbol'].upper()
                if symbol != 'USDT':  # Skip USDT itself
                    pair = f"{symbol}/USDT"
                    top_cryptos.append(pair)
            
            logger.info(f"Retrieved top {len(top_cryptos)} cryptocurrencies")
            return top_cryptos
            
        except Exception as e:
            logger.error(f"Error fetching top cryptos: {e}")
            # Fallback to predefined list
            return self._get_fallback_crypto_list()
    
    def _get_fallback_crypto_list(self) -> List[str]:
        """Fallback list of top cryptocurrencies"""
        return [
            'BTC/USDT', 'ETH/USDT', 'BNB/USDT', 'XRP/USDT', 'ADA/USDT',
            'DOGE/USDT', 'SOL/USDT', 'TRX/USDT', 'DOT/USDT', 'MATIC/USDT',
            'LTC/USDT', 'SHIB/USDT', 'AVAX/USDT', 'UNI/USDT', 'ATOM/USDT',
            'LINK/USDT', 'XMR/USDT', 'ETC/USDT', 'BCH/USDT', 'NEAR/USDT',
            'ALGO/USDT', 'VET/USDT', 'ICP/USDT', 'FIL/USDT', 'FLOW/USDT',
            'MANA/USDT', 'SAND/USDT', 'APE/USDT', 'CHZ/USDT', 'EOS/USDT'
        ]
    
    def fetch_ohlcv_data(self, symbol: str, timeframe: str, 
                        start_date: str, end_date: str = None) -> pd.DataFrame:
        """Fetch OHLCV data for a specific symbol and timeframe"""
        try:
            if end_date is None:
                end_date = datetime.now().strftime('%Y-%m-%d')
            
            # Convert dates to timestamps
            since = self.exchange.parse8601(f"{start_date}T00:00:00Z")
            until = self.exchange.parse8601(f"{end_date}T23:59:59Z")
            
            all_ohlcv = []
            current_since = since
            
            while current_since < until:
                try:
                    ohlcv = self.exchange.fetch_ohlcv(
                        symbol, timeframe, since=current_since, limit=1000
                    )
                    
                    if not ohlcv:
                        break
                    
                    all_ohlcv.extend(ohlcv)
                    current_since = ohlcv[-1][0] + 1
                    
                    # Rate limiting
                    time.sleep(self.exchange.rateLimit / 1000)
                    
                except Exception as e:
                    logger.warning(f"Error fetching data for {symbol}: {e}")
                    break
            
            if not all_ohlcv:
                logger.warning(f"No data found for {symbol}")
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(all_ohlcv, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume'
            ])
            
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            df = df.astype(float)
            
            # Remove duplicates and sort
            df = df[~df.index.duplicated(keep='first')]
            df.sort_index(inplace=True)
            
            logger.info(f"Fetched {len(df)} records for {symbol} {timeframe}")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching OHLCV data for {symbol}: {e}")
            return pd.DataFrame()
    
    def save_data(self, data: pd.DataFrame, symbol: str, timeframe: str):
        """Save data to CSV file"""
        try:
            filename = f"{symbol.replace('/', '_')}_{timeframe}.csv"
            filepath = os.path.join(self.data_dir, 'raw', filename)
            data.to_csv(filepath)
            logger.info(f"Saved data to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving data: {e}")
    
    def load_data(self, symbol: str, timeframe: str) -> pd.DataFrame:
        """Load data from CSV file"""
        try:
            filename = f"{symbol.replace('/', '_')}_{timeframe}.csv"
            filepath = os.path.join(self.data_dir, 'raw', filename)
            
            if os.path.exists(filepath):
                df = pd.read_csv(filepath, index_col=0, parse_dates=True)
                logger.info(f"Loaded {len(df)} records from {filepath}")
                return df
            else:
                logger.warning(f"Data file not found: {filepath}")
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return pd.DataFrame()
    
    def update_data(self, symbol: str, timeframe: str) -> pd.DataFrame:
        """Update existing data with latest records"""
        try:
            # Load existing data
            existing_data = self.load_data(symbol, timeframe)
            
            if existing_data.empty:
                # No existing data, fetch from scratch
                start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
                new_data = self.fetch_ohlcv_data(symbol, timeframe, start_date)
            else:
                # Fetch only recent data
                last_date = existing_data.index[-1].strftime('%Y-%m-%d')
                new_data = self.fetch_ohlcv_data(symbol, timeframe, last_date)
                
                # Combine with existing data
                combined_data = pd.concat([existing_data, new_data])
                combined_data = combined_data[~combined_data.index.duplicated(keep='last')]
                combined_data.sort_index(inplace=True)
                new_data = combined_data
            
            # Save updated data
            if not new_data.empty:
                self.save_data(new_data, symbol, timeframe)
            
            return new_data
            
        except Exception as e:
            logger.error(f"Error updating data for {symbol}: {e}")
            return pd.DataFrame()
    
    def collect_all_data(self, symbols: List[str], timeframes: List[str], 
                        start_date: str) -> Dict[str, Dict[str, pd.DataFrame]]:
        """Collect data for all symbols and timeframes"""
        logger.info(f"Starting data collection for {len(symbols)} symbols")
        
        all_data = {}
        total_combinations = len(symbols) * len(timeframes)
        current_count = 0
        
        for symbol in symbols:
            all_data[symbol] = {}
            
            for timeframe in timeframes:
                current_count += 1
                logger.info(f"Progress: {current_count}/{total_combinations} - {symbol} {timeframe}")
                
                try:
                    data = self.fetch_ohlcv_data(symbol, timeframe, start_date)
                    
                    if not data.empty:
                        all_data[symbol][timeframe] = data
                        self.save_data(data, symbol, timeframe)
                    else:
                        logger.warning(f"No data for {symbol} {timeframe}")
                        
                except Exception as e:
                    logger.error(f"Error collecting {symbol} {timeframe}: {e}")
                    continue
                
                # Rate limiting between requests
                time.sleep(0.1)
        
        logger.info("Data collection completed")
        return all_data
    
    def get_available_symbols(self) -> List[str]:
        """Get list of available trading symbols from exchange"""
        try:
            markets = self.exchange.load_markets()
            symbols = [symbol for symbol in markets.keys() if '/USDT' in symbol]
            logger.info(f"Found {len(symbols)} USDT pairs")
            return symbols
            
        except Exception as e:
            logger.error(f"Error getting available symbols: {e}")
            return []
    
    def validate_data_quality(self, data: pd.DataFrame, symbol: str) -> Dict[str, any]:
        """Validate data quality and return metrics"""
        if data.empty:
            return {'valid': False, 'reason': 'Empty dataset'}
        
        metrics = {
            'valid': True,
            'total_records': len(data),
            'date_range': {
                'start': data.index[0],
                'end': data.index[-1],
                'days': (data.index[-1] - data.index[0]).days
            },
            'missing_values': data.isnull().sum().sum(),
            'zero_volume_days': (data['volume'] == 0).sum(),
            'price_gaps': self._detect_price_gaps(data),
            'data_completeness': len(data) / self._expected_records(data, symbol)
        }
        
        # Mark as invalid if too many issues
        if (metrics['missing_values'] > len(data) * 0.05 or 
            metrics['data_completeness'] < 0.8):
            metrics['valid'] = False
            metrics['reason'] = 'Poor data quality'
        
        return metrics
    
    def _detect_price_gaps(self, data: pd.DataFrame, threshold: float = 0.1) -> int:
        """Detect significant price gaps in the data"""
        if len(data) < 2:
            return 0
        
        price_changes = data['close'].pct_change().abs()
        gaps = (price_changes > threshold).sum()
        return gaps
    
    def _expected_records(self, data: pd.DataFrame, symbol: str) -> int:
        """Calculate expected number of records based on timeframe"""
        if data.empty:
            return 0
        
        time_diff = data.index[-1] - data.index[0]
        # Rough estimate - actual calculation would depend on timeframe
        return int(time_diff.total_seconds() / 3600)  # Hourly estimate

def main():
    """Main function for data collection"""
    collector = CryptoDataCollector()
    
    # Get top 100 cryptocurrencies
    top_cryptos = collector.get_top_cryptos_by_market_cap(100)
    
    # Filter to available symbols
    available_symbols = collector.get_available_symbols()
    valid_symbols = [symbol for symbol in top_cryptos if symbol in available_symbols]
    
    print(f"Found {len(valid_symbols)} valid symbols out of top 100")
    
    # Collect data for multiple timeframes
    timeframes = ['1h', '4h', '1d']
    start_date = '2022-01-01'
    
    # Collect data (start with subset for testing)
    test_symbols = valid_symbols[:5]  # Start with top 5
    all_data = collector.collect_all_data(test_symbols, timeframes, start_date)
    
    # Validate data quality
    for symbol in test_symbols:
        for timeframe in timeframes:
            if symbol in all_data and timeframe in all_data[symbol]:
                metrics = collector.validate_data_quality(all_data[symbol][timeframe], symbol)
                print(f"{symbol} {timeframe}: {metrics}")

if __name__ == "__main__":
    main()