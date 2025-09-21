"""
Comprehensive Technical Indicators Library for Cryptocurrency Trading
Implements all major technical indicators used in trading strategies
"""

import pandas as pd
import numpy as np
import ta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class TechnicalIndicators:
    """Comprehensive technical indicators calculator"""
    
    def __init__(self, data: pd.DataFrame):
        """Initialize with OHLCV data"""
        self.data = data.copy()
        self.required_columns = ['open', 'high', 'low', 'close', 'volume']
        self._validate_data()
    
    def _validate_data(self):
        """Validate input data has required columns"""
        missing_cols = [col for col in self.required_columns if col not in self.data.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
    
    # ===========================================
    # TREND INDICATORS
    # ===========================================
    
    def simple_moving_average(self, periods: List[int]) -> pd.DataFrame:
        """Calculate Simple Moving Averages"""
        result = pd.DataFrame(index=self.data.index)
        for period in periods:
            result[f'SMA_{period}'] = self.data['close'].rolling(window=period).mean()
        return result
    
    def exponential_moving_average(self, periods: List[int]) -> pd.DataFrame:
        """Calculate Exponential Moving Averages"""
        result = pd.DataFrame(index=self.data.index)
        for period in periods:
            result[f'EMA_{period}'] = self.data['close'].ewm(span=period).mean()
        return result
    
    def macd(self, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        """Calculate MACD (Moving Average Convergence Divergence)"""
        ema_fast = self.data['close'].ewm(span=fast).mean()
        ema_slow = self.data['close'].ewm(span=slow).mean()
        
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal).mean()
        histogram = macd_line - signal_line
        
        return pd.DataFrame({
            'MACD': macd_line,
            'MACD_Signal': signal_line,
            'MACD_Histogram': histogram
        }, index=self.data.index)
    
    def adx(self, period: int = 14) -> pd.DataFrame:
        """Calculate Average Directional Index"""
        adx_value = ta.trend.adx(self.data['high'], self.data['low'], 
                                self.data['close'], window=period)
        adx_pos = ta.trend.adx_pos(self.data['high'], self.data['low'], 
                                  self.data['close'], window=period)
        adx_neg = ta.trend.adx_neg(self.data['high'], self.data['low'], 
                                  self.data['close'], window=period)
        
        return pd.DataFrame({
            'ADX': adx_value,
            'ADX_POS': adx_pos,
            'ADX_NEG': adx_neg
        }, index=self.data.index)
    
    def parabolic_sar(self, acceleration: float = 0.02, maximum: float = 0.2) -> pd.Series:
        """Calculate Parabolic SAR"""
        return ta.trend.PSARIndicator(
            self.data['high'], self.data['low'], self.data['close'],
            step=acceleration, max_step=maximum
        ).psar()
    
    def ichimoku_cloud(self, tenkan: int = 9, kijun: int = 26, 
                      senkou_b: int = 52) -> pd.DataFrame:
        """Calculate Ichimoku Cloud components"""
        ichimoku = ta.trend.IchimokuIndicator(
            self.data['high'], self.data['low'], 
            window1=tenkan, window2=kijun, window3=senkou_b
        )
        
        return pd.DataFrame({
            'Ichimoku_Tenkan': ichimoku.ichimoku_conversion_line(),
            'Ichimoku_Kijun': ichimoku.ichimoku_base_line(),
            'Ichimoku_Senkou_A': ichimoku.ichimoku_a(),
            'Ichimoku_Senkou_B': ichimoku.ichimoku_b()
        }, index=self.data.index)
    
    # ===========================================
    # MOMENTUM INDICATORS
    # ===========================================
    
    def rsi(self, periods: List[int]) -> pd.DataFrame:
        """Calculate Relative Strength Index"""
        result = pd.DataFrame(index=self.data.index)
        for period in periods:
            result[f'RSI_{period}'] = ta.momentum.rsi(self.data['close'], window=period)
        return result
    
    def stochastic_oscillator(self, k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
        """Calculate Stochastic Oscillator"""
        stoch = ta.momentum.StochasticOscillator(
            self.data['high'], self.data['low'], self.data['close'],
            window=k_period, smooth_window=d_period
        )
        
        return pd.DataFrame({
            'Stoch_K': stoch.stoch(),
            'Stoch_D': stoch.stoch_signal()
        }, index=self.data.index)
    
    def williams_r(self, period: int = 14) -> pd.Series:
        """Calculate Williams %R"""
        return ta.momentum.williams_r(
            self.data['high'], self.data['low'], self.data['close'], 
            lbp=period
        )
    
    def cci(self, period: int = 20) -> pd.Series:
        """Calculate Commodity Channel Index"""
        return ta.momentum.cci(
            self.data['high'], self.data['low'], self.data['close'],
            window=period
        )
    
    def money_flow_index(self, period: int = 14) -> pd.Series:
        """Calculate Money Flow Index"""
        return ta.volume.money_flow_index(
            self.data['high'], self.data['low'], self.data['close'],
            self.data['volume'], window=period
        )
    
    def rate_of_change(self, periods: List[int]) -> pd.DataFrame:
        """Calculate Rate of Change"""
        result = pd.DataFrame(index=self.data.index)
        for period in periods:
            result[f'ROC_{period}'] = ta.momentum.roc(self.data['close'], window=period)
        return result
    
    # ===========================================
    # VOLATILITY INDICATORS
    # ===========================================
    
    def bollinger_bands(self, period: int = 20, std: float = 2) -> pd.DataFrame:
        """Calculate Bollinger Bands"""
        bb = ta.volatility.BollingerBands(
            self.data['close'], window=period, window_dev=std
        )
        
        return pd.DataFrame({
            'BB_Upper': bb.bollinger_hband(),
            'BB_Middle': bb.bollinger_mavg(),
            'BB_Lower': bb.bollinger_lband(),
            'BB_Width': bb.bollinger_wband(),
            'BB_Percent': bb.bollinger_pband()
        }, index=self.data.index)
    
    def average_true_range(self, period: int = 14) -> pd.Series:
        """Calculate Average True Range"""
        return ta.volatility.average_true_range(
            self.data['high'], self.data['low'], self.data['close'],
            window=period
        )
    
    def donchian_channel(self, period: int = 20) -> pd.DataFrame:
        """Calculate Donchian Channel"""
        dc = ta.volatility.DonchianChannel(
            self.data['high'], self.data['low'], self.data['close'],
            window=period
        )
        
        return pd.DataFrame({
            'DC_Upper': dc.donchian_channel_hband(),
            'DC_Middle': dc.donchian_channel_mband(),
            'DC_Lower': dc.donchian_channel_lband(),
            'DC_Width': dc.donchian_channel_wband(),
            'DC_Percent': dc.donchian_channel_pband()
        }, index=self.data.index)
    
    def keltner_channel(self, period: int = 20, atr_period: int = 10) -> pd.DataFrame:
        """Calculate Keltner Channel"""
        kc = ta.volatility.KeltnerChannel(
            self.data['high'], self.data['low'], self.data['close'],
            window=period, window_atr=atr_period
        )
        
        return pd.DataFrame({
            'KC_Upper': kc.keltner_channel_hband(),
            'KC_Middle': kc.keltner_channel_mband(),
            'KC_Lower': kc.keltner_channel_lband(),
            'KC_Width': kc.keltner_channel_wband(),
            'KC_Percent': kc.keltner_channel_pband()
        }, index=self.data.index)
    
    # ===========================================
    # VOLUME INDICATORS
    # ===========================================
    
    def on_balance_volume(self) -> pd.Series:
        """Calculate On Balance Volume"""
        return ta.volume.on_balance_volume(self.data['close'], self.data['volume'])
    
    def volume_sma(self, periods: List[int]) -> pd.DataFrame:
        """Calculate Volume Simple Moving Averages"""
        result = pd.DataFrame(index=self.data.index)
        for period in periods:
            result[f'Volume_SMA_{period}'] = self.data['volume'].rolling(window=period).mean()
        return result
    
    def vwap(self) -> pd.Series:
        """Calculate Volume Weighted Average Price"""
        return ta.volume.volume_weighted_average_price(
            self.data['high'], self.data['low'], self.data['close'], 
            self.data['volume']
        )
    
    def accumulation_distribution_line(self) -> pd.Series:
        """Calculate Accumulation/Distribution Line"""
        return ta.volume.acc_dist_index(
            self.data['high'], self.data['low'], self.data['close'], 
            self.data['volume']
        )
    
    def chaikin_money_flow(self, period: int = 20) -> pd.Series:
        """Calculate Chaikin Money Flow"""
        return ta.volume.chaikin_money_flow(
            self.data['high'], self.data['low'], self.data['close'], 
            self.data['volume'], window=period
        )
    
    # ===========================================
    # CUSTOM INDICATORS
    # ===========================================
    
    def price_channels(self, period: int = 20) -> pd.DataFrame:
        """Calculate Price Channels (Support/Resistance)"""
        highest = self.data['high'].rolling(window=period).max()
        lowest = self.data['low'].rolling(window=period).min()
        middle = (highest + lowest) / 2
        
        return pd.DataFrame({
            'Price_Channel_Upper': highest,
            'Price_Channel_Middle': middle,
            'Price_Channel_Lower': lowest
        }, index=self.data.index)
    
    def volatility_ratio(self, short_period: int = 10, long_period: int = 30) -> pd.Series:
        """Calculate Volatility Ratio"""
        short_vol = self.data['close'].rolling(window=short_period).std()
        long_vol = self.data['close'].rolling(window=long_period).std()
        return short_vol / long_vol
    
    def momentum_divergence(self, period: int = 14) -> pd.DataFrame:
        """Calculate Price-RSI Divergence"""
        rsi = ta.momentum.rsi(self.data['close'], window=period)
        
        # Calculate price and RSI slopes
        price_slope = self.data['close'].rolling(window=period).apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0]
        )
        rsi_slope = rsi.rolling(window=period).apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0]
        )
        
        # Divergence occurs when slopes have opposite signs
        bullish_divergence = (price_slope < 0) & (rsi_slope > 0)
        bearish_divergence = (price_slope > 0) & (rsi_slope < 0)
        
        return pd.DataFrame({
            'Bullish_Divergence': bullish_divergence,
            'Bearish_Divergence': bearish_divergence,
            'Price_Slope': price_slope,
            'RSI_Slope': rsi_slope
        }, index=self.data.index)
    
    def market_structure(self, swing_period: int = 10) -> pd.DataFrame:
        """Identify market structure (Higher Highs, Lower Lows, etc.)"""
        high_roll = self.data['high'].rolling(window=swing_period*2+1, center=True)
        low_roll = self.data['low'].rolling(window=swing_period*2+1, center=True)
        
        swing_highs = self.data['high'] == high_roll.max()
        swing_lows = self.data['low'] == low_roll.min()
        
        return pd.DataFrame({
            'Swing_Highs': swing_highs,
            'Swing_Lows': swing_lows
        }, index=self.data.index)
    
    # ===========================================
    # COMPREHENSIVE INDICATOR CALCULATION
    # ===========================================
    
    def calculate_all_indicators(self, config: Dict) -> pd.DataFrame:
        """Calculate all indicators based on configuration"""
        all_indicators = pd.DataFrame(index=self.data.index)
        
        # Add original OHLCV data
        all_indicators = pd.concat([all_indicators, self.data], axis=1)
        
        try:
            # Trend Indicators
            if 'trend' in config:
                trend_config = config['trend']
                
                if 'SMA' in trend_config:
                    sma_data = self.simple_moving_average(trend_config['SMA'])
                    all_indicators = pd.concat([all_indicators, sma_data], axis=1)
                
                if 'EMA' in trend_config:
                    ema_data = self.exponential_moving_average(trend_config['EMA'])
                    all_indicators = pd.concat([all_indicators, ema_data], axis=1)
                
                if 'MACD' in trend_config:
                    macd_data = self.macd(**trend_config['MACD'])
                    all_indicators = pd.concat([all_indicators, macd_data], axis=1)
                
                if 'ADX' in trend_config:
                    adx_data = self.adx(trend_config['ADX'])
                    all_indicators = pd.concat([all_indicators, adx_data], axis=1)
                
                if 'Parabolic_SAR' in trend_config:
                    sar_data = self.parabolic_sar(**trend_config['Parabolic_SAR'])
                    all_indicators['Parabolic_SAR'] = sar_data
                
                if 'Ichimoku' in trend_config:
                    ichimoku_data = self.ichimoku_cloud(**trend_config['Ichimoku'])
                    all_indicators = pd.concat([all_indicators, ichimoku_data], axis=1)
            
            # Momentum Indicators
            if 'momentum' in config:
                momentum_config = config['momentum']
                
                if 'RSI' in momentum_config:
                    rsi_data = self.rsi(momentum_config['RSI'])
                    all_indicators = pd.concat([all_indicators, rsi_data], axis=1)
                
                if 'Stochastic' in momentum_config:
                    stoch_data = self.stochastic_oscillator(**momentum_config['Stochastic'])
                    all_indicators = pd.concat([all_indicators, stoch_data], axis=1)
                
                if 'Williams_R' in momentum_config:
                    williams_data = self.williams_r(momentum_config['Williams_R'])
                    all_indicators['Williams_R'] = williams_data
                
                if 'CCI' in momentum_config:
                    cci_data = self.cci(momentum_config['CCI'])
                    all_indicators['CCI'] = cci_data
                
                if 'MFI' in momentum_config:
                    mfi_data = self.money_flow_index(momentum_config['MFI'])
                    all_indicators['MFI'] = mfi_data
                
                if 'ROC' in momentum_config:
                    roc_data = self.rate_of_change(momentum_config['ROC'])
                    all_indicators = pd.concat([all_indicators, roc_data], axis=1)
            
            # Volatility Indicators
            if 'volatility' in config:
                volatility_config = config['volatility']
                
                if 'Bollinger_Bands' in volatility_config:
                    bb_data = self.bollinger_bands(**volatility_config['Bollinger_Bands'])
                    all_indicators = pd.concat([all_indicators, bb_data], axis=1)
                
                if 'ATR' in volatility_config:
                    atr_data = self.average_true_range(volatility_config['ATR'])
                    all_indicators['ATR'] = atr_data
                
                if 'Donchian_Channel' in volatility_config:
                    dc_data = self.donchian_channel(volatility_config['Donchian_Channel'])
                    all_indicators = pd.concat([all_indicators, dc_data], axis=1)
                
                if 'Keltner_Channel' in volatility_config:
                    kc_data = self.keltner_channel(**volatility_config['Keltner_Channel'])
                    all_indicators = pd.concat([all_indicators, kc_data], axis=1)
            
            # Volume Indicators
            if 'volume' in config:
                volume_config = config['volume']
                
                if 'OBV' in volume_config and volume_config['OBV']:
                    obv_data = self.on_balance_volume()
                    all_indicators['OBV'] = obv_data
                
                if 'Volume_SMA' in volume_config:
                    vol_sma_data = self.volume_sma(volume_config['Volume_SMA'])
                    all_indicators = pd.concat([all_indicators, vol_sma_data], axis=1)
                
                if 'VWAP' in volume_config and volume_config['VWAP']:
                    vwap_data = self.vwap()
                    all_indicators['VWAP'] = vwap_data
                
                if 'A_D_Line' in volume_config and volume_config['A_D_Line']:
                    ad_data = self.accumulation_distribution_line()
                    all_indicators['A_D_Line'] = ad_data
                
                if 'Chaikin_MF' in volume_config:
                    cmf_data = self.chaikin_money_flow(volume_config['Chaikin_MF'])
                    all_indicators['Chaikin_MF'] = cmf_data
            
            # Custom Indicators
            price_channels = self.price_channels()
            all_indicators = pd.concat([all_indicators, price_channels], axis=1)
            
            all_indicators['Volatility_Ratio'] = self.volatility_ratio()
            
            divergence_data = self.momentum_divergence()
            all_indicators = pd.concat([all_indicators, divergence_data], axis=1)
            
            structure_data = self.market_structure()
            all_indicators = pd.concat([all_indicators, structure_data], axis=1)
            
        except Exception as e:
            print(f"Error calculating indicators: {e}")
        
        return all_indicators
    
    def get_signal_summary(self, indicators_df: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals summary from all indicators"""
        signals = pd.DataFrame(index=indicators_df.index)
        
        # Trend Signals
        if 'SMA_50' in indicators_df.columns and 'SMA_200' in indicators_df.columns:
            signals['Golden_Cross'] = (indicators_df['SMA_50'] > indicators_df['SMA_200']) & \
                                    (indicators_df['SMA_50'].shift(1) <= indicators_df['SMA_200'].shift(1))
            signals['Death_Cross'] = (indicators_df['SMA_50'] < indicators_df['SMA_200']) & \
                                   (indicators_df['SMA_50'].shift(1) >= indicators_df['SMA_200'].shift(1))
        
        # Momentum Signals
        if 'RSI_14' in indicators_df.columns:
            signals['RSI_Oversold'] = indicators_df['RSI_14'] < 30
            signals['RSI_Overbought'] = indicators_df['RSI_14'] > 70
        
        # Volatility Signals
        if 'BB_Percent' in indicators_df.columns:
            signals['BB_Squeeze'] = indicators_df['BB_Width'] < indicators_df['BB_Width'].rolling(20).mean()
            signals['BB_Breakout_Upper'] = indicators_df['BB_Percent'] > 1
            signals['BB_Breakout_Lower'] = indicators_df['BB_Percent'] < 0
        
        # MACD Signals
        if 'MACD' in indicators_df.columns and 'MACD_Signal' in indicators_df.columns:
            signals['MACD_Bull_Cross'] = (indicators_df['MACD'] > indicators_df['MACD_Signal']) & \
                                       (indicators_df['MACD'].shift(1) <= indicators_df['MACD_Signal'].shift(1))
            signals['MACD_Bear_Cross'] = (indicators_df['MACD'] < indicators_df['MACD_Signal']) & \
                                       (indicators_df['MACD'].shift(1) >= indicators_df['MACD_Signal'].shift(1))
        
        return signals

def test_indicators():
    """Test function for technical indicators"""
    # Create sample data
    dates = pd.date_range('2023-01-01', periods=1000, freq='1H')
    np.random.seed(42)
    
    # Generate realistic crypto price data
    returns = np.random.normal(0, 0.02, 1000)
    price = 100 * np.exp(np.cumsum(returns))
    
    data = pd.DataFrame({
        'open': price * (1 + np.random.normal(0, 0.001, 1000)),
        'high': price * (1 + np.abs(np.random.normal(0, 0.01, 1000))),
        'low': price * (1 - np.abs(np.random.normal(0, 0.01, 1000))),
        'close': price,
        'volume': np.random.exponential(1000, 1000)
    }, index=dates)
    
    # Test indicators
    indicators = TechnicalIndicators(data)
    
    # Sample configuration
    from config.trading_config import INDICATORS_CONFIG
    
    all_indicators = indicators.calculate_all_indicators(INDICATORS_CONFIG)
    signals = indicators.get_signal_summary(all_indicators)
    
    print(f"Generated {len(all_indicators.columns)} technical indicators")
    print(f"Generated {len(signals.columns)} trading signals")
    print("\nSample indicators:")
    print(all_indicators.tail().round(4))
    
    return all_indicators, signals

if __name__ == "__main__":
    test_indicators()