"""
Multi-Timeframe Cryptocurrency Trading Strategy Framework
Implements various trading strategies with technical indicators
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings('ignore')

from indicators.technical_indicators import TechnicalIndicators

class BaseStrategy(ABC):
    """Base class for all trading strategies"""
    
    def __init__(self, name: str, timeframes: List[str], indicators_config: Dict):
        self.name = name
        self.timeframes = timeframes
        self.indicators_config = indicators_config
        self.data = {}
        self.indicators = {}
        self.signals = {}
        
    @abstractmethod
    def generate_signals(self, symbol: str) -> pd.DataFrame:
        """Generate trading signals for a symbol"""
        pass
    
    @abstractmethod
    def calculate_position_size(self, signal: Dict, portfolio_value: float) -> float:
        """Calculate position size based on signal strength and risk management"""
        pass
    
    def add_data(self, symbol: str, timeframe: str, data: pd.DataFrame):
        """Add market data for a symbol and timeframe"""
        if symbol not in self.data:
            self.data[symbol] = {}
        self.data[symbol][timeframe] = data
        
        # Calculate indicators for this timeframe
        indicators_calc = TechnicalIndicators(data)
        indicators_data = indicators_calc.calculate_all_indicators(self.indicators_config)
        
        if symbol not in self.indicators:
            self.indicators[symbol] = {}
        self.indicators[symbol][timeframe] = indicators_data
    
    def get_multi_timeframe_signal(self, symbol: str, timestamp: pd.Timestamp) -> Dict:
        """Get combined signal from multiple timeframes"""
        signals = {}
        
        for timeframe in self.timeframes:
            if (symbol in self.indicators and 
                timeframe in self.indicators[symbol]):
                
                tf_indicators = self.indicators[symbol][timeframe]
                tf_signal = self._get_timeframe_signal(tf_indicators, timestamp, timeframe)
                signals[timeframe] = tf_signal
        
        # Combine signals based on timeframe hierarchy
        combined_signal = self._combine_timeframe_signals(signals)
        return combined_signal
    
    @abstractmethod
    def _get_timeframe_signal(self, indicators: pd.DataFrame, 
                            timestamp: pd.Timestamp, timeframe: str) -> Dict:
        """Get signal for specific timeframe"""
        pass
    
    def _combine_timeframe_signals(self, signals: Dict) -> Dict:
        """Combine signals from multiple timeframes"""
        # Default implementation - can be overridden
        combined = {
            'action': 'hold',
            'strength': 0.0,
            'timeframe_signals': signals,
            'primary_timeframe': None,
            'confirmation_count': 0
        }
        
        # Count confirmations across timeframes
        buy_signals = sum(1 for s in signals.values() if s.get('action') == 'buy')
        sell_signals = sum(1 for s in signals.values() if s.get('action') == 'sell')
        
        combined['confirmation_count'] = max(buy_signals, sell_signals)
        
        # Determine primary action based on longer timeframes having more weight
        timeframe_weights = {'1m': 1, '5m': 2, '15m': 3, '30m': 4, '1h': 5, '4h': 6, '1d': 7}
        
        weighted_score = 0
        total_weight = 0
        
        for tf, signal in signals.items():
            weight = timeframe_weights.get(tf, 1)
            if signal.get('action') == 'buy':
                weighted_score += weight * signal.get('strength', 0)
            elif signal.get('action') == 'sell':
                weighted_score -= weight * signal.get('strength', 0)
            total_weight += weight
        
        if total_weight > 0:
            combined['strength'] = abs(weighted_score / total_weight)
            
            if weighted_score > 0.3:
                combined['action'] = 'buy'
            elif weighted_score < -0.3:
                combined['action'] = 'sell'
        
        return combined

class TrendFollowingStrategy(BaseStrategy):
    """Trend following strategy using multiple indicators"""
    
    def __init__(self, timeframes: List[str] = ['1h', '4h', '1d']):
        indicators_config = {
            'trend': {
                'SMA': [20, 50, 200],
                'EMA': [12, 26, 50],
                'MACD': {'fast': 12, 'slow': 26, 'signal': 9},
                'ADX': 14
            },
            'momentum': {
                'RSI': [14],
                'Stochastic': {'k_period': 14, 'd_period': 3}
            },
            'volatility': {
                'Bollinger_Bands': {'period': 20, 'std': 2},
                'ATR': 14
            }
        }
        super().__init__("Trend Following", timeframes, indicators_config)
    
    def generate_signals(self, symbol: str) -> pd.DataFrame:
        """Generate trend following signals"""
        if symbol not in self.indicators:
            return pd.DataFrame()
        
        # Use primary timeframe (usually the longest)
        primary_tf = self.timeframes[-1]
        if primary_tf not in self.indicators[symbol]:
            return pd.DataFrame()
        
        indicators = self.indicators[symbol][primary_tf]
        signals = pd.DataFrame(index=indicators.index)
        
        # Trend direction
        signals['trend_direction'] = self._identify_trend_direction(indicators)
        
        # Entry signals
        signals['buy_signal'] = self._get_buy_signals(indicators)
        signals['sell_signal'] = self._get_sell_signals(indicators)
        
        # Signal strength
        signals['signal_strength'] = self._calculate_signal_strength(indicators)
        
        return signals
    
    def _get_timeframe_signal(self, indicators: pd.DataFrame, 
                            timestamp: pd.Timestamp, timeframe: str) -> Dict:
        """Get trend following signal for specific timeframe"""
        try:
            if timestamp not in indicators.index:
                # Find closest timestamp
                closest_idx = indicators.index.get_indexer([timestamp], method='nearest')[0]
                if closest_idx >= 0:
                    row = indicators.iloc[closest_idx]
                else:
                    return {'action': 'hold', 'strength': 0.0}
            else:
                row = indicators.loc[timestamp]
            
            signal = {'action': 'hold', 'strength': 0.0, 'timeframe': timeframe}
            
            # Trend direction check
            if 'SMA_20' in row and 'SMA_50' in row:
                trend_up = row['SMA_20'] > row['SMA_50']
                
                # MACD confirmation
                macd_bullish = False
                if 'MACD' in row and 'MACD_Signal' in row:
                    macd_bullish = row['MACD'] > row['MACD_Signal']
                
                # RSI check
                rsi_ok = True
                if 'RSI_14' in row:
                    rsi_ok = 30 < row['RSI_14'] < 70
                
                # ADX strength check
                strong_trend = True
                if 'ADX' in row:
                    strong_trend = row['ADX'] > 25
                
                if trend_up and macd_bullish and rsi_ok and strong_trend:
                    signal['action'] = 'buy'
                    signal['strength'] = min(1.0, (row.get('ADX', 25) / 50))
                elif not trend_up and not macd_bullish and rsi_ok and strong_trend:
                    signal['action'] = 'sell'
                    signal['strength'] = min(1.0, (row.get('ADX', 25) / 50))
            
            return signal
            
        except Exception as e:
            return {'action': 'hold', 'strength': 0.0, 'error': str(e)}
    
    def _identify_trend_direction(self, indicators: pd.DataFrame) -> pd.Series:
        """Identify overall trend direction"""
        trend = pd.Series(0, index=indicators.index)  # 1=up, -1=down, 0=sideways
        
        if 'SMA_20' in indicators.columns and 'SMA_50' in indicators.columns:
            trend = np.where(indicators['SMA_20'] > indicators['SMA_50'], 1, -1)
        
        return trend
    
    def _get_buy_signals(self, indicators: pd.DataFrame) -> pd.Series:
        """Generate buy signals"""
        buy_signals = pd.Series(False, index=indicators.index)
        
        conditions = []
        
        # Golden cross
        if 'SMA_20' in indicators.columns and 'SMA_50' in indicators.columns:
            golden_cross = (
                (indicators['SMA_20'] > indicators['SMA_50']) &
                (indicators['SMA_20'].shift(1) <= indicators['SMA_50'].shift(1))
            )
            conditions.append(golden_cross)
        
        # MACD bullish cross
        if 'MACD' in indicators.columns and 'MACD_Signal' in indicators.columns:
            macd_cross = (
                (indicators['MACD'] > indicators['MACD_Signal']) &
                (indicators['MACD'].shift(1) <= indicators['MACD_Signal'].shift(1))
            )
            conditions.append(macd_cross)
        
        # RSI oversold recovery
        if 'RSI_14' in indicators.columns:
            rsi_recovery = (
                (indicators['RSI_14'] > 30) &
                (indicators['RSI_14'].shift(1) <= 30)
            )
            conditions.append(rsi_recovery)
        
        # Combine conditions
        if conditions:
            buy_signals = pd.concat(conditions, axis=1).any(axis=1)
        
        return buy_signals
    
    def _get_sell_signals(self, indicators: pd.DataFrame) -> pd.Series:
        """Generate sell signals"""
        sell_signals = pd.Series(False, index=indicators.index)
        
        conditions = []
        
        # Death cross
        if 'SMA_20' in indicators.columns and 'SMA_50' in indicators.columns:
            death_cross = (
                (indicators['SMA_20'] < indicators['SMA_50']) &
                (indicators['SMA_20'].shift(1) >= indicators['SMA_50'].shift(1))
            )
            conditions.append(death_cross)
        
        # MACD bearish cross
        if 'MACD' in indicators.columns and 'MACD_Signal' in indicators.columns:
            macd_cross = (
                (indicators['MACD'] < indicators['MACD_Signal']) &
                (indicators['MACD'].shift(1) >= indicators['MACD_Signal'].shift(1))
            )
            conditions.append(macd_cross)
        
        # RSI overbought decline
        if 'RSI_14' in indicators.columns:
            rsi_decline = (
                (indicators['RSI_14'] < 70) &
                (indicators['RSI_14'].shift(1) >= 70)
            )
            conditions.append(rsi_decline)
        
        # Combine conditions
        if conditions:
            sell_signals = pd.concat(conditions, axis=1).any(axis=1)
        
        return sell_signals
    
    def _calculate_signal_strength(self, indicators: pd.DataFrame) -> pd.Series:
        """Calculate signal strength (0-1)"""
        strength = pd.Series(0.0, index=indicators.index)
        
        factors = []
        
        # ADX strength
        if 'ADX' in indicators.columns:
            adx_strength = np.clip(indicators['ADX'] / 50, 0, 1)
            factors.append(adx_strength)
        
        # MACD histogram strength
        if 'MACD_Histogram' in indicators.columns:
            macd_strength = np.abs(indicators['MACD_Histogram']) / indicators['MACD_Histogram'].rolling(20).std()
            macd_strength = np.clip(macd_strength / 2, 0, 1)
            factors.append(macd_strength)
        
        # RSI distance from extreme
        if 'RSI_14' in indicators.columns:
            rsi_strength = 1 - np.abs(indicators['RSI_14'] - 50) / 50
            factors.append(rsi_strength)
        
        if factors:
            strength = pd.concat(factors, axis=1).mean(axis=1)
        
        return strength
    
    def calculate_position_size(self, signal: Dict, portfolio_value: float) -> float:
        """Calculate position size based on Kelly Criterion and signal strength"""
        if signal.get('action') == 'hold':
            return 0.0
        
        base_position = 0.05  # 5% base position
        signal_strength = signal.get('strength', 0.5)
        confirmation_count = signal.get('confirmation_count', 1)
        
        # Adjust based on signal strength and confirmations
        position_multiplier = signal_strength * (1 + confirmation_count * 0.2)
        position_size = base_position * position_multiplier
        
        # Cap at 20% of portfolio
        max_position = 0.2
        position_size = min(position_size, max_position)
        
        return position_size * portfolio_value

class MeanReversionStrategy(BaseStrategy):
    """Mean reversion strategy for ranging markets"""
    
    def __init__(self, timeframes: List[str] = ['15m', '1h', '4h']):
        indicators_config = {
            'momentum': {
                'RSI': [14, 21],
                'Stochastic': {'k_period': 14, 'd_period': 3},
                'Williams_R': 14
            },
            'volatility': {
                'Bollinger_Bands': {'period': 20, 'std': 2},
                'Keltner_Channel': {'period': 20, 'atr_period': 10}
            },
            'trend': {
                'SMA': [20, 50],
                'ADX': 14
            }
        }
        super().__init__("Mean Reversion", timeframes, indicators_config)
    
    def generate_signals(self, symbol: str) -> pd.DataFrame:
        """Generate mean reversion signals"""
        if symbol not in self.indicators:
            return pd.DataFrame()
        
        primary_tf = self.timeframes[0]  # Use shortest timeframe for mean reversion
        if primary_tf not in self.indicators[symbol]:
            return pd.DataFrame()
        
        indicators = self.indicators[symbol][primary_tf]
        signals = pd.DataFrame(index=indicators.index)
        
        # Identify ranging market
        signals['ranging_market'] = self._identify_ranging_market(indicators)
        
        # Oversold/Overbought conditions
        signals['oversold'] = self._get_oversold_conditions(indicators)
        signals['overbought'] = self._get_overbought_conditions(indicators)
        
        # Entry signals
        signals['buy_signal'] = signals['ranging_market'] & signals['oversold']
        signals['sell_signal'] = signals['ranging_market'] & signals['overbought']
        
        return signals
    
    def _get_timeframe_signal(self, indicators: pd.DataFrame, 
                            timestamp: pd.Timestamp, timeframe: str) -> Dict:
        """Get mean reversion signal for specific timeframe"""
        try:
            if timestamp not in indicators.index:
                closest_idx = indicators.index.get_indexer([timestamp], method='nearest')[0]
                if closest_idx >= 0:
                    row = indicators.iloc[closest_idx]
                else:
                    return {'action': 'hold', 'strength': 0.0}
            else:
                row = indicators.loc[timestamp]
            
            signal = {'action': 'hold', 'strength': 0.0, 'timeframe': timeframe}
            
            # Check for ranging market (low ADX)
            ranging = True
            if 'ADX' in row:
                ranging = row['ADX'] < 25
            
            if not ranging:
                return signal
            
            # Check for oversold conditions
            oversold_count = 0
            overbought_count = 0
            
            if 'RSI_14' in row:
                if row['RSI_14'] < 30:
                    oversold_count += 1
                elif row['RSI_14'] > 70:
                    overbought_count += 1
            
            if 'Williams_R' in row:
                if row['Williams_R'] < -80:
                    oversold_count += 1
                elif row['Williams_R'] > -20:
                    overbought_count += 1
            
            if 'BB_Percent' in row:
                if row['BB_Percent'] < 0:
                    oversold_count += 1
                elif row['BB_Percent'] > 1:
                    overbought_count += 1
            
            # Generate signals
            if oversold_count >= 2:
                signal['action'] = 'buy'
                signal['strength'] = min(1.0, oversold_count / 3)
            elif overbought_count >= 2:
                signal['action'] = 'sell'
                signal['strength'] = min(1.0, overbought_count / 3)
            
            return signal
            
        except Exception as e:
            return {'action': 'hold', 'strength': 0.0, 'error': str(e)}
    
    def _identify_ranging_market(self, indicators: pd.DataFrame) -> pd.Series:
        """Identify ranging market conditions"""
        ranging = pd.Series(True, index=indicators.index)
        
        # Low ADX indicates ranging market
        if 'ADX' in indicators.columns:
            ranging = indicators['ADX'] < 25
        
        return ranging
    
    def _get_oversold_conditions(self, indicators: pd.DataFrame) -> pd.Series:
        """Get oversold conditions"""
        conditions = []
        
        if 'RSI_14' in indicators.columns:
            conditions.append(indicators['RSI_14'] < 30)
        
        if 'Williams_R' in indicators.columns:
            conditions.append(indicators['Williams_R'] < -80)
        
        if 'BB_Percent' in indicators.columns:
            conditions.append(indicators['BB_Percent'] < 0)
        
        if conditions:
            return pd.concat(conditions, axis=1).sum(axis=1) >= 2
        
        return pd.Series(False, index=indicators.index)
    
    def _get_overbought_conditions(self, indicators: pd.DataFrame) -> pd.Series:
        """Get overbought conditions"""
        conditions = []
        
        if 'RSI_14' in indicators.columns:
            conditions.append(indicators['RSI_14'] > 70)
        
        if 'Williams_R' in indicators.columns:
            conditions.append(indicators['Williams_R'] > -20)
        
        if 'BB_Percent' in indicators.columns:
            conditions.append(indicators['BB_Percent'] > 1)
        
        if conditions:
            return pd.concat(conditions, axis=1).sum(axis=1) >= 2
        
        return pd.Series(False, index=indicators.index)
    
    def calculate_position_size(self, signal: Dict, portfolio_value: float) -> float:
        """Calculate position size for mean reversion"""
        if signal.get('action') == 'hold':
            return 0.0
        
        base_position = 0.03  # 3% base position (smaller for mean reversion)
        signal_strength = signal.get('strength', 0.5)
        
        position_size = base_position * signal_strength
        max_position = 0.15  # Max 15% for mean reversion
        
        return min(position_size, max_position) * portfolio_value

class BreakoutStrategy(BaseStrategy):
    """Breakout strategy for volatile markets"""
    
    def __init__(self, timeframes: List[str] = ['30m', '1h', '4h']):
        indicators_config = {
            'volatility': {
                'Bollinger_Bands': {'period': 20, 'std': 2},
                'ATR': 14,
                'Donchian_Channel': 20
            },
            'volume': {
                'OBV': True,
                'Volume_SMA': [20],
                'VWAP': True
            },
            'momentum': {
                'RSI': [14]
            }
        }
        super().__init__("Breakout", timeframes, indicators_config)
    
    def generate_signals(self, symbol: str) -> pd.DataFrame:
        """Generate breakout signals"""
        if symbol not in self.indicators:
            return pd.DataFrame()
        
        primary_tf = self.timeframes[1]  # Use middle timeframe
        if primary_tf not in self.indicators[symbol]:
            return pd.DataFrame()
        
        indicators = self.indicators[symbol][primary_tf]
        signals = pd.DataFrame(index=indicators.index)
        
        # Identify consolidation periods
        signals['consolidation'] = self._identify_consolidation(indicators)
        
        # Breakout signals
        signals['breakout_up'] = self._get_upside_breakouts(indicators)
        signals['breakout_down'] = self._get_downside_breakouts(indicators)
        
        # Volume confirmation
        signals['volume_confirmed'] = self._check_volume_confirmation(indicators)
        
        # Final signals
        signals['buy_signal'] = (signals['consolidation'].shift(1) & 
                               signals['breakout_up'] & 
                               signals['volume_confirmed'])
        signals['sell_signal'] = (signals['consolidation'].shift(1) & 
                                signals['breakout_down'] & 
                                signals['volume_confirmed'])
        
        return signals
    
    def _get_timeframe_signal(self, indicators: pd.DataFrame, 
                            timestamp: pd.Timestamp, timeframe: str) -> Dict:
        """Get breakout signal for specific timeframe"""
        try:
            if timestamp not in indicators.index:
                closest_idx = indicators.index.get_indexer([timestamp], method='nearest')[0]
                if closest_idx >= 0:
                    row = indicators.iloc[closest_idx]
                    prev_row = indicators.iloc[max(0, closest_idx-1)]
                else:
                    return {'action': 'hold', 'strength': 0.0}
            else:
                row = indicators.loc[timestamp]
                prev_idx = indicators.index.get_loc(timestamp)
                prev_row = indicators.iloc[max(0, prev_idx-1)]
            
            signal = {'action': 'hold', 'strength': 0.0, 'timeframe': timeframe}
            
            # Check for breakout
            breakout_up = False
            breakout_down = False
            
            # Bollinger Bands breakout
            if 'BB_Upper' in row and 'BB_Lower' in row:
                if row['close'] > row['BB_Upper'] and prev_row['close'] <= prev_row['BB_Upper']:
                    breakout_up = True
                elif row['close'] < row['BB_Lower'] and prev_row['close'] >= prev_row['BB_Lower']:
                    breakout_down = True
            
            # Donchian Channel breakout
            if 'DC_Upper' in row and 'DC_Lower' in row:
                if row['close'] > row['DC_Upper']:
                    breakout_up = True
                elif row['close'] < row['DC_Lower']:
                    breakout_down = True
            
            # Volume confirmation
            volume_confirmed = True
            if 'Volume_SMA_20' in row:
                volume_confirmed = row['volume'] > row['Volume_SMA_20'] * 1.5
            
            # ATR for volatility expansion
            volatility_expansion = True
            if 'ATR' in row:
                atr_ma = indicators['ATR'].rolling(20).mean()
                if timestamp in atr_ma.index:
                    volatility_expansion = row['ATR'] > atr_ma.loc[timestamp] * 1.2
            
            # Generate signals
            if breakout_up and volume_confirmed and volatility_expansion:
                signal['action'] = 'buy'
                signal['strength'] = 0.8
            elif breakout_down and volume_confirmed and volatility_expansion:
                signal['action'] = 'sell'
                signal['strength'] = 0.8
            
            return signal
            
        except Exception as e:
            return {'action': 'hold', 'strength': 0.0, 'error': str(e)}
    
    def _identify_consolidation(self, indicators: pd.DataFrame) -> pd.Series:
        """Identify consolidation periods"""
        consolidation = pd.Series(False, index=indicators.index)
        
        if 'ATR' in indicators.columns:
            # Low volatility indicates consolidation
            atr_ma = indicators['ATR'].rolling(20).mean()
            consolidation = indicators['ATR'] < atr_ma * 0.8
        
        return consolidation
    
    def _get_upside_breakouts(self, indicators: pd.DataFrame) -> pd.Series:
        """Get upside breakout signals"""
        breakouts = pd.Series(False, index=indicators.index)
        
        conditions = []
        
        # Bollinger Bands upper breakout
        if 'BB_Upper' in indicators.columns:
            bb_breakout = (indicators['close'] > indicators['BB_Upper']) & \
                         (indicators['close'].shift(1) <= indicators['BB_Upper'].shift(1))
            conditions.append(bb_breakout)
        
        # Donchian Channel upper breakout
        if 'DC_Upper' in indicators.columns:
            dc_breakout = indicators['close'] > indicators['DC_Upper']
            conditions.append(dc_breakout)
        
        if conditions:
            breakouts = pd.concat(conditions, axis=1).any(axis=1)
        
        return breakouts
    
    def _get_downside_breakouts(self, indicators: pd.DataFrame) -> pd.Series:
        """Get downside breakout signals"""
        breakouts = pd.Series(False, index=indicators.index)
        
        conditions = []
        
        # Bollinger Bands lower breakout
        if 'BB_Lower' in indicators.columns:
            bb_breakout = (indicators['close'] < indicators['BB_Lower']) & \
                         (indicators['close'].shift(1) >= indicators['BB_Lower'].shift(1))
            conditions.append(bb_breakout)
        
        # Donchian Channel lower breakout
        if 'DC_Lower' in indicators.columns:
            dc_breakout = indicators['close'] < indicators['DC_Lower']
            conditions.append(dc_breakout)
        
        if conditions:
            breakouts = pd.concat(conditions, axis=1).any(axis=1)
        
        return breakouts
    
    def _check_volume_confirmation(self, indicators: pd.DataFrame) -> pd.Series:
        """Check for volume confirmation"""
        confirmed = pd.Series(True, index=indicators.index)
        
        if 'Volume_SMA_20' in indicators.columns:
            confirmed = indicators['volume'] > indicators['Volume_SMA_20'] * 1.5
        
        return confirmed
    
    def calculate_position_size(self, signal: Dict, portfolio_value: float) -> float:
        """Calculate position size for breakout"""
        if signal.get('action') == 'hold':
            return 0.0
        
        base_position = 0.08  # 8% base position (larger for breakouts)
        signal_strength = signal.get('strength', 0.5)
        
        position_size = base_position * signal_strength
        max_position = 0.25  # Max 25% for breakouts
        
        return min(position_size, max_position) * portfolio_value

class StrategyManager:
    """Manages multiple trading strategies"""
    
    def __init__(self):
        self.strategies = {}
        self.active_strategies = []
        
    def add_strategy(self, strategy: BaseStrategy):
        """Add a strategy to the manager"""
        self.strategies[strategy.name] = strategy
        
    def activate_strategy(self, strategy_name: str):
        """Activate a strategy"""
        if strategy_name in self.strategies:
            if strategy_name not in self.active_strategies:
                self.active_strategies.append(strategy_name)
        
    def get_combined_signals(self, symbol: str, timestamp: pd.Timestamp) -> Dict:
        """Get combined signals from all active strategies"""
        strategy_signals = {}
        
        for strategy_name in self.active_strategies:
            strategy = self.strategies[strategy_name]
            signal = strategy.get_multi_timeframe_signal(symbol, timestamp)
            strategy_signals[strategy_name] = signal
        
        # Combine strategy signals
        combined_signal = self._combine_strategy_signals(strategy_signals)
        return combined_signal
    
    def _combine_strategy_signals(self, strategy_signals: Dict) -> Dict:
        """Combine signals from multiple strategies"""
        if not strategy_signals:
            return {'action': 'hold', 'strength': 0.0}
        
        buy_signals = []
        sell_signals = []
        
        for strategy_name, signal in strategy_signals.items():
            if signal.get('action') == 'buy':
                buy_signals.append(signal.get('strength', 0))
            elif signal.get('action') == 'sell':
                sell_signals.append(signal.get('strength', 0))
        
        # Determine final action
        avg_buy_strength = np.mean(buy_signals) if buy_signals else 0
        avg_sell_strength = np.mean(sell_signals) if sell_signals else 0
        
        combined = {
            'action': 'hold',
            'strength': 0.0,
            'strategy_signals': strategy_signals,
            'consensus': len(buy_signals) - len(sell_signals)
        }
        
        if avg_buy_strength > avg_sell_strength and avg_buy_strength > 0.4:
            combined['action'] = 'buy'
            combined['strength'] = avg_buy_strength
        elif avg_sell_strength > avg_buy_strength and avg_sell_strength > 0.4:
            combined['action'] = 'sell'
            combined['strength'] = avg_sell_strength
        
        return combined

def test_strategies():
    """Test the strategy framework"""
    # Create sample data
    dates = pd.date_range('2023-01-01', periods=1000, freq='1H')
    np.random.seed(42)
    
    returns = np.random.normal(0, 0.02, 1000)
    price = 100 * np.exp(np.cumsum(returns))
    
    data = pd.DataFrame({
        'open': price * (1 + np.random.normal(0, 0.001, 1000)),
        'high': price * (1 + np.abs(np.random.normal(0, 0.01, 1000))),
        'low': price * (1 - np.abs(np.random.normal(0, 0.01, 1000))),
        'close': price,
        'volume': np.random.exponential(1000, 1000)
    }, index=dates)
    
    # Test strategies
    manager = StrategyManager()
    
    # Add strategies
    trend_strategy = TrendFollowingStrategy(['1h', '4h'])
    mean_reversion = MeanReversionStrategy(['15m', '1h'])
    breakout_strategy = BreakoutStrategy(['30m', '1h'])
    
    manager.add_strategy(trend_strategy)
    manager.add_strategy(mean_reversion)
    manager.add_strategy(breakout_strategy)
    
    # Activate strategies
    manager.activate_strategy("Trend Following")
    manager.activate_strategy("Mean Reversion")
    manager.activate_strategy("Breakout")
    
    # Add data to strategies
    symbol = "BTC/USDT"
    for strategy_name, strategy in manager.strategies.items():
        for timeframe in strategy.timeframes:
            strategy.add_data(symbol, timeframe, data)
    
    # Test signal generation
    test_timestamp = data.index[500]
    combined_signal = manager.get_combined_signals(symbol, test_timestamp)
    
    print(f"Combined signal at {test_timestamp}:")
    print(f"Action: {combined_signal['action']}")
    print(f"Strength: {combined_signal['strength']:.3f}")
    print(f"Consensus: {combined_signal['consensus']}")
    
    return manager

if __name__ == "__main__":
    test_strategies()