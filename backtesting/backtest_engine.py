"""
Comprehensive Backtesting Engine for Cryptocurrency Trading Strategies
Supports multiple strategies, timeframes, and detailed performance analytics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import json
import os
import warnings
warnings.filterwarnings('ignore')

from strategies.strategy_framework import StrategyManager, BaseStrategy
from data.crypto_data_collector import CryptoDataCollector

class Portfolio:
    """Portfolio management for backtesting"""
    
    def __init__(self, initial_capital: float = 10000, commission: float = 0.001):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.commission = commission
        self.positions = {}  # {symbol: {'quantity': float, 'avg_price': float}}
        self.trade_history = []
        self.portfolio_history = []
        self.timestamp = None
        
    def get_portfolio_value(self, prices: Dict[str, float]) -> float:
        """Calculate total portfolio value"""
        total_value = self.cash
        
        for symbol, position in self.positions.items():
            if symbol in prices:
                total_value += position['quantity'] * prices[symbol]
        
        return total_value
    
    def get_position_value(self, symbol: str, price: float) -> float:
        """Get value of specific position"""
        if symbol in self.positions:
            return self.positions[symbol]['quantity'] * price
        return 0.0
    
    def execute_trade(self, symbol: str, action: str, quantity: float, 
                     price: float, timestamp: pd.Timestamp) -> bool:
        """Execute a trade"""
        try:
            trade_value = quantity * price
            commission_cost = trade_value * self.commission
            
            if action == 'buy':
                total_cost = trade_value + commission_cost
                
                if total_cost > self.cash:
                    return False  # Insufficient funds
                
                # Update cash
                self.cash -= total_cost
                
                # Update position
                if symbol in self.positions:
                    old_quantity = self.positions[symbol]['quantity']
                    old_avg_price = self.positions[symbol]['avg_price']
                    new_quantity = old_quantity + quantity
                    new_avg_price = ((old_quantity * old_avg_price) + (quantity * price)) / new_quantity
                    
                    self.positions[symbol] = {
                        'quantity': new_quantity,
                        'avg_price': new_avg_price
                    }
                else:
                    self.positions[symbol] = {
                        'quantity': quantity,
                        'avg_price': price
                    }
                
            elif action == 'sell':
                if symbol not in self.positions or self.positions[symbol]['quantity'] < quantity:
                    return False  # Insufficient position
                
                # Update cash
                net_proceeds = trade_value - commission_cost
                self.cash += net_proceeds
                
                # Update position
                self.positions[symbol]['quantity'] -= quantity
                
                if self.positions[symbol]['quantity'] <= 0:
                    del self.positions[symbol]
            
            # Record trade
            trade_record = {
                'timestamp': timestamp,
                'symbol': symbol,
                'action': action,
                'quantity': quantity,
                'price': price,
                'value': trade_value,
                'commission': commission_cost,
                'cash_after': self.cash
            }
            self.trade_history.append(trade_record)
            
            return True
            
        except Exception as e:
            print(f"Error executing trade: {e}")
            return False
    
    def record_portfolio_state(self, timestamp: pd.Timestamp, prices: Dict[str, float]):
        """Record current portfolio state"""
        portfolio_value = self.get_portfolio_value(prices)
        
        position_values = {}
        for symbol in prices.keys():
            position_values[symbol] = self.get_position_value(symbol, prices[symbol])
        
        state = {
            'timestamp': timestamp,
            'total_value': portfolio_value,
            'cash': self.cash,
            'positions_value': sum(position_values.values()),
            'positions': position_values.copy(),
            'returns': (portfolio_value - self.initial_capital) / self.initial_capital
        }
        
        self.portfolio_history.append(state)

class BacktestEngine:
    """Main backtesting engine"""
    
    def __init__(self, initial_capital: float = 10000, commission: float = 0.001):
        self.initial_capital = initial_capital
        self.commission = commission
        self.data_collector = CryptoDataCollector()
        self.results = {}
        
    def run_backtest(self, strategy_manager: StrategyManager, symbols: List[str], 
                    timeframes: List[str], start_date: str, end_date: str,
                    rebalance_frequency: str = 'daily') -> Dict:
        """Run comprehensive backtest"""
        
        print(f"🚀 Starting backtest: {start_date} to {end_date}")
        print(f"📊 Symbols: {len(symbols)} | Timeframes: {timeframes}")
        print(f"💰 Initial Capital: ${self.initial_capital:,.2f}")
        
        # Initialize portfolio
        portfolio = Portfolio(self.initial_capital, self.commission)
        
        # Collect and prepare data
        print("📈 Collecting historical data...")
        market_data = self._prepare_market_data(symbols, timeframes, start_date, end_date)
        
        if not market_data:
            print("❌ No market data available")
            return {}
        
        # Add data to strategies
        print("🎯 Initializing strategies...")
        self._add_data_to_strategies(strategy_manager, market_data)
        
        # Generate trading timestamps
        trading_timestamps = self._generate_trading_timestamps(
            market_data, start_date, end_date, rebalance_frequency
        )
        
        print(f"⏰ Trading sessions: {len(trading_timestamps)}")
        
        # Main backtest loop
        print("🔄 Running backtest simulation...")
        for i, timestamp in enumerate(trading_timestamps):
            if i % 100 == 0:
                progress = (i / len(trading_timestamps)) * 100
                print(f"Progress: {progress:.1f}% - {timestamp}")
            
            # Get current prices
            current_prices = self._get_current_prices(market_data, timestamp)
            
            if not current_prices:
                continue
            
            # Generate signals for all symbols
            signals = {}
            for symbol in symbols:
                try:
                    signal = strategy_manager.get_combined_signals(symbol, timestamp)
                    signals[symbol] = signal
                except Exception as e:
                    print(f"Error generating signal for {symbol}: {e}")
                    continue
            
            # Execute trades based on signals
            self._execute_portfolio_rebalancing(portfolio, signals, current_prices, timestamp)
            
            # Record portfolio state
            portfolio.record_portfolio_state(timestamp, current_prices)
        
        print("✅ Backtest completed!")
        
        # Calculate performance metrics
        print("📊 Calculating performance metrics...")
        performance_metrics = self._calculate_performance_metrics(portfolio, market_data)
        
        # Generate results
        results = {
            'backtest_info': {
                'start_date': start_date,
                'end_date': end_date,
                'symbols': symbols,
                'timeframes': timeframes,
                'initial_capital': self.initial_capital,
                'commission': self.commission,
                'rebalance_frequency': rebalance_frequency
            },
            'portfolio_history': portfolio.portfolio_history,
            'trade_history': portfolio.trade_history,
            'performance_metrics': performance_metrics,
            'final_portfolio_value': portfolio.get_portfolio_value(current_prices),
            'total_return': performance_metrics.get('total_return', 0),
            'annual_return': performance_metrics.get('annual_return', 0),
            'sharpe_ratio': performance_metrics.get('sharpe_ratio', 0),
            'max_drawdown': performance_metrics.get('max_drawdown', 0)
        }
        
        return results
    
    def _prepare_market_data(self, symbols: List[str], timeframes: List[str], 
                           start_date: str, end_date: str) -> Dict:
        """Prepare market data for all symbols and timeframes"""
        market_data = {}
        
        for symbol in symbols:
            market_data[symbol] = {}
            
            for timeframe in timeframes:
                try:
                    # Try to load existing data first
                    data = self.data_collector.load_data(symbol, timeframe)
                    
                    if data.empty:
                        # Fetch new data
                        print(f"Fetching {symbol} {timeframe}...")
                        data = self.data_collector.fetch_ohlcv_data(
                            symbol, timeframe, start_date, end_date
                        )
                        
                        if not data.empty:
                            self.data_collector.save_data(data, symbol, timeframe)
                    
                    # Filter data to date range
                    start_ts = pd.to_datetime(start_date)
                    end_ts = pd.to_datetime(end_date)
                    data = data[(data.index >= start_ts) & (data.index <= end_ts)]
                    
                    if not data.empty:
                        market_data[symbol][timeframe] = data
                        print(f"✅ {symbol} {timeframe}: {len(data)} records")
                    else:
                        print(f"❌ No data for {symbol} {timeframe}")
                        
                except Exception as e:
                    print(f"Error loading {symbol} {timeframe}: {e}")
                    continue
        
        return market_data
    
    def _add_data_to_strategies(self, strategy_manager: StrategyManager, market_data: Dict):
        """Add market data to all strategies"""
        for symbol, symbol_data in market_data.items():
            for timeframe, data in symbol_data.items():
                for strategy_name, strategy in strategy_manager.strategies.items():
                    if timeframe in strategy.timeframes:
                        strategy.add_data(symbol, timeframe, data)
    
    def _generate_trading_timestamps(self, market_data: Dict, start_date: str, 
                                   end_date: str, frequency: str) -> List[pd.Timestamp]:
        """Generate timestamps for trading decisions"""
        start_ts = pd.to_datetime(start_date)
        end_ts = pd.to_datetime(end_date)
        
        if frequency == 'daily':
            timestamps = pd.date_range(start=start_ts, end=end_ts, freq='D')
        elif frequency == 'hourly':
            timestamps = pd.date_range(start=start_ts, end=end_ts, freq='H')
        else:
            timestamps = pd.date_range(start=start_ts, end=end_ts, freq='D')
        
        return timestamps.tolist()
    
    def _get_current_prices(self, market_data: Dict, timestamp: pd.Timestamp) -> Dict[str, float]:
        """Get current prices for all symbols"""
        prices = {}
        
        for symbol, symbol_data in market_data.items():
            # Use 1h timeframe for pricing if available, otherwise use any available
            for timeframe in ['1h', '4h', '1d']:
                if timeframe in symbol_data:
                    data = symbol_data[timeframe]
                    
                    # Find closest timestamp
                    try:
                        if timestamp in data.index:
                            prices[symbol] = data.loc[timestamp, 'close']
                        else:
                            # Find nearest timestamp
                            nearest_idx = data.index.get_indexer([timestamp], method='nearest')[0]
                            if nearest_idx >= 0 and nearest_idx < len(data):
                                prices[symbol] = data.iloc[nearest_idx]['close']
                        break
                    except:
                        continue
        
        return prices
    
    def _execute_portfolio_rebalancing(self, portfolio: Portfolio, signals: Dict, 
                                     current_prices: Dict, timestamp: pd.Timestamp):
        """Execute portfolio rebalancing based on signals"""
        portfolio_value = portfolio.get_portfolio_value(current_prices)
        
        # Calculate target allocations
        target_allocations = self._calculate_target_allocations(signals, portfolio_value)
        
        # Execute trades to reach target allocations
        for symbol, target_allocation in target_allocations.items():
            if symbol not in current_prices:
                continue
            
            current_price = current_prices[symbol]
            target_value = target_allocation * portfolio_value
            current_value = portfolio.get_position_value(symbol, current_price)
            
            value_diff = target_value - current_value
            
            # Execute trade if difference is significant
            if abs(value_diff) > portfolio_value * 0.01:  # 1% threshold
                if value_diff > 0:
                    # Buy more
                    quantity = value_diff / current_price
                    portfolio.execute_trade(symbol, 'buy', quantity, current_price, timestamp)
                else:
                    # Sell some
                    quantity = abs(value_diff) / current_price
                    portfolio.execute_trade(symbol, 'sell', quantity, current_price, timestamp)
    
    def _calculate_target_allocations(self, signals: Dict, portfolio_value: float) -> Dict[str, float]:
        """Calculate target allocations based on signals"""
        allocations = {}
        total_signal_strength = 0
        
        # Calculate total signal strength for normalization
        for symbol, signal in signals.items():
            if signal.get('action') in ['buy', 'sell']:
                strength = signal.get('strength', 0)
                if signal.get('action') == 'buy':
                    total_signal_strength += strength
        
        # Assign allocations
        for symbol, signal in signals.items():
            if signal.get('action') == 'buy' and total_signal_strength > 0:
                strength = signal.get('strength', 0)
                allocation = (strength / total_signal_strength) * 0.95  # Keep 5% cash
                allocations[symbol] = allocation
            else:
                allocations[symbol] = 0.0
        
        return allocations
    
    def _calculate_performance_metrics(self, portfolio: Portfolio, market_data: Dict) -> Dict:
        """Calculate comprehensive performance metrics"""
        if not portfolio.portfolio_history:
            return {}
        
        # Convert portfolio history to DataFrame
        df = pd.DataFrame(portfolio.portfolio_history)
        df.set_index('timestamp', inplace=True)
        
        # Calculate returns
        returns = df['total_value'].pct_change().dropna()
        
        # Calculate benchmark (buy and hold BTC)
        benchmark_returns = self._calculate_benchmark_returns(market_data, df.index)
        
        # Basic metrics
        total_return = (df['total_value'].iloc[-1] - df['total_value'].iloc[0]) / df['total_value'].iloc[0]
        days = (df.index[-1] - df.index[0]).days
        annual_return = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0
        
        # Risk metrics
        volatility = returns.std() * np.sqrt(365)  # Annualized
        sharpe_ratio = (annual_return - 0.02) / volatility if volatility > 0 else 0  # Assuming 2% risk-free rate
        
        # Drawdown analysis
        running_max = df['total_value'].expanding().max()
        drawdown = (df['total_value'] - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Calmar ratio
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # Win rate
        winning_trades = len([t for t in portfolio.trade_history 
                            if t['action'] == 'sell' and self._is_profitable_trade(t, portfolio.trade_history)])
        total_trades = len([t for t in portfolio.trade_history if t['action'] == 'sell'])
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # Profit factor
        winning_pnl = sum([self._calculate_trade_pnl(t, portfolio.trade_history) 
                          for t in portfolio.trade_history 
                          if t['action'] == 'sell' and self._is_profitable_trade(t, portfolio.trade_history)])
        losing_pnl = abs(sum([self._calculate_trade_pnl(t, portfolio.trade_history) 
                             for t in portfolio.trade_history 
                             if t['action'] == 'sell' and not self._is_profitable_trade(t, portfolio.trade_history)]))
        profit_factor = winning_pnl / losing_pnl if losing_pnl > 0 else float('inf')
        
        # Benchmark comparison
        benchmark_total_return = benchmark_returns.iloc[-1] if len(benchmark_returns) > 0 else 0
        alpha = total_return - benchmark_total_return
        
        # Beta calculation
        if len(benchmark_returns) > 1 and len(returns) > 1:
            aligned_returns = returns.reindex(benchmark_returns.index, method='nearest').dropna()
            aligned_benchmark = benchmark_returns.reindex(aligned_returns.index)
            
            if len(aligned_returns) > 1 and len(aligned_benchmark) > 1:
                covariance = np.cov(aligned_returns, aligned_benchmark)[0][1]
                benchmark_variance = np.var(aligned_benchmark)
                beta = covariance / benchmark_variance if benchmark_variance > 0 else 1
            else:
                beta = 1
        else:
            beta = 1
        
        metrics = {
            'total_return': total_return,
            'annual_return': annual_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'alpha': alpha,
            'beta': beta,
            'benchmark_return': benchmark_total_return,
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': total_trades - winning_trades
        }
        
        return metrics
    
    def _calculate_benchmark_returns(self, market_data: Dict, portfolio_index: pd.DatetimeIndex) -> pd.Series:
        """Calculate benchmark returns (BTC buy and hold)"""
        benchmark_symbol = 'BTC/USDT'
        
        if benchmark_symbol in market_data:
            # Use daily data for benchmark
            for timeframe in ['1d', '4h', '1h']:
                if timeframe in market_data[benchmark_symbol]:
                    btc_data = market_data[benchmark_symbol][timeframe]
                    
                    # Align with portfolio index
                    aligned_prices = btc_data['close'].reindex(portfolio_index, method='nearest')
                    returns = aligned_prices.pct_change().fillna(0).cumsum()
                    return returns
        
        # Fallback to zero returns if no BTC data
        return pd.Series(0, index=portfolio_index)
    
    def _is_profitable_trade(self, sell_trade: Dict, trade_history: List[Dict]) -> bool:
        """Check if a trade was profitable"""
        symbol = sell_trade['symbol']
        sell_timestamp = sell_trade['timestamp']
        
        # Find corresponding buy trade(s)
        buy_trades = [t for t in trade_history 
                     if t['symbol'] == symbol and t['action'] == 'buy' and t['timestamp'] < sell_timestamp]
        
        if not buy_trades:
            return False
        
        # Calculate average buy price
        total_quantity = sum(t['quantity'] for t in buy_trades)
        if total_quantity == 0:
            return False
        
        avg_buy_price = sum(t['price'] * t['quantity'] for t in buy_trades) / total_quantity
        
        return sell_trade['price'] > avg_buy_price
    
    def _calculate_trade_pnl(self, sell_trade: Dict, trade_history: List[Dict]) -> float:
        """Calculate P&L for a trade"""
        symbol = sell_trade['symbol']
        sell_timestamp = sell_trade['timestamp']
        
        # Find corresponding buy trade(s)
        buy_trades = [t for t in trade_history 
                     if t['symbol'] == symbol and t['action'] == 'buy' and t['timestamp'] < sell_timestamp]
        
        if not buy_trades:
            return 0
        
        # Calculate average buy price
        total_quantity = sum(t['quantity'] for t in buy_trades)
        if total_quantity == 0:
            return 0
        
        avg_buy_price = sum(t['price'] * t['quantity'] for t in buy_trades) / total_quantity
        
        pnl = (sell_trade['price'] - avg_buy_price) * sell_trade['quantity']
        return pnl

class BacktestAnalyzer:
    """Analyze and visualize backtest results"""
    
    def __init__(self, results: Dict):
        self.results = results
        
    def generate_report(self, save_path: str = None) -> Dict:
        """Generate comprehensive backtest report"""
        
        # Performance summary
        performance = self.results.get('performance_metrics', {})
        
        report = {
            'Executive Summary': {
                'Total Return': f"{performance.get('total_return', 0):.2%}",
                'Annual Return': f"{performance.get('annual_return', 0):.2%}",
                'Sharpe Ratio': f"{performance.get('sharpe_ratio', 0):.2f}",
                'Max Drawdown': f"{performance.get('max_drawdown', 0):.2%}",
                'Win Rate': f"{performance.get('win_rate', 0):.2%}",
                'Profit Factor': f"{performance.get('profit_factor', 0):.2f}"
            },
            'Trading Statistics': {
                'Total Trades': performance.get('total_trades', 0),
                'Winning Trades': performance.get('winning_trades', 0),
                'Losing Trades': performance.get('losing_trades', 0),
                'Alpha vs Benchmark': f"{performance.get('alpha', 0):.2%}",
                'Beta': f"{performance.get('beta', 1):.2f}"
            },
            'Risk Metrics': {
                'Volatility': f"{performance.get('volatility', 0):.2%}",
                'Calmar Ratio': f"{performance.get('calmar_ratio', 0):.2f}",
                'Benchmark Return': f"{performance.get('benchmark_return', 0):.2%}"
            }
        }
        
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
        
        return report
    
    def plot_performance(self, save_path: str = None):
        """Plot performance charts"""
        if not self.results.get('portfolio_history'):
            print("No portfolio history available for plotting")
            return
        
        # Create portfolio performance DataFrame
        df = pd.DataFrame(self.results['portfolio_history'])
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Backtest Performance Analysis', fontsize=16)
        
        # Portfolio value over time
        axes[0, 0].plot(df.index, df['total_value'], label='Portfolio Value', linewidth=2)
        axes[0, 0].axhline(y=self.results['backtest_info']['initial_capital'], 
                          color='red', linestyle='--', alpha=0.7, label='Initial Capital')
        axes[0, 0].set_title('Portfolio Value Over Time')
        axes[0, 0].set_ylabel('Value ($)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Drawdown
        running_max = df['total_value'].expanding().max()
        drawdown = (df['total_value'] - running_max) / running_max * 100
        axes[0, 1].fill_between(df.index, drawdown, 0, alpha=0.7, color='red')
        axes[0, 1].set_title('Drawdown (%)')
        axes[0, 1].set_ylabel('Drawdown (%)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Cash vs Positions
        axes[1, 0].plot(df.index, df['cash'], label='Cash', linewidth=2)
        axes[1, 0].plot(df.index, df['positions_value'], label='Positions Value', linewidth=2)
        axes[1, 0].set_title('Cash vs Positions Value')
        axes[1, 0].set_ylabel('Value ($)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Returns distribution
        returns = df['returns'].pct_change().dropna()
        axes[1, 1].hist(returns, bins=50, alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(returns.mean(), color='red', linestyle='--', 
                          label=f'Mean: {returns.mean():.4f}')
        axes[1, 1].set_title('Returns Distribution')
        axes[1, 1].set_xlabel('Returns')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def print_summary(self):
        """Print backtest summary"""
        print("🎯 BACKTEST RESULTS SUMMARY")
        print("=" * 50)
        
        info = self.results['backtest_info']
        metrics = self.results['performance_metrics']
        
        print(f"📅 Period: {info['start_date']} to {info['end_date']}")
        print(f"💰 Initial Capital: ${info['initial_capital']:,.2f}")
        print(f"🏁 Final Value: ${self.results['final_portfolio_value']:,.2f}")
        print(f"📈 Total Return: {metrics.get('total_return', 0):.2%}")
        print(f"📊 Annual Return: {metrics.get('annual_return', 0):.2%}")
        print(f"⚡ Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
        print(f"📉 Max Drawdown: {metrics.get('max_drawdown', 0):.2%}")
        print(f"🎯 Win Rate: {metrics.get('win_rate', 0):.2%}")
        print(f"💪 Profit Factor: {metrics.get('profit_factor', 0):.2f}")
        print(f"🔥 Alpha: {metrics.get('alpha', 0):.2%}")
        print(f"📊 Beta: {metrics.get('beta', 1):.2f}")
        print(f"🏪 Total Trades: {metrics.get('total_trades', 0)}")

def test_backtest_engine():
    """Test the backtest engine"""
    from strategies.strategy_framework import StrategyManager, TrendFollowingStrategy
    
    # Create strategy manager
    manager = StrategyManager()
    trend_strategy = TrendFollowingStrategy(['1h', '4h'])
    manager.add_strategy(trend_strategy)
    manager.activate_strategy("Trend Following")
    
    # Create backtest engine
    engine = BacktestEngine(initial_capital=10000)
    
    # Run backtest on small dataset
    symbols = ['BTC/USDT', 'ETH/USDT']
    timeframes = ['1h', '4h']
    start_date = '2023-01-01'
    end_date = '2023-03-01'
    
    results = engine.run_backtest(
        manager, symbols, timeframes, start_date, end_date
    )
    
    if results:
        # Analyze results
        analyzer = BacktestAnalyzer(results)
        analyzer.print_summary()
        
        # Generate report
        report = analyzer.generate_report()
        print("\n📊 Detailed Report:")
        for section, metrics in report.items():
            print(f"\n{section}:")
            for metric, value in metrics.items():
                print(f"  {metric}: {value}")
    
    return results

if __name__ == "__main__":
    test_backtest_engine()