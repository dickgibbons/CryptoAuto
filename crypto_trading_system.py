"""
Main Cryptocurrency Trading System Controller
Coordinates all components: data collection, strategy execution, backtesting, and optimization
"""

import pandas as pd
import numpy as np
import json
import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import argparse
import logging

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.crypto_data_collector import CryptoDataCollector
from indicators.technical_indicators import TechnicalIndicators
from strategies.strategy_framework import (
    StrategyManager, TrendFollowingStrategy, MeanReversionStrategy, BreakoutStrategy
)
from backtesting.backtest_engine import BacktestEngine, BacktestAnalyzer
from optimization.strategy_optimizer import OptimizationRunner
from config.trading_config import (
    TRADING_CONFIG, INDICATORS_CONFIG, TOP_CRYPTOS, TIMEFRAMES,
    BACKTEST_CONFIG, STRATEGY_CONFIG
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('crypto_trading.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class CryptoTradingSystem:
    """Main trading system controller"""
    
    def __init__(self, config: Dict = None):
        """Initialize the trading system"""
        self.config = config or TRADING_CONFIG
        self.data_collector = CryptoDataCollector()
        self.strategy_manager = StrategyManager()
        self.backtest_engine = BacktestEngine(
            initial_capital=self.config['initial_capital'],
            commission=self.config['commission']
        )
        self.optimizer = OptimizationRunner(self.config['initial_capital'])
        
        # Results storage
        self.results_dir = 'results'
        os.makedirs(self.results_dir, exist_ok=True)
        
        logger.info("🚀 Crypto Trading System initialized")
        
    def collect_market_data(self, symbols: List[str] = None, 
                          timeframes: List[str] = None,
                          start_date: str = None, days_back: int = 365) -> Dict:
        """Collect market data for analysis"""
        
        symbols = symbols or TOP_CRYPTOS[:20]  # Top 20 by default
        timeframes = timeframes or TIMEFRAMES
        
        if not start_date:
            start_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
        
        logger.info(f"📊 Collecting data for {len(symbols)} symbols, {len(timeframes)} timeframes")
        logger.info(f"📅 Date range: {start_date} to present")
        
        # Get available symbols from exchange
        available_symbols = self.data_collector.get_available_symbols()
        valid_symbols = [s for s in symbols if s in available_symbols]
        
        if len(valid_symbols) < len(symbols):
            logger.warning(f"⚠️ Only {len(valid_symbols)}/{len(symbols)} symbols available")
        
        # Collect data
        market_data = self.data_collector.collect_all_data(
            valid_symbols, timeframes, start_date
        )
        
        # Validate data quality
        logger.info("🔍 Validating data quality...")
        quality_report = {}
        
        for symbol in valid_symbols:
            if symbol in market_data:
                for timeframe in timeframes:
                    if timeframe in market_data[symbol]:
                        data = market_data[symbol][timeframe]
                        quality_metrics = self.data_collector.validate_data_quality(data, symbol)
                        quality_report[f"{symbol}_{timeframe}"] = quality_metrics
        
        # Save quality report
        quality_file = os.path.join(self.results_dir, 'data_quality_report.json')
        with open(quality_file, 'w') as f:
            json.dump(quality_report, f, indent=2, default=str)
        
        logger.info(f"💾 Data quality report saved to {quality_file}")
        logger.info(f"✅ Data collection completed for {len(market_data)} symbols")
        
        return market_data
    
    def setup_strategies(self, strategy_names: List[str] = None) -> StrategyManager:
        """Setup and configure trading strategies"""
        
        strategy_names = strategy_names or ['TrendFollowing', 'MeanReversion', 'Breakout']
        
        logger.info(f"🎯 Setting up {len(strategy_names)} strategies")
        
        # Clear existing strategies
        self.strategy_manager = StrategyManager()
        
        for strategy_name in strategy_names:
            if strategy_name == 'TrendFollowing':
                strategy = TrendFollowingStrategy(TIMEFRAMES[:3])  # Use first 3 timeframes
                
            elif strategy_name == 'MeanReversion':
                strategy = MeanReversionStrategy(TIMEFRAMES[:3])
                
            elif strategy_name == 'Breakout':
                strategy = BreakoutStrategy(TIMEFRAMES[:3])
                
            else:
                logger.warning(f"❌ Unknown strategy: {strategy_name}")
                continue
            
            self.strategy_manager.add_strategy(strategy)
            self.strategy_manager.activate_strategy(strategy.name)
            logger.info(f"✅ Added {strategy.name} strategy")
        
        return self.strategy_manager
    
    def run_backtest(self, symbols: List[str] = None, 
                    start_date: str = None, end_date: str = None,
                    strategy_names: List[str] = None) -> Dict:
        """Run comprehensive backtest"""
        
        symbols = symbols or TOP_CRYPTOS[:10]
        start_date = start_date or BACKTEST_CONFIG['start_date']
        end_date = end_date or BACKTEST_CONFIG['end_date']
        
        logger.info("🔬 Starting comprehensive backtest")
        logger.info(f"📊 Symbols: {symbols}")
        logger.info(f"📅 Period: {start_date} to {end_date}")
        
        # Setup strategies
        self.setup_strategies(strategy_names)
        
        # Run backtest
        results = self.backtest_engine.run_backtest(
            self.strategy_manager,
            symbols,
            TIMEFRAMES[:3],  # Use subset for faster backtesting
            start_date,
            end_date,
            rebalance_frequency='daily'
        )
        
        if not results:
            logger.error("❌ Backtest failed")
            return {}
        
        # Analyze results
        analyzer = BacktestAnalyzer(results)
        analyzer.print_summary()
        
        # Generate detailed report
        report = analyzer.generate_report(
            os.path.join(self.results_dir, f'backtest_report_{datetime.now().strftime("%Y%m%d_%H%M")}.json')
        )
        
        # Create performance plots
        analyzer.plot_performance(
            os.path.join(self.results_dir, f'backtest_performance_{datetime.now().strftime("%Y%m%d_%H%M")}.png')
        )
        
        logger.info("✅ Backtest completed successfully")
        
        return results
    
    def optimize_strategies(self, symbols: List[str] = None,
                          strategy_names: List[str] = None,
                          start_date: str = None, end_date: str = None) -> Dict:
        """Run strategy optimization"""
        
        symbols = symbols or TOP_CRYPTOS[:15]
        strategy_names = strategy_names or ['TrendFollowing', 'MeanReversion', 'Breakout']
        start_date = start_date or '2023-01-01'
        end_date = end_date or '2024-01-01'
        
        logger.info("🔧 Starting strategy optimization")
        logger.info(f"🎯 Strategies: {strategy_names}")
        logger.info(f"🪙 Symbols: {len(symbols)} tokens")
        
        # Run comprehensive optimization
        optimization_results = self.optimizer.run_comprehensive_optimization(
            strategy_names, symbols, start_date, end_date
        )
        
        # Generate optimization summary
        self._generate_optimization_summary(optimization_results)
        
        logger.info("✅ Strategy optimization completed")
        
        return optimization_results
    
    def analyze_indicators(self, symbol: str, timeframe: str = '1h',
                          days_back: int = 30) -> pd.DataFrame:
        """Analyze technical indicators for a specific symbol"""
        
        logger.info(f"📈 Analyzing indicators for {symbol} ({timeframe})")
        
        # Get data
        start_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
        data = self.data_collector.fetch_ohlcv_data(symbol, timeframe, start_date)
        
        if data.empty:
            logger.error(f"❌ No data available for {symbol}")
            return pd.DataFrame()
        
        # Calculate indicators
        indicators_calc = TechnicalIndicators(data)
        indicators_df = indicators_calc.calculate_all_indicators(INDICATORS_CONFIG)
        
        # Generate signals
        signals_df = indicators_calc.get_signal_summary(indicators_df)
        
        # Combine data
        analysis_df = pd.concat([indicators_df, signals_df], axis=1)
        
        # Save analysis
        analysis_file = os.path.join(
            self.results_dir, 
            f'indicator_analysis_{symbol.replace("/", "_")}_{timeframe}_{datetime.now().strftime("%Y%m%d")}.csv'
        )
        analysis_df.to_csv(analysis_file)
        
        logger.info(f"💾 Analysis saved to {analysis_file}")
        logger.info(f"📊 Generated {len(indicators_df.columns)} indicators and {len(signals_df.columns)} signals")
        
        return analysis_df
    
    def get_current_signals(self, symbols: List[str] = None,
                          timeframes: List[str] = None) -> Dict:
        """Get current trading signals for symbols"""
        
        symbols = symbols or TOP_CRYPTOS[:10]
        timeframes = timeframes or ['1h', '4h']
        
        logger.info(f"🎯 Generating current signals for {len(symbols)} symbols")
        
        # Setup strategies if not already done
        if not self.strategy_manager.active_strategies:
            self.setup_strategies()
        
        current_signals = {}
        current_time = datetime.now()
        
        for symbol in symbols:
            try:
                # Get recent data for each timeframe
                for timeframe in timeframes:
                    data = self.data_collector.update_data(symbol, timeframe)
                    
                    if not data.empty:
                        # Add data to strategies
                        for strategy_name, strategy in self.strategy_manager.strategies.items():
                            if timeframe in strategy.timeframes:
                                strategy.add_data(symbol, timeframe, data)
                
                # Generate combined signal
                signal = self.strategy_manager.get_combined_signals(symbol, current_time)
                current_signals[symbol] = signal
                
                logger.info(f"📊 {symbol}: {signal.get('action', 'hold')} "
                          f"(strength: {signal.get('strength', 0):.2f})")
                
            except Exception as e:
                logger.error(f"❌ Error generating signal for {symbol}: {e}")
                continue
        
        # Save signals
        signals_file = os.path.join(
            self.results_dir,
            f'current_signals_{datetime.now().strftime("%Y%m%d_%H%M")}.json'
        )
        with open(signals_file, 'w') as f:
            json.dump(current_signals, f, indent=2, default=str)
        
        logger.info(f"💾 Current signals saved to {signals_file}")
        
        return current_signals
    
    def _generate_optimization_summary(self, optimization_results: Dict):
        """Generate and save optimization summary"""
        
        summary = {
            'optimization_date': datetime.now().isoformat(),
            'best_strategies': {},
            'strategy_rankings': []
        }
        
        for strategy_name, results in optimization_results.items():
            param_results = results.get('parameter_optimization', {})
            
            strategy_summary = {
                'strategy': strategy_name,
                'best_sharpe_ratio': param_results.get('best_score', 0),
                'best_parameters': param_results.get('best_parameters'),
                'optimization_metric': param_results.get('optimization_metric'),
                'total_combinations_tested': param_results.get('total_combinations_tested', 0)
            }
            
            summary['strategy_rankings'].append(strategy_summary)
        
        # Sort by performance
        summary['strategy_rankings'].sort(
            key=lambda x: x['best_sharpe_ratio'], reverse=True
        )
        
        if summary['strategy_rankings']:
            summary['best_strategies'] = summary['strategy_rankings'][0]
        
        # Save summary
        summary_file = os.path.join(self.results_dir, 'optimization_summary.json')
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        logger.info(f"📊 Optimization summary saved to {summary_file}")
        
        # Print summary
        print("\n🏆 OPTIMIZATION RESULTS SUMMARY")
        print("=" * 50)
        for i, strategy in enumerate(summary['strategy_rankings']):
            print(f"{i+1}. {strategy['strategy']}")
            print(f"   Sharpe Ratio: {strategy['best_sharpe_ratio']:.3f}")
            print(f"   Best Parameters: {strategy['best_parameters']}")
            print()

def main():
    """Main function with command line interface"""
    
    parser = argparse.ArgumentParser(description='Cryptocurrency Trading System')
    parser.add_argument('--mode', choices=['collect', 'backtest', 'optimize', 'signals', 'analyze'],
                       required=True, help='Operation mode')
    parser.add_argument('--symbols', nargs='+', help='Cryptocurrency symbols')
    parser.add_argument('--strategies', nargs='+', help='Strategy names')
    parser.add_argument('--start-date', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', help='End date (YYYY-MM-DD)')
    parser.add_argument('--timeframe', help='Timeframe for analysis')
    parser.add_argument('--days-back', type=int, default=365, help='Days of historical data')
    
    args = parser.parse_args()
    
    # Initialize system
    trading_system = CryptoTradingSystem()
    
    try:
        if args.mode == 'collect':
            # Data collection mode
            market_data = trading_system.collect_market_data(
                symbols=args.symbols,
                start_date=args.start_date,
                days_back=args.days_back
            )
            print(f"✅ Collected data for {len(market_data)} symbols")
            
        elif args.mode == 'backtest':
            # Backtesting mode
            results = trading_system.run_backtest(
                symbols=args.symbols,
                start_date=args.start_date,
                end_date=args.end_date,
                strategy_names=args.strategies
            )
            
        elif args.mode == 'optimize':
            # Optimization mode
            optimization_results = trading_system.optimize_strategies(
                symbols=args.symbols,
                strategy_names=args.strategies,
                start_date=args.start_date,
                end_date=args.end_date
            )
            
        elif args.mode == 'signals':
            # Current signals mode
            signals = trading_system.get_current_signals(
                symbols=args.symbols
            )
            
            print("\n🎯 CURRENT TRADING SIGNALS")
            print("=" * 40)
            for symbol, signal in signals.items():
                action = signal.get('action', 'hold')
                strength = signal.get('strength', 0)
                print(f"{symbol:15} | {action:6} | {strength:.3f}")
            
        elif args.mode == 'analyze':
            # Analysis mode
            symbol = args.symbols[0] if args.symbols else 'BTC/USDT'
            timeframe = args.timeframe or '1h'
            
            analysis = trading_system.analyze_indicators(
                symbol=symbol,
                timeframe=timeframe,
                days_back=args.days_back
            )
            
            print(f"✅ Analysis completed for {symbol}")
            print(f"📊 Latest indicators:")
            print(analysis.tail(1).round(4))
            
    except KeyboardInterrupt:
        logger.info("⏹️ Operation cancelled by user")
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise

def quick_demo():
    """Quick demonstration of the system capabilities"""
    
    print("🚀 CRYPTO TRADING SYSTEM DEMO")
    print("=" * 50)
    
    # Initialize system
    system = CryptoTradingSystem()
    
    # Demo 1: Analyze indicators for BTC
    print("\n📈 Demo 1: Analyzing BTC indicators...")
    btc_analysis = system.analyze_indicators('BTC/USDT', '1h', days_back=7)
    if not btc_analysis.empty:
        print("✅ BTC analysis completed")
    
    # Demo 2: Get current signals
    print("\n🎯 Demo 2: Getting current trading signals...")
    signals = system.get_current_signals(['BTC/USDT', 'ETH/USDT'])
    
    print("\nCurrent Signals:")
    for symbol, signal in signals.items():
        print(f"{symbol}: {signal.get('action', 'hold')} (strength: {signal.get('strength', 0):.2f})")
    
    # Demo 3: Quick backtest
    print("\n🔬 Demo 3: Running quick backtest...")
    backtest_results = system.run_backtest(
        symbols=['BTC/USDT', 'ETH/USDT'],
        start_date='2024-01-01',
        end_date='2024-03-01',
        strategy_names=['TrendFollowing']
    )
    
    if backtest_results:
        print("✅ Backtest completed successfully")
    
    print("\n🎉 Demo completed! Check 'results' directory for detailed outputs.")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # No arguments provided, run demo
        quick_demo()
    else:
        # Run with command line arguments
        main()