"""
Strategy Optimization System for Cryptocurrency Trading
Optimizes trading strategies across multiple parameters, timeframes, and tokens
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import itertools
from datetime import datetime, timedelta
import json
import os
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
from functools import partial
import warnings
warnings.filterwarnings('ignore')

from backtesting.backtest_engine import BacktestEngine, BacktestAnalyzer
from strategies.strategy_framework import (
    StrategyManager, TrendFollowingStrategy, MeanReversionStrategy, BreakoutStrategy
)
from data.crypto_data_collector import CryptoDataCollector

class ParameterOptimizer:
    """Optimize strategy parameters using grid search and genetic algorithms"""
    
    def __init__(self, backtest_engine: BacktestEngine):
        self.backtest_engine = backtest_engine
        self.optimization_results = []
        
    def grid_search_optimization(self, strategy_class, parameter_grid: Dict,
                                symbols: List[str], timeframes: List[str],
                                start_date: str, end_date: str,
                                optimization_metric: str = 'sharpe_ratio') -> Dict:
        """Perform grid search optimization"""
        
        print(f"🔍 Starting grid search optimization")
        print(f"📊 Parameter combinations: {self._count_combinations(parameter_grid)}")
        print(f"🎯 Optimization metric: {optimization_metric}")
        
        best_result = None
        best_score = -float('inf') if optimization_metric != 'max_drawdown' else float('inf')
        all_results = []
        
        # Generate all parameter combinations
        param_combinations = self._generate_parameter_combinations(parameter_grid)
        
        for i, params in enumerate(param_combinations):
            if i % 10 == 0:
                progress = (i / len(param_combinations)) * 100
                print(f"Progress: {progress:.1f}% - Testing parameters: {params}")
            
            try:
                # Create strategy with current parameters
                strategy = self._create_strategy_with_params(strategy_class, params, timeframes)
                
                # Create strategy manager
                manager = StrategyManager()
                manager.add_strategy(strategy)
                manager.activate_strategy(strategy.name)
                
                # Run backtest
                results = self.backtest_engine.run_backtest(
                    manager, symbols, timeframes, start_date, end_date
                )
                
                if results and 'performance_metrics' in results:
                    score = results['performance_metrics'].get(optimization_metric, 0)
                    
                    result_record = {
                        'parameters': params,
                        'score': score,
                        'performance_metrics': results['performance_metrics'],
                        'total_return': results.get('total_return', 0),
                        'final_value': results.get('final_portfolio_value', 0)
                    }
                    
                    all_results.append(result_record)
                    
                    # Check if this is the best result
                    is_better = (score > best_score if optimization_metric != 'max_drawdown' 
                               else score < best_score)
                    
                    if is_better:
                        best_score = score
                        best_result = result_record
                        print(f"🎯 New best {optimization_metric}: {score:.4f} with params: {params}")
                
            except Exception as e:
                print(f"❌ Error testing parameters {params}: {e}")
                continue
        
        optimization_summary = {
            'best_parameters': best_result['parameters'] if best_result else None,
            'best_score': best_score,
            'best_performance': best_result['performance_metrics'] if best_result else None,
            'total_combinations_tested': len(all_results),
            'all_results': all_results,
            'optimization_metric': optimization_metric
        }
        
        self.optimization_results.append(optimization_summary)
        
        print(f"✅ Grid search completed!")
        print(f"🏆 Best {optimization_metric}: {best_score:.4f}")
        print(f"🎯 Best parameters: {best_result['parameters'] if best_result else 'None'}")
        
        return optimization_summary
    
    def genetic_algorithm_optimization(self, strategy_class, parameter_bounds: Dict,
                                     symbols: List[str], timeframes: List[str],
                                     start_date: str, end_date: str,
                                     population_size: int = 20, generations: int = 10,
                                     optimization_metric: str = 'sharpe_ratio') -> Dict:
        """Perform genetic algorithm optimization"""
        
        print(f"🧬 Starting genetic algorithm optimization")
        print(f"👥 Population size: {population_size}")
        print(f"🔄 Generations: {generations}")
        print(f"🎯 Optimization metric: {optimization_metric}")
        
        # Initialize population
        population = self._initialize_population(parameter_bounds, population_size)
        best_individual = None
        best_score = -float('inf') if optimization_metric != 'max_drawdown' else float('inf')
        generation_history = []
        
        for generation in range(generations):
            print(f"🔄 Generation {generation + 1}/{generations}")
            
            # Evaluate population
            fitness_scores = []
            for individual in population:
                try:
                    strategy = self._create_strategy_with_params(strategy_class, individual, timeframes)
                    manager = StrategyManager()
                    manager.add_strategy(strategy)
                    manager.activate_strategy(strategy.name)
                    
                    results = self.backtest_engine.run_backtest(
                        manager, symbols, timeframes, start_date, end_date
                    )
                    
                    if results and 'performance_metrics' in results:
                        score = results['performance_metrics'].get(optimization_metric, 0)
                        fitness_scores.append(score)
                        
                        # Track best individual
                        is_better = (score > best_score if optimization_metric != 'max_drawdown' 
                                   else score < best_score)
                        if is_better:
                            best_score = score
                            best_individual = individual.copy()
                            print(f"🎯 New best {optimization_metric}: {score:.4f}")
                    else:
                        fitness_scores.append(-float('inf'))
                        
                except Exception as e:
                    fitness_scores.append(-float('inf'))
            
            # Record generation statistics
            generation_stats = {
                'generation': generation + 1,
                'best_score': max(fitness_scores) if fitness_scores else 0,
                'avg_score': np.mean(fitness_scores) if fitness_scores else 0,
                'worst_score': min(fitness_scores) if fitness_scores else 0
            }
            generation_history.append(generation_stats)
            
            print(f"📊 Gen {generation + 1} - Best: {generation_stats['best_score']:.4f}, "
                  f"Avg: {generation_stats['avg_score']:.4f}")
            
            # Selection, crossover, and mutation
            if generation < generations - 1:  # Don't evolve on last generation
                population = self._evolve_population(population, fitness_scores, parameter_bounds)
        
        optimization_summary = {
            'best_parameters': best_individual,
            'best_score': best_score,
            'optimization_metric': optimization_metric,
            'generation_history': generation_history,
            'final_population': population
        }
        
        print(f"✅ Genetic algorithm completed!")
        print(f"🏆 Best {optimization_metric}: {best_score:.4f}")
        print(f"🎯 Best parameters: {best_individual}")
        
        return optimization_summary
    
    def _count_combinations(self, parameter_grid: Dict) -> int:
        """Count total parameter combinations"""
        count = 1
        for param_values in parameter_grid.values():
            count *= len(param_values)
        return count
    
    def _generate_parameter_combinations(self, parameter_grid: Dict) -> List[Dict]:
        """Generate all parameter combinations"""
        keys = list(parameter_grid.keys())
        values = list(parameter_grid.values())
        
        combinations = []
        for combination in itertools.product(*values):
            param_dict = dict(zip(keys, combination))
            combinations.append(param_dict)
        
        return combinations
    
    def _create_strategy_with_params(self, strategy_class, params: Dict, timeframes: List[str]):
        """Create strategy instance with specific parameters"""
        if strategy_class == TrendFollowingStrategy:
            strategy = TrendFollowingStrategy(timeframes)
            # Modify indicator parameters
            if 'sma_periods' in params:
                strategy.indicators_config['trend']['SMA'] = params['sma_periods']
            if 'rsi_period' in params:
                strategy.indicators_config['momentum']['RSI'] = [params['rsi_period']]
            if 'adx_period' in params:
                strategy.indicators_config['trend']['ADX'] = params['adx_period']
                
        elif strategy_class == MeanReversionStrategy:
            strategy = MeanReversionStrategy(timeframes)
            if 'rsi_periods' in params:
                strategy.indicators_config['momentum']['RSI'] = params['rsi_periods']
            if 'bb_period' in params:
                strategy.indicators_config['volatility']['Bollinger_Bands']['period'] = params['bb_period']
            if 'bb_std' in params:
                strategy.indicators_config['volatility']['Bollinger_Bands']['std'] = params['bb_std']
                
        elif strategy_class == BreakoutStrategy:
            strategy = BreakoutStrategy(timeframes)
            if 'bb_period' in params:
                strategy.indicators_config['volatility']['Bollinger_Bands']['period'] = params['bb_period']
            if 'atr_period' in params:
                strategy.indicators_config['volatility']['ATR'] = params['atr_period']
            if 'dc_period' in params:
                strategy.indicators_config['volatility']['Donchian_Channel'] = params['dc_period']
        else:
            strategy = strategy_class(timeframes)
        
        return strategy
    
    def _initialize_population(self, parameter_bounds: Dict, population_size: int) -> List[Dict]:
        """Initialize random population for genetic algorithm"""
        population = []
        
        for _ in range(population_size):
            individual = {}
            for param, (min_val, max_val, param_type) in parameter_bounds.items():
                if param_type == 'int':
                    individual[param] = np.random.randint(min_val, max_val + 1)
                elif param_type == 'float':
                    individual[param] = np.random.uniform(min_val, max_val)
                elif param_type == 'list':
                    # For list parameters, generate random list of values
                    list_size = np.random.randint(2, 5)  # Random list size
                    individual[param] = sorted([np.random.randint(min_val, max_val) for _ in range(list_size)])
            
            population.append(individual)
        
        return population
    
    def _evolve_population(self, population: List[Dict], fitness_scores: List[float],
                          parameter_bounds: Dict) -> List[Dict]:
        """Evolve population using selection, crossover, and mutation"""
        # Selection (tournament selection)
        selected = self._tournament_selection(population, fitness_scores, len(population) // 2)
        
        # Crossover and mutation
        new_population = []
        while len(new_population) < len(population):
            parent1, parent2 = np.random.choice(len(selected), 2, replace=False)
            child1, child2 = self._crossover(selected[parent1], selected[parent2])
            
            child1 = self._mutate(child1, parameter_bounds)
            child2 = self._mutate(child2, parameter_bounds)
            
            new_population.extend([child1, child2])
        
        return new_population[:len(population)]
    
    def _tournament_selection(self, population: List[Dict], fitness_scores: List[float],
                            num_selected: int) -> List[Dict]:
        """Tournament selection for genetic algorithm"""
        selected = []
        
        for _ in range(num_selected):
            tournament_size = 3
            tournament_indices = np.random.choice(len(population), tournament_size, replace=False)
            tournament_scores = [fitness_scores[i] for i in tournament_indices]
            winner_idx = tournament_indices[np.argmax(tournament_scores)]
            selected.append(population[winner_idx].copy())
        
        return selected
    
    def _crossover(self, parent1: Dict, parent2: Dict) -> Tuple[Dict, Dict]:
        """Crossover operation for genetic algorithm"""
        child1, child2 = parent1.copy(), parent2.copy()
        
        for key in parent1.keys():
            if np.random.random() < 0.5:  # 50% chance to swap
                child1[key], child2[key] = child2[key], child1[key]
        
        return child1, child2
    
    def _mutate(self, individual: Dict, parameter_bounds: Dict, mutation_rate: float = 0.1) -> Dict:
        """Mutation operation for genetic algorithm"""
        mutated = individual.copy()
        
        for param, value in individual.items():
            if np.random.random() < mutation_rate:
                min_val, max_val, param_type = parameter_bounds[param]
                
                if param_type == 'int':
                    mutated[param] = np.random.randint(min_val, max_val + 1)
                elif param_type == 'float':
                    mutated[param] = np.random.uniform(min_val, max_val)
                elif param_type == 'list':
                    list_size = np.random.randint(2, 5)
                    mutated[param] = sorted([np.random.randint(min_val, max_val) for _ in range(list_size)])
        
        return mutated

class MultiTokenOptimizer:
    """Optimize strategies across multiple tokens and timeframes"""
    
    def __init__(self, backtest_engine: BacktestEngine):
        self.backtest_engine = backtest_engine
        self.data_collector = CryptoDataCollector()
        
    def optimize_across_tokens(self, strategy_class, parameters: Dict,
                              token_groups: List[List[str]], timeframes: List[str],
                              start_date: str, end_date: str) -> Dict:
        """Optimize strategy across different token groups"""
        
        print(f"🪙 Optimizing across {len(token_groups)} token groups")
        
        results = {}
        
        for i, tokens in enumerate(token_groups):
            print(f"\n📊 Testing token group {i+1}: {tokens}")
            
            try:
                # Create strategy
                strategy = self._create_strategy_with_params(strategy_class, parameters, timeframes)
                manager = StrategyManager()
                manager.add_strategy(strategy)
                manager.activate_strategy(strategy.name)
                
                # Run backtest
                backtest_results = self.backtest_engine.run_backtest(
                    manager, tokens, timeframes, start_date, end_date
                )
                
                if backtest_results:
                    results[f"group_{i+1}"] = {
                        'tokens': tokens,
                        'performance': backtest_results['performance_metrics'],
                        'total_return': backtest_results.get('total_return', 0),
                        'sharpe_ratio': backtest_results['performance_metrics'].get('sharpe_ratio', 0),
                        'max_drawdown': backtest_results['performance_metrics'].get('max_drawdown', 0)
                    }
                    
                    print(f"✅ Group {i+1} - Return: {results[f'group_{i+1}']['total_return']:.2%}, "
                          f"Sharpe: {results[f'group_{i+1}']['sharpe_ratio']:.2f}")
                
            except Exception as e:
                print(f"❌ Error testing group {i+1}: {e}")
                continue
        
        # Find best performing token group
        best_group = None
        best_sharpe = -float('inf')
        
        for group_name, group_results in results.items():
            if group_results['sharpe_ratio'] > best_sharpe:
                best_sharpe = group_results['sharpe_ratio']
                best_group = group_name
        
        summary = {
            'best_token_group': results[best_group]['tokens'] if best_group else None,
            'best_performance': results[best_group] if best_group else None,
            'all_results': results,
            'strategy_parameters': parameters
        }
        
        print(f"\n🏆 Best token group: {summary['best_token_group']}")
        print(f"📈 Best Sharpe ratio: {best_sharpe:.2f}")
        
        return summary
    
    def optimize_timeframe_combinations(self, strategy_class, parameters: Dict,
                                      symbols: List[str], timeframe_combinations: List[List[str]],
                                      start_date: str, end_date: str) -> Dict:
        """Optimize across different timeframe combinations"""
        
        print(f"⏰ Optimizing across {len(timeframe_combinations)} timeframe combinations")
        
        results = {}
        
        for i, timeframes in enumerate(timeframe_combinations):
            print(f"\n🕒 Testing timeframes {i+1}: {timeframes}")
            
            try:
                strategy = self._create_strategy_with_params(strategy_class, parameters, timeframes)
                manager = StrategyManager()
                manager.add_strategy(strategy)
                manager.activate_strategy(strategy.name)
                
                backtest_results = self.backtest_engine.run_backtest(
                    manager, symbols, timeframes, start_date, end_date
                )
                
                if backtest_results:
                    results[f"tf_combo_{i+1}"] = {
                        'timeframes': timeframes,
                        'performance': backtest_results['performance_metrics'],
                        'total_return': backtest_results.get('total_return', 0),
                        'sharpe_ratio': backtest_results['performance_metrics'].get('sharpe_ratio', 0)
                    }
                    
                    print(f"✅ Combo {i+1} - Return: {results[f'tf_combo_{i+1}']['total_return']:.2%}, "
                          f"Sharpe: {results[f'tf_combo_{i+1}']['sharpe_ratio']:.2f}")
                
            except Exception as e:
                print(f"❌ Error testing timeframe combo {i+1}: {e}")
                continue
        
        # Find best timeframe combination
        best_combo = max(results.keys(), 
                        key=lambda x: results[x]['sharpe_ratio']) if results else None
        
        summary = {
            'best_timeframes': results[best_combo]['timeframes'] if best_combo else None,
            'best_performance': results[best_combo] if best_combo else None,
            'all_results': results
        }
        
        print(f"\n🏆 Best timeframe combination: {summary['best_timeframes']}")
        
        return summary
    
    def _create_strategy_with_params(self, strategy_class, params: Dict, timeframes: List[str]):
        """Create strategy with parameters (helper method)"""
        # This is a simplified version - extend based on your strategy classes
        return strategy_class(timeframes)

class OptimizationRunner:
    """Main optimization runner that coordinates all optimization tasks"""
    
    def __init__(self, initial_capital: float = 10000):
        self.backtest_engine = BacktestEngine(initial_capital)
        self.parameter_optimizer = ParameterOptimizer(self.backtest_engine)
        self.multi_token_optimizer = MultiTokenOptimizer(self.backtest_engine)
        self.results_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
        os.makedirs(self.results_dir, exist_ok=True)
        
    def run_comprehensive_optimization(self, strategies_to_test: List[str],
                                     symbols: List[str], start_date: str, end_date: str) -> Dict:
        """Run comprehensive optimization across strategies, parameters, and tokens"""
        
        print("🚀 STARTING COMPREHENSIVE STRATEGY OPTIMIZATION")
        print("=" * 60)
        
        optimization_results = {}
        
        # Define parameter grids for each strategy
        parameter_grids = {
            'TrendFollowing': {
                'sma_periods': [[10, 20, 50], [20, 50, 100], [50, 100, 200]],
                'rsi_period': [14, 21, 28],
                'adx_period': [14, 21, 28]
            },
            'MeanReversion': {
                'rsi_periods': [[14], [14, 21], [21]],
                'bb_period': [20, 25, 30],
                'bb_std': [1.5, 2.0, 2.5]
            },
            'Breakout': {
                'bb_period': [20, 25, 30],
                'atr_period': [14, 21, 28],
                'dc_period': [20, 25, 30]
            }
        }
        
        # Test each strategy
        for strategy_name in strategies_to_test:
            print(f"\n🎯 OPTIMIZING {strategy_name.upper()} STRATEGY")
            print("-" * 40)
            
            # Get strategy class
            strategy_class = self._get_strategy_class(strategy_name)
            if not strategy_class:
                print(f"❌ Unknown strategy: {strategy_name}")
                continue
            
            # Parameter optimization
            if strategy_name in parameter_grids:
                print("🔍 Running parameter optimization...")
                param_results = self.parameter_optimizer.grid_search_optimization(
                    strategy_class,
                    parameter_grids[strategy_name],
                    symbols[:5],  # Use subset for faster optimization
                    ['1h', '4h'],
                    start_date,
                    end_date
                )
                
                # Token group optimization with best parameters
                if param_results['best_parameters']:
                    print("🪙 Running token group optimization...")
                    token_groups = [
                        ['BTC/USDT', 'ETH/USDT'],
                        ['BTC/USDT', 'ETH/USDT', 'BNB/USDT'],
                        ['BTC/USDT', 'ETH/USDT', 'ADA/USDT', 'DOT/USDT'],
                        symbols[:10]  # Top 10 tokens
                    ]
                    
                    token_results = self.multi_token_optimizer.optimize_across_tokens(
                        strategy_class,
                        param_results['best_parameters'],
                        token_groups,
                        ['1h', '4h'],
                        start_date,
                        end_date
                    )
                    
                    # Timeframe optimization
                    print("⏰ Running timeframe optimization...")
                    timeframe_combinations = [
                        ['15m', '1h'],
                        ['1h', '4h'],
                        ['4h', '1d'],
                        ['1h', '4h', '1d'],
                        ['15m', '1h', '4h']
                    ]
                    
                    timeframe_results = self.multi_token_optimizer.optimize_timeframe_combinations(
                        strategy_class,
                        param_results['best_parameters'],
                        symbols[:5],
                        timeframe_combinations,
                        start_date,
                        end_date
                    )
                    
                    optimization_results[strategy_name] = {
                        'parameter_optimization': param_results,
                        'token_optimization': token_results,
                        'timeframe_optimization': timeframe_results
                    }
            
            # Save intermediate results
            self._save_results(optimization_results, f"optimization_results_{strategy_name}.json")
        
        # Generate final summary
        summary = self._generate_optimization_summary(optimization_results)
        self._save_results(summary, "optimization_summary.json")
        
        print("\n✅ COMPREHENSIVE OPTIMIZATION COMPLETED!")
        print("📊 Check results directory for detailed reports")
        
        return optimization_results
    
    def _get_strategy_class(self, strategy_name: str):
        """Get strategy class by name"""
        strategy_classes = {
            'TrendFollowing': TrendFollowingStrategy,
            'MeanReversion': MeanReversionStrategy,
            'Breakout': BreakoutStrategy
        }
        return strategy_classes.get(strategy_name)
    
    def _generate_optimization_summary(self, results: Dict) -> Dict:
        """Generate summary of all optimization results"""
        summary = {
            'optimization_date': datetime.now().isoformat(),
            'strategies_tested': list(results.keys()),
            'best_strategy': None,
            'best_sharpe_ratio': -float('inf'),
            'strategy_rankings': []
        }
        
        for strategy_name, strategy_results in results.items():
            param_results = strategy_results.get('parameter_optimization', {})
            best_sharpe = param_results.get('best_score', 0)
            
            strategy_summary = {
                'strategy': strategy_name,
                'best_sharpe_ratio': best_sharpe,
                'best_parameters': param_results.get('best_parameters'),
                'best_tokens': strategy_results.get('token_optimization', {}).get('best_token_group'),
                'best_timeframes': strategy_results.get('timeframe_optimization', {}).get('best_timeframes')
            }
            
            summary['strategy_rankings'].append(strategy_summary)
            
            if best_sharpe > summary['best_sharpe_ratio']:
                summary['best_sharpe_ratio'] = best_sharpe
                summary['best_strategy'] = strategy_summary
        
        # Sort rankings by Sharpe ratio
        summary['strategy_rankings'].sort(key=lambda x: x['best_sharpe_ratio'], reverse=True)
        
        return summary
    
    def _save_results(self, results: Dict, filename: str):
        """Save results to JSON file"""
        filepath = os.path.join(self.results_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"💾 Results saved to: {filepath}")

def test_optimization():
    """Test the optimization system"""
    print("🧪 Testing optimization system...")
    
    # Create optimizer
    optimizer = OptimizationRunner(initial_capital=10000)
    
    # Test with small dataset
    symbols = ['BTC/USDT', 'ETH/USDT', 'BNB/USDT']
    strategies = ['TrendFollowing']
    start_date = '2023-01-01'
    end_date = '2023-02-01'
    
    # Run optimization
    results = optimizer.run_comprehensive_optimization(
        strategies, symbols, start_date, end_date
    )
    
    print("\n📊 Optimization test completed!")
    return results

if __name__ == "__main__":
    test_optimization()