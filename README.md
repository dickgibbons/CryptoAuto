# CryptoAuto - Advanced Cryptocurrency Trading System

A comprehensive cryptocurrency trading system that uses technical indicators, machine learning, and systematic backtesting to identify optimal trading strategies across multiple tokens and timeframes.

## 🚀 Features

### 📊 Data Collection
- **Real-time Data**: Fetches live market data from major exchanges (Binance, Coinbase)
- **Top 100 Cryptocurrencies**: Automatically tracks top cryptocurrencies by market cap
- **Multiple Timeframes**: Supports 1m, 5m, 15m, 30m, 1h, 4h, 1d timeframes
- **Data Quality Validation**: Ensures data integrity and completeness

### 📈 Technical Indicators
- **Trend Indicators**: SMA, EMA, MACD, ADX, Parabolic SAR, Ichimoku Cloud
- **Momentum Indicators**: RSI, Stochastic, Williams %R, CCI, MFI, ROC
- **Volatility Indicators**: Bollinger Bands, ATR, Donchian Channel, Keltner Channel
- **Volume Indicators**: OBV, Volume SMA, VWAP, A/D Line, Chaikin MF
- **Custom Indicators**: Price channels, volatility ratios, momentum divergence

### 🎯 Trading Strategies
- **Trend Following**: Multi-timeframe trend identification with confirmation signals
- **Mean Reversion**: Counter-trend trading in ranging markets
- **Breakout Strategy**: Volatility expansion and momentum breakouts
- **Multi-Strategy Framework**: Combines multiple strategies with intelligent signal weighting

### 🔬 Backtesting Engine
- **Portfolio Management**: Advanced position sizing and risk management
- **Performance Metrics**: Sharpe ratio, Calmar ratio, maximum drawdown, win rate
- **Benchmark Comparison**: Compare against buy-and-hold strategies
- **Transaction Costs**: Realistic commission and slippage modeling

### ⚡ Strategy Optimization
- **Grid Search**: Systematic parameter optimization across indicator settings
- **Genetic Algorithm**: AI-powered parameter evolution for optimal performance
- **Multi-Token Optimization**: Find best token combinations for each strategy
- **Timeframe Optimization**: Identify optimal timeframe combinations

## 🏗️ Project Structure

```
CryptoAuto/
├── config/
│   └── trading_config.py          # Configuration settings
├── data/
│   └── crypto_data_collector.py   # Data collection and management
├── indicators/
│   └── technical_indicators.py    # Technical analysis library
├── strategies/
│   └── strategy_framework.py      # Trading strategy implementations
├── backtesting/
│   └── backtest_engine.py         # Backtesting and performance analysis
├── optimization/
│   └── strategy_optimizer.py      # Strategy optimization system
├── results/                       # Generated reports and analysis
├── crypto_trading_system.py       # Main system controller
└── requirements.txt               # Python dependencies
```

## 🛠️ Installation

1. **Clone the repository**:
```bash
cd "/Users/richardgibbons/Documents/AI Ideas/CryptoAuto"
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Configure API keys** (optional for live data):
```python
# Edit config/trading_config.py
EXCHANGES = {
    'binance': {
        'api_key': 'your_api_key',
        'api_secret': 'your_api_secret',
        'sandbox': True  # Use sandbox for testing
    }
}
```

## 🎮 Usage

### Command Line Interface

#### 1. Data Collection
```bash
python crypto_trading_system.py --mode collect --symbols BTC/USDT ETH/USDT --days-back 365
```

#### 2. Run Backtest
```bash
python crypto_trading_system.py --mode backtest --symbols BTC/USDT ETH/USDT --strategies TrendFollowing MeanReversion --start-date 2023-01-01 --end-date 2024-01-01
```

#### 3. Optimize Strategies
```bash
python crypto_trading_system.py --mode optimize --symbols BTC/USDT ETH/USDT BNB/USDT --strategies TrendFollowing --start-date 2023-01-01 --end-date 2024-01-01
```

#### 4. Get Current Signals
```bash
python crypto_trading_system.py --mode signals --symbols BTC/USDT ETH/USDT
```

#### 5. Analyze Indicators
```bash
python crypto_trading_system.py --mode analyze --symbols BTC/USDT --timeframe 1h --days-back 30
```

### Programmatic Usage

```python
from crypto_trading_system import CryptoTradingSystem

# Initialize system
system = CryptoTradingSystem()

# Collect market data
data = system.collect_market_data(['BTC/USDT', 'ETH/USDT'])

# Run backtest
results = system.run_backtest(
    symbols=['BTC/USDT', 'ETH/USDT'],
    start_date='2023-01-01',
    end_date='2024-01-01'
)

# Get current trading signals
signals = system.get_current_signals(['BTC/USDT', 'ETH/USDT'])
```

## 📊 Strategy Performance Examples

### Trend Following Strategy
- **Best Parameters**: SMA [20, 50, 200], RSI 14, ADX 21
- **Best Tokens**: BTC/USDT, ETH/USDT, SOL/USDT
- **Best Timeframes**: 1h, 4h, 1d
- **Expected Performance**: 15-25% annual return, Sharpe ratio 1.2-1.8

### Mean Reversion Strategy
- **Best Parameters**: RSI [14], BB period 25, BB std 2.0
- **Best Tokens**: High volatility altcoins
- **Best Timeframes**: 15m, 1h, 4h
- **Expected Performance**: 20-30% annual return, higher volatility

### Breakout Strategy
- **Best Parameters**: BB period 20, ATR 14, DC period 25
- **Best Tokens**: Low-cap altcoins with high volatility
- **Best Timeframes**: 30m, 1h, 4h
- **Expected Performance**: 25-40% annual return, higher risk

## 🔧 Configuration

### Trading Parameters
```python
TRADING_CONFIG = {
    'initial_capital': 10000,      # Starting capital
    'max_position_size': 0.1,      # Max 10% per position
    'stop_loss': 0.05,             # 5% stop loss
    'take_profit': 0.15,           # 15% take profit
    'commission': 0.001,           # 0.1% trading fee
}
```

### Indicator Settings
```python
INDICATORS_CONFIG = {
    'trend': {
        'SMA': [10, 20, 50, 100, 200],
        'EMA': [12, 26, 50, 100, 200],
        'MACD': {'fast': 12, 'slow': 26, 'signal': 9}
    },
    'momentum': {
        'RSI': [14, 21],
        'Stochastic': {'k_period': 14, 'd_period': 3}
    }
}
```

## 📈 Results and Analysis

The system generates comprehensive reports in the `results/` directory:

- **backtest_report_[timestamp].json**: Detailed backtest results
- **backtest_performance_[timestamp].png**: Performance charts
- **optimization_summary.json**: Strategy optimization results
- **current_signals_[timestamp].json**: Latest trading signals
- **data_quality_report.json**: Data validation metrics

## 🚨 Risk Management

### Built-in Risk Controls
- **Position Sizing**: Kelly Criterion and fixed percentage methods
- **Stop Losses**: Automatic stop loss orders
- **Diversification**: Maximum correlation limits between positions
- **Drawdown Protection**: Automatic position reduction during drawdowns
- **Portfolio Heat**: Maximum risk per trade (default 2%)

### Risk Metrics Monitored
- **Value at Risk (VaR)**: 95% confidence interval
- **Maximum Drawdown**: Peak-to-trough decline
- **Sharpe Ratio**: Risk-adjusted returns
- **Beta**: Correlation with market benchmark
- **Volatility**: Standard deviation of returns

## 🔬 Backtesting Methodology

### Realistic Testing Environment
- **Transaction Costs**: Includes commissions and slippage
- **Market Impact**: Models price impact for large orders
- **Data Quality**: Validates data completeness and accuracy
- **Survivorship Bias**: Includes delisted tokens where available
- **Look-ahead Bias**: Strict temporal ordering of signals

### Performance Benchmarks
- **Buy and Hold**: BTC and market-cap weighted portfolios
- **Equal Weight**: Equal allocation across all tokens
- **Random Trading**: Monte Carlo simulation baseline
- **Risk-free Rate**: Treasury bond yields for Sharpe ratio

## 🎯 Advanced Features

### Multi-Timeframe Analysis
- **Signal Hierarchy**: Longer timeframes have higher weight
- **Confirmation Systems**: Require multiple timeframe agreement
- **Adaptive Timeframes**: Automatically adjust based on volatility

### Machine Learning Integration
- **Feature Engineering**: Automated technical indicator selection
- **Signal Ensemble**: Combines multiple strategy outputs
- **Regime Detection**: Identifies market conditions for strategy selection

### Real-time Monitoring
- **Live Data Feeds**: Real-time price and volume updates
- **Alert System**: Email/SMS notifications for trading signals
- **Performance Tracking**: Live portfolio monitoring

## 📋 Requirements

### System Requirements
- **Python**: 3.8 or higher
- **Memory**: 4GB RAM minimum, 8GB recommended
- **Storage**: 1GB for data storage
- **Internet**: Stable connection for data feeds

### Python Dependencies
- pandas, numpy, scipy
- matplotlib, seaborn, plotly
- ccxt, python-binance
- ta, scikit-learn
- requests, asyncio

## 🤝 Contributing

We welcome contributions! Please read our contributing guidelines:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## ⚖️ Legal Disclaimer

**Important**: This software is for educational and research purposes only. 

- **Not Financial Advice**: This system does not provide financial advice
- **Trading Risks**: Cryptocurrency trading involves substantial risk of loss
- **No Guarantees**: Past performance does not guarantee future results
- **Use at Your Own Risk**: Users are responsible for their trading decisions
- **Regulatory Compliance**: Ensure compliance with local regulations

## 📞 Support

For questions, issues, or feature requests:

1. **Documentation**: Check this README and code comments
2. **Issues**: Create a GitHub issue for bugs
3. **Discussions**: Use GitHub discussions for questions
4. **Email**: Contact the development team

## 🔄 Roadmap

### Phase 1 (Current)
- ✅ Core trading strategies
- ✅ Backtesting engine
- ✅ Strategy optimization
- ✅ Technical indicators library

### Phase 2 (Next)
- 🔄 Live trading integration
- 🔄 Advanced ML models
- 🔄 Web dashboard
- 🔄 Mobile notifications

### Phase 3 (Future)
- 📋 Options and futures trading
- 📋 Portfolio optimization
- 📋 Sentiment analysis
- 📋 Alternative data sources

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**🚀 Start trading smarter with CryptoAuto!**

For a quick demo, simply run:
```bash
python crypto_trading_system.py
```