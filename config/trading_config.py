"""
Crypto Trading Configuration
"""

# API Configuration
EXCHANGES = {
    'binance': {
        'api_key': '',  # Add your API key
        'api_secret': '',  # Add your API secret
        'sandbox': True,  # Use sandbox for testing
        'rateLimit': 1200,
        'enableRateLimit': True
    },
    'coinbase': {
        'api_key': '',
        'api_secret': '',
        'sandbox': True
    }
}

# Trading Parameters
TRADING_CONFIG = {
    'initial_capital': 10000,  # Starting capital in USD
    'max_position_size': 0.1,  # Max 10% of portfolio per trade
    'stop_loss': 0.05,  # 5% stop loss
    'take_profit': 0.15,  # 15% take profit
    'commission': 0.001,  # 0.1% trading fee
    'slippage': 0.001,  # 0.1% slippage
}

# Timeframes to analyze
TIMEFRAMES = ['1m', '5m', '15m', '30m', '1h', '4h', '1d']

# Technical Indicators Configuration
INDICATORS_CONFIG = {
    'trend': {
        'SMA': [10, 20, 50, 100, 200],
        'EMA': [12, 26, 50, 100, 200],
        'MACD': {'fast': 12, 'slow': 26, 'signal': 9},
        'ADX': 14,
        'Parabolic_SAR': {'acceleration': 0.02, 'maximum': 0.2},
        'Ichimoku': {'tenkan': 9, 'kijun': 26, 'senkou_b': 52}
    },
    'momentum': {
        'RSI': [14, 21],
        'Stochastic': {'k_period': 14, 'd_period': 3},
        'Williams_R': 14,
        'CCI': 20,
        'MFI': 14,
        'ROC': [12, 25]
    },
    'volatility': {
        'Bollinger_Bands': {'period': 20, 'std': 2},
        'ATR': 14,
        'Donchian_Channel': 20,
        'Keltner_Channel': {'period': 20, 'atr_period': 10}
    },
    'volume': {
        'OBV': True,
        'Volume_SMA': [20, 50],
        'VWAP': True,
        'A_D_Line': True,
        'Chaikin_MF': 20
    }
}

# Strategy Configuration
STRATEGY_CONFIG = {
    'min_historical_days': 365,  # Minimum 1 year of data
    'lookback_period': 252,  # Trading days for analysis
    'rebalance_frequency': 'daily',
    'risk_management': {
        'max_drawdown': 0.2,  # 20% max drawdown
        'var_confidence': 0.95,  # 95% VaR confidence
        'position_sizing': 'kelly_criterion'
    }
}

# Top 100 Cryptocurrencies (will be updated dynamically)
TOP_CRYPTOS = [
    'BTC/USDT', 'ETH/USDT', 'BNB/USDT', 'XRP/USDT', 'ADA/USDT',
    'DOGE/USDT', 'SOL/USDT', 'TRX/USDT', 'DOT/USDT', 'MATIC/USDT',
    'LTC/USDT', 'SHIB/USDT', 'AVAX/USDT', 'UNI/USDT', 'ATOM/USDT',
    'LINK/USDT', 'XMR/USDT', 'ETC/USDT', 'BCH/USDT', 'NEAR/USDT',
    'ALGO/USDT', 'VET/USDT', 'ICP/USDT', 'FIL/USDT', 'FLOW/USDT',
    'MANA/USDT', 'SAND/USDT', 'APE/USDT', 'CHZ/USDT', 'EOS/USDT'
]

# Backtesting Configuration
BACKTEST_CONFIG = {
    'start_date': '2022-01-01',
    'end_date': '2024-12-31',
    'benchmark': 'BTC/USDT',
    'metrics': [
        'total_return', 'annual_return', 'volatility', 'sharpe_ratio',
        'max_drawdown', 'calmar_ratio', 'win_rate', 'profit_factor',
        'var_95', 'cvar_95', 'beta', 'alpha'
    ]
}

# Risk Management
RISK_CONFIG = {
    'max_correlation': 0.7,  # Max correlation between positions
    'portfolio_heat': 0.02,  # 2% portfolio heat (risk per trade)
    'diversification_requirement': 5,  # Min 5 different tokens
    'sector_limits': {
        'defi': 0.3,
        'layer1': 0.4,
        'meme': 0.1,
        'exchange': 0.2
    }
}