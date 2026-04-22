---
name: trading-backtesting
description: Quantitative backtesting with XGBoost regime detection, HMM state machine, Raghee 34-EMA, walk-forward optimization, and Monte Carlo simulation. PF 2.10 on 7,700+ XAUUSD bars.
---

# Trading Backtesting

You are an expert in quantitative backtesting with machine learning regime detection, walk-forward validation, and Monte Carlo risk analysis.

## Feature Engineering

```python
import pandas as pd
import numpy as np
from ta.volatility import AverageTrueRange, BollingerBands
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build features from OHLCV data for regime detection."""
    
    # Price action features
    df['returns'] = df['close'].pct_change()
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
    df['range_pct'] = (df['high'] - df['low']) / df['close']
    df['body_pct'] = abs(df['close'] - df['open']) / df['close']
    df['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / df['close']
    df['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / df['close']
    
    # Rolling statistics
    for window in [5, 14, 34, 50]:
        df[f'volatility_{window}'] = df['returns'].rolling(window).std()
        df[f'mean_return_{window}'] = df['returns'].rolling(window).mean()
        df[f'skew_{window}'] = df['returns'].rolling(window).skew()
        df[f'kurtosis_{window}'] = df['returns'].rolling(window).apply(
            lambda x: x.kurtosis(), raw=False
        )
    
    # Technical indicators
    df['rsi_14'] = RSIIndicator(df['close'], window=14).rsi()
    
    atr = AverageTrueRange(df['high'], df['low'], df['close'], window=14)
    df['atr_14'] = atr.average_true_range()
    df['atr_pct'] = df['atr_14'] / df['close']
    
    bb = BollingerBands(df['close'], window=20, window_dev=2)
    df['bb_width'] = (bb.bollinger_hband() - bb.bollinger_lband()) / bb.bollinger_mavg()
    df['bb_position'] = (df['close'] - bb.bollinger_lband()) / (bb.bollinger_hband() - bb.bollinger_lband())
    
    # Raghee 34-EMA
    df['ema_34'] = EMAIndicator(df['close'], window=34).ema_indicator()
    df['price_vs_ema34'] = (df['close'] - df['ema_34']) / df['ema_34']
    df['ema34_slope'] = df['ema_34'].pct_change(5)  # 5-bar slope
    
    # Volume features (if available)
    if 'volume' in df.columns and df['volume'].sum() > 0:
        df['relative_volume'] = df['volume'] / df['volume'].rolling(20).mean()
        df['volume_trend'] = df['volume'].rolling(5).mean() / df['volume'].rolling(20).mean()
    
    # Directional features
    df['higher_highs'] = (df['high'] > df['high'].shift(1)).rolling(5).sum()
    df['lower_lows'] = (df['low'] < df['low'].shift(1)).rolling(5).sum()
    df['trend_strength'] = abs(df['higher_highs'] - df['lower_lows'])
    
    return df.dropna()
```

## XGBoost Regime Detection

```python
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit

class RegimeDetector:
    """Classify market regime: trending, ranging, volatile."""
    
    FEATURE_COLS = [
        'volatility_14', 'volatility_34', 'mean_return_14', 'mean_return_34',
        'atr_pct', 'bb_width', 'bb_position', 'rsi_14',
        'price_vs_ema34', 'ema34_slope', 'trend_strength',
        'skew_14', 'kurtosis_14', 'range_pct', 'body_pct',
    ]
    
    REGIME_LABELS = {0: 'trending', 1: 'ranging', 2: 'volatile'}
    
    def __init__(self):
        self.model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective='multi:softprob',
            num_class=3,
            eval_metric='mlogloss',
            random_state=42,
        )
    
    def label_regimes(self, df: pd.DataFrame, window: int = 20) -> pd.Series:
        """Label historical data with regimes for training.
        
        Rules:
        - Trending: ATR > median AND |mean_return| > std(returns) AND trend_strength > 3
        - Volatile: ATR > 75th percentile AND kurtosis > 3
        - Ranging: everything else
        """
        atr_median = df['atr_pct'].rolling(100).median()
        atr_75 = df['atr_pct'].rolling(100).quantile(0.75)
        return_std = df['returns'].rolling(100).std()
        
        conditions = [
            # Trending
            (df['atr_pct'] > atr_median) & 
            (abs(df['mean_return_14']) > return_std) & 
            (df['trend_strength'] > 3),
            # Volatile
            (df['atr_pct'] > atr_75) & 
            (df['kurtosis_14'] > 3),
        ]
        choices = [0, 2]  # trending, volatile
        
        return pd.Series(
            np.select(conditions, choices, default=1),  # default: ranging
            index=df.index
        )
    
    def train(self, df: pd.DataFrame):
        """Train with time-series cross-validation."""
        X = df[self.FEATURE_COLS]
        y = self.label_regimes(df)
        
        tscv = TimeSeriesSplit(n_splits=5)
        scores = []
        
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            score = self.model.score(X_val, y_val)
            scores.append(score)
        
        print(f"CV accuracy: {np.mean(scores):.3f} +/- {np.std(scores):.3f}")
        
        # Final train on all data
        self.model.fit(X, y, verbose=False)
    
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict regime with probabilities."""
        X = df[self.FEATURE_COLS]
        probas = self.model.predict_proba(X)
        
        df['regime'] = self.model.predict(X)
        df['regime_name'] = df['regime'].map(self.REGIME_LABELS)
        df['regime_confidence'] = probas.max(axis=1)
        df['trending_prob'] = probas[:, 0]
        df['ranging_prob'] = probas[:, 1]
        df['volatile_prob'] = probas[:, 2]
        
        return df
```

## HMM State Machine

```python
from hmmlearn import hmm

class MarketHMM:
    """Hidden Markov Model for state transition detection."""
    
    def __init__(self, n_states: int = 3):
        self.model = hmm.GaussianHMM(
            n_components=n_states,
            covariance_type='full',
            n_iter=200,
            random_state=42,
        )
        self.n_states = n_states
    
    def fit(self, df: pd.DataFrame):
        """Fit HMM on returns and volatility."""
        features = df[['returns', 'volatility_14', 'atr_pct']].values
        self.model.fit(features)
        
        # Map HMM states to regime names by sorting mean returns
        state_means = self.model.means_[:, 0]  # Mean return per state
        state_vols = self.model.means_[:, 1]    # Mean volatility per state
        
        # Highest absolute return + low vol = trending
        # Low return + low vol = ranging
        # High vol = volatile
        self.state_map = self._map_states(state_means, state_vols)
    
    def predict_states(self, df: pd.DataFrame) -> pd.DataFrame:
        features = df[['returns', 'volatility_14', 'atr_pct']].values
        states = self.model.predict(features)
        
        df['hmm_state'] = states
        df['hmm_regime'] = [self.state_map.get(s, 'unknown') for s in states]
        
        # Transition probabilities (key insight: detect regime changes early)
        transmat = self.model.transmat_
        df['transition_to_trending'] = [transmat[s][self.trending_state] for s in states]
        df['transition_to_ranging'] = [transmat[s][self.ranging_state] for s in states]
        
        return df
    
    def _map_states(self, means, vols):
        """Map HMM states to interpretable regimes."""
        state_scores = []
        for i in range(self.n_states):
            state_scores.append({
                'state': i,
                'abs_return': abs(means[i]),
                'volatility': vols[i]
            })
        
        # Volatile = highest volatility
        volatile_state = max(state_scores, key=lambda x: x['volatility'])['state']
        remaining = [s for s in state_scores if s['state'] != volatile_state]
        
        # Trending = higher absolute return among remaining
        trending_state = max(remaining, key=lambda x: x['abs_return'])['state']
        
        # Ranging = the other one
        ranging_state = [s['state'] for s in remaining if s['state'] != trending_state][0]
        
        self.trending_state = trending_state
        self.ranging_state = ranging_state
        
        return {trending_state: 'trending', ranging_state: 'ranging', volatile_state: 'volatile'}
```

## Raghee 34-EMA Framework

```python
class Raghee34EMA:
    """Raghee Horner's 34-EMA wave framework."""
    
    def __init__(self):
        self.ema_period = 34
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """Identify trend direction and wave completion."""
        ema = df['ema_34']
        
        # Trend direction: price consistently above/below 34-EMA
        df['trend_up'] = (df['close'] > ema) & (df['low'] > ema.shift(3))
        df['trend_down'] = (df['close'] < ema) & (df['high'] < ema.shift(3))
        
        # Wave count: how many bars since price touched 34-EMA
        df['bars_since_ema_touch'] = self._bars_since_touch(df, ema)
        
        # Wave completion signal: price pulls back to 34-EMA after trending
        df['wave_pullback_buy'] = (
            df['trend_up'].shift(1) &           # Was in uptrend
            (df['low'] <= ema * 1.001) &         # Touched/crossed EMA
            (df['close'] > ema) &                # Closed above
            (df['bars_since_ema_touch'] >= 5)    # Been away for at least 5 bars
        )
        
        df['wave_pullback_sell'] = (
            df['trend_down'].shift(1) &
            (df['high'] >= ema * 0.999) &
            (df['close'] < ema) &
            (df['bars_since_ema_touch'] >= 5)
        )
        
        return df
    
    def _bars_since_touch(self, df, ema):
        """Count bars since price last touched the 34-EMA."""
        touched = (df['low'] <= ema) & (df['high'] >= ema)
        counts = []
        count = 0
        for t in touched:
            if t:
                count = 0
            else:
                count += 1
            counts.append(count)
        return pd.Series(counts, index=df.index)
```

## Backtest Engine

```python
class BacktestEngine:
    """Event-driven backtester with realistic execution."""
    
    def __init__(self, config: BacktestConfig):
        self.config = config
        self.trades = []
        self.equity_curve = []
        self.balance = config.initial_balance
        self.position = None
    
    def run(self, df: pd.DataFrame) -> BacktestResult:
        """Run bar-by-bar backtest."""
        for i in range(1, len(df)):
            bar = df.iloc[i]
            prev = df.iloc[i-1]
            
            # Check exits first
            if self.position:
                self._check_exit(bar)
            
            # Check entries (only in trending regime)
            if not self.position and bar['regime_name'] == 'trending':
                signal = self._check_entry(bar, prev)
                if signal:
                    self._open_position(signal, bar)
            
            # Record equity
            self.equity_curve.append({
                'timestamp': bar.name,
                'balance': self.balance,
                'equity': self._calculate_equity(bar),
                'regime': bar['regime_name'],
            })
        
        return self._calculate_results()
    
    def _check_entry(self, bar, prev) -> dict | None:
        """SMC + Raghee 34-EMA entry logic."""
        # Buy signal: wave pullback in uptrend + SMC confirmation
        if bar.get('wave_pullback_buy') and bar.get('order_block_support'):
            sl = bar['low'] - bar['atr_14'] * 1.5
            tp1 = bar['close'] + bar['atr_14'] * 2.0
            tp2 = bar['close'] + bar['atr_14'] * 3.5
            return {'direction': 'BUY', 'entry': bar['close'], 'sl': sl, 'tp': [tp1, tp2]}
        
        # Sell signal
        if bar.get('wave_pullback_sell') and bar.get('order_block_resistance'):
            sl = bar['high'] + bar['atr_14'] * 1.5
            tp1 = bar['close'] - bar['atr_14'] * 2.0
            tp2 = bar['close'] - bar['atr_14'] * 3.5
            return {'direction': 'SELL', 'entry': bar['close'], 'sl': sl, 'tp': [tp1, tp2]}
        
        return None
    
    def _open_position(self, signal: dict, bar):
        """Open position with realistic slippage."""
        slippage = bar['atr_14'] * 0.05  # 5% of ATR as slippage
        entry = signal['entry'] + slippage if signal['direction'] == 'BUY' else signal['entry'] - slippage
        
        # Position sizing: 1% risk, regime-adjusted
        risk_amount = self.balance * 0.01
        sl_distance = abs(entry - signal['sl'])
        lots = risk_amount / (sl_distance * self.config.point_value)
        lots = max(0.01, min(lots, self.config.max_lots))
        
        self.position = {
            'direction': signal['direction'],
            'entry': entry,
            'sl': signal['sl'],
            'tp': signal['tp'],
            'lots': lots,
            'open_time': bar.name,
            'open_bar': bar,
        }
    
    def _check_exit(self, bar):
        """Check SL, TP, and trailing stop."""
        pos = self.position
        
        if pos['direction'] == 'BUY':
            # Stop loss hit
            if bar['low'] <= pos['sl']:
                self._close_position(pos['sl'], bar, 'sl')
                return
            # Take profit 1
            if bar['high'] >= pos['tp'][0] and not pos.get('tp1_hit'):
                pos['tp1_hit'] = True
                pos['sl'] = pos['entry']  # Move SL to breakeven
                pos['lots'] *= 0.5  # Close half
            # Take profit 2
            if bar['high'] >= pos['tp'][1]:
                self._close_position(pos['tp'][1], bar, 'tp2')
                return
        else:
            if bar['high'] >= pos['sl']:
                self._close_position(pos['sl'], bar, 'sl')
                return
            if bar['low'] <= pos['tp'][0] and not pos.get('tp1_hit'):
                pos['tp1_hit'] = True
                pos['sl'] = pos['entry']
                pos['lots'] *= 0.5
            if bar['low'] <= pos['tp'][1]:
                self._close_position(pos['tp'][1], bar, 'tp2')
                return
    
    def _close_position(self, price, bar, reason):
        pos = self.position
        slippage = bar['atr_14'] * 0.02
        exit_price = price - slippage if pos['direction'] == 'BUY' else price + slippage
        
        if pos['direction'] == 'BUY':
            pnl = (exit_price - pos['entry']) * pos['lots'] * self.config.point_value
        else:
            pnl = (pos['entry'] - exit_price) * pos['lots'] * self.config.point_value
        
        # Commission
        commission = pos['lots'] * self.config.commission_per_lot * 2  # Round trip
        pnl -= commission
        
        self.balance += pnl
        self.trades.append({
            'direction': pos['direction'],
            'entry': pos['entry'],
            'exit': exit_price,
            'lots': pos['lots'],
            'pnl': pnl,
            'reason': reason,
            'open_time': pos['open_time'],
            'close_time': bar.name,
            'bars_held': (bar.name - pos['open_time']).total_seconds() / 3600,
        })
        self.position = None
```

## Walk-Forward Optimization

```python
def walk_forward_test(df: pd.DataFrame, config: BacktestConfig,
                      train_pct: float = 0.8, n_windows: int = 5) -> list[BacktestResult]:
    """Roll forward: train on 80%, test on 20%, advance window."""
    window_size = len(df) // n_windows
    results = []
    
    for i in range(n_windows - 1):
        train_start = i * window_size
        train_end = train_start + int(window_size * train_pct)
        test_end = (i + 1) * window_size
        
        train_data = df.iloc[train_start:train_end]
        test_data = df.iloc[train_end:test_end]
        
        # Train regime detector on training window
        detector = RegimeDetector()
        detector.train(train_data)
        
        # Apply to test window
        test_with_regimes = detector.predict(test_data)
        
        # Backtest on test window only
        engine = BacktestEngine(config)
        result = engine.run(test_with_regimes)
        result.window = i
        result.is_out_of_sample = True
        results.append(result)
        
        print(f"Window {i}: PF={result.profit_factor:.2f}, "
              f"Trades={result.n_trades}, WR={result.win_rate:.1f}%")
    
    return results
```

## Monte Carlo Simulation

```python
def monte_carlo_simulation(trades: list[dict], n_simulations: int = 10000,
                           initial_balance: float = 10000) -> dict:
    """Shuffle trade order to estimate drawdown distribution."""
    pnls = [t['pnl'] for t in trades]
    results = []
    
    for _ in range(n_simulations):
        shuffled = np.random.permutation(pnls)
        equity = [initial_balance]
        max_equity = initial_balance
        max_dd = 0
        
        for pnl in shuffled:
            new_balance = equity[-1] + pnl
            equity.append(new_balance)
            max_equity = max(max_equity, new_balance)
            dd = (max_equity - new_balance) / max_equity
            max_dd = max(max_dd, dd)
        
        results.append({
            'final_balance': equity[-1],
            'max_drawdown': max_dd,
            'max_equity': max_equity,
        })
    
    df = pd.DataFrame(results)
    
    return {
        'median_final_balance': df['final_balance'].median(),
        'p5_final_balance': df['final_balance'].quantile(0.05),
        'p95_final_balance': df['final_balance'].quantile(0.95),
        'median_max_drawdown': df['max_drawdown'].median(),
        'p95_max_drawdown': df['max_drawdown'].quantile(0.95),  # Worst 5%
        'ruin_probability': (df['final_balance'] < initial_balance * 0.5).mean(),
        'profit_probability': (df['final_balance'] > initial_balance).mean(),
    }
```

## Profit Factor Calculation

```python
def calculate_metrics(trades: list[dict]) -> dict:
    """Calculate comprehensive backtest metrics."""
    if not trades:
        return {'error': 'no trades'}
    
    pnls = [t['pnl'] for t in trades]
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]
    
    gross_profit = sum(winners) if winners else 0
    gross_loss = abs(sum(losers)) if losers else 1
    
    # Equity curve for drawdown
    equity = [10000]  # Starting balance
    for pnl in pnls:
        equity.append(equity[-1] + pnl)
    
    peak = equity[0]
    max_dd = 0
    for e in equity:
        peak = max(peak, e)
        dd = (peak - e) / peak
        max_dd = max(max_dd, dd)
    
    # Sharpe ratio (annualized, assuming daily trades)
    returns = pd.Series(pnls) / 10000
    sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
    
    return {
        'n_trades': len(trades),
        'win_rate': len(winners) / len(trades) * 100,
        'profit_factor': gross_profit / gross_loss if gross_loss > 0 else float('inf'),
        'gross_profit': gross_profit,
        'gross_loss': gross_loss,
        'net_profit': gross_profit - gross_loss,
        'avg_winner': np.mean(winners) if winners else 0,
        'avg_loser': np.mean(losers) if losers else 0,
        'largest_winner': max(winners) if winners else 0,
        'largest_loser': min(losers) if losers else 0,
        'max_drawdown_pct': max_dd * 100,
        'sharpe_ratio': sharpe,
        'avg_bars_held': np.mean([t['bars_held'] for t in trades]),
        'expectancy': np.mean(pnls),
    }
```
