# trading-backtesting

Quantitative backtesting framework: XGBoost regime detection, HMM state machine, Raghee 34-EMA, walk-forward optimization, and Monte Carlo simulation.

## What It Does

- XGBoost-based market regime detection (trending / ranging / volatile) using engineered features
- Hidden Markov Model (HMM) for state transitions — knows when regime is about to change
- Raghee Horner's 34-EMA framework for trend identification and entry timing
- SMC (Smart Money Concepts) integration: order blocks, fair value gaps, liquidity sweeps
- Walk-forward optimization to prevent overfitting (train on 80%, validate on 20%, roll forward)
- Monte Carlo simulation for drawdown distribution and ruin probability
- Profit Factor analysis with statistical significance testing

## Production Results

| Metric | Value |
|--------|-------|
| Symbol | XAUUSD (Gold) |
| Timeframe | H1 |
| Bars tested | 7,700+ |
| Profit Factor | 2.10 |
| Win Rate | 58% |
| Max Drawdown | -8.3% |
| Sharpe Ratio | 1.85 |
| Strategy | SMC + HMM + Raghee 34-EMA |
| Regime filter | XGBoost (trending only) |

## Architecture

```
Historical Data (MT5 bars via MetaAPI)
    |
    v
Feature Engineering
    ├── Price action: returns, volatility, range
    ├── Technical: RSI, ATR, Bollinger Bands, 34-EMA
    ├── Volume: relative volume, VWAP deviation
    └── Microstructure: spread, tick count
    |
    v
Regime Detection
    ├── XGBoost classifier → trending/ranging/volatile
    └── HMM state machine → state transition probabilities
    |
    v
Strategy Logic (active only in "trending" regime)
    ├── SMC: order blocks, FVG, liquidity sweeps
    ├── Raghee 34-EMA: trend direction + wave completion
    └── Entry/exit rules with dynamic SL/TP
    |
    v
Backtest Engine
    ├── Event-driven (bar-by-bar)
    ├── Realistic fills (spread + slippage)
    ├── Position sizing (Kelly * regime)
    └── Trade log → SQLite
    |
    v
Validation
    ├── Walk-forward optimization (rolling window)
    ├── Monte Carlo simulation (10,000 runs)
    ├── Out-of-sample testing
    └── Statistical significance (t-test on PF)
```

## Tech Stack

- **Data**: MetaAPI (MT5 historical bars), pandas
- **ML**: XGBoost, hmmlearn, scikit-learn
- **Backtesting**: Custom event-driven engine (Python)
- **Analysis**: numpy, scipy (statistics), matplotlib
- **Storage**: SQLite (trade log), parquet (OHLCV data)

## Installation

```bash
claude skill install bertbertov/trading-backtesting
```

## Key Lessons Learned

1. **Regime filter is the single biggest edge**: Trading only during "trending" regimes eliminated ~40% of losing trades. The strategy doesn't work in ranging markets — and that's fine.
2. **Walk-forward prevents overfitting**: In-sample PF of 3.5 means nothing if out-of-sample is 0.8. Roll forward, always.
3. **Monte Carlo shows your real risk**: A backtest shows one path. Monte Carlo shows 10,000 paths. The 5th percentile drawdown is what you should size for.
4. **HMM state transitions are the early warning system**: When the HMM shows a high probability of transitioning from trending to ranging, start tightening stops.
5. **PF 2.10 is solid but not magical**: It means you make $2.10 for every $1 you risk. After commissions and slippage, real PF is closer to 1.8. Still good, but respect the gap.

## Related Skills

- [trading-bot-deployment](https://github.com/bertbertov/trading-bot-deployment) — Deploys the strategies tested here
- [signal-validation-pipeline](https://github.com/bertbertov/signal-validation-pipeline) — Uses regime detection from this framework

## Author

**Albert Kamalov** — [LinkedIn](https://linkedin.com/in/albertkamalov) | [GitHub](https://github.com/bertbertov)
