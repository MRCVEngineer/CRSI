"""
Performance Metrics Calculation
================================================================================
Calculates comprehensive trading metrics including:
- Compounded returns with position sizing
- Sharpe ratio (daily returns, annualized)
- Maximum drawdown
- Win rate, profit factor, etc.
- Monte Carlo validation
================================================================================
"""
import pandas as pd
import numpy as np
from typing import List, Dict
from dataclasses import dataclass


def calculate_metrics(trades: List, position_size: float = 0.5) -> Dict:
    """
    Calculate comprehensive performance metrics with compounding.

    Parameters:
    -----------
    trades : List[Trade]
        List of completed trades
    position_size : float
        Fraction of portfolio per trade (default 0.5 = 50%)

    Returns:
    --------
    Dict : Performance metrics
    """
    if not trades:
        return {
            'total_trades': 0, 'win_rate': 0, 'total_return': 0,
            'sharpe': 0, 'max_dd': 0, 'profit_factor': 0,
            'avg_win': 0, 'avg_loss': 0, 'avg_pnl': 0,
            'long_trades': 0, 'short_trades': 0, 'avg_bars': 0,
            'final_equity': 10000
        }

    # Sort by exit time
    sorted_trades = sorted(trades, key=lambda t: t.exit_time if t.exit_time else t.entry_time)

    # Compounded equity curve
    equity = 1.0
    peak = 1.0
    max_dd = 0.0

    for t in sorted_trades:
        trade_return = t.pnl_pct / 100 * position_size
        equity *= (1 + trade_return)
        equity = max(equity, 0.001)  # Prevent negative equity
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        max_dd = max(max_dd, dd)

    total_return = (equity - 1) * 100

    # Daily returns for Sharpe calculation (matching baseline methodology)
    first_date = pd.Timestamp(sorted_trades[0].exit_time).normalize()
    last_date = pd.Timestamp(sorted_trades[-1].exit_time).normalize()
    date_range = pd.date_range(start=first_date, end=last_date, freq='D')
    daily_returns = pd.Series(0.0, index=date_range)

    for t in sorted_trades:
        exit_date = pd.Timestamp(t.exit_time).normalize()
        if exit_date in daily_returns.index:
            daily_returns[exit_date] += t.pnl_pct / 100 * position_size

    # Annualized Sharpe ratio
    sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(365) if daily_returns.std() > 0 else 0

    # Win/Loss statistics
    wins = [t for t in trades if t.pnl_pct > 0]
    losses = [t for t in trades if t.pnl_pct <= 0]
    win_rate = len(wins) / len(trades) * 100

    avg_win = np.mean([t.pnl_pct for t in wins]) if wins else 0
    avg_loss = np.mean([t.pnl_pct for t in losses]) if losses else 0

    # Profit factor
    gross_profit = sum(t.pnl_pct for t in wins) if wins else 0
    gross_loss = abs(sum(t.pnl_pct for t in losses)) if losses else 0.0001
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 999

    # Direction breakdown
    long_trades = len([t for t in trades if t.direction == 'long'])
    short_trades = len([t for t in trades if t.direction == 'short'])

    return {
        'total_trades': len(trades),
        'win_rate': round(win_rate, 1),
        'total_return': round(total_return, 1),
        'sharpe': round(sharpe, 2),
        'max_dd': round(max_dd * 100, 1),
        'profit_factor': round(profit_factor, 2),
        'avg_win': round(avg_win, 2),
        'avg_loss': round(avg_loss, 2),
        'avg_pnl': round(np.mean([t.pnl_pct for t in trades]), 2),
        'long_trades': long_trades,
        'short_trades': short_trades,
        'avg_bars': round(np.mean([t.bars_held for t in trades]), 1),
        'final_equity': round(equity * 10000, 2)
    }


def run_monte_carlo(trades: List, n_sims: int = 10000, position_size: float = 0.5) -> Dict:
    """
    Run Monte Carlo bootstrap validation.

    Parameters:
    -----------
    trades : List[Trade]
        List of completed trades
    n_sims : int
        Number of simulations (default 10000)
    position_size : float
        Position size fraction

    Returns:
    --------
    Dict : Monte Carlo results including confidence intervals
    """
    if len(trades) < 20:
        return {
            'p_positive': 0,
            'sharpe_ci_low': 0,
            'sharpe_ci_high': 0,
            'sharpe_median': 0
        }

    pnls = [t.pnl_pct for t in trades]
    n_trades = len(pnls)

    sim_sharpes = []
    for _ in range(n_sims):
        # Bootstrap resample
        sampled = np.random.choice(pnls, size=n_trades, replace=True)

        # Calculate equity
        equity = 1.0
        for pnl in sampled:
            equity *= (1 + pnl / 100 * position_size)

        # Estimate Sharpe from resampled trades
        mean_pnl = np.mean(sampled)
        std_pnl = np.std(sampled)
        # Annualize assuming ~8.5 trading days per trade on average
        sim_sharpe = (mean_pnl / std_pnl) * np.sqrt(n_trades / 8.5) if std_pnl > 0 else 0
        sim_sharpes.append(sim_sharpe)

    return {
        'p_positive': round(np.mean([s > 0 for s in sim_sharpes]) * 100, 1),
        'sharpe_ci_low': round(np.percentile(sim_sharpes, 2.5), 2),
        'sharpe_ci_high': round(np.percentile(sim_sharpes, 97.5), 2),
        'sharpe_median': round(np.median(sim_sharpes), 2)
    }


def run_walk_forward(df: pd.DataFrame, strategy_func, n_splits: int = 5, **kwargs) -> Dict:
    """
    Run walk-forward analysis to test out-of-sample performance.

    Parameters:
    -----------
    df : pd.DataFrame
        Full dataset with indicators
    strategy_func : callable
        Strategy function to test
    n_splits : int
        Number of time periods to test

    Returns:
    --------
    Dict : Walk-forward results
    """
    split_size = len(df) // n_splits
    oos_results = []

    for i in range(1, n_splits):
        test_start = i * split_size
        test_end = min((i + 1) * split_size, len(df))

        # Test on out-of-sample period
        test_df = df.iloc[test_start:test_end].copy()
        trades = strategy_func(test_df, **kwargs)

        if trades:
            metrics = calculate_metrics(trades)
            oos_results.append({
                'period': i,
                'start': test_df.index[0],
                'end': test_df.index[-1],
                'trades': metrics['total_trades'],
                'return': metrics['total_return'],
                'sharpe': metrics['sharpe'],
                'win_rate': metrics['win_rate']
            })

    if not oos_results:
        return {'avg_sharpe': 0, 'avg_return': 0, 'consistency': 0, 'periods': []}

    sharpes = [r['sharpe'] for r in oos_results]
    returns = [r['return'] for r in oos_results]
    positive_periods = sum(1 for r in returns if r > 0)

    return {
        'avg_sharpe': round(np.mean(sharpes), 2),
        'avg_return': round(np.mean(returns), 1),
        'consistency': round(positive_periods / len(oos_results) * 100, 0),
        'periods': oos_results
    }


def build_equity_curve(trades: List, position_size: float = 0.5) -> pd.DataFrame:
    """
    Build daily equity curve from trades.

    Parameters:
    -----------
    trades : List[Trade]
        List of completed trades
    position_size : float
        Position size fraction

    Returns:
    --------
    pd.DataFrame : Daily equity values
    """
    if not trades:
        return pd.DataFrame()

    sorted_trades = sorted(trades, key=lambda t: t.exit_time)
    first_date = pd.Timestamp(sorted_trades[0].entry_time).normalize()
    last_date = pd.Timestamp(sorted_trades[-1].exit_time).normalize()
    date_range = pd.date_range(start=first_date, end=last_date, freq='D')

    equity = 1.0
    daily_equity = pd.Series(1.0, index=date_range)

    trade_idx = 0
    for date in date_range:
        while trade_idx < len(sorted_trades):
            t = sorted_trades[trade_idx]
            exit_date = pd.Timestamp(t.exit_time).normalize()
            if exit_date <= date:
                trade_return = t.pnl_pct / 100 * position_size
                equity *= (1 + trade_return)
                equity = max(equity, 0.001)
                trade_idx += 1
            else:
                break
        daily_equity[date] = equity

    return pd.DataFrame({'equity': daily_equity, 'equity_10k': daily_equity * 10000})
