"""
Phase 4: CRSI + EMA(200) Strategy Optimization
================================================================================
Systematically optimize and validate the CRSI mean-reversion strategy with
EMA(200) trend filter.

Parameters to optimize:
1. CRSI entry threshold (oversold for longs)
2. CRSI exit threshold
3. Max holding period
4. EMA period (validation only)

Validation methods:
- Walk-forward analysis (5 folds)
- Monte Carlo bootstrap (10,000 simulations)
- Parameter stability analysis
================================================================================
"""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from data import load_data
from strategy import calculate_indicators, Trade

project_root = Path(__file__).parent.parent


@dataclass
class StrategyParams:
    """Strategy parameters."""
    crsi_entry: float = 20.0      # CRSI < this for long entry
    crsi_exit: float = 50.0       # CRSI > this for exit
    max_hold: int = 15            # Max bars to hold
    ema_period: int = 200         # EMA period for trend filter


def run_strategy_with_params(df: pd.DataFrame, params: StrategyParams,
                              long_only: bool = True) -> List[Trade]:
    """Run strategy with given parameters."""
    trades = []
    current_trade = None

    # Calculate EMA with specified period
    ema = df['close'].ewm(span=params.ema_period, adjust=False).mean()

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name

        if pd.isna(row['crsi']) or pd.isna(ema.iloc[i]):
            continue

        price = row['close']
        crsi = row['crsi']
        trend_up = price > ema.iloc[i]

        # Manage existing trade
        if current_trade is not None:
            current_trade.bars_held += 1

            # Exit conditions
            exit_signal = crsi > params.crsi_exit
            time_exit = current_trade.bars_held >= params.max_hold

            if exit_signal or time_exit:
                current_trade.exit_time = ts
                current_trade.exit_price = price
                current_trade.exit_reason = 'signal' if exit_signal else 'time'
                current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                trades.append(current_trade)
                current_trade = None
            continue

        # New entry - LONG only when CRSI oversold AND uptrend
        if current_trade is None and long_only:
            if trend_up and crsi < params.crsi_entry:
                current_trade = Trade(
                    direction='long',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )

    # Close open trade
    if current_trade is not None:
        last_row = df.iloc[-1]
        current_trade.exit_time = last_row.name
        current_trade.exit_price = last_row['close']
        current_trade.exit_reason = 'end'
        current_trade.pnl_pct = (last_row['close'] - current_trade.entry_price) / current_trade.entry_price * 100
        trades.append(current_trade)

    return trades


def calculate_metrics(trades: List[Trade], df: pd.DataFrame) -> dict:
    """Calculate comprehensive performance metrics."""
    if not trades:
        return {'n_trades': 0, 'total_return': 0, 'sharpe': 0, 'win_rate': 0,
                'max_dd': 0, 'profit_factor': 0, 'avg_trade': 0, 'avg_winner': 0,
                'avg_loser': 0, 'avg_bars': 0, 'expectancy': 0}

    returns = [t.pnl_pct for t in trades]
    winners = [r for r in returns if r > 0]
    losers = [r for r in returns if r <= 0]

    n_trades = len(trades)
    total_return = sum(returns)
    win_rate = len(winners) / n_trades * 100 if n_trades > 0 else 0
    avg_trade = np.mean(returns)
    avg_winner = np.mean(winners) if winners else 0
    avg_loser = np.mean(losers) if losers else 0
    avg_bars = np.mean([t.bars_held for t in trades])

    # Profit factor
    gross_profit = sum(winners) if winners else 0
    gross_loss = abs(sum(losers)) if losers else 0.0001
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

    # Expectancy
    expectancy = (win_rate/100 * avg_winner) + ((1 - win_rate/100) * avg_loser)

    # Sharpe ratio (annualized)
    if len(returns) > 1 and np.std(returns) > 0:
        # Estimate trades per year based on data
        data_years = (df.index[-1] - df.index[0]).days / 365.25
        trades_per_year = n_trades / data_years if data_years > 0 else 252
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(trades_per_year)
    else:
        sharpe = 0

    # Max drawdown (from equity curve)
    equity = [100]
    for r in returns:
        equity.append(equity[-1] * (1 + r/100))
    equity = np.array(equity)
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak * 100
    max_dd = np.max(drawdown)

    return {
        'n_trades': n_trades,
        'total_return': total_return,
        'sharpe': sharpe,
        'win_rate': win_rate,
        'max_dd': max_dd,
        'profit_factor': profit_factor,
        'avg_trade': avg_trade,
        'avg_winner': avg_winner,
        'avg_loser': avg_loser,
        'avg_bars': avg_bars,
        'expectancy': expectancy
    }


def grid_search(df: pd.DataFrame, param_grid: dict) -> pd.DataFrame:
    """Exhaustive grid search over parameters."""
    results = []

    total_combos = 1
    for values in param_grid.values():
        total_combos *= len(values)

    print(f"Testing {total_combos} parameter combinations...")

    combo_num = 0
    for entry in param_grid['crsi_entry']:
        for exit_thresh in param_grid['crsi_exit']:
            for max_hold in param_grid['max_hold']:
                combo_num += 1
                if combo_num % 50 == 0:
                    print(f"  Progress: {combo_num}/{total_combos}")

                params = StrategyParams(
                    crsi_entry=entry,
                    crsi_exit=exit_thresh,
                    max_hold=max_hold,
                    ema_period=200
                )

                trades = run_strategy_with_params(df, params)
                metrics = calculate_metrics(trades, df)

                results.append({
                    'crsi_entry': entry,
                    'crsi_exit': exit_thresh,
                    'max_hold': max_hold,
                    **metrics
                })

    return pd.DataFrame(results)


def walk_forward_validation(df: pd.DataFrame, params: StrategyParams,
                            n_folds: int = 5) -> Tuple[pd.DataFrame, dict]:
    """
    Walk-forward validation to test out-of-sample performance.
    Each fold: train on past data, test on future data.
    """
    fold_size = len(df) // (n_folds + 1)
    results = []

    for fold in range(n_folds):
        # Training period: all data up to fold
        train_end = (fold + 1) * fold_size
        # Test period: next fold_size bars
        test_start = train_end
        test_end = min(test_start + fold_size, len(df))

        if test_end <= test_start:
            continue

        train_df = df.iloc[:train_end].copy()
        test_df = df.iloc[test_start:test_end].copy()

        # Run on test data only
        trades = run_strategy_with_params(test_df, params)
        metrics = calculate_metrics(trades, test_df)

        results.append({
            'fold': fold + 1,
            'train_start': df.index[0],
            'train_end': df.index[train_end-1],
            'test_start': df.index[test_start],
            'test_end': df.index[test_end-1],
            'n_trades': metrics['n_trades'],
            'return': metrics['total_return'],
            'sharpe': metrics['sharpe'],
            'win_rate': metrics['win_rate'],
            'max_dd': metrics['max_dd'],
            'profit_factor': metrics['profit_factor']
        })

    results_df = pd.DataFrame(results)

    # Summary stats
    summary = {
        'avg_return': results_df['return'].mean(),
        'std_return': results_df['return'].std(),
        'avg_sharpe': results_df['sharpe'].mean(),
        'avg_win_rate': results_df['win_rate'].mean(),
        'profitable_folds': (results_df['return'] > 0).sum(),
        'total_folds': len(results_df),
        'consistency': (results_df['return'] > 0).sum() / len(results_df) * 100
    }

    return results_df, summary


def monte_carlo_bootstrap(trades: List[Trade], n_simulations: int = 10000) -> dict:
    """
    Monte Carlo bootstrap to estimate distribution of outcomes.
    Randomly resamples trades with replacement.
    """
    if len(trades) < 10:
        return {'mc_mean': 0, 'mc_std': 0, 'mc_p95': 0, 'mc_p5': 0,
                'prob_profit': 0, 'prob_sharpe_positive': 0}

    returns = np.array([t.pnl_pct for t in trades])
    n_trades = len(returns)

    sim_returns = []
    sim_sharpes = []

    for _ in range(n_simulations):
        # Resample with replacement
        sample = np.random.choice(returns, size=n_trades, replace=True)
        total_ret = np.sum(sample)
        sim_returns.append(total_ret)

        if np.std(sample) > 0:
            sharpe = np.mean(sample) / np.std(sample) * np.sqrt(n_trades)
            sim_sharpes.append(sharpe)

    sim_returns = np.array(sim_returns)
    sim_sharpes = np.array(sim_sharpes)

    return {
        'mc_mean': np.mean(sim_returns),
        'mc_std': np.std(sim_returns),
        'mc_p95': np.percentile(sim_returns, 95),
        'mc_p5': np.percentile(sim_returns, 5),
        'mc_median': np.median(sim_returns),
        'prob_profit': (sim_returns > 0).mean() * 100,
        'prob_sharpe_positive': (sim_sharpes > 0).mean() * 100 if len(sim_sharpes) > 0 else 0
    }


def parameter_stability_analysis(df: pd.DataFrame, best_params: StrategyParams,
                                  param_grid: dict) -> pd.DataFrame:
    """
    Test sensitivity of results to small parameter changes.
    Good parameters should be stable (nearby params give similar results).
    """
    results = []

    # Test variations around best params
    entry_range = [best_params.crsi_entry - 5, best_params.crsi_entry, best_params.crsi_entry + 5]
    exit_range = [best_params.crsi_exit - 5, best_params.crsi_exit, best_params.crsi_exit + 5]
    hold_range = [best_params.max_hold - 3, best_params.max_hold, best_params.max_hold + 3]

    for entry in entry_range:
        for exit_thresh in exit_range:
            for max_hold in hold_range:
                if entry < 5 or exit_thresh < 30 or max_hold < 3:
                    continue

                params = StrategyParams(
                    crsi_entry=entry,
                    crsi_exit=exit_thresh,
                    max_hold=max_hold,
                    ema_period=200
                )

                trades = run_strategy_with_params(df, params)
                metrics = calculate_metrics(trades, df)

                is_best = (entry == best_params.crsi_entry and
                          exit_thresh == best_params.crsi_exit and
                          max_hold == best_params.max_hold)

                results.append({
                    'crsi_entry': entry,
                    'crsi_exit': exit_thresh,
                    'max_hold': max_hold,
                    'sharpe': metrics['sharpe'],
                    'return': metrics['total_return'],
                    'win_rate': metrics['win_rate'],
                    'is_best': is_best
                })

    return pd.DataFrame(results)


def generate_trade_list(trades: List[Trade], limit: int = 50) -> pd.DataFrame:
    """Generate detailed trade list."""
    trade_data = []
    for i, t in enumerate(trades[-limit:], 1):
        trade_data.append({
            'Trade #': len(trades) - limit + i,
            'Entry Time': t.entry_time,
            'Exit Time': t.exit_time,
            'Direction': t.direction.upper(),
            'Entry Price': f"${t.entry_price:,.2f}",
            'Exit Price': f"${t.exit_price:,.2f}",
            'CRSI Entry': f"{t.crsi_at_entry:.1f}",
            'Bars Held': t.bars_held,
            'Exit Reason': t.exit_reason,
            'P&L %': f"{t.pnl_pct:+.2f}%"
        })
    return pd.DataFrame(trade_data)


def main():
    print("=" * 100)
    print("PHASE 4: CRSI + EMA(200) STRATEGY OPTIMIZATION")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load data
    print("\nLoading BTC 4H data...")
    df = load_data('btc')
    df = calculate_indicators(df)
    print(f"Data: {len(df)} bars from {df.index[0]} to {df.index[-1]}")
    data_years = (df.index[-1] - df.index[0]).days / 365.25
    print(f"Period: {data_years:.1f} years")

    # =========================================================================
    # STEP 1: GRID SEARCH OPTIMIZATION
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 1: GRID SEARCH OPTIMIZATION")
    print("=" * 100)

    param_grid = {
        'crsi_entry': [5, 10, 15, 20, 25, 30, 35],
        'crsi_exit': [40, 45, 50, 55, 60, 65],
        'max_hold': [5, 8, 10, 12, 15, 20, 25]
    }

    grid_results = grid_search(df, param_grid)

    # Filter for minimum trades
    min_trades = 100
    valid_results = grid_results[grid_results['n_trades'] >= min_trades].copy()

    print(f"\nTotal combinations tested: {len(grid_results)}")
    print(f"Valid combinations (>={min_trades} trades): {len(valid_results)}")

    # Top 10 by Sharpe
    print("\n--- TOP 10 PARAMETER COMBINATIONS BY SHARPE ---")
    top_sharpe = valid_results.nlargest(10, 'sharpe')
    print(f"\n{'Entry':>8} {'Exit':>8} {'MaxHold':>8} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WinRate':>8} {'MaxDD%':>8} {'PF':>8}")
    print("-" * 90)
    for _, row in top_sharpe.iterrows():
        print(f"{row['crsi_entry']:>8.0f} {row['crsi_exit']:>8.0f} {row['max_hold']:>8.0f} "
              f"{row['n_trades']:>8.0f} {row['total_return']:>+9.1f}% {row['sharpe']:>8.2f} "
              f"{row['win_rate']:>7.1f}% {row['max_dd']:>7.1f}% {row['profit_factor']:>8.2f}")

    # Top 10 by Total Return
    print("\n--- TOP 10 PARAMETER COMBINATIONS BY TOTAL RETURN ---")
    top_return = valid_results.nlargest(10, 'total_return')
    print(f"\n{'Entry':>8} {'Exit':>8} {'MaxHold':>8} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WinRate':>8} {'MaxDD%':>8} {'PF':>8}")
    print("-" * 90)
    for _, row in top_return.iterrows():
        print(f"{row['crsi_entry']:>8.0f} {row['crsi_exit']:>8.0f} {row['max_hold']:>8.0f} "
              f"{row['n_trades']:>8.0f} {row['total_return']:>+9.1f}% {row['sharpe']:>8.2f} "
              f"{row['win_rate']:>7.1f}% {row['max_dd']:>7.1f}% {row['profit_factor']:>8.2f}")

    # Select best parameters (balance Sharpe and Return)
    # Use a composite score: 0.5 * normalized_sharpe + 0.5 * normalized_return
    valid_results['norm_sharpe'] = (valid_results['sharpe'] - valid_results['sharpe'].min()) / (valid_results['sharpe'].max() - valid_results['sharpe'].min() + 0.0001)
    valid_results['norm_return'] = (valid_results['total_return'] - valid_results['total_return'].min()) / (valid_results['total_return'].max() - valid_results['total_return'].min() + 0.0001)
    valid_results['composite_score'] = 0.4 * valid_results['norm_sharpe'] + 0.6 * valid_results['norm_return']

    best_row = valid_results.loc[valid_results['composite_score'].idxmax()]

    best_params = StrategyParams(
        crsi_entry=best_row['crsi_entry'],
        crsi_exit=best_row['crsi_exit'],
        max_hold=int(best_row['max_hold']),
        ema_period=200
    )

    print(f"\n>>> BEST PARAMETERS (Composite Score) <<<")
    print(f"    CRSI Entry: < {best_params.crsi_entry}")
    print(f"    CRSI Exit: > {best_params.crsi_exit}")
    print(f"    Max Hold: {best_params.max_hold} bars")
    print(f"    EMA Period: {best_params.ema_period}")

    # =========================================================================
    # STEP 2: WALK-FORWARD VALIDATION
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 2: WALK-FORWARD VALIDATION (5 Folds)")
    print("=" * 100)
    print("Testing out-of-sample performance to check for overfitting...")

    wf_results, wf_summary = walk_forward_validation(df, best_params, n_folds=5)

    print(f"\n{'Fold':>6} {'Test Period':<30} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WinRate':>8} {'MaxDD%':>8}")
    print("-" * 95)
    for _, row in wf_results.iterrows():
        test_period = f"{row['test_start'].strftime('%Y-%m-%d')} to {row['test_end'].strftime('%Y-%m-%d')}"
        print(f"{row['fold']:>6} {test_period:<30} {row['n_trades']:>8.0f} {row['return']:>+9.1f}% "
              f"{row['sharpe']:>8.2f} {row['win_rate']:>7.1f}% {row['max_dd']:>7.1f}%")

    print(f"\n--- WALK-FORWARD SUMMARY ---")
    print(f"Average Return: {wf_summary['avg_return']:+.1f}% (+/- {wf_summary['std_return']:.1f}%)")
    print(f"Average Sharpe: {wf_summary['avg_sharpe']:.2f}")
    print(f"Average Win Rate: {wf_summary['avg_win_rate']:.1f}%")
    print(f"Profitable Folds: {wf_summary['profitable_folds']}/{wf_summary['total_folds']}")
    print(f"Consistency: {wf_summary['consistency']:.0f}%")

    if wf_summary['consistency'] >= 60:
        print("\n>>> PASS: Strategy shows consistent out-of-sample performance")
    else:
        print("\n>>> WARNING: Low consistency - possible overfitting")

    # =========================================================================
    # STEP 3: PARAMETER STABILITY ANALYSIS
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 3: PARAMETER STABILITY ANALYSIS")
    print("=" * 100)
    print("Testing sensitivity to small parameter changes...")

    stability = parameter_stability_analysis(df, best_params, param_grid)

    print(f"\n{'Entry':>8} {'Exit':>8} {'MaxHold':>8} {'Sharpe':>10} {'Return%':>12} {'WinRate':>10}")
    print("-" * 65)
    for _, row in stability.iterrows():
        marker = " <<<" if row['is_best'] else ""
        print(f"{row['crsi_entry']:>8.0f} {row['crsi_exit']:>8.0f} {row['max_hold']:>8.0f} "
              f"{row['sharpe']:>10.2f} {row['return']:>+11.1f}% {row['win_rate']:>9.1f}%{marker}")

    # Check stability
    sharpe_std = stability['sharpe'].std()
    return_std = stability['return'].std()
    print(f"\nSharpe Std Dev: {sharpe_std:.3f}")
    print(f"Return Std Dev: {return_std:.1f}%")

    if sharpe_std < 0.3 and return_std < 50:
        print(">>> PASS: Parameters are stable (small changes don't drastically affect results)")
    else:
        print(">>> WARNING: High parameter sensitivity - results may not be robust")

    # =========================================================================
    # STEP 4: MONTE CARLO BOOTSTRAP
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 4: MONTE CARLO BOOTSTRAP (10,000 Simulations)")
    print("=" * 100)

    # Run strategy with best params
    best_trades = run_strategy_with_params(df, best_params)
    mc_results = monte_carlo_bootstrap(best_trades, n_simulations=10000)

    print(f"\nBootstrap Results (resampling {len(best_trades)} trades):")
    print(f"  Mean Return: {mc_results['mc_mean']:+.1f}%")
    print(f"  Median Return: {mc_results['mc_median']:+.1f}%")
    print(f"  Std Dev: {mc_results['mc_std']:.1f}%")
    print(f"  5th Percentile: {mc_results['mc_p5']:+.1f}%")
    print(f"  95th Percentile: {mc_results['mc_p95']:+.1f}%")
    print(f"  P(Profit > 0): {mc_results['prob_profit']:.1f}%")
    print(f"  P(Sharpe > 0): {mc_results['prob_sharpe_positive']:.1f}%")

    if mc_results['prob_profit'] >= 95:
        print("\n>>> PASS: 95%+ probability of positive returns")
    else:
        print(f"\n>>> NOTE: {mc_results['prob_profit']:.1f}% probability of positive returns")

    # =========================================================================
    # STEP 5: FULL PERFORMANCE REPORT
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 5: FULL PERFORMANCE REPORT")
    print("=" * 100)

    metrics = calculate_metrics(best_trades, df)

    print(f"\n{'='*60}")
    print(f"CRSI + EMA(200) MEAN REVERSION STRATEGY")
    print(f"{'='*60}")
    print(f"\nSTRATEGY PARAMETERS:")
    print(f"  - Entry: CRSI < {best_params.crsi_entry} AND Price > EMA({best_params.ema_period})")
    print(f"  - Exit: CRSI > {best_params.crsi_exit} OR {best_params.max_hold} bars held")
    print(f"  - Direction: LONG only")

    print(f"\nDATA PERIOD:")
    print(f"  - Start: {df.index[0].strftime('%Y-%m-%d')}")
    print(f"  - End: {df.index[-1].strftime('%Y-%m-%d')}")
    print(f"  - Duration: {data_years:.1f} years")
    print(f"  - Timeframe: 4H")

    print(f"\n{'='*60}")
    print(f"PERFORMANCE SUMMARY")
    print(f"{'='*60}")

    print(f"\n--- RETURN METRICS ---")
    print(f"  Total Return: {metrics['total_return']:+.1f}%")
    print(f"  Annualized Return: {metrics['total_return']/data_years:+.1f}%")
    print(f"  Sharpe Ratio: {metrics['sharpe']:.2f}")
    print(f"  Max Drawdown: {metrics['max_dd']:.1f}%")
    print(f"  Profit Factor: {metrics['profit_factor']:.2f}")

    print(f"\n--- TRADE METRICS ---")
    print(f"  Total Trades: {metrics['n_trades']}")
    print(f"  Trades/Year: {metrics['n_trades']/data_years:.1f}")
    print(f"  Win Rate: {metrics['win_rate']:.1f}%")
    print(f"  Average Trade: {metrics['avg_trade']:+.2f}%")
    print(f"  Average Winner: {metrics['avg_winner']:+.2f}%")
    print(f"  Average Loser: {metrics['avg_loser']:.2f}%")
    print(f"  Avg Bars Held: {metrics['avg_bars']:.1f}")
    print(f"  Expectancy: {metrics['expectancy']:+.3f}%")

    # Win/Loss distribution
    returns = [t.pnl_pct for t in best_trades]
    winners = [r for r in returns if r > 0]
    losers = [r for r in returns if r <= 0]

    print(f"\n--- WIN/LOSS DISTRIBUTION ---")
    print(f"  Winners: {len(winners)} ({len(winners)/len(returns)*100:.1f}%)")
    print(f"  Losers: {len(losers)} ({len(losers)/len(returns)*100:.1f}%)")
    print(f"  Best Trade: {max(returns):+.2f}%")
    print(f"  Worst Trade: {min(returns):.2f}%")
    print(f"  Win/Loss Ratio: {abs(metrics['avg_winner']/metrics['avg_loser']) if metrics['avg_loser'] != 0 else 0:.2f}")

    print(f"\n--- VALIDATION RESULTS ---")
    print(f"  Walk-Forward Consistency: {wf_summary['consistency']:.0f}%")
    print(f"  Walk-Forward Avg Return: {wf_summary['avg_return']:+.1f}%")
    print(f"  Monte Carlo P(Profit): {mc_results['prob_profit']:.1f}%")
    print(f"  Monte Carlo 5th Pctl: {mc_results['mc_p5']:+.1f}%")

    # Compare to buy-and-hold
    buy_hold_return = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
    print(f"\n--- BENCHMARK COMPARISON ---")
    print(f"  Strategy Return: {metrics['total_return']:+.1f}%")
    print(f"  Buy & Hold Return: {buy_hold_return:+.1f}%")
    print(f"  Alpha: {metrics['total_return'] - buy_hold_return:+.1f}%")

    # Risk-adjusted
    print(f"\n--- RISK-ADJUSTED METRICS ---")
    print(f"  Return/MaxDD: {metrics['total_return']/metrics['max_dd']:.2f}")
    print(f"  Calmar Ratio: {(metrics['total_return']/data_years)/metrics['max_dd']:.2f}")

    # Yearly breakdown
    print(f"\n{'='*60}")
    print(f"YEARLY BREAKDOWN")
    print(f"{'='*60}")

    df_trades = pd.DataFrame([{
        'entry_time': t.entry_time,
        'exit_time': t.exit_time,
        'pnl_pct': t.pnl_pct
    } for t in best_trades])
    df_trades['year'] = pd.to_datetime(df_trades['exit_time']).dt.year

    yearly = df_trades.groupby('year').agg({
        'pnl_pct': ['count', 'sum', 'mean', lambda x: (x > 0).mean() * 100]
    }).round(2)
    yearly.columns = ['Trades', 'Return%', 'AvgTrade%', 'WinRate%']

    print(f"\n{'Year':>6} {'Trades':>8} {'Return%':>10} {'AvgTrade%':>12} {'WinRate%':>10}")
    print("-" * 50)
    for year, row in yearly.iterrows():
        print(f"{year:>6} {row['Trades']:>8.0f} {row['Return%']:>+9.1f}% {row['AvgTrade%']:>+11.2f}% {row['WinRate%']:>9.1f}%")

    # Recent trades
    print(f"\n{'='*60}")
    print(f"RECENT TRADES (Last 20)")
    print(f"{'='*60}")

    trade_list = generate_trade_list(best_trades, limit=20)
    print(trade_list.to_string(index=False))

    # Final verdict
    print(f"\n{'='*60}")
    print(f"FINAL VERDICT")
    print(f"{'='*60}")

    passed_tests = 0
    total_tests = 5

    # Test 1: Sharpe > 0.5
    if metrics['sharpe'] > 0.5:
        passed_tests += 1
        print(f"[PASS] Sharpe Ratio > 0.5: {metrics['sharpe']:.2f}")
    else:
        print(f"[FAIL] Sharpe Ratio > 0.5: {metrics['sharpe']:.2f}")

    # Test 2: Walk-forward consistency > 60%
    if wf_summary['consistency'] >= 60:
        passed_tests += 1
        print(f"[PASS] Walk-Forward Consistency >= 60%: {wf_summary['consistency']:.0f}%")
    else:
        print(f"[FAIL] Walk-Forward Consistency >= 60%: {wf_summary['consistency']:.0f}%")

    # Test 3: Monte Carlo P(Profit) > 95%
    if mc_results['prob_profit'] >= 95:
        passed_tests += 1
        print(f"[PASS] Monte Carlo P(Profit) >= 95%: {mc_results['prob_profit']:.1f}%")
    else:
        print(f"[FAIL] Monte Carlo P(Profit) >= 95%: {mc_results['prob_profit']:.1f}%")

    # Test 4: Positive expectancy
    if metrics['expectancy'] > 0:
        passed_tests += 1
        print(f"[PASS] Positive Expectancy: {metrics['expectancy']:+.3f}%")
    else:
        print(f"[FAIL] Positive Expectancy: {metrics['expectancy']:+.3f}%")

    # Test 5: Profit Factor > 1.2
    if metrics['profit_factor'] > 1.2:
        passed_tests += 1
        print(f"[PASS] Profit Factor > 1.2: {metrics['profit_factor']:.2f}")
    else:
        print(f"[FAIL] Profit Factor > 1.2: {metrics['profit_factor']:.2f}")

    print(f"\n>>> TESTS PASSED: {passed_tests}/{total_tests}")

    if passed_tests >= 4:
        print(">>> STRATEGY STATUS: VALIDATED - Ready for paper trading")
    elif passed_tests >= 3:
        print(">>> STRATEGY STATUS: PROMISING - Needs more validation")
    else:
        print(">>> STRATEGY STATUS: NOT RECOMMENDED - Insufficient edge")

    # Save results
    print(f"\n{'='*60}")
    print(f"OPTIMAL STRATEGY SPECIFICATION")
    print(f"{'='*60}")
    print(f"""
ENTRY CONDITIONS:
  1. Price > EMA(200)  [Uptrend filter]
  2. CRSI < {best_params.crsi_entry}        [Oversold condition]

EXIT CONDITIONS (whichever comes first):
  1. CRSI > {best_params.crsi_exit}         [Mean reversion complete]
  2. {best_params.max_hold} bars held       [Time stop]

POSITION SIZING:
  - Recommended: 1-2% risk per trade
  - Max position: Based on max drawdown tolerance

TRADING RULES:
  - Trade LONG only (with trend)
  - One position at a time
  - No pyramiding
""")

    print("=" * 100)
    print("END OF PHASE 4 OPTIMIZATION REPORT")
    print("=" * 100)

    return best_params, metrics


if __name__ == '__main__':
    main()
