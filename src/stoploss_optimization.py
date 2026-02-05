"""
Stop Loss Optimization for CRSI Strategy
================================================================================
Test various stop loss methods with max_hold = 3 bars (12 hours on 4H):

1. No Stop Loss (baseline)
2. Fixed Percentage Stop (1%, 2%, 3%, 4%, 5%)
3. ATR-based Stop (1x, 1.5x, 2x, 2.5x, 3x ATR)
4. Volatility-adjusted Stop (% of 20-bar volatility)
5. Chandelier Exit (ATR from recent high)
================================================================================
"""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List, Optional, Callable
import warnings
warnings.filterwarnings('ignore')

from data import load_data
from strategy import calculate_indicators, Trade


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate Average True Range."""
    high = df['high']
    low = df['low']
    close = df['close']

    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()

    return atr


def calculate_volatility(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Calculate rolling volatility (standard deviation of returns)."""
    returns = df['close'].pct_change()
    volatility = returns.rolling(period).std() * 100  # as percentage
    return volatility


@dataclass
class StopLossConfig:
    """Stop loss configuration."""
    name: str
    stop_type: str  # 'none', 'fixed_pct', 'atr', 'volatility', 'chandelier'
    param: float = 0.0  # multiplier or percentage


def run_strategy_with_stoploss(df: pd.DataFrame, sl_config: StopLossConfig,
                                max_hold: int = 3,
                                long_entry: float = 35.0,
                                long_exit: float = 60.0,
                                short_entry: float = 85.0,
                                short_exit: float = 30.0) -> List[Trade]:
    """Run strategy with specified stop loss configuration."""

    trades = []
    current_trade = None
    stop_price = None

    ema_200 = df['close'].ewm(span=200, adjust=False).mean()
    atr = calculate_atr(df, 14)
    volatility = calculate_volatility(df, 20)

    # Calculate swing highs/lows for chandelier
    swing_high = df['high'].rolling(10).max()
    swing_low = df['low'].rolling(10).min()

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name

        if pd.isna(row['crsi']) or pd.isna(ema_200.iloc[i]):
            continue

        price = row['close']
        high = row['high']
        low = row['low']
        crsi = row['crsi']
        trend_up = price > ema_200.iloc[i]
        trend_down = price < ema_200.iloc[i]

        current_atr = atr.iloc[i] if not pd.isna(atr.iloc[i]) else price * 0.02
        current_vol = volatility.iloc[i] if not pd.isna(volatility.iloc[i]) else 2.0

        # Manage existing trade
        if current_trade is not None:
            current_trade.bars_held += 1

            # Check stop loss first (using low for longs, high for shorts)
            stop_hit = False
            exit_price = price

            if current_trade.direction == 'long':
                if stop_price is not None and low <= stop_price:
                    stop_hit = True
                    # Exit at stop price (or open if gapped below)
                    exit_price = min(row['open'], stop_price)
                    exit_price = max(exit_price, low)  # Can't be below low
            else:  # short
                if stop_price is not None and high >= stop_price:
                    stop_hit = True
                    exit_price = max(row['open'], stop_price)
                    exit_price = min(exit_price, high)  # Can't be above high

            if stop_hit:
                current_trade.exit_time = ts
                current_trade.exit_price = exit_price
                current_trade.exit_reason = 'stop'
                if current_trade.direction == 'long':
                    current_trade.pnl_pct = (exit_price - current_trade.entry_price) / current_trade.entry_price * 100
                else:
                    current_trade.pnl_pct = (current_trade.entry_price - exit_price) / current_trade.entry_price * 100
                trades.append(current_trade)
                current_trade = None
                stop_price = None
                continue

            # Check signal exit
            if current_trade.direction == 'long':
                exit_signal = crsi > long_exit
                time_exit = current_trade.bars_held >= max_hold

                if exit_signal or time_exit:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if exit_signal else 'time'
                    current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
                    stop_price = None
            else:  # short
                exit_signal = crsi < short_exit
                time_exit = current_trade.bars_held >= max_hold

                if exit_signal or time_exit:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if exit_signal else 'time'
                    current_trade.pnl_pct = (current_trade.entry_price - price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
                    stop_price = None
            continue

        # New entries
        if current_trade is None:
            entry_price = price

            # LONG entry
            if trend_up and crsi < long_entry:
                current_trade = Trade(
                    direction='long',
                    entry_time=ts,
                    entry_price=entry_price,
                    crsi_at_entry=crsi
                )

                # Calculate stop price based on config
                if sl_config.stop_type == 'none':
                    stop_price = None
                elif sl_config.stop_type == 'fixed_pct':
                    stop_price = entry_price * (1 - sl_config.param / 100)
                elif sl_config.stop_type == 'atr':
                    stop_price = entry_price - (sl_config.param * current_atr)
                elif sl_config.stop_type == 'volatility':
                    stop_price = entry_price * (1 - sl_config.param * current_vol / 100)
                elif sl_config.stop_type == 'chandelier':
                    stop_price = swing_high.iloc[i] - (sl_config.param * current_atr)

            # SHORT entry
            elif trend_down and crsi > short_entry:
                current_trade = Trade(
                    direction='short',
                    entry_time=ts,
                    entry_price=entry_price,
                    crsi_at_entry=crsi
                )

                # Calculate stop price for short
                if sl_config.stop_type == 'none':
                    stop_price = None
                elif sl_config.stop_type == 'fixed_pct':
                    stop_price = entry_price * (1 + sl_config.param / 100)
                elif sl_config.stop_type == 'atr':
                    stop_price = entry_price + (sl_config.param * current_atr)
                elif sl_config.stop_type == 'volatility':
                    stop_price = entry_price * (1 + sl_config.param * current_vol / 100)
                elif sl_config.stop_type == 'chandelier':
                    stop_price = swing_low.iloc[i] + (sl_config.param * current_atr)

    # Close open trade
    if current_trade is not None:
        last_row = df.iloc[-1]
        current_trade.exit_time = last_row.name
        current_trade.exit_price = last_row['close']
        current_trade.exit_reason = 'end'
        if current_trade.direction == 'long':
            current_trade.pnl_pct = (last_row['close'] - current_trade.entry_price) / current_trade.entry_price * 100
        else:
            current_trade.pnl_pct = (current_trade.entry_price - last_row['close']) / current_trade.entry_price * 100
        trades.append(current_trade)

    return trades


def calculate_metrics(trades: List[Trade], df: pd.DataFrame) -> dict:
    """Calculate comprehensive performance metrics."""
    if not trades:
        return {'n_trades': 0, 'total_return': 0, 'sharpe': 0, 'win_rate': 0,
                'max_dd': 0, 'profit_factor': 0, 'avg_trade': 0, 'avg_winner': 0,
                'avg_loser': 0, 'avg_bars': 0}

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

    gross_profit = sum(winners) if winners else 0
    gross_loss = abs(sum(losers)) if losers else 0.0001
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

    if len(returns) > 1 and np.std(returns) > 0:
        data_years = (df.index[-1] - df.index[0]).days / 365.25
        trades_per_year = n_trades / data_years if data_years > 0 else 252
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(trades_per_year)
    else:
        sharpe = 0

    equity = [100]
    for r in returns:
        equity.append(equity[-1] * (1 + r/100))
    equity = np.array(equity)
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak * 100
    max_dd = np.max(drawdown)

    # Count exits by reason
    stop_exits = len([t for t in trades if t.exit_reason == 'stop'])
    signal_exits = len([t for t in trades if t.exit_reason == 'signal'])
    time_exits = len([t for t in trades if t.exit_reason == 'time'])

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
        'stop_exits': stop_exits,
        'signal_exits': signal_exits,
        'time_exits': time_exits
    }


def analyze_by_holding_period(trades: List[Trade]) -> pd.DataFrame:
    """Analyze trades by holding period."""
    if not trades:
        return pd.DataFrame()

    trade_df = pd.DataFrame([{
        'bars_held': t.bars_held,
        'pnl_pct': t.pnl_pct,
        'is_winner': t.pnl_pct > 0
    } for t in trades])

    by_bars = trade_df.groupby('bars_held').agg({
        'pnl_pct': ['count', 'mean', 'sum'],
        'is_winner': 'mean'
    }).round(3)
    by_bars.columns = ['Count', 'Avg P&L', 'Total P&L', 'Win Rate']

    return by_bars


def analyze_winners_losers(trades: List[Trade]) -> dict:
    """Analyze winner/loser asymmetry."""
    if not trades:
        return {}

    returns = [t.pnl_pct for t in trades]
    winners = [r for r in returns if r > 0]
    losers = [r for r in returns if r <= 0]

    return {
        'n_winners': len(winners),
        'n_losers': len(losers),
        'avg_winner': np.mean(winners) if winners else 0,
        'avg_loser': np.mean(losers) if losers else 0,
        'max_winner': max(winners) if winners else 0,
        'max_loser': min(losers) if losers else 0,
        'win_loss_ratio': abs(np.mean(winners) / np.mean(losers)) if losers and np.mean(losers) != 0 else 0
    }


def main():
    print("=" * 100)
    print("STOP LOSS OPTIMIZATION FOR CRSI STRATEGY")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nSettings: Max Hold = 3 bars (12 hours), CRSI Entry < 35, Exit > 60")

    # Load data
    print("\nLoading BTC 4H data...")
    df = load_data('btc')
    df = calculate_indicators(df)
    print(f"Data: {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    # Define stop loss configurations to test
    sl_configs = [
        # Baseline - no stop
        StopLossConfig("No Stop Loss", "none", 0),

        # Fixed percentage stops
        StopLossConfig("Fixed 1%", "fixed_pct", 1.0),
        StopLossConfig("Fixed 1.5%", "fixed_pct", 1.5),
        StopLossConfig("Fixed 2%", "fixed_pct", 2.0),
        StopLossConfig("Fixed 2.5%", "fixed_pct", 2.5),
        StopLossConfig("Fixed 3%", "fixed_pct", 3.0),
        StopLossConfig("Fixed 4%", "fixed_pct", 4.0),
        StopLossConfig("Fixed 5%", "fixed_pct", 5.0),

        # ATR-based stops
        StopLossConfig("ATR 1.0x", "atr", 1.0),
        StopLossConfig("ATR 1.5x", "atr", 1.5),
        StopLossConfig("ATR 2.0x", "atr", 2.0),
        StopLossConfig("ATR 2.5x", "atr", 2.5),
        StopLossConfig("ATR 3.0x", "atr", 3.0),

        # Volatility-based stops
        StopLossConfig("Vol 1.0x", "volatility", 1.0),
        StopLossConfig("Vol 1.5x", "volatility", 1.5),
        StopLossConfig("Vol 2.0x", "volatility", 2.0),
        StopLossConfig("Vol 2.5x", "volatility", 2.5),

        # Chandelier exits (ATR from swing high/low)
        StopLossConfig("Chandelier 2.0x", "chandelier", 2.0),
        StopLossConfig("Chandelier 2.5x", "chandelier", 2.5),
        StopLossConfig("Chandelier 3.0x", "chandelier", 3.0),
    ]

    # Run all configurations
    print(f"\nTesting {len(sl_configs)} stop loss configurations...")

    results = []
    for sl_config in sl_configs:
        trades = run_strategy_with_stoploss(df, sl_config, max_hold=3)
        metrics = calculate_metrics(trades, df)
        wl = analyze_winners_losers(trades)

        results.append({
            'name': sl_config.name,
            'type': sl_config.stop_type,
            'param': sl_config.param,
            **metrics,
            **wl
        })

    results_df = pd.DataFrame(results)

    # =========================================================================
    # MAIN COMPARISON TABLE
    # =========================================================================
    print("\n" + "=" * 100)
    print("STOP LOSS COMPARISON TABLE (Max Hold = 3 bars)")
    print("=" * 100)

    print(f"\n{'Stop Loss':<20} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WinRate':>8} {'MaxDD%':>8} {'PF':>6} {'AvgWin':>8} {'AvgLoss':>9} {'W/L':>6}")
    print("-" * 110)

    for _, row in results_df.iterrows():
        print(f"{row['name']:<20} {row['n_trades']:>8} {row['total_return']:>+9.1f}% {row['sharpe']:>8.2f} "
              f"{row['win_rate']:>7.1f}% {row['max_dd']:>7.1f}% {row['profit_factor']:>6.2f} "
              f"{row['avg_winner']:>+7.2f}% {row['avg_loser']:>+8.2f}% {row['win_loss_ratio']:>6.2f}")

    # =========================================================================
    # TOP 10 BY SHARPE
    # =========================================================================
    print("\n" + "=" * 100)
    print("TOP 10 STOP LOSS METHODS BY SHARPE RATIO")
    print("=" * 100)

    top_sharpe = results_df.nlargest(10, 'sharpe')
    print(f"\n{'Rank':<6} {'Stop Loss':<20} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WinRate':>8} {'MaxDD%':>8} {'W/L Ratio':>10}")
    print("-" * 90)

    for i, (_, row) in enumerate(top_sharpe.iterrows(), 1):
        print(f"{i:<6} {row['name']:<20} {row['n_trades']:>8} {row['total_return']:>+9.1f}% {row['sharpe']:>8.2f} "
              f"{row['win_rate']:>7.1f}% {row['max_dd']:>7.1f}% {row['win_loss_ratio']:>10.2f}")

    # =========================================================================
    # TOP 10 BY RETURN / MAX DD (Risk-Adjusted)
    # =========================================================================
    print("\n" + "=" * 100)
    print("TOP 10 BY RETURN/MAXDD RATIO (Risk-Adjusted)")
    print("=" * 100)

    results_df['return_dd_ratio'] = results_df['total_return'] / results_df['max_dd'].replace(0, 0.01)
    top_risk_adj = results_df.nlargest(10, 'return_dd_ratio')

    print(f"\n{'Rank':<6} {'Stop Loss':<20} {'Return%':>10} {'MaxDD%':>8} {'Ret/DD':>8} {'Sharpe':>8} {'WinRate':>8}")
    print("-" * 80)

    for i, (_, row) in enumerate(top_risk_adj.iterrows(), 1):
        print(f"{i:<6} {row['name']:<20} {row['total_return']:>+9.1f}% {row['max_dd']:>7.1f}% "
              f"{row['return_dd_ratio']:>8.2f} {row['sharpe']:>8.2f} {row['win_rate']:>7.1f}%")

    # =========================================================================
    # DETAILED ANALYSIS OF BEST STOP LOSS
    # =========================================================================
    best_config_name = results_df.loc[results_df['sharpe'].idxmax(), 'name']
    best_config = [c for c in sl_configs if c.name == best_config_name][0]

    print("\n" + "=" * 100)
    print(f"DETAILED ANALYSIS: {best_config_name}")
    print("=" * 100)

    best_trades = run_strategy_with_stoploss(df, best_config, max_hold=3)
    best_metrics = calculate_metrics(best_trades, df)

    print(f"\nPerformance Summary:")
    print(f"  Total Return: {best_metrics['total_return']:+.1f}%")
    print(f"  Sharpe Ratio: {best_metrics['sharpe']:.2f}")
    print(f"  Win Rate: {best_metrics['win_rate']:.1f}%")
    print(f"  Max Drawdown: {best_metrics['max_dd']:.1f}%")
    print(f"  Profit Factor: {best_metrics['profit_factor']:.2f}")
    print(f"  Avg Trade: {best_metrics['avg_trade']:+.3f}%")
    print(f"  Avg Bars Held: {best_metrics['avg_bars']:.1f}")

    print(f"\nExit Breakdown:")
    print(f"  Signal Exits: {best_metrics['signal_exits']} ({best_metrics['signal_exits']/best_metrics['n_trades']*100:.1f}%)")
    print(f"  Stop Exits: {best_metrics['stop_exits']} ({best_metrics['stop_exits']/best_metrics['n_trades']*100:.1f}%)")
    print(f"  Time Exits: {best_metrics['time_exits']} ({best_metrics['time_exits']/best_metrics['n_trades']*100:.1f}%)")

    # Holding period analysis
    print(f"\n--- HOLDING PERIOD ANALYSIS ---")
    by_bars = analyze_by_holding_period(best_trades)
    print(f"\n{'Bars Held':>10} {'Count':>8} {'Avg P&L%':>12} {'Total P&L%':>12} {'Win Rate':>10}")
    print("-" * 55)
    for bars, row in by_bars.iterrows():
        print(f"{bars:>10} {row['Count']:>8.0f} {row['Avg P&L']:>+11.3f}% "
              f"{row['Total P&L']:>+11.1f}% {row['Win Rate']:>9.1%}")

    # =========================================================================
    # COMPARISON: NO STOP vs BEST STOP
    # =========================================================================
    print("\n" + "=" * 100)
    print("COMPARISON: NO STOP vs BEST STOP")
    print("=" * 100)

    no_stop = results_df[results_df['name'] == 'No Stop Loss'].iloc[0]
    best_stop = results_df.loc[results_df['sharpe'].idxmax()]

    print(f"\n{'Metric':<25} {'No Stop':>15} {'Best Stop':>15} {'Improvement':>15}")
    print("-" * 75)
    print(f"{'Stop Method':<25} {'None':>15} {best_stop['name']:>15}")
    print(f"{'Total Return':<25} {no_stop['total_return']:>+14.1f}% {best_stop['total_return']:>+14.1f}% {best_stop['total_return']-no_stop['total_return']:>+14.1f}%")
    print(f"{'Sharpe Ratio':<25} {no_stop['sharpe']:>15.2f} {best_stop['sharpe']:>15.2f} {best_stop['sharpe']-no_stop['sharpe']:>+15.2f}")
    print(f"{'Win Rate':<25} {no_stop['win_rate']:>14.1f}% {best_stop['win_rate']:>14.1f}% {best_stop['win_rate']-no_stop['win_rate']:>+14.1f}%")
    print(f"{'Max Drawdown':<25} {no_stop['max_dd']:>14.1f}% {best_stop['max_dd']:>14.1f}% {best_stop['max_dd']-no_stop['max_dd']:>+14.1f}%")
    print(f"{'Profit Factor':<25} {no_stop['profit_factor']:>15.2f} {best_stop['profit_factor']:>15.2f} {best_stop['profit_factor']-no_stop['profit_factor']:>+15.2f}")
    print(f"{'Avg Winner':<25} {no_stop['avg_winner']:>+14.2f}% {best_stop['avg_winner']:>+14.2f}% {best_stop['avg_winner']-no_stop['avg_winner']:>+14.2f}%")
    print(f"{'Avg Loser':<25} {no_stop['avg_loser']:>+14.2f}% {best_stop['avg_loser']:>+14.2f}% {best_stop['avg_loser']-no_stop['avg_loser']:>+14.2f}%")
    print(f"{'W/L Ratio':<25} {no_stop['win_loss_ratio']:>15.2f} {best_stop['win_loss_ratio']:>15.2f} {best_stop['win_loss_ratio']-no_stop['win_loss_ratio']:>+15.2f}")

    # =========================================================================
    # WINNER/LOSER ANALYSIS WITH BEST STOP
    # =========================================================================
    print("\n" + "=" * 100)
    print(f"WINNER/LOSER ANALYSIS: {best_stop['name']}")
    print("=" * 100)

    wl = analyze_winners_losers(best_trades)
    print(f"\n{'Metric':<25} {'Winners':>15} {'Losers':>15}")
    print("-" * 60)
    print(f"{'Count':<25} {wl['n_winners']:>15} {wl['n_losers']:>15}")
    print(f"{'Average P&L':<25} {wl['avg_winner']:>+14.2f}% {wl['avg_loser']:>+14.2f}%")
    print(f"{'Max P&L':<25} {wl['max_winner']:>+14.2f}% {wl['max_loser']:>+14.2f}%")
    print(f"{'Win/Loss Ratio':<25} {wl['win_loss_ratio']:>15.2f}")

    # =========================================================================
    # BY STOP LOSS TYPE SUMMARY
    # =========================================================================
    print("\n" + "=" * 100)
    print("SUMMARY BY STOP LOSS TYPE")
    print("=" * 100)

    type_summary = results_df.groupby('type').agg({
        'total_return': 'mean',
        'sharpe': 'mean',
        'win_rate': 'mean',
        'max_dd': 'mean',
        'win_loss_ratio': 'mean'
    }).round(2)

    print(f"\n{'Type':<15} {'Avg Return%':>12} {'Avg Sharpe':>12} {'Avg WinRate':>12} {'Avg MaxDD%':>12} {'Avg W/L':>10}")
    print("-" * 75)
    for type_name, row in type_summary.iterrows():
        print(f"{type_name:<15} {row['total_return']:>+11.1f}% {row['sharpe']:>12.2f} "
              f"{row['win_rate']:>11.1f}% {row['max_dd']:>11.1f}% {row['win_loss_ratio']:>10.2f}")

    # =========================================================================
    # FINAL RECOMMENDATION
    # =========================================================================
    print("\n" + "=" * 100)
    print("FINAL RECOMMENDATION")
    print("=" * 100)

    print(f"""
    Based on the analysis, the recommended stop loss configuration is:

    >>> {best_stop['name']} <<<

    Key Improvements vs No Stop:
    - Sharpe: {no_stop['sharpe']:.2f} -> {best_stop['sharpe']:.2f} ({best_stop['sharpe']-no_stop['sharpe']:+.2f})
    - Max DD: {no_stop['max_dd']:.1f}% -> {best_stop['max_dd']:.1f}% ({best_stop['max_dd']-no_stop['max_dd']:+.1f}%)
    - W/L Ratio: {no_stop['win_loss_ratio']:.2f} -> {best_stop['win_loss_ratio']:.2f} ({best_stop['win_loss_ratio']-no_stop['win_loss_ratio']:+.2f})

    Strategy Settings:
    - Entry: CRSI < 35 (Long), CRSI > 85 (Short)
    - Exit: CRSI > 60 (Long), CRSI < 30 (Short)
    - Max Hold: 3 bars (12 hours)
    - Stop Loss: {best_stop['name']}
    """)

    print("=" * 100)
    print("END OF STOP LOSS OPTIMIZATION")
    print("=" * 100)


if __name__ == '__main__':
    main()
