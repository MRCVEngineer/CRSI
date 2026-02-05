"""
Phase 3: Combined CRSI + Trend Filter Edge Analysis
================================================================================
Test CRSI edge WITHIN trend-filtered regimes and combine into strategies.

Key Questions to Answer:
1. Does CRSI behave differently in uptrend vs downtrend?
2. Should we trade MOMENTUM (high CRSI = long) or MEAN REVERSION (low CRSI = long)?
3. What is the optimal combination?

Based on Phase 1-2 findings:
- Raw CRSI shows MOMENTUM (not mean reversion)
- EMA(200) is the best trend filter
================================================================================
"""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List, Optional, Literal

project_root = Path(__file__).parent.parent


@dataclass
class Trade:
    direction: Literal['long', 'short']
    entry_time: datetime
    entry_price: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl_pct: float = 0.0
    bars_held: int = 0
    exit_reason: str = ''


def load_data():
    """Load BTC 4H data."""
    path = project_root / 'data' / 'BTCUSDT_4h.csv'
    df = pd.read_csv(path)
    df['timestamp'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('timestamp', inplace=True)
    df = df[['open', 'high', 'low', 'close']].copy()
    return df


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate CRSI and trend indicators."""
    df = df.copy()

    # RSI helper
    def calc_rsi(series, period):
        delta = series.diff()
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)
        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    # RSI(3)
    df['rsi_3'] = calc_rsi(df['close'], 3)

    # Streak
    up_streak = np.zeros(len(df))
    down_streak = np.zeros(len(df))
    for i in range(1, len(df)):
        if df['close'].iloc[i] > df['close'].iloc[i-1]:
            up_streak[i] = up_streak[i-1] + 1
        elif df['close'].iloc[i] < df['close'].iloc[i-1]:
            down_streak[i] = down_streak[i-1] + 1
    streak = up_streak - down_streak

    # StreakRSI
    streak_series = pd.Series(streak, index=df.index)
    streak_delta = streak_series.diff()
    streak_gain = streak_delta.where(streak_delta > 0, 0)
    streak_loss = (-streak_delta).where(streak_delta < 0, 0)
    streak_avg_gain = streak_gain.ewm(span=2, adjust=False).mean()
    streak_avg_loss = streak_loss.ewm(span=2, adjust=False).mean()
    streak_rs = streak_avg_gain / streak_avg_loss.replace(0, np.nan)
    df['streak_rsi'] = 100 - (100 / (1 + streak_rs))

    # PercentRank
    df['return'] = df['close'].pct_change()
    def pct_rank(x):
        if len(x) > 1:
            return np.sum(x[-1] > x[:-1]) / (len(x) - 1) * 100
        return 50
    df['pct_rank'] = df['return'].rolling(100).apply(pct_rank, raw=True)

    # CRSI
    df['crsi'] = (df['rsi_3'].fillna(50) + df['streak_rsi'].fillna(50) + df['pct_rank'].fillna(50)) / 3

    # Trend filters
    df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['sma_200'] = df['close'].rolling(200).mean()
    df['uptrend'] = df['close'] > df['ema_200']
    df['downtrend'] = df['close'] < df['ema_200']

    return df


def test_crsi_within_trend(df: pd.DataFrame) -> dict:
    """
    Test CRSI edge WITHIN each trend regime.
    This answers: Does CRSI predict differently in uptrend vs downtrend?
    """
    results = {'uptrend': {}, 'downtrend': {}}
    horizons = [1, 2, 4, 8, 12]

    # Calculate forward returns
    for h in horizons:
        df[f'fwd_{h}'] = (df['close'].shift(-h) / df['close'] - 1) * 100

    for regime, mask_col in [('uptrend', 'uptrend'), ('downtrend', 'downtrend')]:
        regime_df = df[df[mask_col] == True].copy()

        # Test oversold in this regime
        for thresh in [5, 10, 15, 20, 25, 30]:
            signal_mask = regime_df['crsi'] < thresh
            for h in horizons:
                fwd_col = f'fwd_{h}'
                signal_ret = regime_df.loc[signal_mask, fwd_col].dropna()
                baseline_ret = regime_df.loc[~signal_mask, fwd_col].dropna()

                if len(signal_ret) >= 30:
                    t_stat, p_val = stats.ttest_ind(signal_ret, baseline_ret)
                    key = f'oversold_{thresh}_{h}bar'
                    results[regime][key] = {
                        'n': len(signal_ret),
                        'mean': signal_ret.mean(),
                        'baseline': baseline_ret.mean(),
                        'edge': signal_ret.mean() - baseline_ret.mean(),
                        't_stat': t_stat,
                        'p_val': p_val
                    }

        # Test overbought in this regime
        for thresh in [95, 90, 85, 80, 75, 70]:
            signal_mask = regime_df['crsi'] > thresh
            for h in horizons:
                fwd_col = f'fwd_{h}'
                signal_ret = regime_df.loc[signal_mask, fwd_col].dropna()
                baseline_ret = regime_df.loc[~signal_mask, fwd_col].dropna()

                if len(signal_ret) >= 30:
                    t_stat, p_val = stats.ttest_ind(signal_ret, baseline_ret)
                    key = f'overbought_{thresh}_{h}bar'
                    results[regime][key] = {
                        'n': len(signal_ret),
                        'mean': signal_ret.mean(),
                        'baseline': baseline_ret.mean(),
                        'edge': signal_ret.mean() - baseline_ret.mean(),
                        't_stat': t_stat,
                        'p_val': p_val
                    }

    return results


def run_strategy(df: pd.DataFrame, strategy_type: str,
                 crsi_entry_thresh: float, crsi_exit_thresh: float = 50,
                 max_hold: int = 12, use_trend_filter: bool = True) -> List[Trade]:
    """
    Run a trading strategy.

    strategy_type:
      - 'momentum_long': LONG when CRSI > threshold AND uptrend
      - 'momentum_short': SHORT when CRSI < threshold AND downtrend
      - 'reversion_long': LONG when CRSI < threshold AND uptrend
      - 'reversion_short': SHORT when CRSI > threshold AND downtrend
    """
    trades = []
    current_trade = None

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name

        if pd.isna(row['crsi']) or pd.isna(row['ema_200']):
            continue

        price = row['close']
        crsi = row['crsi']
        uptrend = row['uptrend']
        downtrend = row['downtrend']

        # Manage existing trade
        if current_trade is not None:
            current_trade.bars_held += 1

            # Exit conditions
            exit_signal = False
            if current_trade.direction == 'long':
                if strategy_type.startswith('momentum'):
                    exit_signal = crsi < crsi_exit_thresh
                else:  # reversion
                    exit_signal = crsi > crsi_exit_thresh
            else:  # short
                if strategy_type.startswith('momentum'):
                    exit_signal = crsi > crsi_exit_thresh
                else:  # reversion
                    exit_signal = crsi < crsi_exit_thresh

            if exit_signal or current_trade.bars_held >= max_hold:
                current_trade.exit_time = ts
                current_trade.exit_price = price
                current_trade.exit_reason = 'signal' if exit_signal else 'time'
                if current_trade.direction == 'long':
                    current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                else:
                    current_trade.pnl_pct = (current_trade.entry_price - price) / current_trade.entry_price * 100
                trades.append(current_trade)
                current_trade = None
            continue

        # Entry conditions
        if current_trade is None:
            enter_long = False
            enter_short = False

            if strategy_type == 'momentum_long':
                # LONG when CRSI high (momentum) in uptrend
                enter_long = crsi > crsi_entry_thresh and (uptrend if use_trend_filter else True)

            elif strategy_type == 'momentum_short':
                # SHORT when CRSI low (momentum) in downtrend
                enter_short = crsi < crsi_entry_thresh and (downtrend if use_trend_filter else True)

            elif strategy_type == 'reversion_long':
                # LONG when CRSI low (buy dip) in uptrend
                enter_long = crsi < crsi_entry_thresh and (uptrend if use_trend_filter else True)

            elif strategy_type == 'reversion_short':
                # SHORT when CRSI high (sell rally) in downtrend
                enter_short = crsi > crsi_entry_thresh and (downtrend if use_trend_filter else True)

            if enter_long:
                current_trade = Trade(
                    direction='long',
                    entry_time=ts,
                    entry_price=price
                )
            elif enter_short:
                current_trade = Trade(
                    direction='short',
                    entry_time=ts,
                    entry_price=price
                )

    # Close open trade
    if current_trade is not None:
        last = df.iloc[-1]
        current_trade.exit_time = last.name
        current_trade.exit_price = last['close']
        current_trade.exit_reason = 'end'
        if current_trade.direction == 'long':
            current_trade.pnl_pct = (last['close'] - current_trade.entry_price) / current_trade.entry_price * 100
        else:
            current_trade.pnl_pct = (current_trade.entry_price - last['close']) / current_trade.entry_price * 100
        trades.append(current_trade)

    return trades


def calculate_metrics(trades: List[Trade], position_size: float = 0.5) -> dict:
    """Calculate strategy metrics."""
    if not trades:
        return {'n': 0, 'win_rate': 0, 'return': 0, 'sharpe': 0, 'max_dd': 0, 'pf': 0}

    # Compounded equity
    equity = 1.0
    peak = 1.0
    max_dd = 0.0

    sorted_trades = sorted(trades, key=lambda t: t.exit_time)

    for t in sorted_trades:
        ret = t.pnl_pct / 100 * position_size
        equity *= (1 + ret)
        equity = max(equity, 0.001)
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        max_dd = max(max_dd, dd)

    total_return = (equity - 1) * 100

    # Daily returns for Sharpe
    first_date = pd.Timestamp(sorted_trades[0].exit_time).normalize()
    last_date = pd.Timestamp(sorted_trades[-1].exit_time).normalize()
    date_range = pd.date_range(start=first_date, end=last_date, freq='D')
    daily_returns = pd.Series(0.0, index=date_range)

    for t in sorted_trades:
        exit_date = pd.Timestamp(t.exit_time).normalize()
        if exit_date in daily_returns.index:
            daily_returns[exit_date] += t.pnl_pct / 100 * position_size

    sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(365) if daily_returns.std() > 0 else 0

    # Win rate and profit factor
    wins = [t for t in trades if t.pnl_pct > 0]
    losses = [t for t in trades if t.pnl_pct <= 0]
    win_rate = len(wins) / len(trades) * 100

    gross_profit = sum(t.pnl_pct for t in wins) if wins else 0
    gross_loss = abs(sum(t.pnl_pct for t in losses)) if losses else 0.0001
    pf = gross_profit / gross_loss if gross_loss > 0 else 999

    avg_pnl = np.mean([t.pnl_pct for t in trades])

    return {
        'n': len(trades),
        'win_rate': round(win_rate, 1),
        'return': round(total_return, 1),
        'sharpe': round(sharpe, 2),
        'max_dd': round(max_dd * 100, 1),
        'pf': round(pf, 2),
        'avg_pnl': round(avg_pnl, 3)
    }


def run_monte_carlo(trades: List[Trade], n_sims: int = 5000) -> dict:
    """Monte Carlo validation."""
    if len(trades) < 20:
        return {'p_positive': 0, 'ci_low': 0, 'ci_high': 0}

    pnls = [t.pnl_pct for t in trades]
    n = len(pnls)

    sim_sharpes = []
    for _ in range(n_sims):
        sampled = np.random.choice(pnls, size=n, replace=True)
        mean_pnl = np.mean(sampled)
        std_pnl = np.std(sampled)
        sharpe = (mean_pnl / std_pnl) * np.sqrt(n / 8.5) if std_pnl > 0 else 0
        sim_sharpes.append(sharpe)

    return {
        'p_positive': round(np.mean([s > 0 for s in sim_sharpes]) * 100, 1),
        'ci_low': round(np.percentile(sim_sharpes, 2.5), 2),
        'ci_high': round(np.percentile(sim_sharpes, 97.5), 2)
    }


def main():
    print("=" * 120)
    print("PHASE 3: COMBINED CRSI + TREND FILTER EDGE ANALYSIS")
    print("=" * 120)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Load and prepare data
    print("Loading data...")
    df = load_data()
    df = calculate_indicators(df)
    print(f"Data: {len(df)} bars from {df.index.min()} to {df.index.max()}")

    # Count regime bars
    uptrend_bars = df['uptrend'].sum()
    downtrend_bars = df['downtrend'].sum()
    print(f"Uptrend bars: {uptrend_bars} ({uptrend_bars/len(df)*100:.1f}%)")
    print(f"Downtrend bars: {downtrend_bars} ({downtrend_bars/len(df)*100:.1f}%)")

    # =========================================================================
    # PART 1: Test CRSI edge WITHIN each trend regime
    # =========================================================================
    print("\n" + "=" * 120)
    print("PART 1: CRSI EDGE WITHIN TREND REGIMES")
    print("=" * 120)
    print("Question: Does CRSI predict differently in uptrend vs downtrend?\n")

    regime_results = test_crsi_within_trend(df)

    # Show oversold results in uptrend (this is the mean reversion setup)
    print("--- OVERSOLD (CRSI < threshold) IN UPTREND ---")
    print("This is the MEAN REVERSION setup: Buy the dip in a bull market")
    print(f"{'Threshold':<12} {'Horizon':<10} {'N':>8} {'Mean%':>10} {'Edge%':>10} {'P-value':>10} {'Sig?':>6}")
    print("-" * 75)

    for thresh in [5, 10, 15, 20, 25, 30]:
        for h in [1, 4, 8, 12]:
            key = f'oversold_{thresh}_{h}bar'
            if key in regime_results['uptrend']:
                r = regime_results['uptrend'][key]
                sig = "***" if r['p_val'] < 0.01 else "**" if r['p_val'] < 0.05 else "*" if r['p_val'] < 0.1 else ""
                print(f"CRSI < {thresh:<5} {h*4}h{'':<5} {r['n']:>8} {r['mean']:>+9.3f}% {r['edge']:>+9.3f}% {r['p_val']:>10.4f} {sig:>6}")

    # Show overbought results in uptrend (this is the momentum setup)
    print("\n--- OVERBOUGHT (CRSI > threshold) IN UPTREND ---")
    print("This is the MOMENTUM setup: Ride the trend when strong")
    print(f"{'Threshold':<12} {'Horizon':<10} {'N':>8} {'Mean%':>10} {'Edge%':>10} {'P-value':>10} {'Sig?':>6}")
    print("-" * 75)

    for thresh in [95, 90, 85, 80, 75, 70]:
        for h in [1, 4, 8, 12]:
            key = f'overbought_{thresh}_{h}bar'
            if key in regime_results['uptrend']:
                r = regime_results['uptrend'][key]
                sig = "***" if r['p_val'] < 0.01 else "**" if r['p_val'] < 0.05 else "*" if r['p_val'] < 0.1 else ""
                print(f"CRSI > {thresh:<5} {h*4}h{'':<5} {r['n']:>8} {r['mean']:>+9.3f}% {r['edge']:>+9.3f}% {r['p_val']:>10.4f} {sig:>6}")

    # Show oversold results in downtrend (this is momentum short setup)
    print("\n--- OVERSOLD (CRSI < threshold) IN DOWNTREND ---")
    print("This is the MOMENTUM SHORT setup: Follow weakness in bear market")
    print(f"{'Threshold':<12} {'Horizon':<10} {'N':>8} {'Mean%':>10} {'Edge%':>10} {'P-value':>10} {'Sig?':>6}")
    print("-" * 75)

    for thresh in [5, 10, 15, 20, 25, 30]:
        for h in [1, 4, 8, 12]:
            key = f'oversold_{thresh}_{h}bar'
            if key in regime_results['downtrend']:
                r = regime_results['downtrend'][key]
                sig = "***" if r['p_val'] < 0.01 else "**" if r['p_val'] < 0.05 else "*" if r['p_val'] < 0.1 else ""
                print(f"CRSI < {thresh:<5} {h*4}h{'':<5} {r['n']:>8} {r['mean']:>+9.3f}% {r['edge']:>+9.3f}% {r['p_val']:>10.4f} {sig:>6}")

    # Show overbought results in downtrend (this is mean reversion short setup)
    print("\n--- OVERBOUGHT (CRSI > threshold) IN DOWNTREND ---")
    print("This is the MEAN REVERSION SHORT setup: Sell the rally in bear market")
    print(f"{'Threshold':<12} {'Horizon':<10} {'N':>8} {'Mean%':>10} {'Edge%':>10} {'P-value':>10} {'Sig?':>6}")
    print("-" * 75)

    for thresh in [95, 90, 85, 80, 75, 70]:
        for h in [1, 4, 8, 12]:
            key = f'overbought_{thresh}_{h}bar'
            if key in regime_results['downtrend']:
                r = regime_results['downtrend'][key]
                sig = "***" if r['p_val'] < 0.01 else "**" if r['p_val'] < 0.05 else "*" if r['p_val'] < 0.1 else ""
                print(f"CRSI > {thresh:<5} {h*4}h{'':<5} {r['n']:>8} {r['mean']:>+9.3f}% {r['edge']:>+9.3f}% {r['p_val']:>10.4f} {sig:>6}")

    # =========================================================================
    # PART 2: Compare Trading Strategies
    # =========================================================================
    print("\n" + "=" * 120)
    print("PART 2: STRATEGY COMPARISON - MOMENTUM vs MEAN REVERSION")
    print("=" * 120)
    print()

    strategies_to_test = [
        # Momentum strategies
        ('MOMENTUM: Long when CRSI>90 + Uptrend', 'momentum_long', 90, 50, True),
        ('MOMENTUM: Long when CRSI>85 + Uptrend', 'momentum_long', 85, 50, True),
        ('MOMENTUM: Long when CRSI>80 + Uptrend', 'momentum_long', 80, 50, True),
        ('MOMENTUM: Short when CRSI<10 + Downtrend', 'momentum_short', 10, 50, True),
        ('MOMENTUM: Short when CRSI<15 + Downtrend', 'momentum_short', 15, 50, True),
        ('MOMENTUM: Short when CRSI<20 + Downtrend', 'momentum_short', 20, 50, True),

        # Mean Reversion strategies
        ('REVERSION: Long when CRSI<10 + Uptrend', 'reversion_long', 10, 50, True),
        ('REVERSION: Long when CRSI<15 + Uptrend', 'reversion_long', 15, 50, True),
        ('REVERSION: Long when CRSI<20 + Uptrend', 'reversion_long', 20, 50, True),
        ('REVERSION: Long when CRSI<30 + Uptrend', 'reversion_long', 30, 50, True),
        ('REVERSION: Short when CRSI>90 + Downtrend', 'reversion_short', 90, 50, True),
        ('REVERSION: Short when CRSI>85 + Downtrend', 'reversion_short', 85, 50, True),
        ('REVERSION: Short when CRSI>80 + Downtrend', 'reversion_short', 80, 50, True),
        ('REVERSION: Short when CRSI>70 + Downtrend', 'reversion_short', 70, 50, True),
    ]

    print(f"{'Strategy':<50} {'N':>6} {'WR%':>7} {'Return%':>10} {'Sharpe':>8} {'MaxDD%':>8} {'PF':>6} {'MC P>0':>8}")
    print("-" * 115)

    all_results = []

    for name, strat_type, entry_thresh, exit_thresh, use_filter in strategies_to_test:
        trades = run_strategy(df, strat_type, entry_thresh, exit_thresh, max_hold=12, use_trend_filter=use_filter)
        metrics = calculate_metrics(trades)
        mc = run_monte_carlo(trades)

        all_results.append({
            'name': name,
            'type': strat_type,
            'entry': entry_thresh,
            'metrics': metrics,
            'mc': mc
        })

        print(f"{name:<50} {metrics['n']:>6} {metrics['win_rate']:>6.1f}% {metrics['return']:>+9.1f}% "
              f"{metrics['sharpe']:>8.2f} {metrics['max_dd']:>7.1f}% {metrics['pf']:>6.2f} {mc['p_positive']:>7.1f}%")

    # =========================================================================
    # PART 3: Best Strategies Analysis
    # =========================================================================
    print("\n" + "=" * 120)
    print("PART 3: BEST STRATEGIES ANALYSIS")
    print("=" * 120)

    # Sort by Sharpe
    sorted_results = sorted(all_results, key=lambda x: x['metrics']['sharpe'], reverse=True)

    print("\nTop 5 Strategies by Sharpe Ratio:")
    print("-" * 80)
    for i, r in enumerate(sorted_results[:5], 1):
        print(f"{i}. {r['name']}")
        print(f"   Sharpe: {r['metrics']['sharpe']:.2f}, Return: {r['metrics']['return']:+.1f}%, "
              f"WR: {r['metrics']['win_rate']:.1f}%, MC P>0: {r['mc']['p_positive']:.1f}%")

    print("\nBottom 5 Strategies by Sharpe Ratio:")
    print("-" * 80)
    for i, r in enumerate(sorted_results[-5:], 1):
        print(f"{i}. {r['name']}")
        print(f"   Sharpe: {r['metrics']['sharpe']:.2f}, Return: {r['metrics']['return']:+.1f}%, "
              f"WR: {r['metrics']['win_rate']:.1f}%, MC P>0: {r['mc']['p_positive']:.1f}%")

    # =========================================================================
    # PART 4: Key Finding Summary
    # =========================================================================
    print("\n" + "=" * 120)
    print("PART 4: KEY FINDINGS SUMMARY")
    print("=" * 120)

    # Separate momentum vs reversion
    momentum_results = [r for r in all_results if 'MOMENTUM' in r['name']]
    reversion_results = [r for r in all_results if 'REVERSION' in r['name']]

    avg_momentum_sharpe = np.mean([r['metrics']['sharpe'] for r in momentum_results])
    avg_reversion_sharpe = np.mean([r['metrics']['sharpe'] for r in reversion_results])

    best_momentum = max(momentum_results, key=lambda x: x['metrics']['sharpe'])
    best_reversion = max(reversion_results, key=lambda x: x['metrics']['sharpe'])

    print(f"""
MOMENTUM vs MEAN REVERSION:
----------------------------
Average Momentum Sharpe:    {avg_momentum_sharpe:+.2f}
Average Reversion Sharpe:   {avg_reversion_sharpe:+.2f}

Best Momentum Strategy:     {best_momentum['name']}
                           Sharpe: {best_momentum['metrics']['sharpe']:.2f}, Return: {best_momentum['metrics']['return']:+.1f}%

Best Reversion Strategy:    {best_reversion['name']}
                           Sharpe: {best_reversion['metrics']['sharpe']:.2f}, Return: {best_reversion['metrics']['return']:+.1f}%

WINNER: {'MOMENTUM' if avg_momentum_sharpe > avg_reversion_sharpe else 'MEAN REVERSION'}

KEY INSIGHT:
""")

    if avg_momentum_sharpe > avg_reversion_sharpe:
        print("""
The MOMENTUM approach works better than MEAN REVERSION for CRSI.
This aligns with our Phase 1 finding that raw CRSI shows momentum (not mean reversion).

RECOMMENDED STRATEGY:
- LONG when CRSI > 80-90 AND price > EMA(200) (ride momentum in uptrend)
- SHORT when CRSI < 10-20 AND price < EMA(200) (follow weakness in downtrend)
""")
    else:
        print("""
The MEAN REVERSION approach works better than MOMENTUM for CRSI.
The trend filter transforms CRSI's raw momentum signal into a reversion opportunity.

RECOMMENDED STRATEGY:
- LONG when CRSI < 20-30 AND price > EMA(200) (buy dips in uptrend)
- SHORT when CRSI > 70-80 AND price < EMA(200) (sell rallies in downtrend)
""")


if __name__ == '__main__':
    main()
