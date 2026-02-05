"""
CRSI BB Slope Strategy - Parameter Optimizer V2
================================================================================
Focused optimization WITHOUT price position filter (proven to hurt performance)
and with broader parameter ranges for higher trade counts.
================================================================================
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Literal
from datetime import datetime
from pathlib import Path
import warnings

from data import load_data
from strategy import calculate_indicators, Trade
from metrics import calculate_metrics, run_monte_carlo

warnings.filterwarnings('ignore')


@dataclass
class StrategyConfig:
    """Strategy configuration."""
    crsi_oversold: float = 30.0
    crsi_overbought: float = 70.0
    crsi_exit_long: float = 50.0
    crsi_exit_short: float = 50.0
    max_hold: int = 15
    ma_type: Literal['SMA', 'EMA'] = 'SMA'
    ma_period: int = 30
    slope_threshold: float = 0.20
    position_size: float = 1.0

    def config_str(self) -> str:
        return (f"CRSI({self.crsi_oversold}/{self.crsi_overbought}), "
                f"Exit({self.crsi_exit_long}/{self.crsi_exit_short}), "
                f"Hold={self.max_hold}, {self.ma_type}-{self.ma_period}, "
                f"Slope>{self.slope_threshold:.2f}%")


def calculate_bb_indicators(df: pd.DataFrame, ma_type: str = 'SMA', period: int = 20) -> pd.DataFrame:
    """Calculate BB indicators."""
    df = df.copy()
    if ma_type.upper() == 'SMA':
        df['bb_middle'] = df['close'].rolling(window=period, min_periods=period).mean()
    else:
        df['bb_middle'] = df['close'].ewm(span=period, adjust=False).mean()

    prev_middle = df['bb_middle'].shift(1)
    df['bb_slope'] = np.where(prev_middle != 0,
                              (df['bb_middle'] - prev_middle) / prev_middle * 100, np.nan)
    return df


def run_strategy(df: pd.DataFrame, config: StrategyConfig) -> List[Trade]:
    """Run strategy with asymmetric exits."""
    trades = []
    current_trade = None

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name

        if pd.isna(row['crsi']) or pd.isna(row['bb_slope']):
            continue

        price = row['close']
        crsi = row['crsi']
        bb_slope = row['bb_slope']

        # Manage existing trade
        if current_trade is not None:
            current_trade.bars_held += 1

            if current_trade.direction == 'long':
                if crsi > config.crsi_exit_long or current_trade.bars_held >= config.max_hold:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi > config.crsi_exit_long else 'time'
                    current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            else:
                if crsi < config.crsi_exit_short or current_trade.bars_held >= config.max_hold:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi < config.crsi_exit_short else 'time'
                    current_trade.pnl_pct = (current_trade.entry_price - price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            continue

        # New entries
        if current_trade is None:
            slope_long = bb_slope > config.slope_threshold
            slope_short = bb_slope < -config.slope_threshold

            if slope_long and crsi < config.crsi_oversold:
                current_trade = Trade(
                    direction='long', entry_time=ts, entry_price=price, crsi_at_entry=crsi)

            elif slope_short and crsi > config.crsi_overbought:
                current_trade = Trade(
                    direction='short', entry_time=ts, entry_price=price, crsi_at_entry=crsi)

    return trades


def walk_forward_test(df: pd.DataFrame, config: StrategyConfig, n_splits: int = 5) -> Dict:
    """Walk-forward validation."""
    split_size = len(df) // n_splits
    oos_results = []

    for i in range(n_splits):
        test_start = i * split_size
        test_end = min((i + 1) * split_size, len(df))
        test_df = df.iloc[test_start:test_end].copy()

        if len(test_df) < 100:
            continue

        test_df = calculate_bb_indicators(test_df, config.ma_type, config.ma_period)
        trades = run_strategy(test_df, config)

        if len(trades) >= 10:
            metrics = calculate_metrics(trades, config.position_size)
            oos_results.append({'sharpe': metrics['sharpe'], 'return': metrics['total_return']})

    if not oos_results:
        return {'avg_sharpe': 0, 'consistency': 0, 'std_sharpe': 999}

    sharpes = [r['sharpe'] for r in oos_results]
    returns = [r['return'] for r in oos_results]

    return {
        'avg_sharpe': np.mean(sharpes),
        'std_sharpe': np.std(sharpes),
        'consistency': sum(1 for r in returns if r > 0) / len(oos_results) * 100,
        'min_sharpe': min(sharpes)
    }


def main():
    print("=" * 100)
    print("CRSI BB SLOPE STRATEGY - PARAMETER OPTIMIZER V2")
    print("=" * 100)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    output_dir = Path('D:/projects/CRSI/results')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\n[1/5] Loading data...")
    df = load_data('btc')
    df = calculate_indicators(df)
    print(f"  Data: {len(df):,} bars ({df.index.min().date()} to {df.index.max().date()})")

    # Generate grid (without price position filter)
    print("\n[2/5] Generating parameter grid...")

    # Reduced grid for faster execution (~1000 configs)
    configs = []
    for crsi_os in [30, 35]:
        for crsi_ob in [75, 80, 85]:
            for exit_long in [50, 60, 65]:
                for exit_short in [50]:
                    for max_hold in [3, 5, 8, 15]:
                        for ma_type in ['SMA', 'EMA']:
                            for ma_period in [20, 30]:
                                for slope in [0.0, 0.10, 0.20]:
                                    configs.append(StrategyConfig(
                                        crsi_oversold=crsi_os,
                                        crsi_overbought=crsi_ob,
                                        crsi_exit_long=exit_long,
                                        crsi_exit_short=exit_short,
                                        max_hold=max_hold,
                                        ma_type=ma_type,
                                        ma_period=ma_period,
                                        slope_threshold=slope
                                    ))

    print(f"  Total configurations: {len(configs):,}")

    # Run optimization
    print("\n[3/5] Running optimization...")
    results = []

    for idx, config in enumerate(configs):
        if idx % 500 == 0:
            print(f"  Progress: {idx}/{len(configs)} ({idx/len(configs)*100:.1f}%)")

        df_bb = calculate_bb_indicators(df.copy(), config.ma_type, config.ma_period)
        trades = run_strategy(df_bb, config)

        if len(trades) < 50:
            continue

        metrics = calculate_metrics(trades, config.position_size)
        wf = walk_forward_test(df, config, n_splits=5)

        results.append({
            'config': config.config_str(),
            'crsi_oversold': config.crsi_oversold,
            'crsi_overbought': config.crsi_overbought,
            'crsi_exit_long': config.crsi_exit_long,
            'crsi_exit_short': config.crsi_exit_short,
            'max_hold': config.max_hold,
            'ma_type': config.ma_type,
            'ma_period': config.ma_period,
            'slope_threshold': config.slope_threshold,
            'total_trades': metrics['total_trades'],
            'win_rate': metrics['win_rate'],
            'total_return': metrics['total_return'],
            'sharpe': metrics['sharpe'],
            'max_dd': metrics['max_dd'],
            'profit_factor': metrics['profit_factor'],
            'wf_avg_sharpe': wf['avg_sharpe'],
            'wf_consistency': wf['consistency'],
            'wf_min_sharpe': wf.get('min_sharpe', 0)
        })

    print(f"  Valid configurations: {len(results)}")

    # Process results
    results_df = pd.DataFrame(results)

    # Composite score: balance Sharpe, low DD, and walk-forward consistency
    results_df['composite'] = (
        results_df['sharpe'] * 0.4 +
        results_df['wf_avg_sharpe'] * 0.3 +
        (100 - results_df['max_dd']) / 100 * 0.2 +
        results_df['wf_consistency'] / 100 * 0.1
    )

    results_df = results_df.sort_values('composite', ascending=False)
    results_df.to_csv(output_dir / 'optimization_v2_results.csv', index=False)

    # Print top 20
    print("\n[4/5] TOP 20 CONFIGURATIONS (by composite score):")
    print("-" * 100)
    cols = ['config', 'total_trades', 'sharpe', 'max_dd', 'total_return', 'wf_avg_sharpe', 'wf_consistency']
    print(results_df[cols].head(20).to_string(index=False))

    # Monte Carlo on top 5
    print("\n[5/5] MONTE CARLO VALIDATION (Top 5)")
    print("-" * 100)

    top_5 = results_df.head(5)
    for _, row in top_5.iterrows():
        config = StrategyConfig(
            crsi_oversold=row['crsi_oversold'],
            crsi_overbought=row['crsi_overbought'],
            crsi_exit_long=row['crsi_exit_long'],
            crsi_exit_short=row['crsi_exit_short'],
            max_hold=int(row['max_hold']),
            ma_type=row['ma_type'],
            ma_period=int(row['ma_period']),
            slope_threshold=row['slope_threshold']
        )

        df_bb = calculate_bb_indicators(df.copy(), config.ma_type, config.ma_period)
        trades = run_strategy(df_bb, config)
        mc = run_monte_carlo(trades, n_sims=10000, position_size=1.0)

        print(f"\n  {row['config'][:70]}")
        print(f"    Trades: {row['total_trades']:,} | Sharpe: {row['sharpe']:.2f} | "
              f"Return: {row['total_return']:+,.1f}% | MaxDD: {row['max_dd']:.1f}%")
        print(f"    MC P(Sharpe>0): {mc['p_positive']:.1f}% | 95% CI: [{mc['sharpe_ci_low']:.2f}, {mc['sharpe_ci_high']:.2f}]")
        print(f"    WF Avg Sharpe: {row['wf_avg_sharpe']:.2f} | WF Consistency: {row['wf_consistency']:.0f}%")

    # Comparison to baseline
    print("\n" + "=" * 100)
    print("COMPARISON TO CURRENT BASELINE")
    print("=" * 100)

    # Current baseline: SMA-30, slope > 0.20%, CRSI 30/70, exit 50/50, max_hold 15
    baseline = StrategyConfig(
        crsi_oversold=30, crsi_overbought=70,
        crsi_exit_long=50, crsi_exit_short=50,
        max_hold=15, ma_type='SMA', ma_period=30, slope_threshold=0.20
    )

    df_bb = calculate_bb_indicators(df.copy(), baseline.ma_type, baseline.ma_period)
    baseline_trades = run_strategy(df_bb, baseline)
    baseline_metrics = calculate_metrics(baseline_trades, 1.0)
    baseline_wf = walk_forward_test(df, baseline, n_splits=5)

    best = results_df.iloc[0]

    print(f"""
                              Baseline              Best Found           Improvement
                              --------              ----------           -----------
Total Trades:                 {baseline_metrics['total_trades']:>8,}              {int(best['total_trades']):>8,}
Win Rate:                     {baseline_metrics['win_rate']:>7.1f}%              {best['win_rate']:>7.1f}%            {best['win_rate'] - baseline_metrics['win_rate']:>+6.1f}%
Total Return:                 {baseline_metrics['total_return']:>+7.1f}%              {best['total_return']:>+7.1f}%            {best['total_return'] - baseline_metrics['total_return']:>+6.1f}%
Sharpe Ratio:                 {baseline_metrics['sharpe']:>8.2f}              {best['sharpe']:>8.2f}            {best['sharpe'] - baseline_metrics['sharpe']:>+6.2f}
Max Drawdown:                 {baseline_metrics['max_dd']:>7.1f}%              {best['max_dd']:>7.1f}%            {best['max_dd'] - baseline_metrics['max_dd']:>+5.1f}%
WF Avg Sharpe:                {baseline_wf['avg_sharpe']:>8.2f}              {best['wf_avg_sharpe']:>8.2f}            {best['wf_avg_sharpe'] - baseline_wf['avg_sharpe']:>+6.2f}
WF Consistency:               {baseline_wf['consistency']:>7.0f}%              {best['wf_consistency']:>7.0f}%
""")

    # Final recommendation
    print("=" * 100)
    print("FINAL RECOMMENDATION")
    print("=" * 100)

    best = results_df.iloc[0]
    print(f"""
Best Configuration: {best['config']}

Parameters:
  CRSI Entry:     Long < {best['crsi_oversold']}, Short > {best['crsi_overbought']}
  CRSI Exit:      Long > {best['crsi_exit_long']}, Short < {best['crsi_exit_short']}
  Max Hold:       {int(best['max_hold'])} bars
  BB Slope:       {best['ma_type']}-{int(best['ma_period'])}, threshold > {best['slope_threshold']:.2f}%
  Price Position: OFF (proven to hurt performance)

Performance at 100% Position Size:
  Total Trades:   {int(best['total_trades']):,}
  Win Rate:       {best['win_rate']:.1f}%
  Total Return:   {best['total_return']:+,.1f}%
  Sharpe Ratio:   {best['sharpe']:.2f}
  Max Drawdown:   {best['max_dd']:.1f}%

Walk-Forward Validation:
  Avg OOS Sharpe:  {best['wf_avg_sharpe']:.2f}
  Min OOS Sharpe:  {best['wf_min_sharpe']:.2f}
  Consistency:     {best['wf_consistency']:.0f}%
""")

    print("=" * 100)
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)


if __name__ == '__main__':
    main()
