"""
Final Validation: Optimized CRSI Strategy
================================================================================
1. Compare WITH vs WITHOUT BB slope filter
2. Run comprehensive Monte Carlo validation
3. Run extended walk-forward (more periods)
4. Compare to web dashboard parameters
5. Generate final recommendation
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
class Config:
    crsi_oversold: float
    crsi_overbought: float
    crsi_exit_long: float
    crsi_exit_short: float
    max_hold: int
    ma_type: str = 'SMA'
    ma_period: int = 30
    slope_threshold: float = 0.20
    use_slope_filter: bool = True

    def __str__(self):
        slope_str = f"{self.ma_type}-{self.ma_period}, slope>{self.slope_threshold:.2f}%" if self.use_slope_filter else "No slope filter"
        return (f"CRSI({self.crsi_oversold}/{self.crsi_overbought}), "
                f"Exit({self.crsi_exit_long}/{self.crsi_exit_short}), "
                f"Hold={self.max_hold}, {slope_str}")


def calculate_bb_slope(df: pd.DataFrame, ma_type: str, period: int) -> pd.DataFrame:
    df = df.copy()
    if ma_type == 'SMA':
        df['bb_middle'] = df['close'].rolling(period).mean()
    else:
        df['bb_middle'] = df['close'].ewm(span=period, adjust=False).mean()

    prev = df['bb_middle'].shift(1)
    df['bb_slope'] = np.where(prev != 0, (df['bb_middle'] - prev) / prev * 100, np.nan)
    return df


def run_strategy(df: pd.DataFrame, config: Config) -> List[Trade]:
    trades = []
    current_trade = None

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name

        if pd.isna(row['crsi']):
            continue

        price = row['close']
        crsi = row['crsi']

        # Check slope filter if enabled
        if config.use_slope_filter:
            if pd.isna(row.get('bb_slope', np.nan)):
                continue
            bb_slope = row['bb_slope']
            slope_long = bb_slope > config.slope_threshold
            slope_short = bb_slope < -config.slope_threshold
        else:
            slope_long = True
            slope_short = True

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
            if slope_long and crsi < config.crsi_oversold:
                current_trade = Trade(direction='long', entry_time=ts, entry_price=price, crsi_at_entry=crsi)
            elif slope_short and crsi > config.crsi_overbought:
                current_trade = Trade(direction='short', entry_time=ts, entry_price=price, crsi_at_entry=crsi)

    return trades


def walk_forward_extended(df_base: pd.DataFrame, config: Config, n_splits: int = 8) -> Dict:
    """Extended walk-forward with more periods for robustness check."""
    split_size = len(df_base) // n_splits
    results = []

    for i in range(n_splits):
        test_start = i * split_size
        test_end = min((i + 1) * split_size, len(df_base))
        test_df = df_base.iloc[test_start:test_end].copy()

        if len(test_df) < 100:
            continue

        if config.use_slope_filter:
            test_df = calculate_bb_slope(test_df, config.ma_type, config.ma_period)

        trades = run_strategy(test_df, config)

        if len(trades) >= 5:
            metrics = calculate_metrics(trades, 1.0)
            results.append({
                'period': i + 1,
                'start': test_df.index[0].strftime('%Y-%m'),
                'end': test_df.index[-1].strftime('%Y-%m'),
                'trades': metrics['total_trades'],
                'return': metrics['total_return'],
                'sharpe': metrics['sharpe'],
                'max_dd': metrics['max_dd']
            })

    if not results:
        return {'avg_sharpe': 0, 'consistency': 0}

    sharpes = [r['sharpe'] for r in results]
    returns = [r['return'] for r in results]

    return {
        'avg_sharpe': np.mean(sharpes),
        'std_sharpe': np.std(sharpes),
        'min_sharpe': min(sharpes),
        'max_sharpe': max(sharpes),
        'consistency': sum(1 for r in returns if r > 0) / len(results) * 100,
        'periods': results
    }


def main():
    print("=" * 100)
    print("FINAL VALIDATION: OPTIMIZED CRSI STRATEGY")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Load data
    df = load_data('btc')
    df = calculate_indicators(df)
    print(f"Data: {len(df):,} bars ({df.index.min().date()} to {df.index.max().date()})")

    # Define configurations to test
    configs = {
        'Optimized (with BB slope)': Config(
            crsi_oversold=35, crsi_overbought=85,
            crsi_exit_long=65, crsi_exit_short=50,
            max_hold=3, ma_type='SMA', ma_period=30,
            slope_threshold=0.20, use_slope_filter=True
        ),
        'Optimized (NO BB slope)': Config(
            crsi_oversold=35, crsi_overbought=85,
            crsi_exit_long=65, crsi_exit_short=50,
            max_hold=3, use_slope_filter=False
        ),
        'Web Dashboard params': Config(
            crsi_oversold=35, crsi_overbought=85,
            crsi_exit_long=65, crsi_exit_short=50,
            max_hold=3, use_slope_filter=False
        ),
        'Current Baseline': Config(
            crsi_oversold=30, crsi_overbought=70,
            crsi_exit_long=50, crsi_exit_short=50,
            max_hold=15, ma_type='SMA', ma_period=30,
            slope_threshold=0.20, use_slope_filter=True
        ),
    }

    # Evaluate each configuration
    print("\n" + "=" * 100)
    print("CONFIGURATION COMPARISON")
    print("=" * 100)

    results = {}
    for name, config in configs.items():
        df_test = df.copy()
        if config.use_slope_filter:
            df_test = calculate_bb_slope(df_test, config.ma_type, config.ma_period)

        trades = run_strategy(df_test, config)
        metrics = calculate_metrics(trades, 1.0)
        mc = run_monte_carlo(trades, n_sims=10000, position_size=1.0)
        wf = walk_forward_extended(df, config, n_splits=8)

        results[name] = {
            'config': str(config),
            'trades': metrics['total_trades'],
            'win_rate': metrics['win_rate'],
            'total_return': metrics['total_return'],
            'sharpe': metrics['sharpe'],
            'max_dd': metrics['max_dd'],
            'mc_p_positive': mc['p_positive'],
            'mc_ci_low': mc['sharpe_ci_low'],
            'mc_ci_high': mc['sharpe_ci_high'],
            'wf_avg_sharpe': wf['avg_sharpe'],
            'wf_consistency': wf['consistency'],
            'wf_min_sharpe': wf.get('min_sharpe', 0)
        }

        print(f"\n{name}:")
        print(f"  Config: {config}")
        print(f"  Trades: {metrics['total_trades']:,} | Win Rate: {metrics['win_rate']:.1f}%")
        print(f"  Return: {metrics['total_return']:+,.1f}% | Sharpe: {metrics['sharpe']:.2f} | Max DD: {metrics['max_dd']:.1f}%")
        print(f"  MC P(Sharpe>0): {mc['p_positive']:.1f}% | 95% CI: [{mc['sharpe_ci_low']:.2f}, {mc['sharpe_ci_high']:.2f}]")
        print(f"  WF Avg Sharpe: {wf['avg_sharpe']:.2f} | WF Consistency: {wf['consistency']:.0f}% | WF Min: {wf.get('min_sharpe', 0):.2f}")

    # Feature importance: BB slope filter
    print("\n" + "=" * 100)
    print("FEATURE IMPORTANCE: BB SLOPE FILTER")
    print("=" * 100)

    with_slope = results['Optimized (with BB slope)']
    without_slope = results['Optimized (NO BB slope)']

    print(f"""
                              With BB Slope       Without BB Slope      Difference
                              -------------       ----------------      ----------
Total Trades:                 {with_slope['trades']:>12,}       {without_slope['trades']:>12,}       {without_slope['trades'] - with_slope['trades']:>+10,}
Win Rate:                     {with_slope['win_rate']:>11.1f}%       {without_slope['win_rate']:>11.1f}%       {without_slope['win_rate'] - with_slope['win_rate']:>+9.1f}%
Total Return:                 {with_slope['total_return']:>+11.1f}%       {without_slope['total_return']:>+11.1f}%       {without_slope['total_return'] - with_slope['total_return']:>+9.1f}%
Sharpe Ratio:                 {with_slope['sharpe']:>12.2f}       {without_slope['sharpe']:>12.2f}       {without_slope['sharpe'] - with_slope['sharpe']:>+9.2f}
Max Drawdown:                 {with_slope['max_dd']:>11.1f}%       {without_slope['max_dd']:>11.1f}%       {without_slope['max_dd'] - with_slope['max_dd']:>+8.1f}%
WF Avg Sharpe:                {with_slope['wf_avg_sharpe']:>12.2f}       {without_slope['wf_avg_sharpe']:>12.2f}       {without_slope['wf_avg_sharpe'] - with_slope['wf_avg_sharpe']:>+9.2f}
WF Consistency:               {with_slope['wf_consistency']:>11.0f}%       {without_slope['wf_consistency']:>11.0f}%
MC 95% CI Lower:              {with_slope['mc_ci_low']:>12.2f}       {without_slope['mc_ci_low']:>12.2f}
""")

    if with_slope['sharpe'] > without_slope['sharpe']:
        print("CONCLUSION: BB Slope filter IMPROVES performance - KEEP IT")
        best_config = 'Optimized (with BB slope)'
    else:
        print("CONCLUSION: BB Slope filter HURTS performance - REMOVE IT")
        best_config = 'Optimized (NO BB slope)'

    # Final recommendation
    print("\n" + "=" * 100)
    print("FINAL RECOMMENDATION")
    print("=" * 100)

    best = results[best_config]
    config = configs[best_config]

    print(f"""
RECOMMENDED CONFIGURATION: {best_config}

Parameters:
  CRSI Entry:     Long < {config.crsi_oversold}, Short > {config.crsi_overbought}
  CRSI Exit:      Long > {config.crsi_exit_long}, Short < {config.crsi_exit_short}
  Max Hold:       {config.max_hold} bars
  BB Slope:       {'SMA-30 > 0.20%' if config.use_slope_filter else 'DISABLED'}

Performance at 100% Position Size:
  Total Trades:   {best['trades']:,}
  Win Rate:       {best['win_rate']:.1f}%
  Total Return:   {best['total_return']:+,.1f}%
  Sharpe Ratio:   {best['sharpe']:.2f}
  Max Drawdown:   {best['max_dd']:.1f}%

Statistical Validation:
  MC P(Sharpe > 0): {best['mc_p_positive']:.1f}%
  MC 95% CI: [{best['mc_ci_low']:.2f}, {best['mc_ci_high']:.2f}]
  WF Avg Sharpe: {best['wf_avg_sharpe']:.2f}
  WF Consistency: {best['wf_consistency']:.0f}%
  WF Min Sharpe: {best['wf_min_sharpe']:.2f}

vs Current Baseline:
  Sharpe:  {best['sharpe']:.2f} vs {results['Current Baseline']['sharpe']:.2f} ({best['sharpe'] - results['Current Baseline']['sharpe']:+.2f})
  Return:  {best['total_return']:+,.1f}% vs {results['Current Baseline']['total_return']:+,.1f}%
  Max DD:  {best['max_dd']:.1f}% vs {results['Current Baseline']['max_dd']:.1f}%
""")

    # Save results
    output_dir = Path('D:/projects/CRSI/results')
    results_df = pd.DataFrame(results).T
    results_df.to_csv(output_dir / 'final_validation_results.csv')
    print(f"\nResults saved to: {output_dir / 'final_validation_results.csv'}")

    print("=" * 100)
    print("VALIDATION COMPLETE")
    print("=" * 100)


if __name__ == '__main__':
    main()
