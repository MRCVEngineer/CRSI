"""
MTF Strategy with Loosened 4H Criteria
================================================================================
Test if expanding the 4H CRSI zone and using LTF patterns to filter
can improve performance.

Hypothesis: Looser 4H criteria + LTF pattern filter may capture more good trades
while still filtering out noise.
================================================================================
"""
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from mtf_data_loader import MTFDataLoader
from mtf_strategy import MTFStrategy, MTFStrategyConfig
from mtf_analysis import calculate_metrics

def run_experiment(htf_df, ltf_df, config_name, long_entry, long_exit, short_entry, short_exit,
                   patterns, ltf_timeframe, max_hold=3, max_wait=1):
    """Run a single experiment configuration."""
    config = MTFStrategyConfig(
        crsi_long_entry=long_entry,
        crsi_long_exit=long_exit,
        crsi_short_entry=short_entry,
        crsi_short_exit=short_exit,
        max_hold=max_hold,
        max_wait_bars=max_wait,
        ltf_timeframe=ltf_timeframe,
        patterns_required=patterns
    )

    strategy = MTFStrategy(config)
    trades = strategy.run_backtest(htf_df, ltf_df)
    metrics = calculate_metrics(trades)

    return {
        'name': config_name,
        'trades': len(trades),
        **metrics
    }


def main():
    print("=" * 100)
    print("MTF STRATEGY WITH LOOSENED 4H CRITERIA")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load data
    print("\nLoading data...")
    loader = MTFDataLoader()
    loader.load_all()
    htf_df = loader.df_4h.copy()
    ltf_15m = loader.df_15m.copy()
    ltf_1h = loader.df_1h.copy()

    print(f"4H bars: {len(htf_df)}")
    print(f"1H bars: {len(ltf_1h)}")
    print(f"15M bars: {len(ltf_15m)}")

    results = []

    # ==========================================================================
    # BASELINE CONFIGURATIONS (strict 4H criteria)
    # ==========================================================================
    print("\n" + "=" * 100)
    print("PHASE 1: BASELINE (Strict 4H: CRSI < 35 / > 85)")
    print("=" * 100)

    # Baseline: 4H only
    results.append(run_experiment(
        htf_df, None,
        'Baseline_4H_Only (35/65/85/50)',
        long_entry=35, long_exit=65, short_entry=85, short_exit=50,
        patterns=[], ltf_timeframe=None
    ))
    print(f"  Baseline 4H Only: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # 15m Pin Bar with strict criteria
    results.append(run_experiment(
        htf_df, ltf_15m,
        '15m_PinBar_Strict (35/65/85/50)',
        long_entry=35, long_exit=65, short_entry=85, short_exit=50,
        patterns=['bullish_pin_bar', 'bearish_pin_bar'], ltf_timeframe='15m'
    ))
    print(f"  15m PinBar Strict: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # ==========================================================================
    # LOOSENED 4H CRITERIA (CRSI < 40 / > 80)
    # ==========================================================================
    print("\n" + "=" * 100)
    print("PHASE 2: LOOSENED (4H: CRSI < 40 / > 80)")
    print("=" * 100)

    # Loosened 4H only (no LTF filter)
    results.append(run_experiment(
        htf_df, None,
        'Loosened_4H_Only (40/65/80/50)',
        long_entry=40, long_exit=65, short_entry=80, short_exit=50,
        patterns=[], ltf_timeframe=None
    ))
    print(f"  Loosened 4H Only: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # Loosened + 15m Pin Bar
    results.append(run_experiment(
        htf_df, ltf_15m,
        'Loosened_15m_PinBar (40/65/80/50)',
        long_entry=40, long_exit=65, short_entry=80, short_exit=50,
        patterns=['bullish_pin_bar', 'bearish_pin_bar'], ltf_timeframe='15m'
    ))
    print(f"  Loosened + 15m PinBar: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # Loosened + 15m Engulfing
    results.append(run_experiment(
        htf_df, ltf_15m,
        'Loosened_15m_Engulfing (40/65/80/50)',
        long_entry=40, long_exit=65, short_entry=80, short_exit=50,
        patterns=['bullish_engulfing', 'bearish_engulfing'], ltf_timeframe='15m'
    ))
    print(f"  Loosened + 15m Engulfing: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # Loosened + 1H Pin Bar
    results.append(run_experiment(
        htf_df, ltf_1h,
        'Loosened_1h_PinBar (40/65/80/50)',
        long_entry=40, long_exit=65, short_entry=80, short_exit=50,
        patterns=['bullish_pin_bar', 'bearish_pin_bar'], ltf_timeframe='1h'
    ))
    print(f"  Loosened + 1H PinBar: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # Loosened + 1H Engulfing
    results.append(run_experiment(
        htf_df, ltf_1h,
        'Loosened_1h_Engulfing (40/65/80/50)',
        long_entry=40, long_exit=65, short_entry=80, short_exit=50,
        patterns=['bullish_engulfing', 'bearish_engulfing'], ltf_timeframe='1h'
    ))
    print(f"  Loosened + 1H Engulfing: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # ==========================================================================
    # VERY LOOSE 4H CRITERIA (CRSI < 45 / > 75)
    # ==========================================================================
    print("\n" + "=" * 100)
    print("PHASE 3: VERY LOOSE (4H: CRSI < 45 / > 75)")
    print("=" * 100)

    # Very loose 4H only
    results.append(run_experiment(
        htf_df, None,
        'VeryLoose_4H_Only (45/65/75/50)',
        long_entry=45, long_exit=65, short_entry=75, short_exit=50,
        patterns=[], ltf_timeframe=None
    ))
    print(f"  Very Loose 4H Only: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # Very loose + 15m Pin Bar
    results.append(run_experiment(
        htf_df, ltf_15m,
        'VeryLoose_15m_PinBar (45/65/75/50)',
        long_entry=45, long_exit=65, short_entry=75, short_exit=50,
        patterns=['bullish_pin_bar', 'bearish_pin_bar'], ltf_timeframe='15m'
    ))
    print(f"  Very Loose + 15m PinBar: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # Very loose + 15m Pin Bar + Engulfing
    results.append(run_experiment(
        htf_df, ltf_15m,
        'VeryLoose_15m_PinBar+Engulf (45/65/75/50)',
        long_entry=45, long_exit=65, short_entry=75, short_exit=50,
        patterns=['bullish_pin_bar', 'bearish_pin_bar', 'bullish_engulfing', 'bearish_engulfing'],
        ltf_timeframe='15m'
    ))
    print(f"  Very Loose + 15m PinBar+Engulf: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # Very loose + 1H Pin Bar
    results.append(run_experiment(
        htf_df, ltf_1h,
        'VeryLoose_1h_PinBar (45/65/75/50)',
        long_entry=45, long_exit=65, short_entry=75, short_exit=50,
        patterns=['bullish_pin_bar', 'bearish_pin_bar'], ltf_timeframe='1h'
    ))
    print(f"  Very Loose + 1H PinBar: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # ==========================================================================
    # ALTERNATIVE: USE LTF FOR BETTER ENTRY PRICE, NOT FILTERING
    # ==========================================================================
    print("\n" + "=" * 100)
    print("PHASE 4: HYBRID - Wait Longer for LTF Pattern (max_wait=2)")
    print("=" * 100)

    # Strict + 15m PinBar with max_wait=2
    results.append(run_experiment(
        htf_df, ltf_15m,
        '15m_PinBar_Wait2 (35/65/85/50)',
        long_entry=35, long_exit=65, short_entry=85, short_exit=50,
        patterns=['bullish_pin_bar', 'bearish_pin_bar'], ltf_timeframe='15m',
        max_wait=2
    ))
    print(f"  15m PinBar Wait2: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # Loosened + 15m PinBar with max_wait=2
    results.append(run_experiment(
        htf_df, ltf_15m,
        'Loosened_15m_PinBar_Wait2 (40/65/80/50)',
        long_entry=40, long_exit=65, short_entry=80, short_exit=50,
        patterns=['bullish_pin_bar', 'bearish_pin_bar'], ltf_timeframe='15m',
        max_wait=2
    ))
    print(f"  Loosened 15m PinBar Wait2: {results[-1]['trades']} trades, {results[-1]['total_return']:.1f}% return, Sharpe={results[-1]['sharpe']:.2f}")

    # ==========================================================================
    # RESULTS SUMMARY
    # ==========================================================================
    print("\n" + "=" * 100)
    print("COMPREHENSIVE RESULTS SUMMARY")
    print("=" * 100)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('sharpe', ascending=False)

    print(f"\n{'Configuration':<45} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WinRate':>8} {'MaxDD%':>8}")
    print("-" * 95)

    for _, row in results_df.iterrows():
        print(f"{row['name']:<45} {row['trades']:>8} {row['total_return']:>+9.1f}% {row['sharpe']:>8.2f} "
              f"{row['win_rate']:>7.1f}% {row['max_dd']:>7.1f}%")

    # Key comparisons
    print("\n" + "=" * 100)
    print("KEY COMPARISONS")
    print("=" * 100)

    baseline = results_df[results_df['name'].str.contains('Baseline')].iloc[0]

    print(f"\nBaseline (4H Only): {baseline['trades']} trades, {baseline['total_return']:.1f}% return, Sharpe={baseline['sharpe']:.2f}")

    # Find best MTF configuration
    mtf_results = results_df[~results_df['name'].str.contains('_Only')]
    if not mtf_results.empty:
        best_mtf = mtf_results.iloc[0]
        print(f"Best MTF Config:    {best_mtf['name']}")
        print(f"                    {best_mtf['trades']} trades, {best_mtf['total_return']:.1f}% return, Sharpe={best_mtf['sharpe']:.2f}")

        sharpe_diff = best_mtf['sharpe'] - baseline['sharpe']
        return_diff = best_mtf['total_return'] - baseline['total_return']

        if sharpe_diff > 0:
            print(f"\n>>> MTF IMPROVES Sharpe by {sharpe_diff:.2f}")
        else:
            print(f"\n>>> Baseline BETTER by Sharpe {-sharpe_diff:.2f}")

    # Check if loosened + filter beats strict
    strict_baseline = results_df[results_df['name'].str.contains('Baseline')].iloc[0]
    loosened_results = results_df[results_df['name'].str.contains('Loosened')]

    if not loosened_results.empty:
        best_loosened = loosened_results.iloc[0]
        print(f"\nBest Loosened Config: {best_loosened['name']}")
        print(f"                      {best_loosened['trades']} trades, Sharpe={best_loosened['sharpe']:.2f}")

        if best_loosened['sharpe'] > strict_baseline['sharpe']:
            print(f">>> LOOSENED + FILTER beats STRICT baseline!")
        else:
            print(f">>> Strict baseline still better")

    print("\n" + "=" * 100)
    print("ANALYSIS COMPLETE")
    print("=" * 100)


if __name__ == '__main__':
    main()
