"""
CRSI Strategy Backtest Runner
================================================================================
Main script to run backtests on BTC and ETH with full validation.

Usage:
    python src/backtest.py
    python src/backtest.py --asset btc
    python src/backtest.py --no-filter  # Run without trend filter (not recommended)
================================================================================
"""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

from data import load_data
from strategy import calculate_indicators, run_strategy
from metrics import calculate_metrics, run_monte_carlo, run_walk_forward, build_equity_curve

project_root = Path(__file__).parent.parent


def analyze_by_year(trades: list) -> pd.DataFrame:
    """Analyze performance by year."""
    if not trades:
        return pd.DataFrame()

    yearly = {}
    for t in trades:
        year = t.entry_time.year
        if year not in yearly:
            yearly[year] = []
        yearly[year].append(t)

    rows = []
    for year in sorted(yearly.keys()):
        year_trades = yearly[year]
        metrics = calculate_metrics(year_trades)
        rows.append({
            'year': year,
            'trades': metrics['total_trades'],
            'win_rate': metrics['win_rate'],
            'return': metrics['total_return'],
            'sharpe': metrics['sharpe'],
            'max_dd': metrics['max_dd'],
            'pf': metrics['profit_factor']
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description='CRSI Strategy Backtest')
    parser.add_argument('--asset', type=str, default='all',
                       help='Asset to backtest: btc, eth, or all (default: all)')
    parser.add_argument('--no-filter', action='store_true',
                       help='Run without trend filter (not recommended)')
    parser.add_argument('--oversold', type=float, default=30.0,
                       help='CRSI oversold threshold (default: 30)')
    parser.add_argument('--overbought', type=float, default=70.0,
                       help='CRSI overbought threshold (default: 70)')
    parser.add_argument('--max-hold', type=int, default=15,
                       help='Maximum hold bars (default: 15)')
    parser.add_argument('--position-size', type=float, default=0.5,
                       help='Position size as fraction (default: 0.5)')
    args = parser.parse_args()

    print("=" * 100)
    print("CONNORS RSI (CRSI) STRATEGY BACKTEST")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Strategy parameters
    params = {
        'crsi_oversold': args.oversold,
        'crsi_overbought': args.overbought,
        'use_trend_filter': not args.no_filter,
        'max_hold': args.max_hold
    }

    print(f"\nParameters:")
    print(f"  CRSI Oversold:    {params['crsi_oversold']}")
    print(f"  CRSI Overbought:  {params['crsi_overbought']}")
    print(f"  Trend Filter:     {'ON' if params['use_trend_filter'] else 'OFF (NOT RECOMMENDED)'}")
    print(f"  Max Hold Bars:    {params['max_hold']}")
    print(f"  Position Size:    {args.position_size*100:.0f}%")

    # Determine assets to test
    if args.asset.lower() == 'all':
        assets = ['btc', 'eth']
    else:
        assets = [args.asset.lower()]

    all_trades = []
    results = {}

    for asset in assets:
        print(f"\n{'='*100}")
        print(f"ASSET: {asset.upper()}")
        print("=" * 100)

        # Load and prepare data
        try:
            df = load_data(asset)
        except FileNotFoundError:
            print(f"Error: Data file for {asset} not found in data/ directory")
            continue

        df = calculate_indicators(df)
        print(f"Data: {len(df)} bars ({df.index.min().date()} to {df.index.max().date()})")

        # Run strategy
        trades = run_strategy(df, **params)
        all_trades.extend(trades)

        # Calculate metrics
        metrics = calculate_metrics(trades, args.position_size)
        mc = run_monte_carlo(trades)
        wf = run_walk_forward(df, run_strategy, **params)

        results[asset] = {
            'trades': trades,
            'metrics': metrics,
            'monte_carlo': mc,
            'walk_forward': wf
        }

        # Print results
        print(f"\n--- Performance Summary ---")
        print(f"Total Trades:      {metrics['total_trades']:>10}")
        print(f"Win Rate:          {metrics['win_rate']:>10.1f}%")
        print(f"Total Return:      {metrics['total_return']:>10.1f}%")
        print(f"Sharpe Ratio:      {metrics['sharpe']:>10.2f}")
        print(f"Max Drawdown:      {metrics['max_dd']:>10.1f}%")
        print(f"Profit Factor:     {metrics['profit_factor']:>10.2f}")
        print(f"Avg Win:           {metrics['avg_win']:>10.2f}%")
        print(f"Avg Loss:          {metrics['avg_loss']:>10.2f}%")
        print(f"Avg PnL/Trade:     {metrics['avg_pnl']:>10.2f}%")
        print(f"Avg Bars Held:     {metrics['avg_bars']:>10.1f}")
        print(f"Long/Short:        {metrics['long_trades']}/{metrics['short_trades']}")

        print(f"\n--- Monte Carlo Validation ---")
        print(f"P(Sharpe > 0):     {mc['p_positive']:>10.1f}%")
        print(f"95% CI:            [{mc['sharpe_ci_low']:.2f}, {mc['sharpe_ci_high']:.2f}]")
        print(f"Median Sharpe:     {mc['sharpe_median']:>10.2f}")

        verdict = "STRONG" if mc['sharpe_ci_low'] > 0 else "MODERATE" if mc['p_positive'] > 80 else "WEAK"
        print(f"Evidence:          {verdict}")

        print(f"\n--- Walk-Forward Analysis ---")
        print(f"Avg OOS Sharpe:    {wf['avg_sharpe']:>10.2f}")
        print(f"Avg OOS Return:    {wf['avg_return']:>10.1f}%")
        print(f"Consistency:       {wf['consistency']:>10.0f}%")

        print(f"\n--- Yearly Breakdown ---")
        yearly = analyze_by_year(trades)
        if not yearly.empty:
            print(yearly.to_string(index=False))

    # Combined results
    if len(assets) > 1 and all_trades:
        print(f"\n{'='*100}")
        print("COMBINED RESULTS")
        print("=" * 100)

        combined_metrics = calculate_metrics(all_trades, args.position_size)
        combined_mc = run_monte_carlo(all_trades)

        print(f"\n--- Combined Performance ---")
        print(f"Total Trades:      {combined_metrics['total_trades']:>10}")
        print(f"Win Rate:          {combined_metrics['win_rate']:>10.1f}%")
        print(f"Total Return:      {combined_metrics['total_return']:>10.1f}%")
        print(f"Sharpe Ratio:      {combined_metrics['sharpe']:>10.2f}")
        print(f"Max Drawdown:      {combined_metrics['max_dd']:>10.1f}%")
        print(f"Profit Factor:     {combined_metrics['profit_factor']:>10.2f}")

        print(f"\n--- Combined Monte Carlo ---")
        print(f"P(Sharpe > 0):     {combined_mc['p_positive']:>10.1f}%")
        print(f"95% CI:            [{combined_mc['sharpe_ci_low']:.2f}, {combined_mc['sharpe_ci_high']:.2f}]")

        verdict = "STRONG" if combined_mc['sharpe_ci_low'] > 0 else "MODERATE" if combined_mc['p_positive'] > 80 else "WEAK"
        print(f"\nOVERALL VERDICT: {verdict} evidence of edge")

    # Save results
    output_dir = project_root / 'results'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save trades
    trades_data = [{
        'asset': 'BTC' if t in results.get('btc', {}).get('trades', []) else 'ETH',
        'direction': t.direction,
        'entry_time': t.entry_time,
        'entry_price': t.entry_price,
        'exit_time': t.exit_time,
        'exit_price': t.exit_price,
        'pnl_pct': round(t.pnl_pct, 2),
        'bars_held': t.bars_held,
        'exit_reason': t.exit_reason,
        'crsi_at_entry': round(t.crsi_at_entry, 2)
    } for t in all_trades]

    trades_df = pd.DataFrame(trades_data)
    trades_df.to_csv(output_dir / 'trades.csv', index=False)
    print(f"\nTrades saved to: {output_dir / 'trades.csv'}")


if __name__ == '__main__':
    main()
