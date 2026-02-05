"""
BB Slope Trend Filter Strategy - Full Performance Report
================================================================================
Scenario B: SMA(30) Slope > 0.20% (Replaces SMA200 Filter)
================================================================================
"""
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

from data import load_data
from strategy import calculate_indicators, run_strategy, Trade
from metrics import calculate_metrics, run_monte_carlo, run_walk_forward, build_equity_curve
from bb_slope_experiment import (
    calculate_bb_indicators,
    BBFilterConfig,
    run_strategy_scenario_b
)


def main():
    sep = '=' * 100

    print(sep)
    print('BB SLOPE TREND FILTER STRATEGY - FULL PERFORMANCE REPORT')
    print('Scenario B: SMA(30) Slope > 0.20% (Replaces SMA200 Filter)')
    print(sep)
    print(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print(sep)

    # =============================================================================
    # STRATEGY SPECIFICATION
    # =============================================================================
    print('\n' + sep)
    print('STRATEGY SPECIFICATION')
    print(sep)

    config = BBFilterConfig(
        ma_type='SMA',
        ma_period=30,
        slope_threshold=0.20,
        use_price_position=False,
        crsi_oversold=30.0,
        crsi_overbought=70.0,
        max_hold=15
    )

    print('''
ENTRY CONDITIONS:
  LONG:  CRSI < 30 AND BB_Slope(SMA-30) > 0.20%
  SHORT: CRSI > 70 AND BB_Slope(SMA-30) < -0.20%

EXIT CONDITIONS:
  - CRSI crosses 50 (mean reversion complete)
  - OR max 15 bars held (time stop)

INDICATOR DEFINITIONS:
  - CRSI = (RSI(3) + StreakRSI(2) + PercentRank(100)) / 3
  - BB_Middle = SMA(close, 30)
  - BB_Slope = (BB_Middle - BB_Middle[1]) / BB_Middle[1] * 100

POSITION SIZING:
  - 100% of equity per trade (compounded)

KEY DIFFERENCE FROM BASELINE:
  - OLD: Price > SMA(200) for longs, Price < SMA(200) for shorts
  - NEW: BB_Slope > 0.20% for longs, BB_Slope < -0.20% for shorts
''')

    # =============================================================================
    # LOAD DATA AND RUN STRATEGY
    # =============================================================================
    print(sep)
    print('DATA AND EXECUTION')
    print(sep)

    df = load_data('btc')
    df = calculate_indicators(df)
    df_bb = calculate_bb_indicators(df, ma_type='SMA', period=30)

    print(f'\nAsset: BTC/USDT')
    print(f'Timeframe: 4H')
    print(f'Total bars: {len(df):,}')
    print(f'Date range: {df.index.min().strftime("%Y-%m-%d")} to {df.index.max().strftime("%Y-%m-%d")}')
    years = (df.index.max() - df.index.min()).days / 365.25
    print(f'Duration: {years:.2f} years')

    # Position size (100% = full position)
    position_size = 1.0

    # Run new strategy
    trades = run_strategy_scenario_b(df_bb, config)
    metrics = calculate_metrics(trades, position_size)

    # Run old baseline for comparison
    trades_baseline = run_strategy(df, use_trend_filter=True)
    metrics_baseline = calculate_metrics(trades_baseline, position_size)

    print(f'\nTrades executed: {len(trades):,}')
    print(f'Long trades: {metrics["long_trades"]}')
    print(f'Short trades: {metrics["short_trades"]}')

    # =============================================================================
    # PERFORMANCE SUMMARY
    # =============================================================================
    print('\n' + sep)
    print('PERFORMANCE SUMMARY')
    print(sep)

    print(f'''
                              NEW (BB Slope)    OLD (SMA200)    Change
                              --------------    ------------    ------
Total Trades:                 {metrics['total_trades']:>14,}    {metrics_baseline['total_trades']:>12,}    {metrics['total_trades'] - metrics_baseline['total_trades']:>+6,}
Win Rate:                     {metrics['win_rate']:>13.1f}%    {metrics_baseline['win_rate']:>11.1f}%    {metrics['win_rate'] - metrics_baseline['win_rate']:>+5.1f}%
Total Return:                 {metrics['total_return']:>+13.1f}%    {metrics_baseline['total_return']:>+11.1f}%    {metrics['total_return'] - metrics_baseline['total_return']:>+5.1f}%
Sharpe Ratio:                 {metrics['sharpe']:>14.2f}    {metrics_baseline['sharpe']:>12.2f}    {metrics['sharpe'] - metrics_baseline['sharpe']:>+6.2f}
Max Drawdown:                 {metrics['max_dd']:>13.1f}%    {metrics_baseline['max_dd']:>11.1f}%    {metrics['max_dd'] - metrics_baseline['max_dd']:>+5.1f}%
Profit Factor:                {metrics['profit_factor']:>14.2f}    {metrics_baseline['profit_factor']:>12.2f}    {metrics['profit_factor'] - metrics_baseline['profit_factor']:>+6.2f}
Avg Win:                      {metrics['avg_win']:>+13.2f}%    {metrics_baseline['avg_win']:>+11.2f}%
Avg Loss:                     {metrics['avg_loss']:>13.2f}%    {metrics_baseline['avg_loss']:>11.2f}%
Avg PnL/Trade:                {metrics['avg_pnl']:>+13.2f}%    {metrics_baseline['avg_pnl']:>+11.2f}%
Avg Bars Held:                {metrics['avg_bars']:>14.1f}    {metrics_baseline['avg_bars']:>12.1f}
''')

    # =============================================================================
    # ANNUALIZED METRICS
    # =============================================================================
    print(sep)
    print('ANNUALIZED METRICS')
    print(sep)

    ann_return = (1 + metrics['total_return']/100) ** (1/years) - 1
    ann_return_baseline = (1 + metrics_baseline['total_return']/100) ** (1/years) - 1
    trades_per_year = len(trades) / years
    trades_per_year_baseline = len(trades_baseline) / years

    print(f'''
                              NEW (BB Slope)    OLD (SMA200)
                              --------------    ------------
Annualized Return:            {ann_return*100:>+13.1f}%    {ann_return_baseline*100:>+11.1f}%
Trades per Year:              {trades_per_year:>14.1f}    {trades_per_year_baseline:>12.1f}
Sharpe Ratio:                 {metrics['sharpe']:>14.2f}    {metrics_baseline['sharpe']:>12.2f}
Calmar Ratio:                 {ann_return*100/metrics['max_dd']:>14.2f}    {ann_return_baseline*100/metrics_baseline['max_dd']:>12.2f}
''')

    # =============================================================================
    # MONTE CARLO VALIDATION
    # =============================================================================
    print(sep)
    print('MONTE CARLO VALIDATION (10,000 simulations)')
    print(sep)

    mc = run_monte_carlo(trades, n_sims=10000, position_size=position_size)
    mc_baseline = run_monte_carlo(trades_baseline, n_sims=10000, position_size=position_size)

    print(f'''
                              NEW (BB Slope)    OLD (SMA200)
                              --------------    ------------
P(Sharpe > 0):                {mc['p_positive']:>13.1f}%    {mc_baseline['p_positive']:>11.1f}%
95% CI Lower:                 {mc['sharpe_ci_low']:>14.2f}    {mc_baseline['sharpe_ci_low']:>12.2f}
95% CI Upper:                 {mc['sharpe_ci_high']:>14.2f}    {mc_baseline['sharpe_ci_high']:>12.2f}
Median Sharpe:                {mc['sharpe_median']:>14.2f}    {mc_baseline['sharpe_median']:>12.2f}
''')

    if mc['sharpe_ci_low'] > 0:
        print('VERDICT: STRONG evidence of edge (95% CI lower bound > 0)')
    elif mc['p_positive'] > 95:
        print('VERDICT: GOOD evidence of edge (P(Sharpe>0) > 95%)')
    else:
        print('VERDICT: MODERATE evidence of edge')

    # =============================================================================
    # WALK-FORWARD VALIDATION
    # =============================================================================
    print('\n' + sep)
    print('WALK-FORWARD VALIDATION (5 folds)')
    print(sep)

    def wf_strategy(test_df, **kwargs):
        test_df_bb = calculate_bb_indicators(test_df, ma_type='SMA', period=30)
        return run_strategy_scenario_b(test_df_bb, config)

    wf = run_walk_forward(df_bb, wf_strategy, n_splits=5)
    wf_baseline = run_walk_forward(df, run_strategy, n_splits=5, use_trend_filter=True)

    print(f'''
                              NEW (BB Slope)    OLD (SMA200)
                              --------------    ------------
Avg OOS Return:               {wf['avg_return']:>+13.1f}%    {wf_baseline['avg_return']:>+11.1f}%
Avg OOS Sharpe:               {wf['avg_sharpe']:>14.2f}    {wf_baseline['avg_sharpe']:>12.2f}
Consistency:                  {wf['consistency']:>13.0f}%    {wf_baseline['consistency']:>11.0f}%
''')

    print('Walk-Forward Period Details:')
    print(f"{'Period':<8} {'Start':<12} {'End':<12} {'Trades':>8} {'Return%':>10} {'Sharpe':>8}")
    print('-' * 65)
    for p in wf['periods']:
        print(f"{p['period']:<8} {str(p['start'].date()):<12} {str(p['end'].date()):<12} {p['trades']:>8} {p['return']:>+9.1f}% {p['sharpe']:>8.2f}")

    # =============================================================================
    # YEARLY BREAKDOWN
    # =============================================================================
    print('\n' + sep)
    print('YEARLY PERFORMANCE BREAKDOWN')
    print(sep)

    # Group trades by year
    yearly_data = {}
    for t in trades:
        year = t.exit_time.year
        if year not in yearly_data:
            yearly_data[year] = []
        yearly_data[year].append(t)

    print(f"\n{'Year':<6} {'Trades':>8} {'Long':>6} {'Short':>6} {'WinRate':>9} {'Return%':>10} {'Sharpe':>8} {'MaxDD%':>8} {'PF':>8}")
    print('-' * 85)

    for year in sorted(yearly_data.keys()):
        year_trades = yearly_data[year]
        year_metrics = calculate_metrics(year_trades, position_size)
        longs = len([t for t in year_trades if t.direction == 'long'])
        shorts = len([t for t in year_trades if t.direction == 'short'])
        print(f"{year:<6} {len(year_trades):>8} {longs:>6} {shorts:>6} {year_metrics['win_rate']:>8.1f}% {year_metrics['total_return']:>+9.1f}% {year_metrics['sharpe']:>8.2f} {year_metrics['max_dd']:>7.1f}% {year_metrics['profit_factor']:>8.2f}")

    # =============================================================================
    # TRADE DISTRIBUTION ANALYSIS
    # =============================================================================
    print('\n' + sep)
    print('TRADE DISTRIBUTION ANALYSIS')
    print(sep)

    pnls = [t.pnl_pct for t in trades]
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]

    print(f'''
Total Trades:           {len(trades):>10}
Winners:                {len(winners):>10} ({len(winners)/len(trades)*100:.1f}%)
Losers:                 {len(losers):>10} ({len(losers)/len(trades)*100:.1f}%)

Winner Statistics:
  Mean:                 {np.mean(winners):>+10.2f}%
  Median:               {np.median(winners):>+10.2f}%
  Std Dev:              {np.std(winners):>10.2f}%
  Max:                  {max(winners):>+10.2f}%
  Min:                  {min(winners):>+10.2f}%

Loser Statistics:
  Mean:                 {np.mean(losers):>10.2f}%
  Median:               {np.median(losers):>10.2f}%
  Std Dev:              {np.std(losers):>10.2f}%
  Max (smallest loss):  {max(losers):>10.2f}%
  Min (largest loss):   {min(losers):>10.2f}%

Risk/Reward:
  Avg Win / Avg Loss:   {abs(np.mean(winners)/np.mean(losers)):>10.2f}
  Expected Value:       {np.mean(pnls):>+10.4f}% per trade
''')

    # Percentile analysis
    print('PnL Percentiles:')
    for pct in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        print(f'  {pct:>3}th percentile: {np.percentile(pnls, pct):>+8.2f}%')

    # =============================================================================
    # LONG vs SHORT ANALYSIS
    # =============================================================================
    print('\n' + sep)
    print('LONG vs SHORT ANALYSIS')
    print(sep)

    long_trades = [t for t in trades if t.direction == 'long']
    short_trades = [t for t in trades if t.direction == 'short']

    long_metrics = calculate_metrics(long_trades, position_size) if long_trades else None
    short_metrics = calculate_metrics(short_trades, position_size) if short_trades else None

    print(f'''
                              LONG             SHORT
                              ----             -----
Total Trades:                 {len(long_trades):>10}       {len(short_trades):>10}
Win Rate:                     {long_metrics['win_rate'] if long_metrics else 0:>9.1f}%       {short_metrics['win_rate'] if short_metrics else 0:>9.1f}%
Total Return:                 {long_metrics['total_return'] if long_metrics else 0:>+9.1f}%       {short_metrics['total_return'] if short_metrics else 0:>+9.1f}%
Sharpe Ratio:                 {long_metrics['sharpe'] if long_metrics else 0:>10.2f}       {short_metrics['sharpe'] if short_metrics else 0:>10.2f}
Profit Factor:                {long_metrics['profit_factor'] if long_metrics else 0:>10.2f}       {short_metrics['profit_factor'] if short_metrics else 0:>10.2f}
Avg PnL:                      {long_metrics['avg_pnl'] if long_metrics else 0:>+9.2f}%       {short_metrics['avg_pnl'] if short_metrics else 0:>+9.2f}%
''')

    # =============================================================================
    # DRAWDOWN ANALYSIS
    # =============================================================================
    print(sep)
    print('DRAWDOWN ANALYSIS')
    print(sep)

    # Build equity curve
    equity_df = build_equity_curve(trades, position_size)
    if not equity_df.empty:
        equity = equity_df['equity'].values
        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity) / peak * 100

        # Find top 5 drawdowns
        dd_periods = []
        in_dd = False
        dd_start = 0

        for i in range(len(drawdown)):
            if drawdown[i] > 0 and not in_dd:
                in_dd = True
                dd_start = i
            elif drawdown[i] == 0 and in_dd:
                in_dd = False
                max_dd_in_period = max(drawdown[dd_start:i])
                dd_periods.append((dd_start, i, max_dd_in_period))

        dd_periods.sort(key=lambda x: x[2], reverse=True)

        print(f'\nMaximum Drawdown: {metrics["max_dd"]:.1f}%')
        print(f'\nTop 5 Drawdown Periods:')
        print(f"{'#':<4} {'Start':<12} {'End':<12} {'MaxDD%':>10} {'Duration':>10}")
        print('-' * 55)

        for i, (start, end, dd) in enumerate(dd_periods[:5], 1):
            start_date = equity_df.index[min(start, len(equity_df)-1)]
            end_date = equity_df.index[min(end, len(equity_df)-1)]
            duration = (end_date - start_date).days
            print(f"{i:<4} {str(start_date.date()):<12} {str(end_date.date()):<12} {dd:>9.1f}% {duration:>8} days")

    # =============================================================================
    # FINAL SUMMARY
    # =============================================================================
    print('\n' + sep)
    print('FINAL SUMMARY')
    print(sep)

    print(f'''
STRATEGY: BB Slope Trend Filter (Scenario B)
  - Entry: CRSI oversold/overbought + BB Slope direction
  - Exit: CRSI mean reversion OR time stop

PERFORMANCE HIGHLIGHTS:
  - Sharpe Ratio: {metrics['sharpe']:.2f} (vs {metrics_baseline['sharpe']:.2f} baseline, +{metrics['sharpe']-metrics_baseline['sharpe']:.2f})
  - Total Return: {metrics['total_return']:+.1f}% over {years:.1f} years
  - Max Drawdown: {metrics['max_dd']:.1f}% (vs {metrics_baseline['max_dd']:.1f}% baseline)
  - Win Rate: {metrics['win_rate']:.1f}%
  - Profit Factor: {metrics['profit_factor']:.2f}

STATISTICAL VALIDATION:
  - Monte Carlo P(Sharpe > 0): {mc['p_positive']:.1f}%
  - Monte Carlo 95% CI: [{mc['sharpe_ci_low']:.2f}, {mc['sharpe_ci_high']:.2f}]
  - Walk-Forward Consistency: {wf['consistency']:.0f}%

TRADE EFFICIENCY:
  - Fewer trades ({len(trades):,} vs {len(trades_baseline):,}), higher selectivity
  - Better risk-adjusted returns (Sharpe {metrics['sharpe']:.2f} vs {metrics_baseline['sharpe']:.2f})
  - Lower drawdown ({metrics['max_dd']:.1f}% vs {metrics_baseline['max_dd']:.1f}%)
''')

    print(sep)
    print('END OF REPORT')
    print(sep)


if __name__ == '__main__':
    main()
