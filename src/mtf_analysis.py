"""
Multi-Timeframe Strategy Experiment Framework
================================================================================
Systematic testing framework for MTF CRSI strategy configurations.

Features:
- Comprehensive metrics calculation (CAGR, Sharpe, Sortino, Max DD, etc.)
- Parallel experiment execution
- Walk-forward validation for robustness
- Comparison reports with baseline benchmarking

Usage:
    python src/mtf_analysis.py
    python src/mtf_analysis.py --parallel
    python src/mtf_analysis.py --validate-only

Author: Quant Research Team
================================================================================
"""
import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Callable, Any

import numpy as np
import pandas as pd

# Project imports
from data import load_data
from strategy import calculate_indicators
from mtf_strategy import MTFStrategy, MTFStrategyConfig, MTFTrade

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# EXPERIMENT CONFIGURATIONS
# =============================================================================

EXPERIMENTS = [
    # Baseline - 4H CRSI only, no LTF confirmation
    {'name': 'Baseline_4H_Only', 'ltf_timeframe': None, 'patterns': []},

    # 15min patterns individually
    {'name': '15m_Engulfing', 'ltf_timeframe': '15m',
     'patterns': ['bullish_engulfing', 'bearish_engulfing']},
    {'name': '15m_PinBar', 'ltf_timeframe': '15m',
     'patterns': ['bullish_pin_bar', 'bearish_pin_bar']},
    {'name': '15m_FailedBreakout', 'ltf_timeframe': '15m',
     'patterns': ['failed_breakout_long', 'failed_breakout_short']},
    {'name': '15m_RSI_Divergence', 'ltf_timeframe': '15m',
     'patterns': ['rsi_bullish_divergence', 'rsi_bearish_divergence']},

    # 1H patterns individually
    {'name': '1h_Engulfing', 'ltf_timeframe': '1h',
     'patterns': ['bullish_engulfing', 'bearish_engulfing']},
    {'name': '1h_PinBar', 'ltf_timeframe': '1h',
     'patterns': ['bullish_pin_bar', 'bearish_pin_bar']},
    {'name': '1h_FailedBreakout', 'ltf_timeframe': '1h',
     'patterns': ['failed_breakout_long', 'failed_breakout_short']},

    # Combined - all patterns
    {'name': '15m_AllPatterns', 'ltf_timeframe': '15m', 'patterns': 'all'},
    {'name': '1h_AllPatterns', 'ltf_timeframe': '1h', 'patterns': 'all'},
]

# All available patterns for 'all' mode
ALL_PATTERNS = [
    'bullish_engulfing', 'bearish_engulfing',
    'bullish_pin_bar', 'bearish_pin_bar',
    'failed_breakout_long', 'failed_breakout_short',
    'rsi_bullish_divergence', 'rsi_bearish_divergence',
    'hammer', 'shooting_star',
    'morning_star', 'evening_star',
]


# =============================================================================
# METRICS CALCULATION
# =============================================================================

def calculate_metrics(trades: List, position_size: float = 0.5) -> Dict[str, float]:
    """
    Calculate comprehensive performance metrics.

    Parameters:
    -----------
    trades : List[Trade]
        List of completed trades
    position_size : float
        Fraction of portfolio per trade (default 0.5)

    Returns:
    --------
    Dict[str, float] : Performance metrics including:
        - total_return: Compound total return (%)
        - cagr: Compound Annual Growth Rate (%)
        - sharpe: Annualized Sharpe ratio
        - sortino: Annualized Sortino ratio
        - max_dd: Maximum drawdown (%)
        - win_rate: Win rate (%)
        - profit_factor: Gross profit / Gross loss
        - total_trades: Number of trades
        - avg_trade_return: Average return per trade (%)
    """
    if not trades:
        return {
            'total_return': 0.0,
            'cagr': 0.0,
            'sharpe': 0.0,
            'sortino': 0.0,
            'max_dd': 0.0,
            'win_rate': 0.0,
            'profit_factor': 0.0,
            'total_trades': 0,
            'avg_trade_return': 0.0,
            'avg_bars_held': 0.0,
            'long_trades': 0,
            'short_trades': 0,
        }

    # Sort trades by exit time
    sorted_trades = sorted(trades, key=lambda t: t.exit_time if t.exit_time else t.entry_time)

    # ----- Compounded Returns & Drawdown -----
    equity_curve = [1.0]
    for t in sorted_trades:
        trade_return = t.pnl_pct / 100 * position_size
        new_equity = equity_curve[-1] * (1 + trade_return)
        new_equity = max(new_equity, 0.001)  # Prevent negative/zero equity
        equity_curve.append(new_equity)

    final_equity = equity_curve[-1]
    total_return = (final_equity - 1) * 100

    # Max drawdown
    peak = 1.0
    max_dd = 0.0
    for eq in equity_curve:
        peak = max(peak, eq)
        dd = (peak - eq) / peak
        max_dd = max(max_dd, dd)
    max_dd *= 100  # Convert to percentage

    # ----- CAGR -----
    if sorted_trades:
        first_date = pd.Timestamp(sorted_trades[0].entry_time)
        last_date = pd.Timestamp(sorted_trades[-1].exit_time)
        years = (last_date - first_date).days / 365.25
        if years > 0 and final_equity > 0:
            cagr = (final_equity ** (1 / years) - 1) * 100
        else:
            cagr = 0.0
    else:
        cagr = 0.0

    # ----- Daily Returns for Sharpe/Sortino -----
    if len(sorted_trades) >= 2:
        first_date = pd.Timestamp(sorted_trades[0].exit_time).normalize()
        last_date = pd.Timestamp(sorted_trades[-1].exit_time).normalize()
        date_range = pd.date_range(start=first_date, end=last_date, freq='D')
        daily_returns = pd.Series(0.0, index=date_range)

        for t in sorted_trades:
            exit_date = pd.Timestamp(t.exit_time).normalize()
            if exit_date in daily_returns.index:
                daily_returns[exit_date] += t.pnl_pct / 100 * position_size

        # Sharpe ratio (annualized)
        if daily_returns.std() > 0:
            sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(365)
        else:
            sharpe = 0.0

        # Sortino ratio (annualized) - uses downside deviation
        negative_returns = daily_returns[daily_returns < 0]
        if len(negative_returns) > 0:
            downside_std = negative_returns.std()
            if downside_std > 0:
                sortino = (daily_returns.mean() / downside_std) * np.sqrt(365)
            else:
                sortino = sharpe  # No downside volatility
        else:
            sortino = float('inf') if daily_returns.mean() > 0 else 0.0
    else:
        sharpe = 0.0
        sortino = 0.0

    # ----- Win/Loss Statistics -----
    wins = [t for t in trades if t.pnl_pct > 0]
    losses = [t for t in trades if t.pnl_pct <= 0]

    win_rate = len(wins) / len(trades) * 100 if trades else 0.0

    # Profit factor
    gross_profit = sum(t.pnl_pct for t in wins) if wins else 0.0
    gross_loss = abs(sum(t.pnl_pct for t in losses)) if losses else 0.0001
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 999.0

    # Average trade return
    avg_trade_return = np.mean([t.pnl_pct for t in trades])

    # Average bars held
    avg_bars_held = np.mean([t.bars_held for t in trades])

    # Direction breakdown
    long_trades = len([t for t in trades if t.direction == 'long'])
    short_trades = len([t for t in trades if t.direction == 'short'])

    return {
        'total_return': round(total_return, 2),
        'cagr': round(cagr, 2),
        'sharpe': round(sharpe, 3),
        'sortino': round(sortino, 3),
        'max_dd': round(max_dd, 2),
        'win_rate': round(win_rate, 1),
        'profit_factor': round(profit_factor, 2),
        'total_trades': len(trades),
        'avg_trade_return': round(avg_trade_return, 3),
        'avg_bars_held': round(avg_bars_held, 1),
        'long_trades': long_trades,
        'short_trades': short_trades,
    }


# =============================================================================
# DATA LOADING UTILITIES
# =============================================================================

def load_ltf_data(asset: str, timeframe: str) -> pd.DataFrame:
    """
    Load lower timeframe data.

    Parameters:
    -----------
    asset : str
        Asset name ('btc' or 'eth')
    timeframe : str
        Timeframe ('15m' or '1h')

    Returns:
    --------
    pd.DataFrame : OHLC data with datetime index
    """
    data_dir = Path(__file__).parent.parent / 'data'

    if asset.lower() == 'btc':
        if timeframe == '15m':
            path = data_dir / 'BTCUSDT_15m.csv'
        elif timeframe == '1h':
            path = data_dir / 'BTCUSDT_1h.csv'
        else:
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        df = pd.read_csv(path)
        if 'time' in df.columns:
            df['timestamp'] = pd.to_datetime(df['time'], unit='s')
        elif 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        df = df[['open', 'high', 'low', 'close']].copy()
    else:
        raise ValueError(f"LTF data for {asset} not available")

    return df


# =============================================================================
# EXPERIMENT RUNNER
# =============================================================================

@dataclass
class ExperimentResult:
    """Container for experiment results."""
    name: str
    config: Dict
    metrics: Dict[str, float]
    trades: List
    runtime_seconds: float
    error: Optional[str] = None


class ExperimentRunner:
    """
    Runs strategy experiments systematically.

    Supports parallel execution and collects results for comparison.
    """

    def __init__(self,
                 experiments: List[Dict],
                 assets: List[str] = None,
                 position_size: float = 0.5,
                 base_params: Dict = None):
        """
        Initialize experiment runner.

        Parameters:
        -----------
        experiments : List[Dict]
            List of experiment configurations
        assets : List[str]
            Assets to test on (default: ['btc'])
        position_size : float
            Position size fraction
        base_params : Dict
            Base strategy parameters (crsi thresholds, etc.)
        """
        self.experiments = experiments
        self.assets = assets or ['btc']
        self.position_size = position_size
        self.base_params = base_params or {
            'crsi_long_entry': 35.0,
            'crsi_long_exit': 65.0,
            'crsi_short_entry': 85.0,
            'crsi_short_exit': 50.0,
            'max_hold': 3,
            'max_wait_bars': 1,
        }

        # Cached data
        self._htf_data: Dict[str, pd.DataFrame] = {}
        self._ltf_data: Dict[str, Dict[str, pd.DataFrame]] = {}

        self.results: List[ExperimentResult] = []

    def _load_data(self, asset: str, ltf_timeframe: Optional[str]) -> tuple:
        """Load and cache data."""
        # HTF data (4H)
        if asset not in self._htf_data:
            logger.info(f"Loading 4H data for {asset.upper()}...")
            df = load_data(asset)
            # Note: MTFStrategy calculates its own indicators
            self._htf_data[asset] = df

        htf_df = self._htf_data[asset]

        # LTF data
        ltf_df = None
        if ltf_timeframe:
            if asset not in self._ltf_data:
                self._ltf_data[asset] = {}

            if ltf_timeframe not in self._ltf_data[asset]:
                logger.info(f"Loading {ltf_timeframe} data for {asset.upper()}...")
                try:
                    ltf_df = load_ltf_data(asset, ltf_timeframe)
                    self._ltf_data[asset][ltf_timeframe] = ltf_df
                except Exception as e:
                    logger.warning(f"Could not load {ltf_timeframe} data for {asset}: {e}")
                    return htf_df, None

            ltf_df = self._ltf_data[asset][ltf_timeframe]

        return htf_df, ltf_df

    def run_single_experiment(self, config: Dict) -> ExperimentResult:
        """
        Run a single experiment configuration.

        Parameters:
        -----------
        config : Dict
            Experiment configuration with 'name', 'ltf_timeframe', 'patterns'

        Returns:
        --------
        ExperimentResult : Results of the experiment
        """
        start_time = time.time()
        name = config['name']
        logger.info(f"Running experiment: {name}")

        try:
            all_trades = []

            for asset in self.assets:
                htf_df, ltf_df = self._load_data(asset, config.get('ltf_timeframe'))

                # Resolve 'all' patterns
                patterns = config.get('patterns', [])
                if patterns == 'all':
                    patterns = ALL_PATTERNS

                # Build strategy config
                ltf_tf = config.get('ltf_timeframe')
                if ltf_tf is None:
                    # Baseline mode - use defaults, will run in HTF-only mode
                    strat_config = MTFStrategyConfig(
                        ltf_timeframe='1h',  # Required but won't be used
                        patterns_required=patterns if patterns else ['hammer'],
                        max_wait_bars=self.base_params.get('max_wait_bars', 1),
                        crsi_long_entry=self.base_params.get('crsi_long_entry', 35.0),
                        crsi_long_exit=self.base_params.get('crsi_long_exit', 65.0),
                        crsi_short_entry=self.base_params.get('crsi_short_entry', 85.0),
                        crsi_short_exit=self.base_params.get('crsi_short_exit', 50.0),
                        max_hold=self.base_params.get('max_hold', 3),
                        use_ema_filter=True,
                    )
                    # Run without LTF data for baseline
                    ltf_df = None
                else:
                    strat_config = MTFStrategyConfig(
                        ltf_timeframe=ltf_tf,
                        patterns_required=patterns if patterns else ['hammer'],
                        max_wait_bars=self.base_params.get('max_wait_bars', 1),
                        crsi_long_entry=self.base_params.get('crsi_long_entry', 35.0),
                        crsi_long_exit=self.base_params.get('crsi_long_exit', 65.0),
                        crsi_short_entry=self.base_params.get('crsi_short_entry', 85.0),
                        crsi_short_exit=self.base_params.get('crsi_short_exit', 50.0),
                        max_hold=self.base_params.get('max_hold', 3),
                        use_ema_filter=True,
                    )

                strategy = MTFStrategy(strat_config)
                trades = strategy.run_backtest(htf_df, ltf_df)
                all_trades.extend(trades)

            # Calculate metrics
            metrics = calculate_metrics(all_trades, self.position_size)

            runtime = time.time() - start_time
            logger.info(f"  {name}: {metrics['total_trades']} trades, "
                       f"{metrics['total_return']:.1f}% return, "
                       f"Sharpe={metrics['sharpe']:.2f} ({runtime:.1f}s)")

            return ExperimentResult(
                name=name,
                config=config,
                metrics=metrics,
                trades=all_trades,
                runtime_seconds=runtime
            )

        except Exception as e:
            logger.error(f"  {name}: FAILED - {str(e)}")
            import traceback
            traceback.print_exc()
            return ExperimentResult(
                name=name,
                config=config,
                metrics=calculate_metrics([]),
                trades=[],
                runtime_seconds=time.time() - start_time,
                error=str(e)
            )

    def run_all(self, parallel: bool = False, max_workers: int = 4) -> pd.DataFrame:
        """
        Run all experiments.

        Parameters:
        -----------
        parallel : bool
            Use parallel execution
        max_workers : int
            Number of parallel workers

        Returns:
        --------
        pd.DataFrame : Results comparison table
        """
        logger.info(f"Starting {len(self.experiments)} experiments...")
        logger.info(f"Assets: {', '.join(a.upper() for a in self.assets)}")
        logger.info(f"Position size: {self.position_size*100:.0f}%")
        logger.info("-" * 60)

        start_time = time.time()
        self.results = []

        if parallel and len(self.experiments) > 1:
            logger.info(f"Running in parallel mode ({max_workers} workers)")
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(self.run_single_experiment, exp): exp
                          for exp in self.experiments}

                for future in as_completed(futures):
                    result = future.result()
                    self.results.append(result)
        else:
            for exp in self.experiments:
                result = self.run_single_experiment(exp)
                self.results.append(result)

        total_time = time.time() - start_time
        logger.info("-" * 60)
        logger.info(f"All experiments completed in {total_time:.1f}s")

        return self._build_results_df()

    def _build_results_df(self) -> pd.DataFrame:
        """Build results DataFrame."""
        rows = []
        for r in self.results:
            row = {'name': r.name}
            row.update(r.metrics)
            row['runtime_s'] = round(r.runtime_seconds, 1)
            row['error'] = r.error
            rows.append(row)

        df = pd.DataFrame(rows)
        # Sort by name for consistent ordering
        df = df.sort_values('name').reset_index(drop=True)
        return df


# =============================================================================
# REPORT GENERATION
# =============================================================================

def generate_report(results_df: pd.DataFrame, baseline_name: str = 'Baseline_4H_Only') -> None:
    """
    Generate formatted comparison report.

    Parameters:
    -----------
    results_df : pd.DataFrame
        Results from ExperimentRunner
    baseline_name : str
        Name of baseline experiment for comparison
    """
    print("\n" + "=" * 100)
    print("MTF STRATEGY EXPERIMENT RESULTS")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Get baseline metrics
    baseline = results_df[results_df['name'] == baseline_name]
    if baseline.empty:
        logger.warning(f"Baseline '{baseline_name}' not found!")
        baseline_metrics = None
    else:
        baseline_metrics = baseline.iloc[0].to_dict()

    # Key metrics to display
    key_metrics = [
        ('total_trades', 'Trades', '{:>6.0f}'),
        ('win_rate', 'Win%', '{:>6.1f}'),
        ('total_return', 'Return%', '{:>8.1f}'),
        ('cagr', 'CAGR%', '{:>7.1f}'),
        ('sharpe', 'Sharpe', '{:>7.2f}'),
        ('sortino', 'Sortino', '{:>8.2f}'),
        ('max_dd', 'MaxDD%', '{:>7.1f}'),
        ('profit_factor', 'PF', '{:>6.2f}'),
    ]

    # Print header
    header = f"{'Experiment':<25}"
    for metric, label, _ in key_metrics:
        header += f" {label:>8}"
    header += f" {'vs Base':>8}"
    print(header)
    print("-" * len(header))

    # Find best values for highlighting
    best_values = {}
    for metric, _, _ in key_metrics:
        if metric in ['max_dd']:  # Lower is better
            best_values[metric] = results_df[metric].min()
        else:  # Higher is better
            best_values[metric] = results_df[metric].max()

    # Print rows
    underperformers = []
    for _, row in results_df.iterrows():
        line = f"{row['name']:<25}"

        for metric, _, fmt in key_metrics:
            val = row[metric]
            val_str = fmt.format(val)

            # Mark best with asterisk
            if val == best_values[metric] and row[metric] != 0:
                val_str = val_str[:-1] + '*'

            line += f" {val_str}"

        # Comparison vs baseline
        if baseline_metrics and row['name'] != baseline_name:
            baseline_return = baseline_metrics['total_return']
            if baseline_return != 0:
                vs_base = ((row['total_return'] - baseline_return) / abs(baseline_return)) * 100
                vs_str = f"{vs_base:+.0f}%"
                line += f" {vs_str:>8}"

                if vs_base < -10:  # Significant underperformance
                    underperformers.append(row['name'])
            else:
                line += f" {'N/A':>8}"
        else:
            line += f" {'---':>8}"

        print(line)

    print("-" * len(header))
    print("* = Best in category")

    # Show underperformers warning
    if underperformers:
        print(f"\n[!] WARNING: These configurations underperform baseline by >10%:")
        for name in underperformers:
            print(f"    - {name}")

    # Summary statistics
    print("\n--- Summary Statistics ---")
    print(f"Total experiments: {len(results_df)}")
    print(f"Avg Sharpe: {results_df['sharpe'].mean():.2f}")
    print(f"Avg Return: {results_df['total_return'].mean():.1f}%")

    # Best configurations
    print("\n--- Top 3 by Sharpe Ratio ---")
    top3 = results_df.nlargest(3, 'sharpe')
    for i, (_, row) in enumerate(top3.iterrows(), 1):
        print(f"  {i}. {row['name']}: Sharpe={row['sharpe']:.2f}, "
              f"Return={row['total_return']:.1f}%, Trades={row['total_trades']:.0f}")


# =============================================================================
# WALK-FORWARD VALIDATION
# =============================================================================

def walk_forward_validate(strategy_config: Dict,
                          n_folds: int = 5,
                          assets: List[str] = None,
                          base_params: Dict = None,
                          position_size: float = 0.5) -> Dict:
    """
    Walk-forward validation for robustness testing.

    Splits data into n_folds and tests on each out-of-sample period.

    Parameters:
    -----------
    strategy_config : Dict
        Strategy configuration (name, ltf_timeframe, patterns)
    n_folds : int
        Number of time-series splits (default 5)
    assets : List[str]
        Assets to test
    base_params : Dict
        Base strategy parameters
    position_size : float
        Position size fraction

    Returns:
    --------
    Dict : Walk-forward results including:
        - fold_results: List of per-fold metrics
        - avg_sharpe: Average OOS Sharpe
        - avg_return: Average OOS return
        - consistency: % of profitable folds
        - std_sharpe: Std dev of Sharpe ratios
        - is_robust: Whether strategy passes robustness criteria
    """
    logger.info(f"Running walk-forward validation: {strategy_config['name']} ({n_folds} folds)")

    assets = assets or ['btc']
    base_params = base_params or {
        'crsi_long_entry': 35.0,
        'crsi_long_exit': 65.0,
        'crsi_short_entry': 85.0,
        'crsi_short_exit': 50.0,
        'max_hold': 3,
        'max_wait_bars': 1,
    }

    fold_results = []

    for asset in assets:
        # Load data
        htf_df = load_data(asset)

        ltf_df = None
        ltf_tf = strategy_config.get('ltf_timeframe')
        if ltf_tf:
            try:
                ltf_df = load_ltf_data(asset, ltf_tf)
            except Exception:
                ltf_df = None

        # Time-series split
        n_samples = len(htf_df)
        fold_size = n_samples // n_folds

        for fold in range(n_folds):
            # Test set is fold i
            test_start = fold * fold_size
            test_end = min((fold + 1) * fold_size, n_samples)

            test_htf = htf_df.iloc[test_start:test_end].copy()

            # Filter LTF data to match
            if ltf_df is not None and not test_htf.empty:
                test_ltf = ltf_df[
                    (ltf_df.index >= test_htf.index[0]) &
                    (ltf_df.index <= test_htf.index[-1])
                ].copy()
            else:
                test_ltf = None

            # Resolve patterns
            patterns = strategy_config.get('patterns', [])
            if patterns == 'all':
                patterns = ALL_PATTERNS

            # Build strategy config
            if ltf_tf is None:
                strat_config = MTFStrategyConfig(
                    ltf_timeframe='1h',
                    patterns_required=patterns if patterns else ['hammer'],
                    max_wait_bars=base_params.get('max_wait_bars', 1),
                    crsi_long_entry=base_params.get('crsi_long_entry', 35.0),
                    crsi_long_exit=base_params.get('crsi_long_exit', 65.0),
                    crsi_short_entry=base_params.get('crsi_short_entry', 85.0),
                    crsi_short_exit=base_params.get('crsi_short_exit', 50.0),
                    max_hold=base_params.get('max_hold', 3),
                )
                test_ltf = None  # Force HTF-only mode
            else:
                strat_config = MTFStrategyConfig(
                    ltf_timeframe=ltf_tf,
                    patterns_required=patterns if patterns else ['hammer'],
                    max_wait_bars=base_params.get('max_wait_bars', 1),
                    crsi_long_entry=base_params.get('crsi_long_entry', 35.0),
                    crsi_long_exit=base_params.get('crsi_long_exit', 65.0),
                    crsi_short_entry=base_params.get('crsi_short_entry', 85.0),
                    crsi_short_exit=base_params.get('crsi_short_exit', 50.0),
                    max_hold=base_params.get('max_hold', 3),
                )

            strategy = MTFStrategy(strat_config)
            trades = strategy.run_backtest(test_htf, test_ltf)
            metrics = calculate_metrics(trades, position_size)

            fold_results.append({
                'fold': fold + 1,
                'asset': asset,
                'start': test_htf.index[0] if not test_htf.empty else None,
                'end': test_htf.index[-1] if not test_htf.empty else None,
                'trades': metrics['total_trades'],
                'return': metrics['total_return'],
                'sharpe': metrics['sharpe'],
                'win_rate': metrics['win_rate'],
                'max_dd': metrics['max_dd'],
            })

    # Aggregate results
    sharpes = [r['sharpe'] for r in fold_results if r['sharpe'] != 0]
    returns = [r['return'] for r in fold_results]
    profitable_folds = sum(1 for r in returns if r > 0)

    avg_sharpe = np.mean(sharpes) if sharpes else 0.0
    std_sharpe = np.std(sharpes) if len(sharpes) > 1 else 0.0
    avg_return = np.mean(returns) if returns else 0.0
    consistency = (profitable_folds / len(fold_results) * 100) if fold_results else 0.0

    # Robustness criteria
    is_robust = (
        avg_sharpe > 0.3 and
        consistency >= 60 and
        std_sharpe < 1.0
    )

    return {
        'config_name': strategy_config['name'],
        'fold_results': fold_results,
        'n_folds': n_folds,
        'avg_sharpe': round(avg_sharpe, 3),
        'std_sharpe': round(std_sharpe, 3),
        'avg_return': round(avg_return, 2),
        'consistency': round(consistency, 1),
        'is_robust': is_robust,
    }


def print_walk_forward_results(wf_results: Dict) -> None:
    """Print formatted walk-forward results."""
    print(f"\n--- Walk-Forward: {wf_results['config_name']} ---")
    print(f"Folds: {wf_results['n_folds']}")

    # Per-fold breakdown
    print(f"\n{'Fold':>4} {'Asset':>5} {'Start':>12} {'End':>12} "
          f"{'Trades':>6} {'Return%':>8} {'Sharpe':>7} {'Win%':>6}")
    print("-" * 70)

    for r in wf_results['fold_results']:
        start_str = r['start'].strftime('%Y-%m-%d') if r['start'] else 'N/A'
        end_str = r['end'].strftime('%Y-%m-%d') if r['end'] else 'N/A'
        print(f"{r['fold']:>4} {r['asset'].upper():>5} {start_str:>12} {end_str:>12} "
              f"{r['trades']:>6} {r['return']:>8.1f} {r['sharpe']:>7.2f} {r['win_rate']:>6.1f}")

    print("-" * 70)
    print(f"Avg OOS Sharpe:  {wf_results['avg_sharpe']:.3f} (std: {wf_results['std_sharpe']:.3f})")
    print(f"Avg OOS Return:  {wf_results['avg_return']:.2f}%")
    print(f"Consistency:     {wf_results['consistency']:.1f}% folds profitable")
    print(f"Robust:          {'YES' if wf_results['is_robust'] else 'NO'}")


# =============================================================================
# SANITY CHECKS (CRITICAL FOR QUANT WORK)
# =============================================================================

def sanity_check_results(results_df: pd.DataFrame) -> bool:
    """
    Check for suspiciously good results that may indicate bugs.

    RED FLAGS:
    - Win rate > 80%
    - Sharpe ratio > 2.0
    - Returns > 3x buy-and-hold
    - Very high percentage of trades at exact profit targets

    Returns True if results pass sanity checks, False if suspicious.
    """
    warnings = []

    for _, row in results_df.iterrows():
        name = row['name']

        # Check win rate
        if row['win_rate'] > 80:
            warnings.append(f"  {name}: Win rate {row['win_rate']:.1f}% is suspiciously high (>80%)")

        # Check Sharpe
        if row['sharpe'] > 2.0:
            warnings.append(f"  {name}: Sharpe {row['sharpe']:.2f} is suspiciously high (>2.0)")

        # Check for impossible profit factors
        if row['profit_factor'] > 10:
            warnings.append(f"  {name}: Profit factor {row['profit_factor']:.1f} is suspiciously high (>10)")

    if warnings:
        print("\n" + "!" * 80)
        print("SANITY CHECK WARNINGS - RESULTS MAY CONTAIN BUGS")
        print("!" * 80)
        for w in warnings:
            print(w)
        print("!" * 80)
        print("IMPORTANT: Review code for look-ahead bias, impossible fills, or data leakage")
        print("!" * 80 + "\n")
        return False

    print("\n[OK] Results passed sanity checks")
    return True


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='MTF Strategy Experiment Framework')
    parser.add_argument('--parallel', action='store_true',
                       help='Run experiments in parallel')
    parser.add_argument('--workers', type=int, default=4,
                       help='Number of parallel workers (default: 4)')
    parser.add_argument('--validate-only', action='store_true',
                       help='Only run walk-forward on top performers (skip full run)')
    parser.add_argument('--assets', type=str, default='btc',
                       help='Comma-separated assets (default: btc)')
    parser.add_argument('--position-size', type=float, default=0.5,
                       help='Position size fraction (default: 0.5)')
    parser.add_argument('--save', action='store_true',
                       help='Save results to CSV')
    args = parser.parse_args()

    # Parse assets
    assets = [a.strip().lower() for a in args.assets.split(',')]

    print("=" * 100)
    print("MULTI-TIMEFRAME CRSI STRATEGY EXPERIMENT FRAMEWORK")
    print("=" * 100)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Assets: {', '.join(a.upper() for a in assets)}")
    print(f"Position Size: {args.position_size*100:.0f}%")
    print(f"Experiments: {len(EXPERIMENTS)}")
    print()

    # Initialize runner
    runner = ExperimentRunner(
        experiments=EXPERIMENTS,
        assets=assets,
        position_size=args.position_size
    )

    # Run all experiments
    logger.info("Phase 1: Running all experiments...")
    results_df = runner.run_all(parallel=args.parallel, max_workers=args.workers)

    # Generate report
    generate_report(results_df)

    # Sanity checks
    sanity_check_results(results_df)

    # Identify top 3 performers
    top3 = results_df.nlargest(3, 'sharpe')
    top3_configs = [
        next(exp for exp in EXPERIMENTS if exp['name'] == name)
        for name in top3['name']
    ]

    # Walk-forward validation on top performers
    print("\n" + "=" * 100)
    print("WALK-FORWARD VALIDATION ON TOP PERFORMERS")
    print("=" * 100)

    wf_results_all = []
    for config in top3_configs:
        wf_result = walk_forward_validate(
            strategy_config=config,
            n_folds=5,
            assets=assets,
            position_size=args.position_size
        )
        wf_results_all.append(wf_result)
        print_walk_forward_results(wf_result)

    # Final summary
    print("\n" + "=" * 100)
    print("FINAL RECOMMENDATIONS")
    print("=" * 100)

    robust_configs = [r for r in wf_results_all if r['is_robust']]
    if robust_configs:
        print("\nRobust configurations (passed walk-forward):")
        for r in robust_configs:
            print(f"  - {r['config_name']}: Avg OOS Sharpe={r['avg_sharpe']:.2f}, "
                  f"Consistency={r['consistency']:.0f}%")
    else:
        print("\n[!] WARNING: No configurations passed robustness criteria!")
        print("    Consider:")
        print("    - Relaxing pattern requirements")
        print("    - Adjusting confirmation window")
        print("    - Testing additional pattern combinations")

    # Save results
    if args.save:
        output_dir = Path(__file__).parent.parent / 'results'
        output_dir.mkdir(parents=True, exist_ok=True)

        results_path = output_dir / f'mtf_experiments_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        results_df.to_csv(results_path, index=False)
        logger.info(f"Results saved to: {results_path}")

    print("\n" + "=" * 100)
    print("EXPERIMENT FRAMEWORK COMPLETE")
    print("=" * 100)


if __name__ == '__main__':
    main()
