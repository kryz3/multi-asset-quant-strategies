"""
Run all trading strategies and generate comprehensive comparison
"""

import sys
import importlib.util
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def load_strategy(path):
    """Dynamically load strategy module from path"""
    spec = importlib.util.spec_from_file_location("strategy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calculate_drawdown(equity):
    """Calculate drawdown series"""
    peak = equity.cummax()
    return (equity / peak) - 1


def run_all_strategies(start="2013-01-01", end=None):
    """Run all 8 strategies"""

    strategies = [
        ("01_equities_momentum", "Equities Momentum"),
        ("02_bonds_duration", "Bonds Duration"),
        ("03_bonds_carry", "Bonds Carry"),
        ("04_commodities_momentum", "Commodities Momentum"),
        ("05_commodities_riskparity", "Commodities Risk Parity"),
        ("06_volatility_selling", "Volatility Selling"),
        ("07_crypto_momentum", "Crypto Momentum"),
        ("08_global_macro", "Global Macro"),
    ]

    results = {}
    stats_list = []

    print("="*80)
    print("RUNNING ALL STRATEGIES")
    print("="*80)
    print(f"Period: {start} to {'today' if end is None else end}\n")

    for folder, name in strategies:
        print(f"Running: {name}...")
        try:
            path = f"strategies/{folder}/strategy.py"
            module = load_strategy(path)

            # Run strategy with appropriate start date
            if folder == "07_crypto_momentum":
                result = module.run(start="2018-01-01", end=end)  # Crypto data starts later
            else:
                result = module.run(start=start, end=end)

            if result and "stats" in result and not result["stats"].empty:
                results[name] = result
                stats_list.append(result["stats"])
                print(f"  ✓ Completed - Sharpe: {result['stats']['Sharpe']:.2f}")
            else:
                print(f"  ✗ Failed - No data")
                results[name] = None
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            results[name] = None

    # Create comparison DataFrame
    df = pd.DataFrame({name: res["stats"] if res else pd.Series(dtype=float)
                      for name, res in results.items()}).T

    return results, df


def generate_comparison_chart(results, filename="Bilan/bilan_chart.png"):
    """Generate comprehensive comparison chart"""

    fig = plt.figure(figsize=(20, 12))

    colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D', '#D96C06',
              '#E63946', '#457B9D', '#1D3557']

    # Panel 1: All Equity Curves
    ax1 = plt.subplot(2, 3, (1, 2))
    for i, (name, result) in enumerate(results.items()):
        if result is None or "equity" not in result:
            continue
        equity = result["equity"]
        ax1.plot(equity.index, equity.values, linewidth=2.5,
                label=name, color=colors[i % len(colors)], alpha=0.85)

    ax1.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, linewidth=1.5)
    ax1.set_title('Equity Curves Comparison (2013-2025)', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Equity (Initial = 1.0)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left', fontsize=10, ncol=2)
    ax1.set_yscale('log')  # Log scale to see all strategies

    # Panel 2: Drawdown Comparison
    ax2 = plt.subplot(2, 3, 3)
    for i, (name, result) in enumerate(results.items()):
        if result is None or "equity" not in result:
            continue
        dd = calculate_drawdown(result["equity"])
        ax2.plot(dd.index, dd.values * 100, linewidth=1.5,
                label=name, color=colors[i % len(colors)], alpha=0.7)

    ax2.set_title('Drawdown (%)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Drawdown (%)', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax2.legend(fontsize=8, ncol=2)

    # Panel 3: Risk-Return Scatter
    ax3 = plt.subplot(2, 3, 4)
    returns = []
    vols = []
    names = []
    sharpes = []

    for name, result in results.items():
        if result is None or "stats" not in result:
            continue
        stats = result["stats"]
        if not pd.isna(stats.get("AnnReturn")):
            returns.append(stats["AnnReturn"] * 100)
            vols.append(stats["AnnVol"] * 100)
            names.append(name)
            sharpes.append(stats["Sharpe"])

    scatter = ax3.scatter(vols, returns, s=300, c=sharpes, cmap='RdYlGn',
                         alpha=0.8, edgecolors='black', linewidth=2,
                         vmin=-0.5, vmax=1.5)

    for i, name in enumerate(names):
        ax3.annotate(name, (vols[i], returns[i]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=9, fontweight='bold')

    ax3.set_title('Risk-Return Profile', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Volatility (% p.a.)', fontsize=11)
    ax3.set_ylabel('Return (% p.a.)', fontsize=11)
    ax3.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax3)
    cbar.set_label('Sharpe Ratio', fontsize=10)

    # Panel 4: Sharpe Ratio Bar Chart
    ax4 = plt.subplot(2, 3, 5)
    sharpe_data = pd.Series({name: result["stats"]["Sharpe"]
                            for name, result in results.items()
                            if result and "stats" in result})
    sharpe_data = sharpe_data.sort_values(ascending=True)

    bars = ax4.barh(range(len(sharpe_data)), sharpe_data.values,
                    color=[colors[i % len(colors)] for i in range(len(sharpe_data))],
                    alpha=0.8, edgecolor='black', linewidth=1.5)

    ax4.set_yticks(range(len(sharpe_data)))
    ax4.set_yticklabels(sharpe_data.index, fontsize=10)
    ax4.set_xlabel('Sharpe Ratio', fontsize=11)
    ax4.set_title('Sharpe Ratio Comparison', fontsize=14, fontweight='bold')
    ax4.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax4.axvline(x=1, color='green', linestyle='--', alpha=0.5, label='Sharpe = 1.0')
    ax4.grid(True, alpha=0.3, axis='x')
    ax4.legend(fontsize=9)

    # Panel 5: Performance Metrics Table
    ax5 = plt.subplot(2, 3, 6)
    ax5.axis('tight')
    ax5.axis('off')

    table_data = []
    headers = ['Strategy', 'Return', 'Vol', 'Sharpe', 'Max DD']

    for name, result in results.items():
        if result is None or "stats" not in result:
            continue
        stats = result["stats"]
        if not pd.isna(stats.get("AnnReturn")):
            row = [
                name[:20],
                f"{stats['AnnReturn']:.1%}",
                f"{stats['AnnVol']:.1%}",
                f"{stats['Sharpe']:.2f}",
                f"{stats['MaxDrawdown']:.1%}"
            ]
            table_data.append(row)

    table_data.sort(key=lambda x: float(x[3]), reverse=True)

    table = ax5.table(cellText=table_data, colLabels=headers,
                     cellLoc='center', loc='center',
                     colColours=['#E0E0E0']*5)

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.2)

    ax5.set_title('Performance Summary', fontsize=14, fontweight='bold', pad=20)

    plt.suptitle('Quantitative Trading Strategies - Comprehensive Comparison',
                fontsize=18, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved comparison chart: {filename}")
    plt.close()


if __name__ == "__main__":
    results, df = run_all_strategies(start="2013-01-01")

    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    print(df.to_string())

    # Generate final chart
    generate_comparison_chart(results)

    print("\n" + "="*80)
    print("COMPLETE")
    print("="*80)
