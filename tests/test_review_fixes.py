"""
Standalone regression checks for the review fixes (no pytest dependency —
run directly: `python tests/test_review_fixes.py`).

Covers:
  1. Withdrawal spill-over: when one sleeve can't cover its share of a
     withdrawal, the rest comes from the other sleeve (after-tax dividends
     first) instead of being paid out of thin air.
  2. The allocation sweep re-runs the exact model behind the main result —
     GKV gap, guardrail, stochastic inflation and a two-phase allocation
     included — so its point at the current allocation reproduces it.
  3. The savings-goal solver compares against a target in today's money.
  4. deflate_runs matches the constant-rate and per-path deflation formulas.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from functions import (  # noqa: E402
    run_simulation_portfolio,
    run_simulations,
    sweep_allocation,
    solve_required_savings,
    deflate_runs,
    base_life_cashflow,
    build_life_cashflow_schedule,
    build_two_phase_allocation,
    build_gkv_gap_schedule,
)

FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


# --- Test 1: withdrawal spill-over between sleeves (deterministic, one year) ---
one_year = dict(
    time=1, rebalance=True, rebalance_threshold=5, std_stocks=0, ter_stocks=0,
    av_return_fi=0, std_fi=0, ter_fi=0, inflation_value=0, tax=0,
    pdf_stocks="gaussian", pdf_fi="gaussian", crash=False,
)

# 90/10, stocks -50% -> 45k stocks / 10k FI: FI is overweight, so the whole
# 30k withdrawal is routed to the 10k FI sleeve. The other 20k must come from stocks.
vals, _ = run_simulation_portfolio(
    starting_capital=100_000, target_stock_allocation=0.9, av_return_stocks=-50,
    dividend_stocks=0, yearly_invest=-30_000, **one_year,
)
check("FI sleeve too small: shortfall is sold from stocks",
      abs(vals[-1] - 25_000) < 1e-6, f"end value {vals[-1]:,.2f} (expected 25,000)")

# Mirror case: 10/90, FI -50% -> 10k stocks / 45k FI: stocks overweight, so the
# whole withdrawal is routed to the 10k stock sleeve. The other 20k must come from FI.
vals, _ = run_simulation_portfolio(
    starting_capital=100_000, target_stock_allocation=0.1, av_return_stocks=0,
    dividend_stocks=0, yearly_invest=-30_000,
    **{**one_year, "av_return_fi": -50},
)
check("Stock sleeve too small: shortfall is sold from FI",
      abs(vals[-1] - 25_000) < 1e-6, f"end value {vals[-1]:,.2f} (expected 25,000)")

# Dividends not needed for the (zero) stock share of the withdrawal cover the
# FI shortfall first: 90k stocks pay 1.8k dividends, price -50% -> 45k; FI 10k.
# Total available 45k + 10k + 1.8k = 56.8k, minus 30k withdrawn = 26.8k.
vals, _ = run_simulation_portfolio(
    starting_capital=100_000, target_stock_allocation=0.9, av_return_stocks=-48,
    dividend_stocks=2, yearly_invest=-30_000, **one_year,
)
check("Surplus dividends cover the FI shortfall before stocks are sold",
      abs(vals[-1] - 26_800) < 1e-6, f"end value {vals[-1]:,.2f} (expected 26,800)")

# Money is conserved across a multi-year run with zero returns/taxes: the
# portfolio only depletes once cumulative withdrawals exceed what it held.
vals, _ = run_simulation_portfolio(
    starting_capital=100_000, target_stock_allocation=0.95, av_return_stocks=0,
    dividend_stocks=0, yearly_invest=-30_000, **{**one_year, "time": 5},
)
check("No withdrawal is paid out of thin air over a multi-year run",
      np.allclose(vals, [100_000, 70_000, 40_000, 10_000, 0, 0]), f"path {np.round(vals).tolist()}")


# --- Test 2: the sweep reproduces the main life-mode model exactly ---
cur, ret, rente_age, until = 40, 55, 67, 85
T, ry = until - cur, ret - cur
cb = dict(time=T, retirement_year=ry, accumulation_savings=15_000, retirement_spending=30_000,
          gesetzliche_rente=14_000, gesetzliche_rente_start_year=rente_age - cur,
          betriebliche_rente=0, betriebliche_rente_start_year=None, events=[])
schedule = build_life_cashflow_schedule(inflation_value=2, **cb)
base_real, base_factor = base_life_cashflow(T, 2, ry, 15_000, 30_000)
shared = dict(time=T, starting_capital=200_000, inflation_value=2, tax=25, tax_free_allowance=1000,
              rebalance=True, rebalance_threshold=5, pdf="studentt", average_annual_return=8,
              std_on_return=16, ter=0.2, dividend=1.4, average_annual_return_fi=2,
              std_on_return_fi=0.2, ter_fi=0.1, crash=True, crash_prob=3)
run_kwargs = dict(  # what app.py stores as res["run_kwargs"] for a life-mode result
    yearly_invest=0, cashflow_schedule=schedule,
    gkv_gap_schedule=build_gkv_gap_schedule(T, ry, rente_age - cur),
    gkv_zusatzbeitrag=2.9, childless=True,
    stochastic_inflation=True, inflation_std=1.3, inflation_phi=0.5, cashflow_builder_kwargs=cb,
    guardrail_base_schedule=base_real * base_factor,
    guardrail_pension_schedule=schedule - base_real * base_factor,
    guardrail_band_pct=20, guardrail_adjust_pct=10,
)
seeds = np.random.RandomState(5).randint(0, 2**31 - 1, 40)
main_runs, _, _, main_infl, _ = run_simulations(
    n=40, seeds=seeds, asset_allocation=90,
    allocation_schedule=build_two_phase_allocation(T, ry, 0.9, 0.6),
    **run_kwargs, **shared,
)
sweep = sweep_allocation(
    [60, 90], n=40, seeds=seeds,
    allocation_schedule_fn=lambda a: build_two_phase_allocation(T, ry, 0.9, 0.01 * a),
    **run_kwargs, **shared,
)
alloc, sweep_runs, sweep_infl = sweep[0]
check("Sweep point at the current allocation reproduces the main run path-for-path",
      alloc == 60 and np.allclose(np.array(sweep_runs), np.array(main_runs))
      and np.allclose(np.array(sweep_infl), np.array(main_infl)))
check("...and a different allocation actually changes the result",
      not np.allclose(np.array(sweep[1][1]), np.array(main_runs)))


# --- Test 3: savings-goal target is in today's money ---
goal = dict(target_net_worth=500_000, target_probability=80, time=20, starting_capital=10_000,
            inflation_value=2, n=150, max_iter=25, crash=False)
np.random.seed(9)
real_savings, real_prob, real_runs, _ = solve_required_savings(**goal)
np.random.seed(9)
nominal_savings, _, _, _ = solve_required_savings(target_in_todays_money=False, **goal)
deflated_finals = np.array([r[-1] for r in real_runs]) / 1.02 ** 20
check("Today's-money target needs more saving than the same nominal target",
      real_savings > nominal_savings * 1.2,
      f"real-target {real_savings:,.0f} €/yr vs nominal-target {nominal_savings:,.0f} €/yr")
check("Reported probability is measured on inflation-adjusted final values",
      abs(np.mean(deflated_finals >= 500_000) - real_prob) < 1e-12 and real_prob >= 0.8,
      f"achieved {real_prob:.3f}")


# --- Test 4: deflate_runs ---
runs = [[100.0, 102.0, 104.04], [100.0, 0.0, 50.0]]
check("deflate_runs: constant rate divides by (1+i)^year",
      np.allclose(deflate_runs(runs, 2.0), [[100, 100, 100], [100, 0, 50 / 1.0404]]))
factors = [[1.0, 1.1, 1.21], [1.0, 1.0, 2.0]]
check("deflate_runs: per-path factors take precedence over the constant rate",
      np.allclose(deflate_runs(runs, 2.0, factors), [[100, 102 / 1.1, 104.04 / 1.21], [100, 0, 25]]))


print()
if FAILURES:
    print(f"{len(FAILURES)} check(s) failed: {FAILURES}")
    sys.exit(1)
print("All checks passed.")
