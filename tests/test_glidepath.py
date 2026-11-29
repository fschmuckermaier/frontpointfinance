"""
Standalone regression checks for dynamic allocation and the inflation-linked
cash rate (no pytest dependency — run directly: `python tests/test_glidepath.py`).

Covers:
  1. build_glidepath / glidepath_schedule shapes: step, glide (finishing in
     the last working year), bond tent, glides that began before the plan.
  2. sample_cash_rate_path: follows last year's inflation, keeps the long-run
     mean, respects the floor, and always draws the same number of randoms.
  3. fi_rate_schedule drives the FI sleeve's growth.
  4. sell_rebalance_band: a glide is followed within the band, with far
     fewer sales than one-per-year exact rebalancing.
  5. compare_allocation_strategies reproduces run_simulations path-for-path,
     summarize_strategy reports sane metrics, diagnostics record stock share.
  6. solve_retirement_age accepts a glidepath spec.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from functions import (  # noqa: E402
    build_glidepath,
    build_two_phase_allocation,
    glidepath_schedule,
    describe_glidepath,
    sample_cash_rate_path,
    sample_inflation_path,
    run_simulation_portfolio,
    run_simulations,
    compare_allocation_strategies,
    summarize_strategy,
    solve_retirement_age,
    base_life_cashflow,
    build_life_cashflow_schedule,
    CASH_RATE_FLOOR,
)

FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


# --- Test 1: glidepath shapes ---
step = build_glidepath(10, 5, 1.0, 0.6)
check("Step: start until retirement, then the retirement mix",
      np.allclose(step, [1, 1, 1, 1, 1, .6, .6, .6, .6, .6]))
check("build_two_phase_allocation is the same one-step shift",
      np.allclose(build_two_phase_allocation(10, 5, 1.0, 0.6), step))

glide = build_glidepath(12, 8, 1.0, 0.6, glide_years_before=4)
check("Glide: equal yearly steps, reaching the retirement mix in the last working year",
      np.allclose(glide, [1, 1, 1, 1, .9, .8, .7, .6, .6, .6, .6, .6]), str(np.round(glide, 2).tolist()))

tent = build_glidepath(14, 6, 1.0, 0.6, glide_years_before=2, end_alloc=1.0, end_year=10)
check("Tent: glide down, then linear back up to the end mix by end_year",
      np.allclose(tent, [1, 1, 1, 1, .8, .6, .6, .7, .8, .9, 1, 1, 1, 1]), str(np.round(tent, 2).tolist()))

late = build_glidepath(6, 2, 1.0, 0.6, glide_years_before=4)
check("A glide that began before the plan starts part-way through",
      np.allclose(late, [.7, .6, .6, .6, .6, .6]), str(np.round(late, 2).tolist()))

tent_past = build_glidepath(6, 3, 1.0, 0.6, end_alloc=0.9, end_year=2)
check("Tent end age before retirement: the end mix applies from retirement",
      np.allclose(tent_past, [1, 1, 1, .9, .9, .9]))

spec = {"kind": "tent", "start": 100, "at_retirement": 60, "years_before": 2, "end": 100, "end_age": 40}
check("glidepath_schedule converts a percent/age spec",
      np.allclose(glidepath_schedule(spec, 14, 6, current_age=30), tent))
check("describe_glidepath reads naturally",
      describe_glidepath(spec) == "100% → 60% stocks over the 2 years before retirement, then back up to 100% by age 40",
      describe_glidepath(spec))
try:
    glidepath_schedule({"kind": "zigzag", "start": 50}, 10, 5, 30)
    check("Unknown strategy kinds are rejected", False)
except ValueError:
    check("Unknown strategy kinds are rejected", True)


# --- Test 2: inflation-linked cash rate ---
infl = np.array([2.0, 8.0, 5.0, 2.0, 2.0])
flat_real = sample_cash_rate_path(5, infl, mean_rate=2.5, inflation_mean=2.0, real_std=0.0)
check("With no real-rate noise, the yield is last year's inflation + the mean real rate",
      np.allclose(flat_real, [2.5, 2.5, 8.5, 5.5, 2.5]), str(flat_real.tolist()))

low =sample_cash_rate_path(3, [0.0, 0.0, 0.0], mean_rate=-2.0, inflation_mean=0.0, real_std=0.0)
check("Yields never go below the floor", np.all(low >= CASH_RATE_FLOOR - 1e-12) and np.isclose(low.min(), CASH_RATE_FLOOR),
      str(low.tolist()))

np.random.seed(11)
sample_cash_rate_path(20, 2.0, 2.0, 2.0, real_std=0.0)
after_zero_std = np.random.rand()
np.random.seed(11)
sample_cash_rate_path(20, 2.0, 2.0, 2.0, real_std=1.5, real_phi=0.3)
after_other_params = np.random.rand()
check("Always draws the same number of randoms, whatever the parameters (keeps seeds aligned)",
      after_zero_std == after_other_params)

np.random.seed(0)
paths = np.array([
    sample_cash_rate_path(40, sample_inflation_path(40, 2.0), mean_rate=2.0, inflation_mean=2.0)
    for _ in range(1500)
])
check("Long-run average yield stays at the input mean", abs(paths.mean() - 2.0) < 0.15, f"mean {paths.mean():.3f}%")


# --- Test 3: fi_rate_schedule drives the FI sleeve ---
fi_only = dict(time=3, target_stock_allocation=0.0, rebalance=True, rebalance_threshold=5,
               av_return_stocks=0, std_stocks=0, ter_stocks=0, dividend_stocks=0,
               av_return_fi=2.0, std_fi=0, ter_fi=0, yearly_invest=0, inflation_value=0,
               tax=25, pdf_stocks="gaussian", pdf_fi="gaussian", crash=False)
vals, _ = run_simulation_portfolio(starting_capital=100_000, fi_rate_schedule=[1.0, 5.0, -0.5], **fi_only)
check("FI grows by the scheduled yield each year",
      np.allclose(vals, [100_000, 101_000, 106_050, 106_050 * 0.995]), str(np.round(vals, 2).tolist()))


# --- Test 4: sell band follows a glide with few sales ---
target = build_glidepath(14, 12, 1.0, 0.6, glide_years_before=10)
flat = dict(time=14, target_stock_allocation=1.0, rebalance=True, rebalance_threshold=5,
            av_return_stocks=0, std_stocks=0, ter_stocks=0, dividend_stocks=0,
            av_return_fi=0, std_fi=0, ter_fi=0, yearly_invest=0, inflation_value=0,
            tax=25, pdf_stocks="gaussian", pdf_fi="gaussian", crash=False)
diag_band, diag_exact = {}, {}
run_simulation_portfolio(starting_capital=100_000, allocation_schedule=target,
                         sell_rebalance_band=10, diagnostics=diag_band, **flat)
run_simulation_portfolio(starting_capital=100_000, allocation_schedule=target, diagnostics=diag_exact, **flat)
share_band, share_exact = diag_band["stock_share"], diag_exact["stock_share"]
# With zero returns and no cashflows, the share only moves when something is sold;
# share[y+1] is the mix held through year y.
sales_band = int(np.sum(np.abs(np.diff(share_band)) > 1e-9))
sales_exact = int(np.sum(np.abs(np.diff(share_exact)) > 1e-9))
check("With a sell band, the mix held each year stays within the band of that year's target",
      np.all(np.abs(share_band[1:] - target) <= 0.10 + 1e-9),
      f"max gap {np.max(np.abs(share_band[1:] - target)):.3f}")
check("...using far fewer sales than rebalancing on every target change",
      sales_band <= 4 and sales_exact == 10, f"{sales_band} sales vs {sales_exact}")
check("Without a band, every target change is rebalanced exactly",
      np.allclose(share_exact[1:], target))


# --- Test 5: strategy comparison ---
cur, ret, rente_age, until = 50, 60, 67, 85
T, ry = until - cur, ret - cur
cb = dict(time=T, retirement_year=ry, accumulation_savings=20_000, retirement_spending=40_000,
          gesetzliche_rente=15_000, gesetzliche_rente_start_year=rente_age - cur,
          betriebliche_rente=0, betriebliche_rente_start_year=None, events=[])
schedule = build_life_cashflow_schedule(inflation_value=2, **cb)
base_real, base_factor = base_life_cashflow(T, 2, ry, 20_000, 40_000)
kw = dict(time=T, starting_capital=500_000, yearly_invest=0, cashflow_schedule=schedule,
          inflation_value=2, stochastic_inflation=True, cashflow_builder_kwargs=cb,
          guardrail_base_schedule=base_real * base_factor,
          guardrail_pension_schedule=schedule - base_real * base_factor,
          tax=25, rebalance=True, rebalance_threshold=5, sell_rebalance_band=10, pdf="studentt",
          average_annual_return=8, std_on_return=16, ter=0.2, dividend=1.4,
          average_annual_return_fi=2, std_on_return_fi=0.2, ter_fi=0.1, crash=True, crash_prob=3,
          cash_rate_linked=True)
seeds = np.random.RandomState(4).randint(0, 2**31 - 1, 60)
glide_spec = {"kind": "glide", "start": 90, "at_retirement": 50, "years_before": 5}
comparison = compare_allocation_strategies(
    [("Constant 70%", np.full(T, 0.7)), ("Glide", glidepath_schedule(glide_spec, T, ry, cur))],
    n=60, seeds=seeds, asset_allocation=12345, **kw,  # asset_allocation must be ignored
)
reference_runs, *_ = run_simulations(n=60, seeds=seeds, asset_allocation=70, **kw)
check("A constant strategy in the comparison reproduces run_simulations path-for-path",
      np.allclose(np.array(comparison[0]["runs"]), np.array(reference_runs)))
check("Different strategies give different results on the same seeds",
      not np.allclose(np.array(comparison[0]["runs"]), np.array(comparison[1]["runs"])))

summary = summarize_strategy(comparison[1], ry, cur, inflation_value=2)
check("summarize_strategy reports probabilities, percentiles and guardrail spending",
      0 <= summary["p_never_depleted"] <= 1
      and summary["wealth_at_retirement_p10"] <= summary["wealth_at_retirement_p50"]
      and summary["end_value_p10"] <= summary["end_value_p50"]
      and 0.5 < summary["spending_p10"] <= summary["spending_median"] <= 1.5,
      str({k: round(v, 3) for k, v in summary.items()}))

shares = np.array(comparison[1]["stock_share_paths"])
check("Stock share diagnostics: one path per run, starting at the strategy's first target",
      shares.shape == (60, T + 1) and np.allclose(shares[:, 0], 0.9))


# --- Test 6: retirement-age solver with a glidepath ---
solver_kw = dict(current_age=40, plan_until_age=85, target_probability=80, starting_capital=150_000,
                 accumulation_savings=20_000, retirement_spending=35_000, inflation_value=2,
                 versicherungsjahre_bisher=15, rente_at_nra_gross=20_000, gesetzliche_rente_start_age=67,
                 average_annual_return=8, std_on_return=16, average_annual_return_fi=2,
                 n=80, max_iter=12, cash_rate_linked=True, sell_rebalance_band=10)
np.random.seed(5)
age_none, prob_none, _, _ = solve_retirement_age(asset_allocation=100, glidepath=None, **solver_kw)
np.random.seed(5)
age_const, prob_const, _, _ = solve_retirement_age(
    asset_allocation=100, glidepath={"kind": "constant", "start": 100}, **solver_kw)
np.random.seed(5)
age_glide, prob_glide, _, _ = solve_retirement_age(
    asset_allocation=100, glidepath={"kind": "glide", "start": 100, "at_retirement": 50, "years_before": 8},
    **solver_kw)
check("Solver: a constant 100% glidepath spec matches no glidepath",
      age_none == age_const and prob_none == prob_const, f"{age_none} vs {age_const}")
check("Solver: a real glide is rebuilt per candidate age and changes the answer or its odds",
      (age_glide, prob_glide) != (age_none, prob_none),
      f"no glide: {age_none} ({prob_none:.0%}), glide: {age_glide} ({prob_glide:.0%})")


print()
if FAILURES:
    print(f"{len(FAILURES)} check(s) failed: {FAILURES}")
    sys.exit(1)
print("All checks passed.")
