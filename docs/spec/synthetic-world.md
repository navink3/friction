# The synthetic world

A simulated market in which the truth is known, so that every part of the model can be checked
against it. Code: `src/pe_model/synth/`. Planted values:
`src/pe_model/synth/params.py`, saved with every dataset as `truth/planted.json`.

```
uv run pe-model synth --profile small --seed 7    # 30 funds, 2006-2024, ~2 s
uv run pe-model synth --profile large --seed 7    # 300 funds, 2000-2025, ~11 s
```

Output: `data/synth/<profile>-seed<seed>/tables/` (the 24 contract tables, validated; all
the model may read) and `truth/` (what the model must recover; never readable by model
code: a test fails if anything outside `synth/` imports it).

## What is simulated

| Layer of the world | How | Planted for later recovery |
|---|---|---|
| Markets | Daily market, size and sector factors; 10-year yield, breakeven and real yield; high-yield and loan spreads; volatility index; EUR and GBP; early-stage, REIT and infrastructure indices; listed comparables with prices, enterprise values and quarterly fundamentals | Three stress windows (2008–09, early 2020, 2022) with pinned market falls; high-yield peaks near 18–19%, 7% and 6% |
| Company value | Enterprise value follows its sector's comparables with a company loading and its own noise (buyout, growth), the early-stage index (venture), spreads and defaults (credit), real yields (infrastructure) or the REIT index (real estate) | Loadings, so mark-forward and factor models have a true answer |
| Fundamentals | Revenue is enterprise value divided by a planted EV/revenue multiple of growth, margin, sector and rates, with noise; private companies sit at a planted discount to listed ones | The multiple function (`MultipleFunction`) and cap-rate function (`CapRateFunction`) |
| Capital structure | Buyout debt of 4–6× EBITDA, paid down; equity is enterprise value less debt; default when debt exceeds value | Defaults, for the survival models |
| Funds | Investments spread over the investment period, management fees, exits whose likelihood rises in hot markets and falls in stress, forced liquidation at the end of term; whole-fund or deal-by-deal carry through the generator's own waterfall | True gross and LP net value per day |
| Reported NAV | Each manager smooths marks over three quarters with their own weights and a level bias; released 45–90 days late. Venture marks follow headline rounds, which overstate common equity by 30% | Smoothing weights and bias per manager |
| Secondary trades | A fund-quarter trades when a latent index is positive; its error is correlated (ρ = 0.5) with the price error. Prices come from the generator's own projection at a planted required return that rises with remaining life, unfunded share, staleness and spreads | The required-return function and the selection model |
| Listed vehicles | Baskets of synthetic funds; true value follows the basket's true return, published NAV its reported NAVs, late; price carries a discount that widens with spreads | The listed discount process |
| Data tiers | Within each strategy, about 40% of funds are Tier 1, 45% Tier 2, 15% Tier 3; a Tier 1 fund shows company data for 60–100% of its holdings | Tier per fund and holding |
| Missing data | Named fields blanked at stated rates; 5% of company quarters not delivered; every blank logged in `truth/missing` | |

## Checks it passes (tests/synth/test_generator.py)

- Same seed, identical files; a different seed, different data.
- Every contract table validates, including after writing and reading back.
- Every strategy and every tier is present, with a Tier 1 fund in every strategy.
- Reported returns are smoother than true returns: median volatility 9.8% against 13.1%,
  autocorrelation 0.31 against 0.01 (small profile, seed 7).
- NAVs arrive 45–90 days late; venture marks sit above true value and buyout marks below.
- Only some fund-quarters trade, and those that do are not a random sample.
- Every trade's price can be rebuilt from its planted required return.
- Listed discounts widen in stress.
