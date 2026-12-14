# Real estate sub-model

Status: **decided 29 Nov 2026.** Real estate is in scope, but the design gave it no
sub-model and no fields. This is the sub-model that was added (D-02).

## Summary, in the form of the other strategy sub-models

| Strategy | Value driver | Bottom-up method | Live public proxies | What makes it hard |
|---|---|---|---|---|
| Real estate | Net operating income and the cap rate it is valued at | Forward NOI ÷ current cap rate, less asset-level debt and committed capex, × ownership | Listed REITs by property type and region (unlevered); real yields; investment-grade and CMBS spreads | Appraisals smooth heavily and lag; debt refinancing risk; vacancy moves NOI abruptly |

Like every sub-model, it returns a value, its variance and its drivers.

## Two estimates, as for other holdings

**Mark forward first.** Take gross asset value at the last appraisal and move it by the
change in an *unlevered* listed REIT index for the same property type and region since the
appraisal date. Then subtract the asset's debt:

```
GAV_t = GAV_appraisal × U_t / U_appraisal,    E_t = GAV_t − Debt_t − Capex_reserve_t
```

`U` is the enterprise-value index of the matched REITs: market capitalisation plus net debt,
so that the REITs' own leverage is not applied twice. This is the mark-forward
formula with REIT enterprise value as `C`.

**Revalue independently second.** Forward NOI divided by a cap rate predicted by the model
ladder. Inputs: property type, region, occupancy, lease term (WALT), indexed
share of rent, real yield and credit spread. The ladder trains on the appraisal cap rates in
`real_estate_assets` and on implied cap rates of listed REITs (NOI ÷ enterprise value). As
elsewhere, where the two estimates disagree, the holding's variance widens and it is flagged.

## Debt and survival

- **Debt at book value** in the baseline. Marking fixed-rate debt to market (discounting it
  at current rates plus a spread) is a challenger, kept only if it beats book value out of
  sample. Rising rates lower the value of fixed-rate debt and so raise equity, a real effect,
  but one that sale-based exits often do not realise.
- **Refinancing risk** uses the Merton logic of the other holdings. Equity is a call on gross asset
  value, struck at the debt, expiring at the debt's maturity. The survival-weighted value
  `E = p × E_going concern + (1 − p) × E_liquidation`, where liquidation is a forced sale of
  the property, applies when loan-to-value is high or maturity is near.

## Rates and inflation

Cap rates move with real yields. The live path applies the REIT index move as it happens,
which carries rate moves through. The independent estimate's cap rate also responds to
the live real yield. Leases indexed to inflation enter through `indexed_lease_share`, which
lowers the cap rate's sensitivity to inflation surprises. This mirrors the explicit
inflation linkage the design asks of infrastructure (not yet modelled there: D-45).

## Smoothing

Real estate is where unsmoothing began: Geltner's first-order correction was written for
appraisal-based returns. Layer 1's unsmoothing step applies it before any beta is estimated, as for
every strategy. Appraisal lag is expected to be the largest of the six strategies.

## Data

The `real_estate_assets` table: property type, NOI (last twelve months and forward),
occupancy, WALT, indexed share, appraised value with its cap rate and date, mortgage balance,
rate and maturity, and committed capex. A holding is Tier 1 when it has NOI and a mortgage
balance (zero if unlevered) and a comparable set of REITs with at least one priced member.

## Layer 2 note

Real estate funds trade at the deepest published discounts (70% of NAV in 2025, Jefferies).
Much of that is stale appraisal rather than a liquidity price. The fallback keeps it as an
upper bound (decided 29 Nov 2026; see [layer2-fallback.md](layer2-fallback.md)).

## Recovery tests

On synthetic data with planted cap rates and REIT moves: the mark-forward estimate tracks
the true value with the planted REIT beta; the cap-rate ladder recovers the planted cap-rate
function; the survival weight falls as planted loan-to-value rises toward 100%.
