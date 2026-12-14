# Layer 2 fallback: rule-based required return

Status: **decided 29 Nov 2026.** The design refers to a fallback for the price layer but
never defines it; the fallback is a rule-based required return (D-01).

## When it is used

For any stake whose strategy has fewer LP trades in the training window than the cut-off in
[cutoffs.md](cutoffs.md), or where the learned model does not beat this rule out of sample.
Every price it produces carries `status = wide_band` at best.

## The rule

The price is solved through the same equation as the learned model. Only the
required return differs:

```
r = g_s + gap_s + stress_t
```

- `g_s` is the growth rate at which the pacing model projects the stake's distributions for
  strategy `s`. Government yield plus a premium is the same thing:
  premium = (g_s − government yield) + gap_s.
- `gap_s` is the strategy's return gap: how much more a buyer requires than the assets are
  expected to earn. Writing the rule in this form means the price does not depend on an
  assumed equity risk premium. Projected distributions grow at `g_s` and are discounted at
  `g_s + gap_s`, so for a stake of cash-weighted duration `D`, price / fair value is about
  `((1 + g_s) / (1 + g_s + gap_s))^D`, the (1.13 / 1.16)³ example.
- `stress_t` is a live add-on from credit spreads and listed private-equity discounts. It
  moves with markets the moment they move, so no lag enters the quoted price.

## Calibrating gap_s

Each gap is solved from published average pricing and an assumed typical duration:
`gap ≈ (1 − d)^(−1/D) − 1`.

| Strategy | Average price, % of NAV | Source | Typical duration `D` (assumed) | gap_s | σ_r |
|---|---|---|---|---|---|
| Buyout | 92 | Jefferies, *2025 Global Secondary Market Review* (full year 2025) | 3.5 years | 2.4% | 3 pp |
| Growth | 78 | Jefferies 2025 (venture and growth reported together) | 4.5 years | 5.7% | 5 pp |
| Venture | 78 | Jefferies 2025 (venture and growth reported together) | 5 years | 5.1% | 6 pp |
| Private credit | 91 | Jefferies 2025 | 2 years | 4.8% | 3 pp |
| Real estate | 70 | Jefferies 2025 | 4 years | 9.3% | 5 pp |
| Infrastructure | 90 | Evercore, reported by ai-CIO ("more than 90% of NAV" for infrastructure, credit and buyout, 2025) | 5 years | 2.1% | 3 pp |

Sources:
[Jefferies 2025 review](https://www.jefferies.com/insights/the-big-picture/2025-global-secondary-market-review-another-record-breaking-year/);
[ai-CIO on Evercore, 2025](https://www.ai-cio.com/news/lp-gp-led-secondaries-grow-to-record-volumes-in-2025/).
The durations are my assumptions, not sourced; the solver uses each stake's own projected
cash flows, so they set only the size of the gap. `σ_r` is the uncertainty on `r` (see
"Band" below).

**These gaps are upper bounds.** Published averages are discounts to *reported* NAV. They
include staleness and marking bias, which this model removes in Layer 1 before Layer 2
applies a gap. Applied to fair value, the gaps overstate the liquidity discount, most of
all for real estate and venture, where appraisals lag the most. The error falls on the side
of a lower price. That protects holders who stay when the pool buys from a leaver; it costs
them when the pool sells. The rule therefore always quotes `wide_band` and never `tradeable`.
**Decided 29 Nov 2026:** the gaps are kept unchanged as upper bounds for every strategy, with
no haircut. The learned model replaces them once enough trades exist.

**Not modelled:** fund age. A third-party summary of the Jefferies review reports funds under
five years old at about 95% and funds over ten years at about 73%. That is unverified, so no
age term is proposed. The solver already prices longer-lived stakes lower through duration,
but not the quality effect of old portfolios. The learned model is where that
effect belongs.

## The stress add-on

```
stress_t = max( k_hy  × max(0, HY_t  − HY_calm),
                k_lpe × max(0, LPE_t − LPE_calm) )
```

- `HY_t`: US high-yield option-adjusted spread, live. `HY_calm` = 3.5%.
- `k_hy` = 1.1 percentage points of required return per percentage point of spread above calm.
  It is set so the rule reproduces the 2022 trough. Jefferies (July 2023 review) reports buyout
  at 90% in H1 2023 after a 600 bp rise from H2 2022, which puts H2 2022 at about 84%. At
  `D` = 3.5 that needs `gap` ≈ 5.1%, so `stress` ≈ 2.7 pp, at a high-yield peak of about 6%.
- Check against 2009: with spreads near 20%, `stress` ≈ 18 pp, giving buyout near 55% of NAV.
  Preqin reports LP pricing around 51–55% of NAV at the March 2009 trough
  ([Preqin, Dec 2009](https://docs.preqin.com/reports/Preqin_Secondaries_Pricing_Analysis_Dec09.pdf));
  Eurazeo puts the 2009 market low near 60%.
- `LPE_t`: average discount of listed private-equity vehicles to their latest published NAV.
  `LPE_calm` is its 2015–2019 median, and `k_lpe` is set so this term also gives 2.7 pp at
  its H2 2022 average. Both are computed by this fixed formula in the data audit; neither is
  chosen by hand.

The two high-yield levels (about 6% at the 2022 peak, about 20% at the 2008–09 peak) are
from my knowledge of the FRED series, not yet checked. The data audit verifies them. If they
differ, `k_hy` is recomputed by the same formula, `k_hy = 2.7 / (HY_2022peak − 3.5)`, and the
change is recorded. The form of the rule does not change.

## Band

`r` is treated as normal with mean from the rule and standard deviation `σ_r`, and fair value
as the Layer 1 posterior. Price quantiles (25th, 50th, 75th → bid, mid, ask) come from Monte
Carlo draws of both, pushed through the solver. The spread therefore widens with both Layer 1
uncertainty and the rule's own uncertainty. `σ_r` is reasoned, not sourced: the age split
above spans about 22 points of price, roughly ±11 points around the mean, which at
`D` ≈ 3.5 is about ±3 pp of `r`. The less-liquid strategies get more.

Once LP trades exist, the conformal step checks the rule's bands for coverage like
any other model's, and widens them if they cover less than 80%.
