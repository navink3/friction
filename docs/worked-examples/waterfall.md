# Waterfall: hand-worked examples

Each example is computed by hand below, then checked by `tests/waterfall/test_engine.py`
against `src/friction/waterfall/engine.py`. All examples use 20% carry and an 8% preferred
return unless stated. Times are in years.

## The tiers

1. **Return of capital and preferred return.** Limited partners receive everything until
   they have their contributions back plus the preferred return. The amount still owed is
   the *hurdle balance* `H`. Compound: `H = Σ C·1.08^(t−tᵢ) − Σ D·1.08^(t−tⱼ)`. Simple:
   `H = Σ C·(1 + 0.08(t−tᵢ)) − Σ D·(1 + 0.08(t−tⱼ))`.
2. **Catch-up.** The manager receives share `k` of each dollar until it holds 20% of all
   profit distributed so far. With profit `P₀` at the end of tier 1 (including carry already
   paid, `G`), the tier is `x = (0.2·P₀ − G) / (k − 0.2)` dollars long.
3. **Split.** Thereafter 80% to limited partners, 20% to the manager.

With no catch-up (`k = 0`), tier 2 is skipped: the manager takes 20% of what exceeds the
hurdle.

## Whole fund (European)

**W1. Full catch-up.** 100 in at 0; 150 out at 2.
`H = 100 × 1.08² = 116.64` → LP 116.64. Excess 33.36. `P₀ = 116.64 − 100 = 16.64`,
`x = (0.2 × 16.64) / 0.8 = 4.16` → GP 4.16. Remaining 29.20 split: GP 5.84, LP 23.36.
**LP 140.00, GP 10.00** (20% of the 50 profit).

**W2. 80% catch-up, catch-up completes.** Same flows.
`x = (0.2 × 16.64) / (0.8 − 0.2) = 5.5467`: GP 4.4373, LP 1.1093.
Remaining 27.8133 split: GP 5.5627, LP 22.2507. **LP 140.00, GP 10.00.**

**W3. 80% catch-up, catch-up does not complete.** 100 in at 0; 120 out at 2.
LP 116.64; excess 3.36 < `x` = 5.5467, all in catch-up: GP 0.8 × 3.36 = 2.688,
LP 0.672. **LP 117.312, GP 2.688.**

**W4. No catch-up.** 100 in at 0; 150 out at 2.
LP 116.64; excess 33.36 split: GP 6.672, LP 26.688. **LP 143.328, GP 6.672.**

**W5. Simple preferred return.** 100 in at 0; 150 out at 2.
`H = 100 × (1 + 0.16) = 116.00`; excess 34. `P₀ = 16`, `x = 0.2 × 16 / 0.8 = 4`;
remaining 30 split 24/6. **LP 140.00, GP 10.00.**

**W6. Below the hurdle.** 100 in at 0; 110 out at 2. **LP 110, GP 0.**

**W7. Several flows.** 100 in at 0; 50 in at 1; 60 out at 2; 200 out at 3.
At 2: `H = 116.64 + 54 = 170.64` > 60, so LP 60, GP 0; `H` falls to 110.64.
At 3: `H = 110.64 × 1.08 = 119.4912`. LP 119.4912; excess 80.5088.
`P₀ = 60 + 119.4912 − 150 = 29.4912`, `x = 0.2 × 29.4912 / 0.8 = 7.3728`.
Remaining 73.136 split: GP 14.6272, LP 58.5088.
Second distribution: **LP 178.00, GP 22.00** (20% of the 110 total profit).

**W8. Hypothetical liquidation.** As W1, but 150 is the gross value of the remaining assets
at 2, not a distribution. Net value to LPs **140.00**; accrued carry 10.00.

## Deal by deal (American)

Two deals, A and B, each costing 50 at time 0. The preferred return accrues on each
deal's cost from its entry to the valuation time.

**D1. Per-deal, no netting.** B written off at 1; A sold for 120 at 2.
A alone: contributed 50, `H = 50 × 1.1664 = 58.32`; LP 58.32; excess 61.68.
`P₀ = 8.32`, `x = 0.2 × 8.32 / 0.8 = 2.08`; remaining 59.60 split: GP 11.92, LP 47.68.
**LP 106.00, GP 14.00** (20% of A's 70 profit; B's loss ignored).

**D2. Realised netting.** Same deals. Realised so far: A and B, cost 100.
`H = 100 × 1.1664 = 116.64` (both costs compound to time 2; B returned nothing).
A's 120: LP 116.64; excess 3.36 < `x` = `0.2 × 16.64 / 0.8` = 4.16, all to the manager.
**LP 116.64, GP 3.36.**

**D3. Realised netting, a loss wipes out carry.** B written off at 1; A sold for 80 at 2.
`H = 116.64` > 80. **LP 80, GP 0.** (Without netting, A alone would pay GP 6.00:
`H = 58.32`, excess 21.68, `P₀ = 8.32`, `x = 2.08`, then 19.60 split 15.68/3.92.)

**D4. Per-deal, catch-up incomplete.** One deal, cost 100 at 0, sold for 120 at 2.
`H = 116.64`; excess 3.36 < `x = 4.16`. **LP 116.64, GP 3.36.**
