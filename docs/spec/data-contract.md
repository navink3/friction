# Data contract

Status: **decided 29 Nov 2026.**

The contract is the code in `src/pe_model/contract/`. The full column list is generated
into [data-contract-tables.md](data-contract-tables.md). This page states the rules.

## 1. What every record carries

| Rule | How it is enforced |
|---|---|
| `as_of`: the moment the record describes. `known_at`: the moment it became available. Both are UTC timestamps with the time of day. | Validator refuses non-UTC columns; `coerce` refuses timestamps with no time zone instead of guessing one. |
| An observation is never known before the moment it describes. | `known_at >= as_of` on every observation table. Reference, terms and cash-flow tables are exempt: terms can be announced before they take effect, and a capital call is noticed before its value date (D-15). |
| A restatement is a new row with a later `known_at`. Rows are never overwritten. | Keys include `known_at` on every table that can be restated. |
| A field a source cannot fill stays empty. | Every column is always present; `coerce` adds missing ones as nulls and never fills values. |
| Every row says where it came from. | `source` column on every table. |
| Names, codes and ranges are closed. | Strategies, flow types, seniorities, counterparty types and so on are fixed vocabularies; money is non-negative unless the column is a signed quantity (EBITDA, net debt); shares lie in [0, 1]. |

Money is in the row's `currency`. Rates and shares are decimals (0.08 = 8%). Basis
points appear only in columns named `_bps`. The output record states discounts in percent.

## 2. Identifiers

`manager_id`, `fund_id`, `stake_id`, `company_id` and `instrument_id` are stable across all
four classes. Each company has one `sector` (one classification for the whole dataset) and
a `comparable_set_id`; `comparable_members` lists the listed companies in each set and
their weights, which define the index *C* in the mark-forward formula. Adapters map source
identifiers onto these; the mapping tables belong to the adapters, not the model.

## 3. The tables

24 tables: 4 reference, 6 Class A, 8 Class B, 1 Class C, 5 Class D.

What the contract adds to the design's list of tables, and why:

| Added | Why |
|---|---|
| `stakes`, `stake_accounts` | The model values a stake, not a fund. A stake's commitment, paid-in, unfunded and capital account are needed for its own roll-forward and for the unfunded amount the buyer assumes. |
| `fund_terms.transfer_*`, `rofr` | Transfer restrictions are a required-return driver, and the design's tables had no field for them. |
| `fund_nav.subscription_line_balance`, `nav_facility_balance` | Fund-level borrowing is a required-return driver. |
| `realisations` | Exits are a filter observation and the cleanest truth; the design's tables had no exit table. |
| `real_estate_assets` | Real estate is in scope without fields; see [real-estate-submodel.md](real-estate-submodel.md). |
| `comparable_members`, `instruments` | Each company maps to a set of listed comparables. |
| `listed_company_fundamentals`, `private_deals` | The multiples ladder is trained on listed comparables and realised private transactions. |
| `listed_vehicles`, `listed_vehicle_navs` | The required-return models also train on listed private-equity vehicles; their discount needs the published NAV and its date. |
| `secondary_trades.deferred_share`, `deal_type` | Deferred payment and portfolio deals change the economic price; a portfolio price is not a price for one interest. |
| `holding_entries` | Entry date and multiple per company. |

## 4. How data decides the tier

Tiers are assigned per holding and per fund at each valuation time, from what the
point-in-time store returns. Nothing else decides them.

| A holding is Tier 1 when the store holds, for it | |
|---|---|
| all strategies | a manager `mark` and a comparable set with at least one priced member |
| buyout | `ebitda` and `net_debt` from the last two reporting periods |
| growth | `revenue` from the last two reporting periods |
| venture | a `venture_rounds` row with `post_money` |
| private credit | a `credit_positions` row with `principal`, a coupon or spread, and `maturity_date` |
| infrastructure | `infra_cashflows` projected from the current or previous reporting date |
| real estate | `noi_ltm` or `noi_forward`, and `mortgage_balance` (zero when unlevered) |

A fund is Tier 2 when it has at least one reported NAV and the public series its strategy
needs. It is Tier 3 when it has only its `funds` row. The fund's NAV is split by tier: the
Tier 1 holdings' share of the last reported NAV runs bottom-up, and the remainder runs
top-down. `tier_mix` on the output record reports that split, and `data_tier` is the tier
covering the largest share of NAV (cut-off in [cutoffs.md](cutoffs.md)).

## 5. The output record

`ValuationRecord` in `src/pe_model/contract/output.py` carries every field of the output record.
It cannot be built without:

- attribution, with all six components (cash flows, public markets, holdings news, FX,
  fees and carry, residual), summing to the change in fair value since the previous record;
- `data_tier` and `status`;
- an ordered band (`fv_p10 <= fv_point <= fv_p90`, `bid <= mid <= ask`) and percentages
  that agree with the amounts.

When a reported NAV exists, the record also carries the market-style quote: the discount to
reference-date NAV after the closing adjustment (calls since added, distributions
since deducted), split into the change in asset value and the price of liquidity. The test
suite builds a worked example ($80m NAV, 85%, +$6m calls, −$10m
distributions, $64m at closing) as a record.
