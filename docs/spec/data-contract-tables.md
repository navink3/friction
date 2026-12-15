# Data contract: tables

Generated from `src/friction/contract/tables.py` by `friction contract-doc`. Do not edit by hand; `tests/contract/test_doc.py` fails if this file is out of date.
The rules behind the tables are in `data-contract.md`.

24 tables. Every table also carries `as_of`, `known_at` and `source`.

## Reference tables: stable identifiers

### `managers`

General partners. manager_id is stable across every class of data.

Key: `manager_id`.
May be known before its `as_of` (reference or terms data).

| Column | Type | Required | Meaning |
|---|---|---|---|
| `manager_id` | identifier | **yes** | Stable manager identifier. |
| `name` | str | no | Manager name. |
| `hq_geography` | str | no | Headquarters region. |
| `first_fund_year` | int, 1900 to 2100 | no | Vintage of the manager's first fund. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `companies`

Portfolio companies, loans' borrowers and real assets. company_id is stable across classes.

Key: `company_id`.
May be known before its `as_of` (reference or terms data).

| Column | Type | Required | Meaning |
|---|---|---|---|
| `company_id` | identifier | **yes** | Stable company or asset identifier. |
| `name` | str | no | Name. |
| `sector` | str | **yes** | Sector (one classification across the whole dataset). |
| `sub_sector` | str | no | Sub-sector. |
| `geography` | str | no | Country or region. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `comparable_set_id` | identifier | no | Set of listed comparables matched to it. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `comparable_members`

Listed companies in each comparable set, matched on sector, size and growth.

Key: `comparable_set_id`, `instrument_id`, `as_of`, `known_at`.
Used for: Comparable index C in the mark-forward formula.
May be known before its `as_of` (reference or terms data).

| Column | Type | Required | Meaning |
|---|---|---|---|
| `comparable_set_id` | identifier | **yes** | Comparable set. |
| `instrument_id` | identifier | **yes** | Listed company in the set. |
| `weight` | float, 0 to 1 | no | Weight in the set's index. |
| `matched_on` | str | no | What the match used, e.g. 'sector,size,growth'. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `instruments`

Every public-market series: comparables, indices, factors, rates, spreads, FX, vehicles.

Key: `instrument_id`.
May be known before its `as_of` (reference or terms data).

| Column | Type | Required | Meaning |
|---|---|---|---|
| `instrument_id` | identifier | **yes** | Stable instrument identifier. |
| `kind` | one of: `equity`, `equity_index`, `debt_index`, `factor`, `rate`, `credit_spread`, `fx`, `volatility_index`, `financial_conditions`, `inflation_swap`, `commodity`, `listed_pe_vehicle`, `bdc`, `reit`, `macro` | **yes** | What the instrument is. |
| `name` | str | no | Name or ticker. |
| `currency` | ISO 4217 | no | Currency of prices, if any. |
| `sector` | str | no | Sector, for comparables and sector indices. |
| `geography` | str | no | Region. |
| `size_bucket` | str | no | Size bucket, for comparables and size factors. |
| `tenor_years` | float, ≥ 0 | no | Tenor, for rates, spreads and swaps. |
| `rating` | str | no | Rating bucket, for credit spreads. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |


## Class A: fund reports

### `funds`

Fund descriptors. Enough for Tier 3 on its own (strategy and vintage cohort).

Key: `fund_id`.
Used for: Tier assignment, peer cohort, pooling groups.
May be known before its `as_of` (reference or terms data).

| Column | Type | Required | Meaning |
|---|---|---|---|
| `fund_id` | identifier | **yes** | Stable fund identifier. |
| `manager_id` | identifier | no | Manager of the fund. |
| `name` | str | no | Fund name. |
| `strategy` | one of: `buyout`, `growth`, `venture`, `private_credit`, `real_estate`, `infrastructure` | **yes** | Strategy; selects the sub-model. |
| `vintage_year` | int, 1980 to 2100 | **yes** | Vintage year. |
| `geography` | str | no | Primary investment region. |
| `sector_focus` | str | no | Sector focus, if any; a pooling group for betas. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `fund_size` | float, ≥ 0 (ccy) | no | Total commitments at final close. |
| `first_close` | UTC timestamp | no | First close date. |
| `final_close` | UTC timestamp | no | Final close date. |
| `investment_period_years` | float, ≥ 0 | no | Investment period length. |
| `term_years` | float, ≥ 0 | no | Contractual term before extensions. |
| `extension_years` | float, ≥ 0 | no | Extensions the GP may take. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `fund_terms`

Fee, carry and transfer terms. A new row when terms are amended.

Key: `fund_id`, `as_of`, `known_at`.
Used for: Fee and carry waterfall (Layer 1, gross to net); transfer frictions (Layer 2).
May be known before its `as_of` (reference or terms data).

| Column | Type | Required | Meaning |
|---|---|---|---|
| `fund_id` | identifier | **yes** | Fund the terms belong to. |
| `mgmt_fee_rate_ip` | float, ≥ -1 (decimal per year) | no | Management fee rate in the investment period. |
| `mgmt_fee_basis_ip` | one of: `committed`, `invested`, `nav` | no | Basis of the fee in the investment period. |
| `mgmt_fee_rate_post` | float, ≥ -1 (decimal per year) | no | Management fee rate after the investment period. |
| `mgmt_fee_basis_post` | one of: `committed`, `invested`, `nav` | no | Basis of the fee after the investment period. |
| `fee_offset_share` | float, 0 to 1 (decimal) | no | Share of transaction and monitoring fees offset. |
| `hurdle_rate` | float, ≥ -1 (decimal per year) | no | Preferred return. |
| `hurdle_compounding` | one of: `compound`, `simple` | no | How the preferred return accrues. |
| `catch_up_share` | float, 0 to 1 (decimal) | no | GP share of profits in the catch-up (1.0 = full catch-up). |
| `carry_rate` | float, 0 to 1 (decimal) | no | Carried interest share. |
| `carry_type` | one of: `whole_fund`, `deal_by_deal` | no | Whole-fund or deal-by-deal carry. |
| `gp_commitment_share` | float, 0 to 1 (decimal) | no | GP commitment as a share of fund size. |
| `clawback` | bool | no | Whether a GP clawback applies. |
| `transfer_consent_required` | bool | no | Whether a transfer needs GP consent. |
| `rofr` | bool | no | Whether the GP or other LPs hold a right of first refusal. |
| `transfer_fee_share` | float, 0 to 1 (decimal) | no | Transfer fee as a share of NAV, if any. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `stakes`

Limited-partner stakes the model values. A stake is an LP interest in one fund.

Key: `stake_id`.
May be known before its `as_of` (reference or terms data).

| Column | Type | Required | Meaning |
|---|---|---|---|
| `stake_id` | identifier | **yes** | Stable stake identifier. |
| `fund_id` | identifier | **yes** | Fund the stake is in. |
| `commitment` | float, ≥ 0 (ccy) | **yes** | LP commitment. |
| `reporting_currency` | ISO 4217 | **yes** | Currency the stake is valued in. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `fund_nav`

Reported fund NAV. as_of = the NAV date; known_at = when it was received.

Key: `fund_id`, `as_of`, `known_at`.
Used for: Roll-forward, unsmoothing, filter observation, Layer 2 quoting basis.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `fund_id` | identifier | **yes** | Fund. |
| `nav` | float, ≥ 0 (ccy) | **yes** | Reported net asset value of the whole fund. |
| `nav_type` | one of: `quarterly_unaudited`, `annual_audited` | no | Quarterly unaudited or annual audited. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `total_commitments` | float, ≥ 0 (ccy) | no | Total commitments. |
| `paid_in_total` | float, ≥ 0 (ccy) | no | Cumulative capital paid in. |
| `distributed_total` | float, ≥ 0 (ccy) | no | Cumulative distributions. |
| `unfunded_total` | float, ≥ 0 (ccy) | no | Remaining unfunded commitments. |
| `subscription_line_balance` | float, ≥ 0 (ccy) | no | Drawn subscription line. |
| `nav_facility_balance` | float, ≥ 0 (ccy) | no | Drawn NAV loan. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `fund_cashflows`

Fund-level cash flows. as_of = value date; known_at = notice date. Amounts are positive. A capital call is noticed before its value date, so known_at may precede as_of.

Key: `flow_id`.
Used for: Roll-forward, pacing model, filter exit observations.
May be known before its `as_of` (reference or terms data).

| Column | Type | Required | Meaning |
|---|---|---|---|
| `flow_id` | identifier | **yes** | Stable flow identifier. |
| `fund_id` | identifier | **yes** | Fund. |
| `flow_type` | one of: `capital_call`, `distribution`, `management_fee`, `fund_expense` | **yes** | Call, distribution, fee or expense. |
| `amount` | float, ≥ 0 (ccy) | **yes** | Amount, positive; direction comes from flow_type. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `company_id` | identifier | no | Holding a distribution came from, when known. |
| `recallable` | bool | no | Whether a distribution may be called again. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `stake_accounts`

LP capital account for a stake. as_of = statement date; known_at = received.

Key: `stake_id`, `as_of`, `known_at`.
Used for: Stake roll-forward; unfunded commitment that travels with the stake.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `stake_id` | identifier | **yes** | Stake. |
| `commitment` | float, ≥ 0 (ccy) | no | Commitment. |
| `paid_in` | float, ≥ 0 (ccy) | no | Cumulative paid in. |
| `distributed` | float, ≥ 0 (ccy) | no | Cumulative distributed. |
| `unfunded` | float, ≥ 0 (ccy) | no | Remaining unfunded commitment. |
| `nav` | float, ≥ 0 (ccy) | no | LP's capital account balance. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |


## Class B: portfolio holdings

### `holdings`

Each holding per reporting date. as_of = mark date; known_at = when the report arrived.

Key: `fund_id`, `company_id`, `as_of`, `known_at`.
Used for: Bottom-up valuation, look-through tier, manager marking effects.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `fund_id` | identifier | **yes** | Fund. |
| `company_id` | identifier | **yes** | Company, loan borrower or asset. |
| `mark` | float, ≥ 0 (ccy) | no | Manager's fair value of the fund's position. |
| `cost` | float, ≥ 0 (ccy) | no | Cost of the position. |
| `ownership_share` | float, 0 to 1 (decimal) | no | Fund's fully diluted ownership. |
| `instrument` | one of: `common_equity`, `preferred_equity`, `loan`, `property`, `other` | no | What the fund holds. |
| `status` | one of: `active`, `partially_realised`, `realised`, `written_off` | no | Active, realised or written off. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `holding_entries`

Entry terms for each holding. as_of = entry date.

Key: `fund_id`, `company_id`.
Used for: Entry multiple, holding period, mark-to-entry features.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `fund_id` | identifier | **yes** | Fund. |
| `company_id` | identifier | **yes** | Company. |
| `entry_ev` | float, ≥ 0 (ccy) | no | Enterprise value at entry. |
| `entry_ebitda` | float (ccy) | no | EBITDA at entry. |
| `entry_revenue` | float, ≥ 0 (ccy) | no | Revenue at entry. |
| `entry_net_debt` | float (ccy) | no | Net debt at entry. |
| `entry_multiple` | float | no | Entry multiple on entry_multiple_basis. |
| `entry_multiple_basis` | one of: `ev_ebitda`, `ev_revenue`, `ev_ebit`, `post_money`, `cap_rate` | no | Basis of entry_multiple. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `company_financials`

Company fundamentals. as_of = period end; known_at = when the figures arrived.

Key: `company_id`, `period_type`, `as_of`, `known_at`.
Used for: Bottom-up revaluation, multiples ladder features, survival model.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `company_id` | identifier | **yes** | Company. |
| `period_type` | one of: `ltm`, `quarter`, `annual` | **yes** | LTM, quarter or annual. |
| `revenue` | float, ≥ 0 (ccy) | no | Revenue. |
| `ebitda` | float (ccy) | no | EBITDA. |
| `ebit` | float (ccy) | no | EBIT. |
| `net_debt` | float (ccy) | no | Net debt (debt less cash). |
| `cash` | float, ≥ 0 (ccy) | no | Cash and equivalents. |
| `interest_expense` | float, ≥ 0 (ccy) | no | Interest expense. |
| `operating_cash_flow` | float (ccy) | no | Cash from operations. |
| `capex` | float, ≥ 0 (ccy) | no | Capital expenditure. |
| `recurring_revenue_share` | float, 0 to 1 (decimal) | no | Recurring share of revenue. |
| `rd_expense` | float, ≥ 0 (ccy) | no | Research and development expense. |
| `sm_expense` | float, ≥ 0 (ccy) | no | Sales and marketing expense. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `venture_rounds`

Funding rounds. as_of = round close; known_at = when the round became known.

Key: `company_id`, `round_name`, `as_of`, `known_at`.
Used for: Venture sub-model: last round, hazard of next outcome, preference waterfall.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `company_id` | identifier | **yes** | Company. |
| `round_name` | str | **yes** | Round label, e.g. 'Series B'. |
| `post_money` | float, ≥ 0 (ccy) | no | Headline post-money valuation. |
| `amount_raised` | float, ≥ 0 (ccy) | no | Amount raised in the round. |
| `share_class` | str | no | Share class issued. |
| `liquidation_preference_multiple` | float, ≥ 0 | no | Preference multiple. |
| `participating` | bool | no | Whether the preference participates. |
| `seniority_rank` | int, ≥ 1 | no | 1 = most senior class. |
| `fund_holds_class` | bool | no | Whether the fund holds this class. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `credit_positions`

Private credit facilities. as_of = report date.

Key: `fund_id`, `facility_id`, `as_of`, `known_at`.
Used for: Private credit sub-model.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `fund_id` | identifier | **yes** | Fund. |
| `facility_id` | identifier | **yes** | Stable facility identifier. |
| `company_id` | identifier | **yes** | Borrower. |
| `principal` | float, ≥ 0 (ccy) | no | Outstanding principal held by the fund. |
| `coupon_type` | one of: `fixed`, `floating` | no | Fixed or floating. |
| `coupon_rate` | float, ≥ -1 (decimal per year) | no | Fixed coupon. |
| `spread_bps` | float (bps) | no | Spread over reference rate. |
| `reference_rate` | str | no | Reference rate name, e.g. SOFR. |
| `floor_rate` | float, ≥ -1 (decimal per year) | no | Reference-rate floor. |
| `maturity_date` | UTC timestamp | no | Final maturity. |
| `seniority` | one of: `first_lien`, `unitranche`, `second_lien`, `mezzanine`, `subordinated` | no | Seniority. |
| `grade` | str | no | Internal or agency grade. |
| `pik_share` | float, 0 to 1 (decimal) | no | Share of interest paid in kind. |
| `non_accrual` | bool | no | Whether the loan is on non-accrual. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `infra_cashflows`

Projected asset cash flows. as_of = projection date; period_end = cash-flow date.

Key: `company_id`, `period_end`, `as_of`, `known_at`.
Used for: Infrastructure sub-model (discounted cash flow).

| Column | Type | Required | Meaning |
|---|---|---|---|
| `company_id` | identifier | **yes** | Asset. |
| `period_end` | UTC timestamp | **yes** | Date the projected cash flow falls on. |
| `cash_flow` | float (ccy) | no | Projected equity cash flow. |
| `contracted_share` | float, 0 to 1 (decimal) | no | Share of the cash flow that is contracted or regulated. |
| `inflation_index` | str | no | Index the cash flow is linked to, if any. |
| `inflation_pass_through` | float, 0 to 1 (decimal) | no | Share of inflation passed through. |
| `power_price_share` | float, 0 to 1 (decimal) | no | Share exposed to merchant power prices. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `real_estate_assets`

Property-level data (docs/spec/real-estate-submodel.md).

Key: `company_id`, `as_of`, `known_at`.
Used for: Real estate sub-model (income over cap rate, less debt).

| Column | Type | Required | Meaning |
|---|---|---|---|
| `company_id` | identifier | **yes** | Asset. |
| `property_type` | one of: `office`, `industrial`, `residential`, `retail`, `hotel`, `data_centre`, `healthcare`, `other` | no | Property type. |
| `noi_ltm` | float (ccy) | no | Net operating income, last twelve months. |
| `noi_forward` | float (ccy) | no | Net operating income, next twelve months. |
| `occupancy` | float, 0 to 1 (decimal) | no | Occupancy by area. |
| `walt_years` | float, ≥ 0 | no | Weighted average lease term. |
| `indexed_lease_share` | float, 0 to 1 (decimal) | no | Share of rent indexed to inflation. |
| `appraised_value` | float, ≥ 0 (ccy) | no | Gross asset value at the last appraisal. |
| `appraisal_cap_rate` | float, ≥ -1 (decimal per year) | no | Cap rate used in the last appraisal. |
| `appraisal_date` | UTC timestamp | no | Date of the last appraisal. |
| `mortgage_balance` | float, ≥ 0 (ccy) | no | Asset-level debt. |
| `mortgage_rate` | float, ≥ -1 (decimal per year) | no | All-in interest rate on the debt. |
| `mortgage_maturity` | UTC timestamp | no | Debt maturity. |
| `capex_reserve` | float, ≥ 0 (ccy) | no | Committed capital expenditure not yet spent. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `realisations`

Exits. as_of = exit date; known_at = when the exit became known.

Key: `fund_id`, `company_id`, `as_of`, `known_at`.
Used for: Filter exit observation; cleanest truth for backtests; marking-bias labels.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `fund_id` | identifier | **yes** | Fund. |
| `company_id` | identifier | **yes** | Company. |
| `proceeds` | float, ≥ 0 (ccy) | **yes** | Proceeds to the fund. |
| `share_sold` | float, 0 to 1 (decimal) | no | Share of the fund's position sold (1.0 = full exit). |
| `exit_type` | one of: `ipo`, `trade_sale`, `secondary_buyout`, `recapitalisation`, `repayment`, `asset_sale`, `write_off`, `other` | no | How the exit happened. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |


## Class C: secondary transactions

### `secondary_trades`

LP-interest trades. as_of = trade date; every price keeps its reference NAV date.

Key: `trade_id`.
Used for: Layer 2 training label (implied required return); noisy Layer 1 observation.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `trade_id` | identifier | **yes** | Stable trade identifier. |
| `fund_id` | identifier | **yes** | Fund traded. |
| `stake_id` | identifier | no | Stake traded, if it is one the model values. |
| `price_pct_nav` | float, ≥ 0 | **yes** | Price as a share of reference NAV (0.92 = 92%). |
| `reference_nav_date` | UTC timestamp | **yes** | NAV date the price referenced. |
| `reference_nav` | float, ≥ 0 (ccy) | no | Stake NAV at the reference date. |
| `unfunded` | float, ≥ 0 (ccy) | no | Unfunded commitment transferred. |
| `deferred_share` | float, 0 to 1 (decimal) | no | Share of the price paid on deferred terms. |
| `buyer_type` | one of: `secondary_fund`, `pension`, `endowment_foundation`, `insurer`, `sovereign`, `family_office`, `fund_of_funds`, `asset_manager`, `bank`, `individual`, `other` | no | Buyer type. |
| `seller_type` | one of: `secondary_fund`, `pension`, `endowment_foundation`, `insurer`, `sovereign`, `family_office`, `fund_of_funds`, `asset_manager`, `bank`, `individual`, `other` | no | Seller type. |
| `deal_type` | one of: `single_interest`, `portfolio` | no | Single interest or part of a portfolio. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |


## Class D: public markets

### `market_series`

Every public series in long form. as_of = observation time; known_at = publication time.

Key: `instrument_id`, `field`, `as_of`, `known_at`.
Used for: Live signal between reports; factors; regime features.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `instrument_id` | identifier | **yes** | Instrument. |
| `field` | one of: `price`, `total_return_index`, `level`, `return`, `enterprise_value`, `market_cap`, `fx_rate` | **yes** | What the value measures. |
| `value` | float | **yes** | Value in the field's natural unit. |
| `unit` | str | no | Unit, e.g. 'ccy', 'decimal', 'bps', 'index'. |
| `currency` | ISO 4217 | no | Currency, for money values. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `listed_company_fundamentals`

Listed companies' fundamentals. as_of = period end; known_at = filing time.

Key: `instrument_id`, `period_type`, `as_of`, `known_at`.
Used for: Multiples ladder training; comparable matching.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `instrument_id` | identifier | **yes** | Listed company. |
| `period_type` | one of: `ltm`, `quarter`, `annual` | **yes** | LTM, quarter or annual. |
| `revenue` | float, ≥ 0 (ccy) | no | Revenue. |
| `ebitda` | float (ccy) | no | EBITDA. |
| `ebit` | float (ccy) | no | EBIT. |
| `net_debt` | float (ccy) | no | Net debt. |
| `cash` | float, ≥ 0 (ccy) | no | Cash. |
| `interest_expense` | float, ≥ 0 (ccy) | no | Interest expense. |
| `operating_cash_flow` | float (ccy) | no | Cash from operations. |
| `recurring_revenue_share` | float, 0 to 1 (decimal) | no | Recurring share of revenue. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `private_deals`

Realised private-company transactions with disclosed terms. as_of = deal date.

Key: `deal_id`.
Used for: Multiples ladder training alongside listed companies.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `deal_id` | identifier | **yes** | Stable deal identifier. |
| `company_id` | identifier | no | Company, when it is one of the dataset's companies. |
| `sector` | str | **yes** | Sector. |
| `geography` | str | no | Region. |
| `enterprise_value` | float, ≥ 0 (ccy) | no | Enterprise value paid. |
| `revenue` | float, ≥ 0 (ccy) | no | Revenue at the deal. |
| `ebitda` | float (ccy) | no | EBITDA at the deal. |
| `revenue_growth` | float (decimal) | no | Trailing revenue growth. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `listed_vehicles`

Listed private-equity vehicles and BDCs, the second training market for Layer 2.

Key: `instrument_id`, `as_of`, `known_at`.
May be known before its `as_of` (reference or terms data).

| Column | Type | Required | Meaning |
|---|---|---|---|
| `instrument_id` | identifier | **yes** | Vehicle. |
| `vehicle_type` | one of: `listed_pe_trust`, `listed_pe_company`, `bdc` | **yes** | Trust, company or BDC. |
| `primary_strategy` | one of: `buyout`, `growth`, `venture`, `private_credit`, `real_estate`, `infrastructure` | no | Dominant strategy of the portfolio. |
| `buyout_share` | float, 0 to 1 (decimal) | no | Share of NAV in buyout. |
| `venture_growth_share` | float, 0 to 1 (decimal) | no | Share of NAV in venture and growth. |
| `credit_share` | float, 0 to 1 (decimal) | no | Share of NAV in credit. |
| `direct_share` | float, 0 to 1 (decimal) | no | Share of NAV held directly rather than through funds. |
| `gearing` | float, ≥ 0 (decimal) | no | Borrowings / NAV. |
| `commitment_overhang` | float, ≥ 0 | no | Undrawn commitments / NAV. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |

### `listed_vehicle_navs`

Published NAV per share. as_of = NAV date; known_at = publication.

Key: `instrument_id`, `as_of`, `known_at`.
Used for: Listed discount = price / NAV - 1, with NAV staleness as a feature.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `instrument_id` | identifier | **yes** | Vehicle. |
| `nav_per_share` | float, ≥ 0 (ccy) | **yes** | NAV per share. |
| `currency` | ISO 4217 | **yes** | ISO 4217 code of the money columns. |
| `as_of` | UTC timestamp | **yes** | Moment the record describes (UTC). |
| `known_at` | UTC timestamp | **yes** | Moment the record became available (UTC). |
| `source` | str | no | Name of the adapter or source that produced the row. |
