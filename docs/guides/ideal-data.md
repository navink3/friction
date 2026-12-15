# The ideal dataset: market, fund and company data

This guide says what data to obtain, in what shape, how much of it, and how to load it. It
is for whoever sources the data and whoever prepares the files.

"Ideal" has a precise meaning here: every technique in
[machine-learning.md](machine-learning.md) can be fitted and tested, for every strategy in
scope, instead of being reported as "not testable". The model also runs on much less.
Section 8 sets the minimum, a good dataset and the ideal one side by side.

Related documents:

- [evaluation-rubric.md](evaluation-rubric.md): how the models are judged, including as
  new data keeps arriving.
- [../reference/data-requirements.md](../reference/data-requirements.md): what each table
  unlocks, with the frozen cut-offs, and the questions to settle with every source.
- [../spec/data-contract-tables.md](../spec/data-contract-tables.md): every column of
  every table.
- `uv run friction templates --out templates`: blank CSV templates and a data dictionary
  with the meaning, type, unit and an example of every field.

## 1. Five properties that matter more than volume

A large dataset without these is worth less than a small one with them.

1. **Knowledge dates.** Every record needs two moments: the date it describes (`as_of`)
   and the date it became available (`known_at`). A 31 March NAV received on 20 May must
   be invisible to the model before 20 May. Without real knowledge dates a backtest lets
   the model see reports early, and every accuracy figure is overstated.
   - Ideal: the source records when each NAV, cash-flow notice, holdings report, filing
     and trade became available.
   - Acceptable: a documented lag rule per source (for example "NAVs arrive 60 days after
     the quarter end"). It is logged as an assumption with the rows it touches.
   - Not acceptable: records "known" on the day they describe. The audit warns
     (`no_reporting_lag`).
2. **Restatements kept as versions.** A revised NAV or a restated financial is a new row
   with a later `known_at`. The earlier figure stays. A source that overwrites history
   makes the past look better informed than it was.
3. **Stable, shared identifiers.** One id per fund, manager, company and instrument, the
   same across every source and over time. Where sources use their own codes, an
   identifier map is part of the delivery. Every company carries one sector from a single
   classification, and a set of listed comparables.
4. **No survivorship.** Funds that were liquidated or stopped reporting, companies that
   were written off and listed companies that were delisted must all be present. A
   dataset of survivors teaches the model that nothing fails.
5. **Units stated, and in the currency the models expect.** Currency on every money row,
   the scale (units, thousands, millions), and whether rates are percent or decimals. The
   intake converts scales and percentages; it does not guess, and it does not convert
   currencies. The models read a currency from `funds`, `stakes` and `companies` only, and
   take every other row to follow these rules (finding F-32):
   - a fund's NAVs, cash flows, holdings marks, exit proceeds, capital accounts and trades
     are in the fund's currency;
   - a company's financials, rounds, loans, projected cash flows and property figures are
     in the company's currency;
   - a listed company's fundamentals are in the currency of its `enterprise_value`
     series, and a listed vehicle's NAV per share in the currency of its `price` series;
   - yields and spreads are decimals (0.04 for 4%).

   The audit stops the fit on a row that breaks one of these (`currency_mismatch`,
   `rate_not_decimal`). One limit remains: the multiples model takes the size of revenue
   as an input and does not convert it, so revenue is best delivered in one currency for
   listed companies, private deals and portfolio companies alike. The audit warns when it
   is not (`size_in_several_currencies`).

One more thing to settle before buying: the licence must allow the data to be stored,
used to fit models, and used to produce prices that other people see.

## 2. Market data

Public markets are the live signal between fund reports, so this is the data the model
reads most often. All of it goes into two tables: `instruments` (one row describing each
series) and `market_series` (the values, one row per instrument, field and date).

### 2.1 Series the models read by name

The models look these up by the identifier in the first column. The audit stops the fit if
one that a strategy in the data needs is absent.

| Identifier | What it is | Field | Read by |
|---|---|---|---|
| `EQ-MKT` | Broad equity market, total return | `total_return_index` | Buyout and growth factor model and baseline; leakage test; drawdown feature of the price layer |
| `FAC-SIZE` | Size factor (small companies against large), as a total-return index | `total_return_index` | Buyout factor model |
| `IDX-VC` | A listed proxy for venture, total return | `total_return_index` | Venture factor model and baseline |
| `IDX-LL` | Leveraged-loan index, total return | `total_return_index` | Private credit factor model and baseline |
| `IDX-REIT` | Listed real estate, total return | `total_return_index` | Real estate factor model and baseline |
| `IDX-INFRA` | Listed infrastructure, total return | `total_return_index` | Infrastructure factor model and baseline |
| `RATE-UST10Y` | 10-year government yield | `level` (decimal) | Growth factor model; price-layer features; infrastructure discounting; the replication cross-check |
| `RATE-REAL10Y` | 10-year real yield | `level` (decimal) | Real estate and infrastructure factor models; cap rates |
| `SPRD-HY` | High-yield credit spread | `level` (decimal) | Buyout and credit factor models; price-layer features; loan pricing; regime model; leakage test |
| `VOL-VIX` | Equity volatility index | `level` | Price-layer feature |
| `FX-<CCY>USD` | Exchange rate, for every currency other than USD in any table | `fx_rate` | Currency conversion |

Optional, and read when present:

| Identifier | What it is | Read by |
|---|---|---|
| `RATE-<name>`, for example `RATE-SOFR` | The floating reference rate named in `credit_positions.reference_rate` | Loan pricing. Without it the 10-year yield less one point stands in (assumption A-08) |
| any instrument of kind `financial_conditions` | A financial-conditions index | A required-return challenger feature |

The identifiers are fixed in `config/`. Which index stands behind each one is a choice to
record in the mapping file. Prefer indices that match the funds: small and mid-cap,
sector-matched and regional where the funds are. A headline large-company index is a poor
stand-in for private companies.

`mappings/examples/fred.yaml` is a worked example for series downloaded as files from a
publisher. Nothing in the repository connects to a network.

### 2.2 Listed comparables

Each portfolio company is revalued from a set of listed companies like it. For every
listed company used as a comparable:

| Table | Fields | Notes |
|---|---|---|
| `instruments` | `instrument_id`, `kind: equity`, `sector`, `geography`, `currency` | The same sector classification as the portfolio companies |
| `market_series` | `enterprise_value`, daily | Enterprise value, not share price: the multiple is EV over revenue |
| `listed_company_fundamentals` | `revenue`, `ebitda` per period, with the filing time as `known_at` | Also `ebit`, `net_debt`, `cash`, `interest_expense`, `operating_cash_flow`, `recurring_revenue_share`: the full-feature challenger reads them |
| `comparable_members` | `comparable_set_id`, `instrument_id`, `weight` | Which listed companies stand behind each portfolio company, matched on sector, size and growth |

The ideal comparable universe is broad and includes companies that were later delisted or
acquired. Sector, size and growth should span those of the portfolio companies. Loss-making
listed companies matter as much as profitable ones, because growth and venture holdings
are mostly loss-making.

### 2.3 Private transactions

`private_deals`: completed private-company transactions with disclosed terms.
`enterprise_value`, `revenue`, `ebitda`, `revenue_growth`, `sector`, `geography` and the
deal date. They train the multiples model beside the listed companies, and they are the
only rows in it that are private.

### 2.4 Listed private-equity vehicles

Listed funds and business development companies trade daily against a published NAV. That
gives thousands of observations of price against NAV where fund trades give a few.

| Table | Fields |
|---|---|
| `listed_vehicles` | `instrument_id`, `vehicle_type`, `primary_strategy` |
| `market_series` | `price`, daily |
| `listed_vehicle_navs` | `nav_per_share`, with the NAV date as `as_of` and the publication date as `known_at` |

### 2.5 History, frequency and knowledge dates

- **Frequency:** daily closes for every market series. The leakage test uses one-day and
  five-day returns, and the live value moves with the market between reports.
- **History:** every series should start before the first fund NAV. The audit warns when a
  series starts late or ends early. Features with one-year windows need a year more.
- **Knowledge date:** the publication time. A closing price is known when it is struck.
  A series that is published late or revised (some indices and macro series are) needs
  its real publication lag, or its earlier versions.

## 3. Fund data

Fund reports are the backbone: with them alone every fund can be valued top-down.

| Table | Must have | Should have | Why |
|---|---|---|---|
| `funds` | `fund_id`, `strategy`, `vintage_year`, `currency` | `manager_id`, `fund_size`, `first_close`, `investment_period_years`, `term_years`, `extension_years` | Strategy selects the models. Manager groups the cross-validation folds. Size and dates drive pacing, fees and the wound-up rule |
| `fund_nav` | `nav`, NAV date, date received | `paid_in_total`, `distributed_total`, `unfunded_total`, `total_commitments`, `subscription_line_balance`, `nav_facility_balance` | The quarterly reading of value. Borrowing is a required-return feature |
| `fund_cashflows` | every capital call, distribution, management fee and fund expense, with its value date and notice date | `company_id` on a distribution that came from an exit | Roll-forward between reports, pacing, and exits as observations |
| `fund_terms` | `fund_id` | `mgmt_fee_rate_ip`, `mgmt_fee_rate_post`, `hurdle_rate`, `hurdle_compounding`, `catch_up_share`, `carry_rate`, `carry_type`, `transfer_consent_required` | The fee and carry waterfall turns gross value into the investor's net value. A missing term takes a default (20% carry, 8% hurdle, full catch-up) and each use is recorded |
| `managers` | `manager_id` | `name` | Groups funds of one manager |
| `stakes` | `stake_id`, `fund_id`, `commitment`, `reporting_currency` | | The model values a stake, not a fund. Without stakes, funds are valued and stakes cannot be |
| `stake_accounts` | `stake_id`, statement date | `unfunded`, `nav` | The stake's own share and the unfunded commitment a buyer would assume |

The six strategies are `buyout`, `growth`, `venture`, `private_credit`, `real_estate` and
`infrastructure`.

**History.** NAVs every quarter, with no gaps, for as long as the fund has existed.

- At least 30 quarters across the dataset, or nothing trains: 8 quarters are held out for
  testing, 8 validate, and a fund needs 12 to be fitted on.
- A fund with fewer than 12 quarters still gets a value, from its strategy's pooled
  sensitivities.
- The results are reported separately for three stress periods: July 2008 to December
  2009, the first half of 2020, and 2022. NAV history from mid-2005 lets the model be
  scored through all three.

**Breadth.** Many managers matter more than many funds of few managers, because folds are
grouped by manager. Each strategy needs at least 40 reported quarterly returns in total
before its own smoothing and pacing are estimated.

## 4. Company and asset data

Holdings data lets the model look through a fund to what it owns. Where a holding has the
fields below, its share of the fund's value is revalued bottom-up ("Tier 1"). The rest of
the fund runs top-down, so partial holdings data is still useful.

For every holding, at every reporting date:

| Table | Fields |
|---|---|
| `holdings` | `fund_id`, `company_id`, `mark` (the manager's fair value), `cost`, `ownership_share`, `status`, the mark date and the date the report arrived |
| `companies` | `company_id`, `sector`, `currency`, `comparable_set_id` |
| `holding_entries` | the entry date of each holding |
| `realisations` | every exit: `proceeds`, `share_sold`, `exit_type`, the exit date and the date it became known |

Exits are the cleanest truth the model is ever tested against, and they are what reveals
how far each manager's marks sit from value. Collect every one, including write-offs.

Then, by strategy:

| Strategy | Table | Needed for Tier 1 | Also read |
|---|---|---|---|
| Buyout | `company_financials` | `ebitda` and `net_debt` from the last two reporting periods | `revenue`, `cash`, `interest_expense`, `operating_cash_flow` |
| Growth | `company_financials` | `revenue` from the last two reporting periods | the same |
| Venture | `venture_rounds` | a round with `post_money` | `amount_raised`, `liquidation_preference_multiple`, `participating` |
| Private credit | `credit_positions` | `principal`, `spread_bps` or a coupon, `maturity_date` | `reference_rate`, `seniority`, `non_accrual`, `grade`, `coupon_type`, `pik_share` |
| Infrastructure | `infra_cashflows` | projected equity cash flows by period, as of the current or previous reporting date | |
| Real estate | `real_estate_assets` | `noi_forward` and `mortgage_balance` (zero when unlevered) | `property_type`, `occupancy`, `walt_years`, `indexed_lease_share`, `appraisal_cap_rate`, `appraisal_date` |

Company figures need the date they reached the fund's investors as `known_at`, not the
period end. Fundamentals arrive a quarter late; a model that sees them early looks better
than it is.

## 5. Secondary trades

Trades in fund interests are what the price layer learns from. Without them it prices
from a rule and marks every price `wide_band`.

`secondary_trades`: `fund_id`, the trade date, `price_pct_nav`, `reference_nav_date`
(the NAV date the price referred to), `reference_nav`, `unfunded`, and `deal_type`
(a single interest, or part of a portfolio). A price without its reference NAV date cannot
be turned into a required return. A portfolio price is not a price for one interest, so
the two must be separable.

## 6. Fields the contract holds that no model reads yet

The contract was written wider than the models. A search of the code on 12 Dec 2026 found
that these 57 fields are validated and stored, and that no model reads them (finding
F-31, D-45). They cost nothing to keep when a source includes them. None is
worth paying for on its own until a model uses it. Labels are not in the count: names,
and the `currency` and `unit` of a row, which the audit checks (section 1, property 5).

| Table | Stored, not read |
|---|---|
| `fund_terms` | fee bases, `fee_offset_share`, `gp_commitment_share`, `clawback`, `rofr`, `transfer_fee_share` |
| `funds`, `fund_nav`, `fund_cashflows` | `geography`, `sector_focus`, `final_close`; `nav_type`; `recallable` |
| `stake_accounts`, `holdings` | `commitment`, `paid_in`, `distributed`; `instrument` |
| `holding_entries` | entry enterprise value, EBITDA, revenue, net debt and multiple |
| `company_financials` | `ebit`, `recurring_revenue_share` (both are read for listed companies only), `capex`, `rd_expense`, `sm_expense` |
| `venture_rounds` | `share_class`, `seniority_rank`, `fund_holds_class` |
| `credit_positions` | `floor_rate` |
| `infra_cashflows` | `contracted_share`, `inflation_index`, `inflation_pass_through`, `power_price_share` |
| `real_estate_assets` | `noi_ltm`, `appraised_value`, `mortgage_rate`, `mortgage_maturity`, `capex_reserve` |
| `secondary_trades` | `deferred_share`, `buyer_type`, `seller_type` |
| `listed_vehicles` | `vehicle_type`, portfolio shares by strategy, `direct_share`, `gearing`, `commitment_overhang` |
| `instruments`, `companies`, `managers`, `comparable_members` | `size_bucket`, `rating`; `sub_sector`, `geography`; `hq_geography`, `first_fund_year`; `matched_on` |

Three things the original design names have no field at all: research and sales expense of listed
companies, invested capital, and undeployed buyer capital (D-38, D-41).

## 7. How much

Every number is a frozen cut-off from `config/`. Below a cut-off the technique does not
run and the report says so.

| Data | Count | What it buys |
|---|---|---|
| NAV history | 30 quarters | Anything trains |
| One fund's NAVs | 12 quarters | Its own market sensitivities |
| Quarterly returns in a strategy | 40 | Its own smoothing and pacing |
| Known truths in a strategy-and-tier group | 50 | A band calibrated for that group |
| Distinct valuation dates | 20 | The leakage test |
| Exits in a strategy | 5 | Manager marking effects |
| Listed and private company-periods | 200 | The multiples model |
| | 10,000 | Its neural-network rung |
| Property observations | 200 | The cap-rate model |
| Rows for a classifier | 200, with 20 positive cases from 20 companies or managers | Write-off, exit, non-accrual, down-round and trade classifiers |
| Labelled trades in a strategy | 50 | A learned required return for it |
| Labelled trades in all | 2,000 | The boosted and network required-return models |
| Funds that completed each year of fund age | 8 | The replication cross-check |

Two worked examples of what the larger counts mean. 10,000 company-periods is 500 listed
companies over 20 quarters. Twenty write-offs from twenty different companies need a
holdings history long and broad enough to contain twenty failures, which a dataset of
survivors never will.

## 8. Minimum, good and ideal

| | Minimum | Good | Ideal |
|---|---|---|---|
| **Market** | The named series of section 2.1 for the strategies present | Plus listed comparables with fundamentals, and listed vehicles | Plus a comparable universe of 10,000 company-periods, private deals, the loan reference rates and a financial-conditions index |
| **Fund** | `funds`, `fund_nav`, `fund_cashflows`, 30 quarters, real knowledge dates | Plus terms, stakes and stake accounts; 40 quarterly returns per strategy; dead funds included | Plus history from mid-2005, many managers per strategy, every restatement kept |
| **Company** | None | Holdings with marks and the Tier 1 fields for the largest positions; every exit | Holdings for every fund at every reporting date, the full strategy tables, and 20 failures per classifier |
| **Trades** | None | 50 per strategy, each with its reference NAV date | 2,000 in all |
| **What runs** | Every fund valued top-down with a calibrated band; price from the rule | Bottom-up values, manager effects, the ladders, a learned required return | Every technique fitted and tested, including the network rungs and all five classifiers |

## 9. Delivering and loading it

1. **Files.** CSV or Parquet, as the source delivers them. Nothing is reshaped by hand.
2. **One mapping file per source** in `mappings/`: which file feeds which table, column
   names, units, currency, date formats and time zone, identifier maps, and the rule that
   sets each row's `known_at`. The format and an annotated example are in
   `src/friction/intake/mapping.py`.
3. **Ingest.**

   ```
   uv run friction ingest --mapping mappings/<source>.yaml --raw <raw folder> --out data/<dataset>
   ```

   The intake never guesses. An unknown label, an unmapped identifier or a non-number
   stops it and nothing is written. Every assumption it makes is listed, with the rows it
   touched, in `data/<dataset>/intake-log.md`.
4. **Audit.**

   ```
   uv run friction check-data --data data/<dataset>
   ```

   writes `data/<dataset>/audit/check-data.md`: coverage, the tier each fund can reach,
   every public series the models read, rows in the wrong currency or scale, and every
   cut-off of section 7 against this data.

The dataset is ready to train on when the audit shows no errors, no `no_reporting_lag`
warning, and the cut-offs met for the techniques that are expected to run.

Real data never enters the repository: `data/` and `runs/` are ignored by git.
