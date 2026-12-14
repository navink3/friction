"""Fixed text for the data requirements (the numbers come from configuration)."""

from __future__ import annotations

UNLOCKS = {
    "fund_nav": "Tier 2 for the fund: unsmoothing, factor model, filter, bands",
    "fund_cashflows": "roll-forward between reports; the Tier 3 flow-based value (D-22);"
    " pacing for Layer 2",
    "fund_terms": "the fee and carry waterfall (gross to net); transfer terms for Layer 2",
    "stakes": "valuing a stake rather than a fund",
    "stake_accounts": "the stake's own share of the fund, and its unfunded commitment",
    "holdings": "Tier 1 on the holdings covered: bottom-up values and attribution",
    "company_financials": "Tier 1 for buyout and growth holdings",
    "venture_rounds": "Tier 1 for venture holdings",
    "credit_positions": "Tier 1 for private credit",
    "infra_cashflows": "Tier 1 for infrastructure",
    "real_estate_assets": "Tier 1 for real estate; the cap-rate ladder",
    "realisations": "exits as truth (the cleanest test); manager marking effects",
    "listed_company_fundamentals": "the multiples ladder (independent revaluation)",
    "private_deals": "the multiples ladder's private-company rows",
    "secondary_trades": "a learned required return instead of the fallback; Layer 2 testing",
    "listed_vehicles": "the listed private-equity discount, a Layer 2 stress feature and"
    " pre-training data",
    "comparable_members": "mark-forward of holdings by their listed comparables",
}

SOURCE_QUESTIONS = [
    "Coverage: which strategies, vintages, regions and years; how many funds; how many have"
    " holdings; how far back do NAVs go?",
    "Licence: may the data be stored, used to fit models, and used to produce prices that"
    " others see? For how long, and what happens to fitted models if the licence ends?",
    "Knowledge dates: does the source record when each NAV, flow and holding became known?"
    " If not, what lag rule is defensible (the mapping file's `known_at` rule is logged as an"
    " assumption, and a backtest on guessed dates overstates accuracy)?",
    "Restatements: are revised NAVs kept as new versions, or overwritten?",
    "Identifiers: are fund, manager and company ids stable over time and shared with the"
    " other sources, or does an identifier map have to be built?",
    "Currency and units: which currency, which scale (units, thousands, millions), rates in"
    " percent or decimals, flows signed or by type?",
    "Survivorship: are funds that stopped reporting, were liquidated or wound up still in the"
    " data?",
    "Secondary trades: price as a percentage of which NAV, at which reference date; deal type;"
    " are portfolio deals separable?",
]
