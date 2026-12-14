"""Closed vocabularies used by the data contract and the output record."""

from __future__ import annotations

from enum import IntEnum, StrEnum


class Strategy(StrEnum):
    BUYOUT = "buyout"
    GROWTH = "growth"
    VENTURE = "venture"
    PRIVATE_CREDIT = "private_credit"
    REAL_ESTATE = "real_estate"
    INFRASTRUCTURE = "infrastructure"


class DataTier(IntEnum):
    """Data tier. 1 = fund reports + holdings + markets; 2 = no look-through; 3 = peer cohort."""

    FULL = 1
    FUND_LEVEL = 2
    PEER = 3


class Status(StrEnum):
    TRADEABLE = "tradeable"
    WIDE_BAND = "wide_band"
    HALT = "halt"


class CarryType(StrEnum):
    WHOLE_FUND = "whole_fund"  # European waterfall
    DEAL_BY_DEAL = "deal_by_deal"  # American waterfall


class FeeBasis(StrEnum):
    COMMITTED = "committed"
    INVESTED = "invested"
    NAV = "nav"


class HurdleCompounding(StrEnum):
    COMPOUND = "compound"
    SIMPLE = "simple"


class NavType(StrEnum):
    QUARTERLY_UNAUDITED = "quarterly_unaudited"
    ANNUAL_AUDITED = "annual_audited"


class CashFlowType(StrEnum):
    CAPITAL_CALL = "capital_call"
    DISTRIBUTION = "distribution"
    MANAGEMENT_FEE = "management_fee"
    FUND_EXPENSE = "fund_expense"


class HoldingInstrument(StrEnum):
    COMMON_EQUITY = "common_equity"
    PREFERRED_EQUITY = "preferred_equity"
    LOAN = "loan"
    PROPERTY = "property"
    OTHER = "other"


class HoldingStatus(StrEnum):
    ACTIVE = "active"
    PARTIALLY_REALISED = "partially_realised"
    REALISED = "realised"
    WRITTEN_OFF = "written_off"


class MultipleBasis(StrEnum):
    EV_EBITDA = "ev_ebitda"
    EV_REVENUE = "ev_revenue"
    EV_EBIT = "ev_ebit"
    POST_MONEY = "post_money"
    CAP_RATE = "cap_rate"


class PeriodType(StrEnum):
    LTM = "ltm"
    QUARTER = "quarter"
    ANNUAL = "annual"


class CouponType(StrEnum):
    FIXED = "fixed"
    FLOATING = "floating"


class Seniority(StrEnum):
    FIRST_LIEN = "first_lien"
    UNITRANCHE = "unitranche"
    SECOND_LIEN = "second_lien"
    MEZZANINE = "mezzanine"
    SUBORDINATED = "subordinated"


class PropertyType(StrEnum):
    OFFICE = "office"
    INDUSTRIAL = "industrial"
    RESIDENTIAL = "residential"
    RETAIL = "retail"
    HOTEL = "hotel"
    DATA_CENTRE = "data_centre"
    HEALTHCARE = "healthcare"
    OTHER = "other"


class ExitType(StrEnum):
    IPO = "ipo"
    TRADE_SALE = "trade_sale"
    SECONDARY_BUYOUT = "secondary_buyout"
    RECAPITALISATION = "recapitalisation"
    REPAYMENT = "repayment"
    ASSET_SALE = "asset_sale"
    WRITE_OFF = "write_off"
    OTHER = "other"


class CounterpartyType(StrEnum):
    SECONDARY_FUND = "secondary_fund"
    PENSION = "pension"
    ENDOWMENT_FOUNDATION = "endowment_foundation"
    INSURER = "insurer"
    SOVEREIGN = "sovereign"
    FAMILY_OFFICE = "family_office"
    FUND_OF_FUNDS = "fund_of_funds"
    ASSET_MANAGER = "asset_manager"
    BANK = "bank"
    INDIVIDUAL = "individual"
    OTHER = "other"


class DealType(StrEnum):
    SINGLE_INTEREST = "single_interest"
    PORTFOLIO = "portfolio"


class InstrumentKind(StrEnum):
    EQUITY = "equity"  # a listed comparable
    EQUITY_INDEX = "equity_index"
    DEBT_INDEX = "debt_index"  # total-return index of loans or bonds
    FACTOR = "factor"  # size, style, sector factor return series
    RATE = "rate"  # government curve point, policy rate, real yield
    CREDIT_SPREAD = "credit_spread"  # high-yield, leveraged-loan, rating buckets
    FX = "fx"
    VOLATILITY_INDEX = "volatility_index"
    FINANCIAL_CONDITIONS = "financial_conditions"
    INFLATION_SWAP = "inflation_swap"
    COMMODITY = "commodity"  # power prices
    LISTED_PE_VEHICLE = "listed_pe_vehicle"
    BDC = "bdc"
    REIT = "reit"
    MACRO = "macro"


class SeriesField(StrEnum):
    PRICE = "price"
    TOTAL_RETURN_INDEX = "total_return_index"
    LEVEL = "level"  # index level, yield, spread, vol index (in natural units; see unit)
    RETURN = "return"  # factor return over the observation interval
    ENTERPRISE_VALUE = "enterprise_value"
    MARKET_CAP = "market_cap"
    FX_RATE = "fx_rate"  # units of `currency` per one unit of the instrument's base currency


class VehicleType(StrEnum):
    LISTED_PE_TRUST = "listed_pe_trust"  # incl. UK investment trusts
    LISTED_PE_COMPANY = "listed_pe_company"
    BDC = "bdc"


class AttributionComponent(StrEnum):
    """Change in fair value since the last report, split by driver."""

    CASH_FLOWS = "cash_flows"
    PUBLIC_MARKETS = "public_markets"
    HOLDINGS_NEWS = "holdings_news"
    FX = "fx"
    FEES_CARRY = "fees_carry"
    RESIDUAL = "residual"
