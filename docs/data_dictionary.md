# Data dictionary

All timestamps are timezone-aware UTC internally. Display conversion to America/New_York is
performed only at the presentation boundary.

## MarketBar

`symbol`, `venue`, `price_type`, `frequency`, `bar_start`, `bar_end`, `open`, `high`,
`low`, `close`, `volume`, `timezone`, `source`.

## CorporateFact

`metric`, `value`, `unit`, `effective_at`, `available_at`, `filing_accepted_at`,
`accession_number`, `source_url`, `revision_id`, `methodology_version`.

`effective_at` records when an economic fact became true. `available_at` records when a
researcher could first have observed it publicly.

## OptionQuote

`observation_time`, `underlying`, `expiry`, `strike`, `option_type`, `exercise_style`,
`settlement_type`, `bid`, `ask`, `mid`, `implied_volatility`, `delta`, `volume`,
`open_interest`, `forward_price`, `source`, `quality_flag`.

## DerivedSeries

`timestamp`, `name`, `value`, `series_type`, `recommended_transform`,
`methodology_version`, `source_lineage`.

Compatible comparison groups are returns, volatility changes, and ratio/spread changes.
Level comparisons require a stationarity or cointegration check.

