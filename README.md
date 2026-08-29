# MSTR–BTC Dependence Atlas

An open-source, notebook-first research project measuring the linear, nonlinear, dynamic,
regime-dependent, and tail dependence between Strategy Inc. (MSTR), Bitcoin, synthetic
Bitcoin-per-share values, mNAV definitions, perpetual futures, option-implied measures,
and Strategy's capital stack.

This repository is descriptive and inferential research. It contains **no trading signals,
paper trading, portfolio optimization, P&L backtests, or investment recommendations**.

## Research map

The project compares like-for-like transformations across four families:

1. **Market returns:** MSTR, BTC spot, BTC perpetual, futures, and preferred securities.
2. **Balance-sheet derivatives:** gross/net Bitcoin per share, synthetic MSTR values, and
   versioned gross/net/fully-diluted/software-adjusted mNAV.
3. **Option measures:** matched-tenor ATM IV, 25-delta risk reversal and butterfly,
   term-structure slopes, risk-neutral moments, and IV amplification.
4. **Dependence estimators:** Pearson/Spearman/Kendall, distance correlation, mutual
   information, partial correlation, rolling/EWMA/Kalman/DCC, wavelet coherence,
   quantile dependence, and copula tail dependence.

## Quick start

```bash
git clone https://github.com/mdenizcoskun/mstr-bitcoin-correlation-research.git
cd mstr-bitcoin-correlation-research
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
python -m pip install --no-deps --no-build-isolation -e .
python scripts/generate_sample_data.py
python scripts/run_notebooks.py
pytest
```

Run public daily ingestion separately (network access required):

```bash
export SEC_USER_AGENT="mstr-bitcoin-correlation-research your-email@example.com"
mstrbtc ingest-public --start 2020-08-11
```

The SEC requires an identifying User-Agent with contact information. Keep the real value in
your shell or secret manager; `.env.example` contains only a non-sensitive format example.

The default equity adapter uses `yfinance` for convenience only. It is neither an official
source nor a redistribution basis. Replace it with CSV/Parquet data conforming to the
documented contracts for serious research.

If a public endpoint is rate-limited or unavailable, ingest a user-supplied file without
changing notebook code:

```bash
mstrbtc ingest-file --name licensed_equity_daily --path /absolute/path/equity.parquet
```

## Notebook order

| Notebook | Purpose |
|---|---|
| `00_data_contracts_and_quality` | Contracts, time alignment, missingness, and point-in-time checks |
| `01_core_correlation_atlas` | Core, rank, nonlinear, and partial dependence |
| `02_dynamic_and_multiscale_dependence` | Rolling, EWMA, Kalman, DCC, lead-lag, and wavelets |
| `03_synthetic_mstr_and_mnav` | Synthetic share values, versioned mNAV, and return decomposition |
| `04_btc_derivative_family` | Spot/perpetual/basis/funding/OI regime comparisons |
| `05_option_surface_comparison` | Matched-tenor option features and IV amplification |
| `06_capital_stack_dependence` | Common/preferred seniority comparisons; convertibles optional |
| `07_tail_regime_and_robustness` | Quantiles, copulas, stationarity, regimes, robustness |
| `08_complete_dependence_atlas` | Consolidated descriptive research atlas |

## Visual dependence atlas

Regenerate the publication figures with:

```bash
python scripts/generate_candidate_figures.py
```

The figures report observation counts, uncertainty where it is statistically meaningful,
and explicit metric definitions. Return-regression beta and accounting-implied BTC elasticity
are kept conceptually separate; realized-volatility amplification is not labeled as option IV.

### Core return dependence

![MSTR–BTC return dependence](docs/assets/02_return_dependence_scatter.png)

### Dynamic exposure and accounting elasticity

![Dynamic return beta and exposure gap](docs/assets/04_dynamic_beta_and_betagap.png)

### Realized-volatility amplification

![Realized-volatility amplification](docs/assets/08_realized_volatility_amplification.png)

### Advanced dependence diagnostics

![Rolling correlation horizons](docs/assets/03_rolling_correlation_horizons_v2.png)

![Conditional quantile beta](docs/assets/10_quantile_beta_profile.png)

Notebooks are committed without outputs. Executed copies and figures are written to
`reports/`, which is intentionally excluded from Git.

## Important methodology boundaries

- BTC is sampled at the MSTR market clock; daily, overnight, regular-session, and weekend
  samples are not mixed.
- Corporate facts use both `effective_at` and `available_at`. Predictive-looking analyses
  may only use facts public by the analysis timestamp.
- Strategy changed its reported mNAV methodology on 2026-07-23. Legacy and current
  definitions are versioned and never spliced. Research mNAV series are independently
  reconstructed.
- mNAV contains the MSTR price and is mechanically endogenous in contemporaneous analyses.
- American-style MSTR options and European-style BTC options are normalized through
  total variance and common tenors; raw premiums are not compared.
- Option-implied forward mNAV is produced only when an exercise-adjusted forward is supplied.
  Otherwise the output is explicitly labelled `carry_implied_forward_mnav`.

## Data policy

No licensed raw market data is committed. `data/sample` contains deterministic synthetic
fixtures only. See [DATA_LICENSE.md](DATA_LICENSE.md) and [docs/data_dictionary.md](docs/data_dictionary.md).

## License and disclaimer

Code is licensed under Apache-2.0. The project is unaffiliated with Strategy Inc., Binance,
Deribit, Yahoo, Nasdaq, CME, or any data provider. See [DISCLAIMER.md](DISCLAIMER.md).
