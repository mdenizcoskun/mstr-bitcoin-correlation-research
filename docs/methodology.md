# Methodology

The atlas treats dependence as a family of sample- and model-conditional quantities, not a
single population constant. Daily Bitcoin returns are sampled at the MSTR close. Overnight,
regular-session, and weekend mappings are kept separate.

Core uncertainty is reported with moving-block bootstrap intervals. Rolling estimates use
multiple windows. Dynamic estimates include EWMA, a state-space beta, and a compact DCC
implementation. Nonlinear dependence includes distance correlation and mutual information;
tail dependence uses empirical quantiles and fitted copulas.

Research mNAV is reconstructed from point-in-time capital-stack facts. Reported Strategy
mNAV definitions before and after 2026-07-23 remain separate. Software-adjusted mNAV is a
scenario analysis and never presented as an observed fact.

Option surfaces are compared at matched calendar tenors using total variance interpolation.
American/European exercise-style differences are retained in the data contract. Raw option
premiums across underlyings are not compared.

## Return beta versus balance-sheet elasticity

Return beta is estimated from the covariance of MSTR and BTC returns. The accounting measure
is the BTC reserve market value divided by fully diluted MSTR equity value. It is therefore an
accounting-implied price elasticity, not a regression beta. Their difference is labelled
`ExposureGap`, and contemporaneous interpretation remains mechanically endogenous because the
elasticity denominator contains the MSTR share price.

## Volatility amplification

`RVA` is the ratio of matched-window MSTR and BTC realized volatility. `IVA` is reserved for
matched observation-time, fixed-tenor ATM option implied volatilities interpolated in total
variance. The two ratios are never spliced. BTC/MSTR calendar and exercise-style differences are
retained in metadata and disclosed in the corresponding analysis.

## Uncertainty

Static correlations use moving-block bootstrap intervals. Rolling correlations show pointwise
Fisher-z intervals, rolling beta uses pointwise regression intervals, Kalman beta uses state
covariance, and quantile regression shows pointwise coefficient intervals. These are not
simultaneous confidence bands and do not establish causality.
