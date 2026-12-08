# Event pipeline: simulation report

All numbers below come from SIMULATED data with planted effects; no real data were used.

100 simulated datasets per scenario; 9 cases x 5 years (Tor: 10 years); main events per case (comm, fin): {'EG': (0, 2), 'ET': (1, 1), 'KE': (2, 0), 'LB': (0, 2), 'LK': (1, 1), 'MM': (2, 2), 'NG': (1, 3), 'PK': (4, 1), 'SD': (4, 0)}; bootstrap 400 reps, 1000 permutations; alpha = 0.05.

## Filter checks (hand-built event table)

- PASS: cross-domain overlap (fin b 50d after comm a): kept in Q1-Q3 set, dropped from Q4 set
- PASS: same-domain overlap (m 40d after c): dropped from both main sets
- PASS: overlapping event kept in robustness set
- PASS: unknown start date dropped from both
- PASS: partial verification -> robustness only
- PASS: regional dropped
- PASS: non-state event does not break a clean run-up
- PASS: run-up rule is within case
- PASS: unverified event neither analysed nor blocking

## Scenarios

- Planted (log units): response +0.3 (communication restriction, non-state); anticipation +0.2 (predictable events only); persistence +0.15; financial-failure response 0.317 in `planted_equal` (calibrated so its placebo-SD-scaled size equals the communication response, 2.82 SD) and 0.149 in `planted_unequal` (1.5 SD smaller).
- Main events per dataset: 27; placebo windows per dataset: 137.9 (cases with fewer than 3 use pooled placebos).

## Dataset checks (every simulated dataset)

- PASS: Q1-Q3 set == planted events
- PASS: all zero-effect extras dropped from main
- PASS: full-shutdown days missing in Tor
- PASS: Q4 set == planted events

## Recovery of planted effects (log units, event minus placebo)

| scenario | estimate | planted | mean estimate | SD | 95% CI coverage | power (CI > 0) | n datasets |
|---|---|---|---|---|---|---|---|
| planted_equal | tor_relay response (restriction) | 0.300 | 0.291 | 0.037 | 0.95 | 0.99 | 100 |
| planted_equal | tor_relay anticipation (predictable) | 0.200 | 0.189 | 0.046 | 0.94 | 0.89 | 100 |
| planted_equal | tor_relay persistence | 0.150 | 0.153 | 0.042 | 0.96 | 0.79 | 100 |
| planted_equal | VPN response (restriction) | 0.295 | 0.270 | 0.056 | 0.99 | 0.97 | 100 |
| planted_equal | Bitcoin response (failure) | 0.312 | 0.292 | 0.065 | 0.96 | 0.98 | 100 |
| planted_unequal | tor_relay response (restriction) | 0.300 | 0.292 | 0.039 | 0.98 | 0.98 | 100 |
| planted_unequal | tor_relay anticipation (predictable) | 0.200 | 0.191 | 0.047 | 0.95 | 0.89 | 100 |
| planted_unequal | tor_relay persistence | 0.150 | 0.147 | 0.045 | 0.99 | 0.67 | 100 |
| planted_unequal | VPN response (restriction) | 0.295 | 0.260 | 0.065 | 0.95 | 0.92 | 100 |
| planted_unequal | Bitcoin response (failure) | 0.146 | 0.132 | 0.071 | 0.95 | 0.38 | 100 |
| null | tor_relay response (restriction) | 0.000 | 0.004 | 0.042 | 0.95 | 0.03 | 100 |
| null | tor_relay anticipation (predictable) | 0.000 | -0.005 | 0.054 | 0.92 | 0.04 | 100 |
| null | tor_relay persistence | 0.000 | 0.004 | 0.048 | 0.97 | 0.01 | 100 |
| null | VPN response (restriction) | 0.000 | -0.005 | 0.066 | 0.96 | 0.02 | 100 |
| null | Bitcoin response (failure) | 0.000 | 0.015 | 0.075 | 0.96 | 0.02 | 100 |

Design diagnostic (25 datasets, planted_equal effects, main events only 14 weeks apart, which the 12-week clean run-up rule allows): the baseline of each event then overlaps the previous event's persistence window.

| estimate | planted | mean estimate | 95% CI coverage |
|---|---|---|---|
| tor_relay response (restriction) | 0.300 | 0.290 | 1.00 |
| tor_relay anticipation (predictable) | 0.200 | 0.190 | 0.96 |
| tor_relay persistence | 0.150 | 0.137 | 1.00 |
| VPN response (restriction) | 0.295 | 0.259 | 1.00 |
| Bitcoin response (failure) | 0.312 | 0.292 | 1.00 |

## Tests: rejection rate at alpha = 0.05

Null column = false-positive rate; planted columns = power.

| test | null | planted_equal | planted_unequal |
|---|---|---|---|
| Q1 response vs placebo (index, all events) | 0.060 | 1.000 | 1.000 |
| Q2 predictable > sudden (anticipation) | 0.020 | 0.970 | 0.980 |
| Q2 predictable vs placebo | 0.030 | 1.000 | 1.000 |
| Q3 persistence vs placebo | 0.050 | 1.000 | 1.000 |
| Q3 persistence vs 0 | 0.050 | 1.000 | 1.000 |
| Q4 comm-restriction != fin-failure | 0.040 | 0.070 | 0.520 |

## Q4 equivalence (comm-restriction vs fin-failure, TOST, placebo-SD units)

| scenario | true difference | mean estimate | equiv 0.25 | equiv 0.5 (main) | equiv 1.0 |
|---|---|---|---|---|---|
| null | 0.00 | -0.08 | 0.01 | 0.03 | 0.25 |
| planted_equal | 0.00 | 0.06 | 0.00 | 0.00 | 0.29 |
| planted_unequal | 1.50 | 1.55 | 0.00 | 0.00 | 0.02 |
