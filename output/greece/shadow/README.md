# Comparison: ratings with uncertainty v plain Elo

There are two ways to rate the clubs ([step 3](../../../docs/PIPELINE.md#3-rate-every-club)). The published odds use **ratings with uncertainty**, called "live" here. This page prices the same matches with **plain Elo**, called "shadow", to see which forecasts better. It doesn't affect the published odds. Run 2026-12-29 07:15 UTC.

## Score so far

Each method's last forecast from before the day of the match. The score is log loss on the 90-minute home/draw/away result: lower is better, so a negative change means the shadow was better. A change smaller than twice its standard error (se) could be chance.

No logged match has been played yet.

## Price differences, unplayed fixtures

| competition | fixtures | average change in home-win probability | largest |
|---|---|---|---|
| gamma | 433 | 0.059 | 0.214 |
| greek_cup | 4 | 0.008 | 0.028 |
| sl1 | 77 | 0.008 | 0.041 |
| sl2 | 112 | 0.046 | 0.121 |

Largest:

| competition | date | home | away | odds1_live | oddsX_live | odds2_live | odds1_shadow | oddsX_shadow | odds2_shadow | prob1_diff |
|---|---|---|---|---|---|---|---|---|---|---|
| gamma | 2027-02-28 | Pannaxiakos | Saronikos Anavyssou | 1.22 | 6.0 | 17.0 | 1.62 | 4.0 | 5.0 | -0.2141 |
| gamma | 2027-02-21 | Ilisiakos | Pannaxiakos | 2.65 | 3.35 | 2.45 | 1.8 | 3.75 | 4.15 | 0.1933 |
| gamma | 2027-02-28 | Katsantonis Agrafon | Tamyniakos | 4.6 | 3.75 | 1.72 | 2.45 | 3.5 | 2.62 | 0.1895 |
| gamma | 2027-02-14 | Doxa Vyrona | Ionikos | 1.2 | 6.25 | 19.0 | 1.53 | 4.15 | 5.75 | -0.1875 |
| gamma | 2027-02-28 | Asteras Vlachioti | Miltiadis Pyrgos | 4.35 | 3.85 | 1.72 | 2.37 | 3.75 | 2.6 | 0.1875 |
| gamma | 2027-01-17 | Ilioupoli | Pannaxiakos | 3.2 | 3.45 | 2.1 | 2.0 | 3.6 | 3.35 | 0.1855 |
| gamma | 2027-02-07 | Kyanos Astir Vari | Pannaxiakos | 2.6 | 3.3 | 2.55 | 1.75 | 3.6 | 4.25 | 0.185 |
| gamma | 2027-02-13 | Doxa Dramas | Xanthi | 1.5 | 4.15 | 6.25 | 2.0 | 3.6 | 3.25 | -0.1728 |
| gamma | 2027-02-14 | Preveza | Tilikratis | 1.35 | 4.6 | 10.0 | 1.72 | 3.75 | 4.5 | -0.1708 |
| gamma | 2027-01-31 | Asteras Amaliada | Korinthos | 1.35 | 4.85 | 9.0 | 1.72 | 3.85 | 4.25 | -0.1696 |

## Ratings

Average by league (this season's clubs):

| league | clubs | elo_live | elo_shadow | diff |
|---|---|---|---|---|
| Super League 1 | 14 | 1459.9 | 1413.6 | -46.3 |
| Super League 2 | 16 | 1088.5 | 1077.0 | -11.5 |
| Gamma Ethniki | 113 | 647.5 | 728.6 | 81.0 |

Largest differences:

| team | last_tournament | last_match | elo_live | elo_shadow | diff |
|---|---|---|---|---|---|
| Iraklis Larissa | GAMMA | 2026-12-20 | 341 | 618 | 277 |
| Vatolakkos | GAMMA | 2026-12-20 | 246 | 500 | 254 |
| Asteras Vlachioti | GAMMA | 2026-12-19 | 469 | 715 | 246 |
| Episkopi | GAMMA | 2026-12-20 | 337 | 581 | 244 |
| Pangytheatikos | GAMMA | 2026-04-08 | 137 | 363 | 226 |
| Ionikos | GAMMA | 2026-12-20 | 598 | 823 | 225 |
| Karitsa | GAMMA | 2026-12-20 | 514 | 735 | 221 |
| Korinthos | GAMMA | 2026-12-19 | 458 | 670 | 212 |
| Doxa Neo Sidirochori | GAMMA | 2026-12-19 | 323 | 535 | 212 |
| Proodeftiki | GAMMA | 2026-12-20 | 535 | 743 | 208 |

## Earlier log

`log_elo_live.csv` holds the forecasts from October to 24 December 2026, when plain Elo set the published odds: there "live" is plain Elo and "shadow" the ratings with uncertainty.
