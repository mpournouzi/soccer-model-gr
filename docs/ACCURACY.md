# How accurate is it? (Greece)

League matches from 2019-20 to 23 December 2026. Written by `tools/accuracy.py`.

Every match is priced only with results from before it. **The settings are another matter:** the rating engine's were fitted on the seasons before 2026-27, and others (scales, rating error, home advantage method, goals average, goals model weights) were chosen on these same matches. So the long-run figures flatter the model somewhat; the 2026-27 rows are the fairer test, on fewer matches. Prices published before kick-off are logged and scored in the [running comparison](../output/greece/shadow/README.md).

## Match odds (1X2, 90 minutes)

Log loss measures forecast error: a match costs −ln(the chance given to what happened), so 50% costs 0.69 and 25% costs 1.39. Lower is better. ± is the standard error: a difference smaller than twice its ± could be luck. The reference gives every match the league's average home, draw and away shares.

| League | Seasons | Matches | Model | League averages | Difference |
|---|---|---|---|---|---|
| Super League 1 | 2019-20 on | 1,776 | 0.957 | 1.088 | -12.0% ± 1.0 |
| Super League 1 | 2026-27 only | 105 | 0.834 | 1.049 | -20.5% ± 3.6 |
| Super League 2 | 2019-20 on | 1,943 | 0.972 | 1.075 | -9.6% ± 1.0 |
| Super League 2 | 2026-27 only | 128 | 0.956 | 1.063 | -10.1% ± 3.1 |
| Gamma Ethniki | 2019-20 on | 7,698 | 0.937 | 1.050 | -10.7% ± 0.5 |
| Gamma Ethniki | 2026-27 only | 735 | 0.899 | 1.043 | -13.8% ± 1.5 |

When the model says 60%, does it happen 60% of the time? Home, draw and away together, all leagues:

| Forecast | Forecasts | Average forecast | Happened |
|---|---|---|---|
| 0–10% | 2,532 | 6.1% | 6.4% |
| 10–20% | 5,388 | 15.5% | 16.6% |
| 20–30% | 11,866 | 25.7% | 26.0% |
| 30–40% | 4,603 | 34.1% | 34.4% |
| 40–50% | 3,122 | 44.9% | 43.0% |
| 50–60% | 2,627 | 54.9% | 52.0% |
| 60–70% | 1,960 | 64.7% | 64.7% |
| 70–80% | 1,329 | 74.5% | 75.5% |
| 80–90% | 670 | 84.1% | 85.1% |
| 90–100% | 154 | 93.5% | 93.5% |

## Over/under 2.5 goals

Log loss against giving every match the league's average goals. **The edge is small:** goals are hard to predict. A league is scored once it has 200 earlier matches to fit on, so Super League 2 starts later.

| League | Seasons | Matches | Model | League average | Difference |
|---|---|---|---|---|---|
| Super League 1 | 2019-20 on | 1,776 | 0.682 | 0.695 | -1.9% ± 0.6 |
| Super League 1 | 2026-27 only | 105 | 0.685 | 0.714 | -4.1% ± 2.1 |
| Super League 2 | 2019-20 on | 1,404 | 0.667 | 0.674 | -1.1% ± 0.4 |
| Super League 2 | 2026-27 only | 128 | 0.666 | 0.663 | +0.3% ± 1.4 |
| Gamma Ethniki | 2019-20 on | 7,698 | 0.673 | 0.686 | -2.0% ± 0.3 |
| Gamma Ethniki | 2026-27 only | 735 | 0.669 | 0.690 | -3.0% ± 0.9 |

Chance of over 2.5, all leagues:

| Forecast | Forecasts | Average forecast | Happened |
|---|---|---|---|
| 20–30% | 294 | 28.7% | 33.7% |
| 30–40% | 4,659 | 35.8% | 39.3% |
| 40–50% | 4,060 | 44.2% | 42.9% |
| 50–60% | 1,367 | 54.0% | 56.3% |
| 60–70% | 376 | 63.9% | 67.3% |
| 70–80% | 92 | 73.7% | 81.5% |

## Season simulations

How often a club's points over the rest of the season fell inside the 80% range simulated at each stage (finished seasons). Lower than 80% means too confident. Points are whole numbers, so even perfect forecasts would score about 82 to 87%.

| League | 5% played | 25% played | 50% played | 75% played |
|---|---|---|---|---|
| Super League 1 | 90% | 81% | 76% | 78% |
| Super League 2 | 86% | 86% | 81% | 80% |
| Gamma Ethniki | 75% | 80% | 80% | 83% |

The Greek Cup is a handful of ties a season, too few to check its outrights this way.

## Against a bookmaker

Bet365's closing 1X2 odds with the margin taken out, August 2019 to November 2026. A closing price also knows line-ups, injuries and transfers, which this model doesn't. The last three columns are the average chance the model and the bookmaker gave the bookmaker's favourite, and how often it won.

| League | Matches with odds | Model behind by | Favourite: model | bookmaker | won |
|---|---|---|---|---|---|
| Super League 1 | 1,728 of 1,776 | 2.7% ± 0.5 | 53.1% | 55.8% | 53.5% |
| Super League 2 | 1,343 of 1,943 | 3.6% ± 0.8 | 52.6% | 55.0% | 55.1% |
| Gamma Ethniki | 1,822 of 7,698 | 1.8% ± 0.7 | 54.8% | 56.4% | 56.4% |

**The bookmaker is better in every league.** Don't read a difference between these prices and the market as value. The odds themselves aren't in this repository.
