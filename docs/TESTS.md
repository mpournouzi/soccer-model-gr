# What was tested

Each choice in the model was compared with alternatives on past matches. This page lists the results, including ideas that didn't
work, so nobody needs to try them again. [PIPELINE.md](PIPELINE.md) explains the model itself.

## How to read the numbers

- **Method.** Each match is forecast only from earlier matches, as if on the day before it.
- **Score.** The change in log loss, a measure of forecast error. **Negative is better.** For scale: these models beat a plain
  league average by about 10%, and a bookmaker beats the model by about 2 to 4%. A change of 0.5% is therefore worth having.
- **±** is the standard error, treating every match as independent. A result smaller than twice its ± could be luck. Seasons
  differ more than that suggests, above all in SL2, where the real uncertainty is two to three times as large.
- **Period.** From 2019-20 or 2021-22 to the current season, unless stated.
- **A caution.** Many ideas were tried on the same matches, so the gains listed are probably a little optimistic. Where it says
  *earlier seasons only*, the setting was chosen without seeing the seasons it was scored on, which avoids most of that.
- **A small leak.** The ratings use home advantage and goal averages from the whole history, so old matches are rated with a
  little knowledge of later ones.

Figures come from the time each test was made, on the model as it then was. Rerunning a test gives slightly different ones.

## Ratings

| Question | Result | Decision |
|---|---|---|
| Does tracking each club's uncertainty beat plain Elo? *(earlier seasons only)* | Gamma **−2.6%** ±0.3, better in all six seasons; SL2 −0.8% ±0.5; SL1 no change; cup +0.95% ±0.75 | Used for the lower divisions, with SL1 on plain Elo |
| The same, on forecasts saved before kick-off (October to December 2026) | Gamma **−6.3%** ±1.3 on 446 matches; SL2 and SL1 no clear difference | Confirms it. The forecasts are in [log_elo_live.csv](../output/greece/shadow/log_elo_live.csv) (there "live" is plain Elo) |
| Would a faster plain Elo do instead (K 45 to 80 in the lower divisions, or double speed early in the season)? | Up to −1.4%, but it put the divisions in the wrong order: some SL2 clubs rated above SL1 clubs | No |
| Pull ratings towards the league average every summer? | Worse, by 0.9 to 2.5% in SL1 | No |
| Should returning clubs get more uncertainty for every season away? | −0.4% ±0.25 on their matches | Yes, up to a new club's level. Without that limit one club moved 942 points in a match |

## Home advantage and draws

| Question | Result | Decision |
|---|---|---|
| SL1: count recent matches more? | Half-life 960 matches: **−0.26%** ±0.10. Shorter ones gained slightly more but less reliably | Yes |
| SL2 and Gamma: the same? | No gain | No |
| Gamma: fit home advantage together with the rating gaps? | **−0.11%** ±0.06 (87 → 108 points). Worse in SL2 (+0.28%) and SL1 (+0.77%) | Gamma only |
| Blend this season's home advantage and draw rate with history? | +0.01 to +0.10% | No |
| Let home advantage or draws change during the season? | No gain in any league | No |
| Set the draw parameter so that average forecast draws match real ones? | **−0.22%** ±0.06 | Yes |

## Match odds

| Question | Result | Decision |
|---|---|---|
| Which scale? (400 is the Elo default) | SL1 350: −0.22% ±0.15. SL2 300: −0.44% ±0.30 from 2022-23 on, but +0.23% ±0.27 with 2021-22 included (see below) | 350 and 300, reviewed once a season |
| Refit the scale before each season? | Worse than a fixed value | No |
| Gamma: a scale that changes during the season? *(earlier seasons only)* | 540 → 270: **−0.34%** ±0.12, better in all six seasons. No gain in SL1 or SL2 | Gamma only |
| For matches months away, use today's scale or the scale of their own date? | Today's: −0.2 to **−1.0%** | Today's |
| Do clubs with nothing to play for do worse? | SL2 and Gamma: worth 64 ±18 Elo points, though it depends on who counts as settled (from −6 to 101); −0.1 to −0.3% on late matches *(earlier seasons only)*. SL1: about 10 such matches a season, no clear result | 70 points in SL2 and Gamma |
| SL1: correct prices by what closing odds said about each club in earlier matches? *(earlier seasons only)* | **−0.64%** ±0.36, better in five of eight seasons. That is about a quarter of the gap to the closing odds themselves (−2.7%) | Comparison run only, until its saved forecasts confirm it |
| SL1: more draws in even matches, fewer in one-sided ones? | At half strength **−0.33%** ±0.12, better in all eight seasons. In the most even fifth of matches 36.0% were draws, against a forecast of 29.6% (32.5% with the rule); in the most one-sided fifth 16.1%, against 18.1% (15.9%). The average draw forecast stays at the real rate. The cut stops growing at a gap of 250 points, a limit chosen on these same seasons; without it −0.27% ±0.16, and big favourites got too few draws. With the correction above: −1.11% ±0.35, partly in sample. No gain in SL2 or Gamma | Comparison run only, until its saved forecasts confirm it |
| SL1: take the draw from a Poisson goals model instead, with goals rising with the rating gap as in the over/under prices? | **−0.20%** ±0.09, better in seven of eight seasons, with no draw setting to fit. The rule above did better by 0.13% ±0.06, on the seasons its cap was chosen on. With goals that don't rise, the goals model gives the same draws as the live price. SL2 no gain; Gamma −0.06% ±0.04, without its goals model | Comparison run only, next to the rule |

SL2's scale by season, 300 against 400:

| 2021-22 | 2022-23 | 2023-24 | 2024-25 | 2025-26 | 2026-27 (so far) |
|---|---|---|---|---|---|
| +1.98% | −0.08% | +1.20% | −1.90% | −1.66% | −0.63% |

The past doesn't settle it. 300 is kept because it has done better in the three latest seasons.

### Blending in the goals model

Change in 1X2 log loss against the ratings alone, for the next matchday:

| League | Weights fitted on earlier seasons only | Fixed weights (Gamma 0.45 / 0.70, others 0.5 / 0.5) |
|---|---|---|
| Gamma | **−0.52%** ±0.15 | **−0.59%** ±0.15 |
| SL1 | −0.27% ±0.33 | −0.16% ±0.23 |
| SL2 | +0.81% ±0.58 | −0.57% ±0.30 |

SL2's two results point in opposite directions, and letting the weight fade with time didn't settle it, so the blend is used in Gamma only.

Recent form helps little for distant matches. Pricing the whole rest of the Gamma season from one point in it:

| Season played | Full weight for every match | Weight halving every 28 days |
|---|---|---|
| 5% | +0.48% ±0.19 | +0.04% ±0.07 |
| 10% | +0.58% ±0.21 | +0.01% ±0.07 |
| 30% | +0.33% ±0.27 | −0.19% ±0.06 |
| 50% | −0.12% ±0.29 | −0.14% ±0.05 |
| 70% | +0.29% ±0.34 | −0.12% ±0.14 |

So the weight fades. Half-lives of 70 to 200 days for the matches themselves gave similar results; 100 is used.

### Cup matches

Do early and late rounds need their own values? No. Once the ratings are allowed for, they don't measurably differ:

| Rounds | Matches | Home advantage | Draw rate of level teams |
|---|---|---|---|
| Up to the last 16 (and the league phase) | 1,012 | 100 ±15 | 27% |
| Play-offs, quarter-finals and semi-finals | 159 | 74 ±36 | 26% |

Change in 1X2 log loss from 2016-17 on, against separate values for early and late rounds *(home advantage and draws from
earlier seasons only; the scale was chosen on these matches)*:

| Matches | One value for the whole cup | Home club's league, scale 400 | Home club's league, scale 350 (used) |
|---|---|---|---|
| All (921) | −0.05% ±0.07 | +0.02% ±0.21 | −0.17% ±0.34 |
| Both clubs from SL1 (251) | −0.12% ±0.22 | −0.35% ±0.40 | −0.57% ±0.53 |
| Home club from a higher division (131) | +0.05% ±0.10 | **+1.70%** ±0.38 | −1.07% ±0.67 |
| Home club from a lower division (303) | −0.08% ±0.06 | −0.23% ±0.38 | −0.31% ±0.77 |

No version is clearly better than the others. The one used was chosen because it is consistent: home advantage in SL1 has fallen to about
55 points since 2020-21, and in cup ties between SL1 clubs to about 52 ±38, while a value taken from all past cup matches is still
near 95.

## Goals

Over/under 2.5, change in log loss against giving every match the league's average goals:

| League | Average × both clubs' tilts | Rating gap added, tilts counted in part (used) |
|---|---|---|
| SL1 | −1.0% ±0.6 | **−1.9%** ±0.6 |
| SL2 | +0.2% ±0.6 | **−1.1%** ±0.4 |
| Gamma | −0.6% ±0.2 | **−2.0%** ±0.3 |

### Recent seasons in the average

SL1 has had more goals since 2023-24, and an average of all seasons lags behind. Change in log loss when a match counts half as
much after so many matches:

| Half-life | SL1 | SL2 | Gamma | SL1: average forecast of over 2.5 (it happened in 46.9%) |
|---|---|---|---|---|
| none | – | – | – | 41.2% |
| 960 | **−0.25%** ±0.07 | +0.03% ±0.02 | −0.02% ±0.05 | 41.8% |
| 480 (used in SL1) | **−0.46%** ±0.15 | +0.07% ±0.04 | +0.01% ±0.07 | 42.6% |
| 240 | **−0.67%** ±0.25 | +0.16% ±0.08 | +0.07% ±0.09 | 43.7% |

240 gained most but swung more from season to season. The gain is all from 2023-24 on; before that it made no difference. Part of
the gap remains.

The attack and defence model was no better than this for
over/under, so it is used for 1X2 only.

## Simulations

**Leagues.** How often a club's points over the rest of the season fell inside the simulated 80% range, starting at 5, 25, 50 and 75% of the
season. The target is 80%, although points are whole numbers, so even perfect forecasts would score about 82 to 87%.

| League | Trusting the ratings completely | With rating error (used) | Points error |
|---|---|---|---|
| SL1 | 67 / 66 / 72 / 76% | 89 / 79 / 77 / 78% | −1.1% |
| SL2 | 52 / 55 / 73 / 76% | 84 / 87 / 81 / 80% | −5.8% |
| Gamma | 56 / 63 / 68 / 78% | 74 / 80 / 81 / 81% | −2.9% |

"Points error" is the change in the average error of the points forecast (CRPS).

**Cup.** Thirteen past cups were replayed from the quarter-finals and eleven from the last 16, with later rounds drawn at random. With
rating error, the winner was forecast slightly better (log loss 33.8 against 34.6, and 30.4 against 30.6); reaching the semi-finals
or the final showed no difference. That is too few cups to prove anything. It is used because it follows from how the leagues behave, and it
does no harm.

## Rerun the tests

```bash
python tools/backtest.py greece scale        # scale per league
python tools/backtest.py greece hfa          # fitted home advantage
python tools/backtest.py greece goals        # goals model blend
python tools/backtest.py greece cup          # cup prices
python tools/backtest.py greece totals       # over/under
python tools/backtest.py greece odds         # correction by past closing odds (needs the odds file)
python tools/backtest.py greece draws        # draws by how even the match is
python tools/backtest.py greece simulation   # rating error in the season simulations
python tools/backtest.py greece stakes       # clubs with nothing to play for
python tools/backtest_greece.py              # home advantage over time, draws, K, order of the divisions
python tools/fit_hierarchical.py greece      # refit the rating settings (10 to 20 minutes)
```

The cup replay and the comparisons that changed the rating method itself were one-off checks and have no command.
