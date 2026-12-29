# How the model works

This model turns football results into ratings, match odds and season forecasts for four Greek competitions:

| Short name | Competition | Format in 2026-27 |
|---|---|---|
| SL1 | Super League 1 | 14 clubs, then three play-off groups |
| SL2 | Super League 2 | 16 clubs |
| Gamma | Gamma Ethniki, the third division | 10 regional groups, then play-offs |
| Cup | Greek Cup | league phase, then knockout |

This page explains every step in the order it runs. You don't need to know the code. For how good the forecasts are, see
[ACCURACY.md](ACCURACY.md); for the tests behind each choice, see [TESTS.md](TESTS.md).

**Contents:** [In one minute](#in-one-minute) · [Terms](#terms-used-on-this-page) ·
[1 Data](#1-read-and-check-the-data) · [2 League averages](#2-measure-each-competition) ·
[3 Ratings](#3-rate-every-club) · [4 Match odds](#4-price-the-next-matches) · [5 Goals](#5-expected-goals-and-overunder) ·
[6 Margin](#6-turn-probabilities-into-odds) · [7 Season](#7-simulate-the-season) · [8 Cup](#8-simulate-the-cup) ·
[Settings](#settings) · [Limits](#known-limits)

## In one minute

```mermaid
flowchart TD
    A[Results, fixtures, settings] --> B[Competition averages<br/>home advantage, draws, goals]
    B --> C[Club ratings]
    B --> E
    A --> G
    C --> E[Match probabilities<br/>1X2 and goals]
    G[Goals model<br/>recent attack and defence] -->|Gamma only| E
    E --> F[Match odds]
    E --> H[20,000 simulated seasons]
    E --> I[20,000 simulated cups]
    F --> R[Report]
    H --> R
    I --> R
```

1. Every club has a **rating**. It goes up after good results and down after bad ones.
2. The rating gap between two clubs, plus home advantage, gives the chances of a home win, draw and away win.
3. The same gap gives the expected goals, and from those the over/under 2.5 odds.
4. The rest of the season is played out 20,000 times on a computer. If a club wins the league in 6,000 of them, its chance
   is 30%.

Every run starts again from the first result in the data (August 2013), so a corrected score reaches everything. Only slow
lookup tables are kept between runs.

## Terms used on this page

| Term | Meaning |
|---|---|
| **1X2** | Home win (1), draw (X), away win (2), after 90 minutes |
| **Elo points** | The unit of the ratings. 100 points more means about 64% of the points on offer, counting a draw as half a win |
| **Home advantage** | How many Elo points playing at home is worth, typically 65 to 110 |
| **Expected goals** | The average number of goals the model expects a side to score. It isn't the shot-based statistic often called xG |
| **Poisson distribution** | The standard way to turn an average number of goals into the chance of 0, 1, 2, … goals. With an average of 1.5: 22%, 33%, 25%, … |
| **Log loss** | The score used to compare forecasts. It punishes confident mistakes; lower is better |
| **Standard deviation (sd)** | The typical size of an error. About two thirds of errors are smaller than one sd |
| **Fitted** | Chosen by the computer as the value that best explains past results |
| **Outright** | A market on a whole competition, such as winner or relegation |

Settings written `like.this` are in [`data/greece/config.yaml`](../data/greece/config.yaml). File names in brackets are in
`soccermodel/`.

---

## 1. Read and check the data
*(`data.py`)*

| File in `data/greece/` | Contents |
|---|---|
| `results.csv` | Results since 2013: competition, season, date, clubs, final score (`hg`, `ag`) and 90-minute score (`hg_90`, `ag_90`) |
| `fixtures/`, `cups/` | This season's matches. A score typed in here counts as a result |
| `initial_elo.csv` | Each club's starting rating |
| `penalties.csv` | How often clubs score their penalties |
| `config.yaml` | All settings and competition rules |

The two scores differ only in cup ties. A club that wins on penalties is stored as winning by one goal in the final score; the
90-minute score stays level.

The run stops with a message if something can't be right:

- a club name that isn't in `initial_elo.csv` (it suggests the closest match);
- an unknown competition label, or swapped columns;
- a date outside its season or in the future;
- a club playing twice on one day this season (in past seasons this is only a warning);
- a score or date that can't be read, or only half a score;
- a league result with no match in the fixture list: entered twice, home and away swapped, or the wrong competition;
- a finished cup tie that is level with no winner given, or whose `winner` isn't one of the two clubs;
- an unknown play-off group name, or a points deduction for a club that isn't in the league.

Competition labels: `SL1`, `SL2`, `GAMMA`, `FL` (Football League, a lower division until 2020-21), `SL1/SL2` (promotion
play-offs), `CUP …` (one per cup round) and `SC` (Super Cup).

## 2. Measure each competition
*(`params.py`)*

Three averages are taken from each competition's own 90-minute scores: **home advantage**, **draw rate** and **goals per
match**.

The basic formula for home advantage compares home and away wins:

```
home advantage = 400 · log10(home wins / away wins)
```

If home sides win 1.5 times as often as away sides, that is worth 70 Elo points. The ratings in step 3 use this value. The odds
in step 4 use the version that suits each competition best:

| Competition | Home advantage used in the odds | Why |
|---|---|---|
| SL1 | The same formula, but recent matches count more: a match counts half as much 960 matches later (about four seasons) | Home advantage in SL1 has fallen a lot since 2013, so a plain average is too high |
| SL2 | The formula over all seasons | It has been stable |
| Gamma | Fitted together with the rating gaps of past matches | Gamma has many one-sided matches. A strong side wins home or away, which hides part of the home advantage from the simple formula |
| Cup | That of the home club's league | Small clubs often host big ones, so the cup's own home wins say little |

**Goals per match** follow the same idea. SL1 has had more goals since 2023-24 than before (about 2.7 a match against 2.3), so
there a match counts half as much 480 matches later (about two seasons). The other competitions use the average of all seasons.

This season's values are at the top of each section of the [report](../output/greece/README.md).

## 3. Rate every club
*(`hierarchical.py`, `elo.py`)*

### The basic idea: Elo

Before each match, the rating gap gives the share of the points the home side should take:

```
expected = 1 / (1 + 10^(−(home rating + home advantage − away rating) / 400))
```

After the match, the ratings move by how much the result differed from that:

```
change = K · G · (actual − expected)            actual = 1 win, ½ draw, 0 defeat
```

- **K** sets the speed: 30 for leagues and late cup rounds, 20 for early cup rounds, 40 for the cup final.
- **G** makes big wins count more. It is the square root of the winning margin, divided by its expected value for a
  favourite of that size, so a favourite isn't rewarded for a margin everybody expected. This is the method of
  [clubelo.com](https://clubelo.com/).

The final score is used here, including extra time and the goal added for winning on penalties.

### The refinement: how sure are we?

Elo moves every club at the same speed. That suits SL1, where clubs change little from year to year, and SL1 clubs are rated
exactly this way. In the lower divisions a club can be almost a new team after a summer, so its rating should move fast in
autumn and slower later. The model therefore gives every lower-division club two numbers: a rating and an **uncertainty**.

- A club with high uncertainty moves a lot after each match. Every match lowers the uncertainty.
- Each summer raises it again. A promoted, relegated or new club gets more.
- A relegated club starts lower than it finished (98 points per division). Relegation often comes with a lost squad.
- A club returning after years away gets the uncertainty of all the summers it missed, up to that of a new club.

### Keeping the divisions apart

League matches only show who is better *within* a division. So a rating has two parts:

```
rating = level of the division + the club's own difference from that level
```

League matches change only the second part. Matches between divisions, in the cup, also move the levels. When the season
changes, promoted and relegated clubs take their strength with them, and each level becomes the average of its new members.

<details>
<summary>The formulas</summary>

This is a simplified Kalman filter ([Szczecinski and Tihon, 2023](https://doi.org/10.1515/jqas-2021-0061)). `v` is a club's variance (its uncertainty squared) and `P` a
division level's.

```
c = 400 / ln 10        w = K / 30        I = expected · (1 − expected) / c²

surprise   = w · G · (actual − expected) / c / (1 + w · (v_home + v_away + P_home + P_away) · I)
home club += v_home · surprise                away club −= v_away · surprise
v_home     = v_home · (1 − w · v_home · I / (1 + …)) + drift²
```

- `P` counts only when the clubs are from different divisions; the levels then move by `P · surprise`.
- After every match a division's club differences are re-centred on zero, so a division can't gain points from nowhere.
- SL1 clubs add nothing to the denominator. In league matches they move by exactly `K · G · (actual − expected)`; in the cup
  the opponent's uncertainty makes their moves a little smaller.

The settings are under `hierarchical.params`, in Elo points:

| Setting | Value | Meaning |
|---|---|---|
| `q_low` | 22 | uncertainty added per match in the lower divisions, so learning never stops |
| `s_low` | 136 | uncertainty added each summer in the lower divisions |
| `up`, `down` | −3, 98 | change on promotion (almost none) and points lost on relegation, per division |
| `move` | 107 | extra uncertainty after changing division |
| `new`, `new_sd` | −58, 204 | a new club's start, relative to its value in `initial_elo.csv`, and its uncertainty |
| `init_sd` | 233 | uncertainty of every club in the first season of the data |
| `p_init`, `p_summer` | 18, 0.6 | uncertainty of a division's level at the start, and what each summer adds |

They were fitted on all league and cup results before this season. `python tools/fit_hierarchical.py greece` repeats the fit.

</details>

## 4. Price the next matches
*(`poisson.py`, `goals.py`, `attack_defence.py`)*

### From a rating gap to 1X2

```
d = (home rating − away rating) · 400 / scale + home advantage

home : draw : away  =  θ : ν·√θ : 1            θ = 10^(d / 400)
```

This is the Davidson model, an extension of Elo with a draw. ν ("nu") sets how common draws are. Draws are most likely between
equal sides. ν is set so that the average forecast over the league's past matches equals its real draw rate.

**Example.** SL1, home side rated 1450, away side 1400, home advantage 66, scale 350, ν = 0.84:
d = 50 · 400/350 + 66 = 123. That gives 48% home, 28% draw, 24% away, or odds of 2.00, 3.25 and 3.80 after margin.

### How much a rating gap counts: the scale

A smaller scale makes a gap count more, so favourites get shorter odds.

| League | Scale | Why |
|---|---|---|
| SL1 | 350 | Best fit to past results |
| SL2 | 300 | Better than 400 in the last three seasons, but worse in 2021-22 and 2023-24. A choice, not a clear finding ([tests](TESTS.md#match-odds)) |
| Gamma | from 540 at the start of the season to 270 at the end | Squads change every summer, so gaps mean little in August and a lot in May |

All matches still to play use today's point on Gamma's line, even matches months away. The scale says how far *today's* ratings
can be trusted, and waiting doesn't improve them.

### A second opinion for Gamma: the goals model

Ratings only see results. A second model looks at goals and gives each club an **attack** and a **defence** strength:

```
expected home goals = exp(league average + home advantage + home attack − away defence)
expected away goals = exp(league average                  + away attack − home defence)
```

It favours recent form: a match counts half as much 100 days later. A club with few recent matches is pulled towards the average
of its division. The two models' 1X2 probabilities are then multiplied together, each raised to a weight, and rescaled to add
up to 100%:

```
P  ∝  P(ratings)^0.45 × P(goals)^0.70
```

Those are the weights for the next matchday. Recent form says little about a match months away, so the goals model's weight
halves for every 28 days further ahead, and the ratings' weight rises towards 1.

Gamma's odds improve with the blend. In SL1 the gain was too small to be sure of, and in SL2 the tests disagreed, so both use the ratings alone.

### Sides with nothing left to play for

Late in the season, SL2 and Gamma clubs with nothing at stake do worse than their rating. A club counts as settled when it has
played 60% of its season and every one of its outright markets is already at 1% or less, or at 99% or more. Its remaining matches are priced as
if it were 70 points weaker. Its rating doesn't change. The report names these clubs.

SL1 has too few such matches to measure an effect, so it has no adjustment.

## 5. Expected goals and over/under
*(`goals.py`)*

**Total goals.** Three things decide how many goals to expect:

```
total = league average · exp(level + gap · |d| / 100) · (home tilt · away tilt)^tilt
```

- the **league average** from step 2;
- the **rating gap**, `|d|`: the size of `d` from step 4, whichever side is stronger. One-sided matches have more goals, about 4 to
  8% more per 100 points in the leagues and 10% in the cup;
- each club's **tilt**: whether its matches have more goals (above 1) or fewer (below 1) than average. After each match a
  tilt moves 4% of the way towards what just happened, allowing for the opponent's own tilt. Only part of a tilt counts in
  the forecast: about 30 to 45% in the leagues and 20% in the cup.

`level`, `gap` and `tilt` are fitted for each league on every run, and once for the cup.

**Who scores them.** The total is split between the sides so that the goals agree with the 1X2 odds: the chance of a home win minus
the chance of an away win is the same both ways.

**Over/under 2.5.** With the two sides' goals treated as independent Poisson counts, the chance of three or more goals follows
from the total.

## 6. Turn probabilities into odds
*(`odds.py`)*

Fair odds are 1 / probability. A bookmaker's margin is then added so that the implied probabilities sum to about 108%:

```
odds = (1 / probability)^k            k = log(n / 1.08) / log(n)          n = number of outcomes
```

This takes more from outsiders than from favourites, as bookmakers do:

| Probability | Fair odds | With margin (1X2), before rounding |
|---|---|---|
| 60% | 1.67 | 1.61 |
| 24% | 4.17 | 3.77 |
| 16% | 6.25 | 5.50 |

The 8% is exact when all outcomes are equally likely. The clearer the favourite, the smaller the total margin: 6.9% in this
example, about 5% when the favourite has 75% and 3% when it has 90%. Prices are then rounded to those bookmakers normally show.

## 7. Simulate the season
*(`league.py`)*

The rest of each league is played out 20,000 times:

1. Start from the current table, including points deductions.
2. Draw a result for each remaining match from its probabilities, then a score that fits that result.
3. Rank the clubs with the league's own tiebreak rules.
4. Count how often each club finishes in each position. "Top 4" is the share of seasons in which it finished 1st to 4th.

### Allowing for wrong ratings

A rating is an estimate, and clubs get better or worse during a season. If every simulated season trusted today's ratings
completely, the forecasts would be far too confident. So in each simulated season every club gets a random error added to its
rating, the same for all its matches that season. The typical size (sd) for a full season is:

| SL1 | SL2 | Gamma |
|---|---|---|
| 80 points | 140 points | 160 points |

It shrinks as the season runs out, with the square root of the share left to play. With it, 74 to 89% of clubs ended up inside
their 80% range ([check](ACCURACY.md#season-simulations)). The odds of single matches don't use it. A side effect: errors in
both directions don't quite cancel, so strong favourites collect up to about one point less over a season than their match odds imply.

### Rules of each league

**Super League 1.** After 26 rounds the table splits into groups that play each other home and away:

| Places | Group | Points carried over |
|---|---|---|
| 1–4 | Championship | all |
| 5–8 | Europe | half, rounded up |
| 9–14 | Relegation | all |

The bottom 2 go down.

A club stays within its group's places whatever its points. Until the split, each simulated season forms its own groups. Once the
real fixtures are in the fixtures file, those are used.

**Super League 2.** One table, home and away. The top 2 go up and the bottom 4 go down. B teams (Olympiakos, PAOK and
Asteras Tripolis) can go down but not up; the model gives their promotion place to the next club.

**Gamma Ethniki.** Each of the 10 groups plays home and away. The upper and lower halves then play one more round among
themselves, keeping their points. The group winners meet in two final groups, North (groups 1–5) and South (6–10), starting from
zero; the top 2 of each go up. The bottom 3 of each regional group go down.

In both leagues the real play-off fixtures replace the simulated groups once they are in the fixtures file.

**Tiebreaks after points**, with a random draw if still level:

| League | Order |
|---|---|
| SL1 | head-to-head points, head-to-head goal difference, goal difference, goals scored, wins, away goals, away wins |
| SL1 play-off groups | head-to-head points and goal difference over the whole season, then position after 26 rounds |
| SL2 and Gamma's final groups | head-to-head points, head-to-head goal difference, goal difference, goals scored |
| Gamma's regional groups | head-to-head points, head-to-head goal difference |

With three or more clubs level, "head-to-head" is a mini-table of the matches between them.

## 8. Simulate the cup
*(`cup.py`, `params.py`)*

### Pricing cup matches

Cup matches use the same method as steps 4 and 5, without the goals model. All rounds are priced the same way:

- **Home advantage** is that of the home club's own league, as used in its league odds. Clubs from below Gamma get Gamma's.
- **Scale** is 350, so favourites are a little shorter than with the Elo default of 400.
- **Draw rate and goals per match** come from all past cup matches. The draw rate is set so that the average forecast equals the
  cup's real one.

A cup tie between two SL1 clubs is therefore priced almost like a league match between them.

The final is on neutral ground, with no home advantage.

### The competition

| Stage | Ties (numbers are league-phase positions, home side first) | If level |
|---|---|---|
| League phase | 16 clubs, 4 matches each, one table | – |
| Play-offs | 5 v 12, 6 v 11, 7 v 10, 8 v 9 | penalties |
| Quarter-finals | 4 v winner of 5/12, 3 v winner of 6/11, 2 v winner of 7/10, 1 v winner of 8/9 | penalties |
| Semi-finals (two legs) | winner of the 4th-placed side's tie v winner of the 1st-placed side's; the same for 3rd v 2nd | extra time, then penalties (no away goals) |
| Final | the two winners | extra time, then penalties |

The table is ranked on points, goal difference, goals, away goals, wins and away wins. Results already played are used as they
are; the rest is played out 20,000 times.

- **Rating error.** As in the leagues, every club gets one random error per simulated cup. Its size comes from the club's own
  league and how much of that season is left. A club that is better than its rating is then better in every round.
- **Extra time** is a third of a match: a third of each side's expected goals.
- **Penalties.** Each side takes five kicks at its own success rate from `penalties.csv`, then sudden death. Clubs not in the
  file score 72%.

---

## Settings

Everything is in [`data/greece/config.yaml`](../data/greece/config.yaml), with a comment next to each setting. Those that change
the odds most:

| Setting | Value | What it does |
|---|---|---|
| `elo.engine` | `hierarchical` | Rating method of step 3; `elo` = plain Elo for every division |
| `elo.default_k` | 30 | Speed of the ratings |
| `prediction_params.scale` | SL1 350, SL2 300, Gamma 540 → 270 | How much a rating gap counts |
| `prediction_params.hfa_halflife` | SL1 960 | Matches after which a match counts half in the home advantage |
| `prediction_params.goals_halflife` | SL1 480 | The same for goals per match |
| `prediction_params.hfa_fitted` | Gamma | Leagues whose home advantage is fitted with the rating gaps |
| `cup_params.scale` | 350 | The same for cup matches |
| `goals_model.blend` | Gamma 0.45 / 0.70, fade 28 | Weights of the ratings and of the goals model |
| `total_goals` | `fitted`, 0.04 | Method for total goals, and how fast tilts move |
| `leagues.<league>.stakes` | SL2 and Gamma, 70 | Points taken off settled clubs |
| `simulation.rating_error` | 80 / 140 / 160 | Rating error in the simulations, by league |
| `margins` | 1.08 | Margin on 1X2, over/under and outrights |

Some settings offer an alternative that isn't in use, such as `prediction_params.method: shrink` or a `season_boost` on K. The
comments in the config say what they do, and [TESTS.md](TESTS.md) why they are off.

**The comparison run.** After each update, the same matches are also priced with plain Elo ratings. The two are compared in
[output/greece/shadow](../output/greece/shadow/README.md), using forecasts saved before the day of each match. It doesn't affect the published odds.

**The comparison with past odds and other draws.** SL1 matches are also priced with these corrections:

- the published price moved towards what bookmakers' closing odds said about the two clubs in their *earlier* matches;
- a draw rule: more draws in even matches, fewer in one-sided ones, alone and together with the first;
- the draw that a Poisson goals model gives when one-sided matches have more goals, as in [step 5](#5-expected-goals-and-overunder).

Both draw versions keep the average draw forecast at the real rate. All are set under `odds_shadow` in the config. They don't affect
the published odds, and neither the odds nor this comparison are part of the public repository. [TESTS.md](TESTS.md#match-odds) has
the backtests.

## Known limits

- **No team news.** The model sees only results. It knows nothing of injuries, line-ups, transfers or a club in financial trouble.
- **Single matches in the lower divisions are uncertain.** Clubs change a lot every summer and early-season odds are the least reliable.
- **SL1 goals.** Over 2.5 has still happened a little more often than forecast in recent seasons.
- **Draws.** Settled clubs draw less often than the model says, and draws become rarer with the rating gap faster than the
  formula allows.
- **Cup ties.** SL1 clubs beat SL2 clubs more often than their ratings suggest.
- **Gamma's final groups** use last season's rules (points from zero, and the tiebreaks); this season's aren't confirmed yet.
- **A tie on every criterion** is decided at random, also where the real rule is a play-off match or last season's ranking.
