# soccer-model-gr

Club ratings, match odds and season forecasts for Greek football: Super League 1, Super League 2, Gamma Ethniki and the Greek
Cup. Updated automatically after every matchday.

- **[Latest report](output/greece/README.md)**: odds for the next matches, tables and outrights (also as
  [Excel](output/greece/report.xlsx))
- **[How accurate is it?](docs/ACCURACY.md)** Calibration, and how far it is behind a bookmaker
- **[How it works](docs/PIPELINE.md)**, step by step in plain language
- **[What was tested](docs/TESTS.md)**, including what didn't work

Each run rates every club from its past results, turns the rating gaps into home/draw/away and over/under odds, and plays the rest
of each competition 20,000 times. It follows the real rules: play-off groups, halved points, points deductions, tiebreaks and the
cup draw. A sister project, [soccer-model-jpn](https://github.com/mpournouzi/soccer-model-jpn), covers Japan.

> **Not betting advice.** This is a statistical hobby project that sees only results. Bookmakers forecast better in all three
> leagues, so a difference from their odds is not a sign of value.

## Data

- **Results** since 2013 are in `data/greece/results.csv`. In December 2026 they were compared with the sources below, and
  the disputed scores were checked by hand.
- **Some older matches are missing.** The published forecasts and accuracy figures use a fuller private file with about 7,300 more
  matches up to 2022-23. Nearly all are Gamma Ethniki, and none has a source that can be shared here. If you run the model
  yourself, the odds therefore differ a little: on average by 0.1 percentage points in Super League 1, 0.3 in Super League 2 and
  0.5 in Gamma Ethniki.
- **Fixtures, points deductions and competition rules** are entered by hand.
- **Bookmaker odds** (Bet365) are used only to measure accuracy. They aren't in this repository.

**Sources of the results**

- [Football data by 5DollarFootballAPI](https://5dollarfootballapi.com)
- [Wikipedia](https://en.wikipedia.org/), season and cup pages for Greek football,
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- [RSSF](https://www.rsssf.org/tablesg/grkchamp.html), Greece 2014 to 2025, by Karel Stokkermans and Christian Lindner
- [Hellenic Football Federation](https://www.epo.gr), Gamma Ethniki promotion play-offs of 2021 and 2022
- Own entries: matches since the 2023-24 season, and some older scores and dates

Found a wrong score or a bug, or have a question? Please open an issue. Code changes are welcome as suggestions too, but this
repository is a copy that each update rewrites, so they are added at the source rather than merged here.

## Run it yourself

The model runs on Python 3.12:

```bash
pip install -r requirements.txt
python -m soccermodel update greece    # about a minute; writes output/greece/
```

| Command | What it does |
|---|---|
| `python -m soccermodel check greece` | only checks the data |
| `python -m soccermodel update greece --sims 2000` | quicker, rougher run |
| `python -m soccermodel shadow greece` | after `update`: compares with the other rating method |
| `python -m pytest tests` | runs the tests (`pip install pytest` first) |

To try your own scores or fixtures, edit the files in `data/greece/` and run `update` again. What each file holds and what is
checked is described in [step 1 of the documentation](docs/PIPELINE.md#1-read-and-check-the-data).

## Layout

```
data/greece/          config.yaml, results.csv, initial_elo.csv, penalties.csv, fixtures/, cups/
output/greece/        generated: report, ratings and tables as CSV
output/greece/shadow/ generated: comparison with the other rating method
soccermodel/          the model
docs/                 how it works, accuracy, tests
tests/                automatic checks of the code and the data
tools/                backtests, accuracy page, refit of the rating settings
.github/workflows/    the automatic tests
```

## License

The code and documentation are under the [Apache License 2.0](LICENSE). The match data in `data/` is **not**: see
[NOTICE](NOTICE).
