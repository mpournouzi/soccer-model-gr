"""
Write the public accuracy page, docs/ACCURACY.md.

    python tools/accuracy.py greece
    python tools/accuracy.py greece --odds matched.csv    # adds the comparison with a bookmaker

Uses the live engine and settings, walking forward as tools/backtest.py does. --odds: a private CSV (not in
the repository) with tournament, date, home, away, b365_close_1, b365_close_x, b365_close_2; only averages
are published. Without --odds the page loses its bookmaker section. Rerun after a model change and a few times a season.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt  # noqa: E402
from soccermodel.poisson import davidson  # noqa: E402
from soccermodel.report import _md  # noqa: E402

BANDS = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1]
P = ['p1', 'px', 'p2']


def names() -> dict:
    return {lg['tournament']: lg['name'] for lg in bt.cfg['leagues'].values()}


def match_odds() -> pd.DataFrame:
    """Every scored league match: 1X2 probabilities, their loss, and the loss of the league's earlier averages."""
    d = bt.live_prices()
    d[P] = np.stack(davidson(d['diff'].values, d['nu'].values), axis=1)
    out = []
    for t, g in d.groupby('tournament', sort=False):
        past = bt.results[bt.results['tournament'] == t]
        for season, m in g.groupby('season'):
            share = np.bincount(bt._outcome(past[past['season'] < season]), minlength=3) / (past['season'] < season).sum()
            out.append(m.assign(naive=-np.log(share[m['outcome']])))
    return pd.concat(out, ignore_index=True)


def gain(loss, base) -> str:
    d = np.asarray(loss) - np.asarray(base)
    return f"{100 * d.mean() / np.mean(base):+.1f}% ± {100 * d.std(ddof=1) / np.sqrt(len(d)) / np.mean(base):.1f}"


def score_table(d, loss, base, label, reference) -> pd.DataFrame:
    rows = []
    for t in bt.LEAGUES:
        g = d[d['tournament'] == t]
        for name, m in ((f"{bt.FROM_SEASON} on", g), (f"{bt.cfg['season']} only", g[g['season'] == bt.cfg['season']])):
            if len(m) > 1:
                rows.append({'League': names()[t], 'Seasons': name, 'Matches': f'{len(m):,}', label: f'{m[loss].mean():.3f}',
                             reference: f'{m[base].mean():.3f}', 'Difference': gain(m[loss], m[base])})
    return pd.DataFrame(rows)


def calibration(prob, hit) -> pd.DataFrame:
    """Forecast v observed frequency by probability band, bands with fewer than 50 forecasts left out."""
    c = pd.DataFrame({'p': np.asarray(prob, dtype=float), 'hit': np.asarray(hit, dtype=float)})
    g = c.groupby(pd.cut(c['p'], BANDS), observed=True).agg(n=('p', 'size'), p=('p', 'mean'), hit=('hit', 'mean'))
    g = g[g['n'] >= 50]
    return pd.DataFrame({'Forecast': [f'{100 * i.left:.0f}–{100 * i.right:.0f}%' for i in g.index],
                         'Forecasts': [f'{n:,}' for n in g['n']], 'Average forecast': [f'{100 * v:.1f}%' for v in g['p']],
                         'Happened': [f'{100 * v:.1f}%' for v in g['hit']]})


def fair(odds: np.ndarray) -> np.ndarray:
    """Probabilities without the margin (power method); NaN where the odds are missing or odd."""
    q = 1 / odds
    out = np.full(q.shape, np.nan)
    for i, r in enumerate(q):
        if np.isfinite(r).all() and 1 < r.sum() < 1.25:
            k = brentq(lambda k: (r ** k).sum() - 1, 0.5, 4)
            out[i] = r ** k
    return out


def bookmaker(d: pd.DataFrame, path: str) -> list:
    o = pd.read_csv(path, low_memory=False, parse_dates=['date'])
    cols = ['b365_close_1', 'b365_close_x', 'b365_close_2']
    o = o.dropna(subset=cols).drop_duplicates(['tournament', 'date', 'home', 'away'])
    m = d.merge(o[['tournament', 'date', 'home', 'away'] + cols], on=['tournament', 'date', 'home', 'away'])
    q = fair(m[cols].values.astype(float))
    m, q = m[~np.isnan(q[:, 0])].reset_index(drop=True), q[~np.isnan(q[:, 0])]
    m['book'] = -np.log(q[np.arange(len(m)), m['outcome']])
    rows = []
    for t in bt.LEAGUES:
        k = (m['tournament'] == t).values
        if not k.any():
            continue
        g, b = m[k], q[k]
        home = b[:, 0] >= b[:, 2]
        rows.append({'League': names()[t], 'Matches with odds': f"{k.sum():,} of {(d['tournament'] == t).sum():,}",
                     'Model behind by': gain(g['loss'], g['book']).lstrip('+'),
                     'Favourite: model': f"{100 * np.where(home, g['p1'], g['p2']).mean():.1f}%",
                     'bookmaker': f"{100 * np.where(home, b[:, 0], b[:, 2]).mean():.1f}%",
                     'won': f"{100 * np.where(home, g['outcome'] == 0, g['outcome'] == 2).mean():.1f}%"})
    return ['## Against a bookmaker', '',
            f"Bet365's closing 1X2 odds with the margin taken out, {m['date'].min():%B %Y} to {m['date'].max():%B %Y}. A closing "
            "price also knows line-ups, injuries and transfers, which this model doesn't. The last three columns are the "
            "average chance the model and the bookmaker gave the bookmaker's favourite, and how often it won.", '',
            _md(pd.DataFrame(rows)), '',
            "**The bookmaker is better in every league.** Don't read a difference between these prices and the market as value. "
            "The odds themselves aren't in this repository.", '']


def simulation(stages=(0.05, 0.25, 0.5, 0.75)) -> pd.DataFrame:
    sds = {t: float(((bt.cfg.get('simulation') or {}).get('rating_error') or {}).get(t, 0)) for t in bt.LEAGUES}
    cover = bt.simulation_coverage(sds, stages)
    return pd.DataFrame([{'League': names()[t], **{f'{100 * s:.0f}% played': f'{100 * v:.0f}%' for s, v in c.items()}}
                         for t, c in cover.items()])


def page(odds: str = None) -> str:
    d = match_odds()
    tot = bt.totals_data()
    hit = pd.concat([pd.Series(d['outcome'].values == i) for i in range(3)])
    lines = [
        f"# How accurate is it? ({bt.cfg['name']})", '',
        f"League matches from {bt.FROM_SEASON} to {bt.results['date'].max():%d %B %Y}. Written by `tools/accuracy.py`.", '',
        "Every match is priced only with results from before it. **The settings are another matter:** the rating engine's were "
        f"fitted on the seasons before {bt.cfg['season']}, and others (scales, rating error, home advantage method, goals average, goals model weights) were chosen on "
        f"these same matches. So the long-run figures flatter the model somewhat; the {bt.cfg['season']} rows are the fairer "
        "test, on fewer matches. Prices published before kick-off are logged and scored in the "
        "[running comparison](../output/greece/shadow/README.md).", '',
        '## Match odds (1X2, 90 minutes)', '',
        "Log loss measures forecast error: a match costs −ln(the chance given to what happened), so 50% costs 0.69 and 25% costs "
        "1.39. Lower is better. ± is the standard error: a difference smaller than twice its ± could be luck. The reference gives every match the league's average home, draw and away shares.", '',
        _md(score_table(d, 'loss', 'naive', 'Model', 'League averages')), '',
        'When the model says 60%, does it happen 60% of the time? Home, draw and away together, all leagues:', '',
        _md(calibration(np.concatenate([d[c] for c in P]), hit)), '',
        '## Over/under 2.5 goals', '',
        "Log loss against giving every match the league's average goals. **The edge is small:** goals are hard to predict. "
        "A league is scored once it has 200 earlier matches to fit on, so Super League 2 starts later.", '',
        _md(score_table(tot, 'fitted', 'average', 'Model', 'League average')), '',
        'Chance of over 2.5, all leagues:', '', _md(calibration(tot['p_over'], tot['over'])), '',
        '## Season simulations', '',
        'How often a club\'s points over the rest of the season fell inside the 80% range simulated at each stage '
        '(finished seasons). Lower than 80% means too '
        'confident. Points are whole numbers, so even perfect forecasts would score about 82 to 87%.', '',
        _md(simulation()), '',
        "The Greek Cup is a handful of ties a season, too few to check its outrights this way.", '']
    if odds:
        lines += bookmaker(d, odds)
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Write docs/ACCURACY.md')
    parser.add_argument('country')
    parser.add_argument('--odds')
    args = parser.parse_args()
    np.seterr(divide='ignore', invalid='ignore')       # shares are 0 before a tournament's first matches
    bt.load(args.country)
    out = bt.ROOT / 'docs' / 'ACCURACY.md'
    out.write_text(page(args.odds), encoding='utf-8', newline='\n')
    print(f'written: {out}')
