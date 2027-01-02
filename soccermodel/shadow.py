"""
Shadow run: price the same matchday with another rating engine and compare it with the live prices,
without touching the published outputs (`python -m soccermodel shadow greece`, after `update`).

Everything goes to output/<country>/shadow/:

  README.md     summary: score so far, biggest rating and price differences
  prices.csv    every unplayed league and cup fixture, live v shadow 1X2 probabilities and odds
  ratings.csv   every club's live and shadow rating
  outrights.csv every outright market, live v shadow probability (%)
  log.csv       the last prediction of both engines from before the day of each match: kept across runs, so
                once the results are in, both can be scored on exactly the same matches (score.csv)
  score.csv     1X2 log loss of both engines on the logged matches that have been played, by competition
"""

import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_config, load_results, match_results
from .pipeline import update

KEY = ['competition', 'date', 'home', 'away']
PROBS = ['prob1', 'probX', 'prob2']


def _competitions(cfg) -> list:
    return list(cfg['leagues']) + list(cfg['cups'])


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def other_engine(cfg) -> str:
    """The rating engine that is not live."""
    live = (cfg.get('elo') or {}).get('engine', 'elo')
    return 'elo' if live == 'hierarchical' else 'hierarchical'


def compare_prices(live_dir: Path, shadow_dir: Path, comps: list) -> pd.DataFrame:
    out = []
    for comp in comps:
        live, shadow = _read(live_dir / comp / 'predictions.csv'), _read(shadow_dir / comp / 'predictions.csv')
        if live.empty or shadow.empty:
            continue
        cols = ['date', 'home', 'away', 'home_elo', 'away_elo'] + PROBS + ['odds1', 'oddsX', 'odds2']
        m = live[cols].merge(shadow[cols], on=['date', 'home', 'away'], suffixes=('_live', '_shadow'))
        out.append(m.assign(competition=comp))
    if not out:                     # nothing left to play: the last matches still have to be scored
        sides = [f'{c}_{side}' for c in PROBS + ['odds1', 'oddsX', 'odds2'] for side in ('live', 'shadow')] + ['prob1_diff']
        return pd.DataFrame(columns=KEY + sides).astype({c: float for c in sides})
    df = pd.concat(out, ignore_index=True)
    df['prob1_diff'] = (df['prob1_shadow'] - df['prob1_live']).round(4)
    return df[KEY + [c for c in df.columns if c not in KEY]]


def compare_outrights(live_dir: Path, shadow_dir: Path, comps: list) -> pd.DataFrame:
    out = []
    for comp in comps:
        live, shadow = _read(live_dir / comp / 'outrights.csv'), _read(shadow_dir / comp / 'outrights.csv')
        if live.empty or shadow.empty:
            continue
        for market in [c[:-2] for c in live.columns if c.endswith(' %') and c in shadow.columns]:
            m = live[['team', f'{market} %']].merge(shadow[['team', f'{market} %']], on='team', suffixes=('_live', '_shadow'))
            m.columns = ['team', 'live %', 'shadow %']
            out.append(m.assign(competition=comp, market=market))
    if not out:
        return pd.DataFrame(columns=['competition', 'market', 'team', 'live %', 'shadow %', 'diff'])
    df = pd.concat(out, ignore_index=True)
    df['diff'] = (df['shadow %'] - df['live %']).round(1)
    return df[['competition', 'market', 'team', 'live %', 'shadow %', 'diff']]


def division_means(ratings: pd.DataFrame, live_dir: Path, cfg) -> pd.DataFrame:
    """Average live and shadow rating of the clubs in each league this season (from the live league tables),
    so clubs that left a division, or whose last match was a cup tie, don't skew it."""
    rows = []
    for key, lg in cfg['leagues'].items():
        table = _read(live_dir / key / 'table.csv')
        if table.empty:
            continue
        g = ratings[ratings['team'].isin(table['team'])]
        rows.append({'league': lg.get('name', key), 'clubs': len(g),
                     **g[['elo_live', 'elo_shadow', 'diff']].mean().round(1).to_dict()})
    return pd.DataFrame(rows, columns=['league', 'clubs', 'elo_live', 'elo_shadow', 'diff'])


def update_log(log: pd.DataFrame, prices: pd.DataFrame, run: str, sides=('live', 'shadow')) -> pd.DataFrame:
    """
    Keep each fixture's latest prediction from before its match day (kick-off times aren't known). run: date and
    time of this run; a fixture dated that day or earlier keeps the prediction it has. sides: the price columns to keep.
    """
    new = prices[KEY + [f'{p}_{side}' for side in sides for p in PROBS]].assign(last_run=run)
    new = new[new['date'].astype(str) > run[:10]]
    if not log.empty:
        log = log[log['date'].astype(str) > log['last_run'].str[:10]]
    if log.empty:
        return new.assign(first_run=run)
    if new.empty:                   # joining an empty table would change the column types
        return log.sort_values(KEY, kind='stable').reset_index(drop=True)
    first = log.set_index(KEY)['first_run']
    new = new.assign(first_run=[first.get(tuple(k), run) for k in new[KEY].itertuples(index=False)])
    keep = log[~log.set_index(KEY).index.isin(new.set_index(KEY).index)]
    return pd.concat([keep, new], ignore_index=True).sort_values(KEY, kind='stable').reset_index(drop=True)


def score(log: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """
    1X2 log loss (90 minutes) of both engines on logged matches that have a result. results: `competition`, date,
    home, away, hg_90, ag_90. A match played on another day than planned counts if its prediction is older than that.
    """
    parts = []
    for comp, g in log.groupby('competition') if len(log) else []:
        res = results[results['competition'] == comp]
        found = match_results(g.assign(date=pd.to_datetime(g['date'])), res, max_days=45)
        m = g.loc[list(found)].reset_index(drop=True)
        r = res.loc[list(found.values())].reset_index(drop=True)
        m[['hg_90', 'ag_90']] = r[['hg_90', 'ag_90']]
        parts.append(m[m['last_run'].str[:10] < r['date'].dt.strftime('%Y-%m-%d')])
    m = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if m.empty:
        return pd.DataFrame(columns=['competition', 'matches', 'live', 'shadow', 'change %', 'se %'])
    o = np.where(m['hg_90'] > m['ag_90'], 0, np.where(m['hg_90'] < m['ag_90'], 2, 1))
    for side in ('live', 'shadow'):
        p = m[[f'{q}_{side}' for q in PROBS]].to_numpy(float)[np.arange(len(m)), o]
        m[side] = -np.log(np.clip(p, 1e-12, None))
    rows = []
    for comp, g in [('all', m)] + list(m.groupby('competition')):
        d = g['shadow'] - g['live']
        se = d.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan
        rows.append({'competition': comp, 'matches': len(g), 'live': round(g['live'].mean(), 5),
                     'shadow': round(g['shadow'].mean(), 5), 'change %': round(100 * d.mean() / g['live'].mean(), 2),
                     'se %': round(100 * se / g['live'].mean(), 2)})
    return pd.DataFrame(rows)


def competition_of(cfg: dict, results: pd.DataFrame) -> pd.Series:
    """The config key (sl1, greek_cup, ...) of every result, None for the others."""
    out = results['tournament'].map({lg['tournament']: key for key, lg in cfg['leagues'].items()}).astype(object)
    for key, cup in cfg['cups'].items():
        out[results['tournament'].str.startswith(cup['results_prefix'])] = key
    return out


def _table(df: pd.DataFrame) -> str:
    if df.empty:
        return '_none_\n'
    head = '| ' + ' | '.join(map(str, df.columns)) + ' |\n|' + '---|' * len(df.columns) + '\n'
    return head + ''.join('| ' + ' | '.join('' if pd.isna(v) else str(v) for v in row) + ' |\n'
                          for row in df.itertuples(index=False))


def shadow(country_dir: Path, live_dir: Path, engine: str = None, n_sims: int = None, log=print) -> Path:
    cfg = load_config(country_dir)
    engine = engine or other_engine(cfg)
    out = live_dir / 'shadow'
    out.mkdir(parents=True, exist_ok=True)
    comps = _competitions(cfg)
    run = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')
    with tempfile.TemporaryDirectory() as tmp:
        update(country_dir, Path(tmp), n_sims=n_sims, log=lambda m: None, engine=engine)
        tmp = Path(tmp)
        prices = compare_prices(live_dir, tmp, comps)
        outrights = compare_outrights(live_dir, tmp, comps)
        live_r = pd.read_csv(live_dir / 'ratings.csv')[['team', 'elo', 'last_match', 'last_tournament']]
        shadow_r = pd.read_csv(tmp / 'ratings.csv')[['team', 'elo']]
    ratings = live_r.merge(shadow_r, on='team', suffixes=('_live', '_shadow'))
    ratings['diff'] = ratings['elo_shadow'] - ratings['elo_live']
    ratings = ratings[['team', 'last_tournament', 'last_match', 'elo_live', 'elo_shadow', 'diff']]

    log_path = out / 'log.csv'
    logged = update_log(_read(log_path), prices, run)
    results = load_results(cfg)
    scores = score(logged, results.assign(competition=competition_of(cfg, results)))

    prices.to_csv(out / 'prices.csv', index=False)
    outrights.to_csv(out / 'outrights.csv', index=False)
    ratings.to_csv(out / 'ratings.csv', index=False)
    logged.to_csv(log_path, index=False)
    scores.to_csv(out / 'score.csv', index=False)

    by_div = division_means(ratings, live_dir, cfg)
    last = pd.to_datetime(ratings['last_match'])
    season = ratings[last >= last.max() - pd.Timedelta(days=365)]                    # clubs seen in the last year
    moved = season.reindex(season['diff'].abs().sort_values(ascending=False).index).head(10)
    big = prices.reindex(prices['prob1_diff'].abs().sort_values(ascending=False).index).head(10)
    big = big[KEY + ['odds1_live', 'oddsX_live', 'odds2_live', 'odds1_shadow', 'oddsX_shadow', 'odds2_shadow', 'prob1_diff']]
    gaps = (prices.assign(gap=prices['prob1_diff'].abs()).groupby('competition')['gap']
            .agg(['size', 'mean', 'max']).round(3).reset_index()
            .rename(columns={'size': 'fixtures', 'mean': 'average change in home-win probability', 'max': 'largest'}))
    names = {'elo': 'plain Elo', 'hierarchical': 'ratings with uncertainty'}
    live = cfg.get('elo', {}).get('engine', 'elo')
    text = (f"# Comparison: {names.get(live, live)} v {names.get(engine, engine)}\n\n"
            f"There are two ways to rate the clubs ([step 3](../../../docs/PIPELINE.md#3-rate-every-club)). The published odds "
            f"use **{names.get(live, live)}**, called \"live\" here. This page prices the same matches with "
            f"**{names.get(engine, engine)}**, called \"shadow\", to see which forecasts better. "
            f"It doesn't affect the published odds. Run {run} UTC.\n\n"
            f"## Score so far\n\nEach method's last forecast from before the day of the match. The score is log loss on the "
            f"90-minute home/draw/away result: lower is better, so a negative change means the shadow was better. A change "
            f"smaller than twice its standard error (se) could be chance.\n\n{_table(scores) if len(scores) else 'No logged match has been played yet.' + chr(10)}\n"
            f"## Price differences, unplayed fixtures\n\n{_table(gaps)}\nLargest:\n\n{_table(big)}\n"
            f"## Ratings\n\nAverage by league (this season's clubs):\n\n{_table(by_div)}\n"
            f"Largest differences:\n\n{_table(moved)}")
    if (out / 'log_elo_live.csv').exists():
        text += ("\n## Earlier log\n\n`log_elo_live.csv` holds the forecasts from October to 24 December 2026, when plain Elo set the "
                 "published odds: there \"live\" is plain Elo and \"shadow\" the ratings with uncertainty.\n")
    (out / 'README.md').write_text(text, encoding='utf-8', newline='\n')
    log(f"Shadow run ({engine}): {len(prices)} fixtures compared, {int(scores['matches'].iloc[0]) if len(scores) else 0} "
        f"logged matches scored -> {out}")
    return out
