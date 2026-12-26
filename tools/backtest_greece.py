"""
Walk-forward backtests of model settings on the Greek data (1X2 log loss on 90-minute results).

    python tools/backtest_greece.py

Every match is priced only with what was known before it: Elo ratings are pre-match by construction,
HFA and draw rates come from earlier matches of the same tournament, and the draw calibration is
refitted at each season start on earlier matches. Scores are league matches (SL1, SL2, Gamma) since
2019-20; "+/-" is the paired standard error of the change. Sections 5 and 8 run on any country and live in
tools/backtest.py (`python tools/backtest.py <country> stakes|scale`); this file adds the Greek-only ones.

1. Price parameters: history (all earlier matches) v shrink (this season blended with earlier
   seasons counting as `prior` matches).
7. HFA recency: price HFA from exponentially weighted earlier matches (half-life in matches) v history and
   shrink, and the Elo HFA used for SL1 *updates*. Run alone with `python tools/backtest_greece.py hfa`.
2. Draws: league_rate (Davidson level-teams draw rate = league draw rate) v calibrated.
3. Elo HFA used for *updates* in the early cup rounds (CUP QUAL, CUP, CUP LP): raw ratio v fixed values.
4. Elo K for SL2/Gamma: steady K v a season-start boost (`season_boost`), by part of the season.
5. Stakes: do sides with nothing left to play for underperform their Elo late in the season?
   SL2/Gamma from the live group table; SL1 in its play-off phase (config `backtest.stakes`).
   Run alone: `python tools/backtest_greece.py stakes` (= `python tools/backtest.py greece stakes`).
6. Divisions: are they placed right against each other? Cup ties between divisions and the first
   matches of promoted/relegated clubs (league log loss can't see a whole division set too high).
8. Davidson scale per league (`prediction_params.scale`), for both rating engines: log loss by scale and
   each season's best. Review once a season: `python tools/backtest_greece.py scale`.
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
import backtest  # noqa: E402
backtest.load('greece')
from backtest import (FROM_SEASON, LEAGUES, _outcome, cfg, elo_history, league_losses, log_loss,  # noqa: E402
                      pct, per_league, results, scale_section, season_fractions, short, stakes_section, stats)
from soccermodel.params import fit_hfa_draw  # noqa: E402
from soccermodel.poisson import davidson, nu_from_draw_rate  # noqa: E402

LOWER = ['SL2', 'GAMMA']
EARLY_CUP = ['CUP QUAL', 'CUP', 'CUP LP']
PREVIOUS_K = {'SL2': {'k': 30, 'season_boost': None}, 'GAMMA': {'k': 30, 'season_boost': None}}


def cup_losses(hist: pd.DataFrame):
    g = hist[hist['tournament'].isin(EARLY_CUP) & (hist['season'] >= FROM_SEASON)]
    d = (g['home_elo'] - g['away_elo']).values
    hfa, draw = fit_hfa_draw(d, g['hg_90'], g['ag_90'])
    p1, px, p2 = davidson(d + hfa, nu_from_draw_rate(draw))
    return log_loss(p1, px, p2, _outcome(g)), hfa


# --------------------------------------------------------------------------------------------------
# Rating moves and division placement (Greek tiers and cup labels)
# --------------------------------------------------------------------------------------------------
def rating_moves(hist: pd.DataFrame) -> pd.DataFrame:
    """|rating change| of each side in each SL2/Gamma match (its next pre-match rating minus this one)."""
    long = pd.concat([hist[['tournament', 'season', 'home', 'home_elo']].set_axis(['tournament', 'season', 'team', 'elo'], axis=1)
                      .assign(i=hist.index, side=0),
                      hist[['tournament', 'season', 'away', 'away_elo']].set_axis(['tournament', 'season', 'team', 'elo'], axis=1)
                      .assign(i=hist.index, side=1)]).sort_values(['i', 'side'], kind='stable')
    long['move'] = (long.groupby('team')['elo'].shift(-1) - long['elo']).abs()
    return long[long['tournament'].isin(LOWER)].dropna(subset=['move'])


TIER = {'SL1': 1, 'SL2': 2, 'FL': 2, 'GAMMA': 3}


def _tiers() -> dict:
    lg = results[results['tournament'].isin(TIER)]
    long = pd.concat([lg[['season', 'home', 'tournament']].set_axis(['season', 'team', 't'], axis=1),
                      lg[['season', 'away', 'tournament']].set_axis(['season', 'team', 't'], axis=1)])
    return long.groupby(['team', 'season'])['t'].agg(lambda x: TIER[x.value_counts().idxmax()]).to_dict()


def division_checks(hist) -> list:
    """(label, n, mean residual, standard error); residual = actual - expected score (win 1, draw 0.5)."""
    tier_of = _tiers()
    rows = []
    g = hist[hist['tournament'].str.startswith('CUP') & (hist['tournament'] != 'CUP F') & (hist['season'] >= FROM_SEASON)]
    th = np.array([tier_of.get((h, s), 0) for h, s in zip(g['home'], g['season'])])
    ta = np.array([tier_of.get((a, s), 0) for a, s in zip(g['away'], g['season'])])
    g, th, ta = g[(th > 0) & (ta > 0)], th[(th > 0) & (ta > 0)], ta[(th > 0) & (ta > 0)]
    d = (g['home_elo'] - g['away_elo']).values
    hfa, draw = fit_hfa_draw(d, g['hg_90'], g['ag_90'])   # each option gets its own venue/draw fit
    p1, px, _ = davidson(d + hfa, nu_from_draw_rate(draw))
    res = np.select([g['hg_90'] > g['ag_90'], g['hg_90'] == g['ag_90']], [1.0, 0.5], 0.0) - (p1 + px / 2)
    for hi, lo, label in ((1, 2, 'cup: SL1 side v SL2 side'), (2, 3, 'cup: SL2 side v Gamma side')):
        r = np.concatenate([res[(th == hi) & (ta == lo)], -res[(th == lo) & (ta == hi)]])
        rows.append((label, len(r), r.mean(), r.std() / np.sqrt(len(r))))
    priced = league_losses(hist)
    p1, px, _ = davidson(priced['diff'].values, priced['nu'].values)
    res = np.select([priced['outcome'] == 0, priced['outcome'] == 1], [1.0, 0.5], 0.0) - (p1 + px / 2)
    seasons = sorted(results['season'].unique())
    prev = dict(zip(seasons[1:], seasons[:-1]))
    count, moved = defaultdict(int), defaultdict(list)
    for k, (t, s, h, a) in enumerate(zip(priced['tournament'], priced['season'], priced['home'], priced['away'])):
        for team, sign in ((h, 1), (a, -1)):
            now, before = tier_of.get((team, s)), tier_of.get((team, prev.get(s)))
            if now is None or before is None or now == before:
                continue
            count[(team, s)] += 1
            if count[(team, s)] <= 10:
                moved[('promoted into ' if now < before else 'relegated into ') + t].append(sign * res[k])
    for label in ('promoted into SL1', 'relegated into SL2', 'promoted into SL2', 'relegated into GAMMA'):
        r = np.array(moved[label])
        rows.append((label + ' (first 10)', len(r), r.mean(), r.std() / np.sqrt(len(r))))
    return rows


def hfa_recency(hist):
    print("7. HFA recency (draw model: calibrated)")
    base = league_losses(hist, 'history')
    sl1 = base.tournament == 'SL1'
    start = lambda df, t: '  '.join(f"{k} {v:.0f}" for k, v in df[df.tournament == t].groupby('season')['hfa'].first().items())
    print(f"   {len(base)} league matches since {FROM_SEASON}; price HFA at each season start")
    print(f"   {'history (current)':22s} {'':>18s}   SL1: {start(base, 'SL1')}")
    options = [('shrink, prior 300', dict(method='shrink', prior=300))]
    options += [(f'half-life {h}', dict(halflife=h)) for h in (240, 480, 960, 1920)]
    for label, kw in options:
        df = league_losses(hist, **kw)
        print(f"   {label:22s} {pct(df.loss, base.loss):>18s}   {per_league(df, base)}")
        print(f"   {'':22s} {'':>18s}   SL1: {start(df, 'SL1')}")
        print(f"   {'':22s} {'':>18s}   SL1 by season (x1000): "
              + '  '.join(f"{k} {1000 * v:+.1f}" for k, v in
                          pd.Series((df.loss - base.loss)[sl1].values, index=df.season[sl1]).groupby(level=0).mean().items()))
    print(f"\n   Elo HFA for SL1 updates (auto = all matches: {float(stats.loc['SL1', 'hfa_elo']):.1f}), priced with"
          f" history | half-life 960; v auto + history")
    for value in (70, 60, 50, 40):
        h = elo_history({'SL1': {'hfa': value}})
        a, b = league_losses(h, 'history'), league_losses(h, halflife=960)
        print(f"   {'fixed ' + str(value):22s} {pct(a.loss, base.loss):>18s} {per_league(a, base)} | "
              f"{pct(b.loss, base.loss):>18s} {per_league(b, base)}")


if __name__ == '__main__':
    np.seterr(divide='ignore', invalid='ignore')   # shares are 0 before a tournament's first matches
    hist = elo_history()
    if 'hfa' in sys.argv[1:]:
        hfa_recency(hist)
        sys.exit()
    if 'stakes' in sys.argv[1:]:
        stakes_section(hist)
        sys.exit()
    if 'scale' in sys.argv[1:]:
        scale_section()
        sys.exit()

    print("1. Price parameters (draw model: calibrated)")
    base = league_losses(hist, 'history')
    print(f"   {len(base)} league matches since {FROM_SEASON} "
          f"({', '.join(f'{t} {(base.tournament == t).sum()}' for t in LEAGUES)}); actual draws {base.draw.mean():.1%}")
    print(f"   {'history (current)':22s} log loss {base.loss.mean():.5f}")
    for prior in (50, 150, 300, 600, 1200):
        s = league_losses(hist, 'shrink', prior)
        print(f"   {'shrink, prior ' + str(prior):22s} {pct(s.loss, base.loss):>18s}   {per_league(s, base)}")
        if prior == 150:
            sl1 = s.tournament == 'SL1'
            by = pd.DataFrame({'season': s.season[sl1], 'd': (s.loss - base.loss)[sl1]}).groupby('season')['d']
            print('      SL1 by season (log loss change, x1000):',
                  '  '.join(f"{k} {1000 * v:+.1f}" for k, v in by.mean().items()))

    print("\n2. Draw model (price parameters: history)")
    lr = league_losses(hist, 'history', draw_model='league_rate')
    for name, df in (('league rate', lr), ('league rate + 0.015', league_losses(hist, 'history', draw_model='bump', bump=0.015)),
                     ('calibrated (current)', base)):
        print(f"   {name:22s} {pct(df.loss, lr.loss):>18s}   predicted draws {df.pred_draw.mean():.1%}   {per_league(df, lr)}")

    print("\n3. Elo HFA for early cup rounds (Elo updates only)")
    print(f"   raw ratios now: { {t: round(float(stats.loc[t, 'hfa_elo']), 1) for t in EARLY_CUP} }")
    cup0, fit0 = cup_losses(hist)
    print(f"   {len(cup0)} early cup matches since {FROM_SEASON}")
    print(f"   {'option':14s} {'league matches':>19s} {'early cup':>19s}   fitted cup HFA")
    print(f"   {'auto (current)':14s} {'':>19s} {'':>19s}   {fit0:6.1f}")
    for value in (-60, 0, 30, 60, 100):
        h = elo_history({t: {'hfa': value} for t in EARLY_CUP})
        cup, fit = cup_losses(h)
        print(f"   {'fixed ' + str(value):14s} {pct(league_losses(h).loss, base.loss):>19s} {pct(cup, cup0):>19s}   {fit:6.1f}")

    print("\n4. Elo K for SL2/Gamma (v the steady K 30 in the config)")
    prev = league_losses(elo_history(PREVIOUS_K))
    split = prev.season < '2023-24'
    fr = season_fractions(hist, LOWER)                        # position in the season doesn't depend on K
    third = {}
    for (d, h_, a_, f1, f2) in fr[['date', 'home', 'away', 'fh', 'fa']].itertuples(index=False):
        third[(d, h_, a_)] = min(int(3 * min(f1, f2)), 2)  # a match's third: the earlier side's position
    key = list(zip(prev.date, prev.home, prev.away))
    part = np.array([third.get(k, -1) for k in key])
    done = (prev.season < cfg['season']).values
    lower = prev.tournament.isin(LOWER).values
    print(f"   {'K (SL2/Gamma)':30s} {'all':>8s} {'2019-23':>8s} {'2023-27':>8s} | SL1      SL2      Gamma   "
          f"| SL2+Gamma by third of season     | avg move, 1st half / 2nd half")
    options = [('steady 30 (current)', PREVIOUS_K)]
    options += [(f'steady {k}', {t: {'k': k, 'season_boost': None} for t in LOWER}) for k in (45, 60, 80)]
    options += [('45, x2 for first half', {t: {'k': 45, 'season_boost': {'k_mult': 2, 'share': 0.5}} for t in LOWER}),
                ('30, x2 for first half', {t: {'k': 30, 'season_boost': {'k_mult': 2, 'share': 0.5}} for t in LOWER}),
                ('  + SL1 30, x2 for first half', {t: {'k': 30, 'season_boost': {'k_mult': 2, 'share': 0.5}}
                                                   for t in LOWER + ['SL1']})]
    for label, over in options:
        h = elo_history(over)
        lg = league_losses(h)
        mv = rating_moves(h)
        fr_h = season_fractions(h, LOWER)
        side_frac = pd.concat([fr_h[['fh']].rename(columns={'fh': 'f'}).assign(i=fr_h.index, side=0),
                               fr_h[['fa']].rename(columns={'fa': 'f'}).assign(i=fr_h.index, side=1)])
        mv = mv.merge(side_frac, on=['i', 'side'])
        mv = mv[mv.season >= FROM_SEASON]
        thirds = '  '.join(short(lg.loss[(part == p) & lower & done], prev.loss[(part == p) & lower & done]).rjust(8)
                           for p in range(3))
        print(f"   {label:30s} {short(lg.loss, prev.loss):>8s} {short(lg.loss[split], prev.loss[split]):>8s} "
              f"{short(lg.loss[~split], prev.loss[~split]):>8s} | {per_league(lg, prev).replace('SL1 ', '').replace('SL2 ', '').replace('GAMMA ', '')} "
              f"| {thirds} | {mv[mv.f < 0.5].move.mean():5.1f} / {mv[mv.f >= 0.5].move.mean():5.1f}")

    print()
    stakes_section(hist)

    print("\n6. Divisions: actual - expected score for the side named first (0.07 is about 50 Elo)")
    for label, over in (('steady 30 (current)', {}),
                        ('45, x2 for first half', {t: {'k': 45, 'season_boost': {'k_mult': 2, 'share': 0.5}} for t in LOWER}),
                        ('30, x2 for first half', {t: {'k': 30, 'season_boost': {'k_mult': 2, 'share': 0.5}} for t in LOWER})):
        print(f"   {label}")
        for name, n, m, se in division_checks(elo_history(over)):
            print(f"      {name:32s} n={n:4d}  {m:+.3f} +/- {se:.3f}")

    print()
    hfa_recency(hist)
