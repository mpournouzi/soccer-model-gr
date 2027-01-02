"""
Odds shadow: live prices corrected by what the closing odds said about each club in its EARLIER matches
(`python -m soccermodel odds-shadow greece [--download]`, after `update`). Nothing from the match being priced
is used, and the published outputs are not touched.

    gap of a played match = market logit - model logit            (logit = ln(prob1 / prob2))
    club state            = Elo on those gaps: after each match both clubs move by k x (gap - expected gap)
    shadow price          = live price moved by tilt x (state home - state away), on the logit

More prices are compared with the live one, the first two with the config's `draw:` block, the last with `goals_draw: true`:

    draw price            = live price with the draw's relative weight x exp(weight x (level - slope x min(|gap|, cap) / 100)),
                            gap = the live price's own rating gap, home advantage included: more draws in even
                            matches, fewer in one-sided ones, no further cut beyond the cap
    both                  = the draw price, then the shadow's move
    goals price           = live price with the draw a Poisson goals model gives at that gap, when total goals rise with
                            the gap as in the over/under prices (goals.fit_totals), scaled so that the average forecast
                            over past matches equals the real draw rate. No setting of its own

The model logit of a played match is its pre-match rating gap with today's scale and home advantage of its league.
The states are rebuilt from the odds file on every run. Backtests: `python tools/backtest.py greece odds` (tilt)
and `python tools/backtest.py greece draws` (level and slope).

Config (`odds_shadow:` in the country's config.yaml):
    league: sl1            league key to shadow-price; its own matches move the states
    k: 0.3                 step of the states
    tilt: 0.8              how much of the state difference goes into the price
    draw: {level, slope, weight, cap}   the draw rule; weight 0.5 = half of the fitted correction
    goals_draw: true       also price the draw from expected goals
    max_age_days: 365      a club without odds for longer than this starts again from 0
    file: odds/SL1.csv     closing odds, under the country folder: season,date,home,away,odds1,oddsX,odds2 (names as in the source)
    url, first_season      football-data.co.uk season file ({season} = 2627 for 2026-27) and the first season to fetch
    columns                closing-odds columns to use, the first set that is there
    names                  source name -> name used here

Everything goes to output/<country>/odds_shadow/:
  README.md   summary: score so far, club states, largest price changes
  prices.csv  every unplayed fixture: probabilities and odds of every price, club states
  states.csv  every club's state (logit; 0.1 is about 17 Elo points) and its last match with odds
  log.csv     the last prices from before the day of each match, kept across runs
  score.csv   1X2 log loss of each correction against the live price on the logged matches
"""

import io
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import odds as odds_mod
from .data import DataError, load_config, load_initial_elo, load_results, match_results
from .elo import ClubEloWeights, run_elo, season_progress
from .hierarchical import run_hierarchical
from .goals import TILT_UPDATE, compute_tilts, fit_totals
from .params import TournamentParams, fit_hfa_draw, recent_goals, scale_spread, tournament_stats
from .pipeline import CACHE_DIR, current_season_lengths
from .poisson import davidson, score_matrix
from .shadow import KEY, PROBS, _read, _table, competition_of, score, update_log

ODDS = ['odds1', 'oddsX', 'odds2']
MARKET = ['mk1', 'mkX', 'mk2']
NAMES = {'shadow': 'past closing odds', 'draw': 'draw rule', 'both': 'both', 'goals': 'draws from goals'}
OVERROUND = (1.0, 1.15)             # a real 1X2 line; outside = broken quote, ignored


# ---------------------------------------------------------------- odds file
def _seasons(first: str, last: str) -> list:
    """'2017-18', ..., '2026-27'"""
    return [f'{y}-{(y + 1) % 100:02d}' for y in range(int(first[:4]), int(last[:4]) + 1)]


def parse_season(raw: bytes, season: str, columns: list) -> pd.DataFrame:
    """One football-data season file -> the rows of our odds file."""
    d = pd.read_csv(io.BytesIO(raw), encoding='utf-8-sig')
    use = next((c for c in columns if set(c) <= set(d.columns)), None)
    if use is None or not {'Date', 'HomeTeam', 'AwayTeam'} <= set(d.columns):
        raise DataError(f"odds of {season}: none of the closing-odds columns {columns} in the file")
    d = d.dropna(subset=['Date', 'HomeTeam', 'AwayTeam', *use])
    date = pd.to_datetime(d['Date'], dayfirst=True, format='mixed').dt.strftime('%Y-%m-%d')
    return pd.DataFrame({'season': season, 'date': date, 'home': d['HomeTeam'].str.strip(), 'away': d['AwayTeam'].str.strip(),
                         **{o: d[c].astype(float) for o, c in zip(ODDS, use)}})


def _fetch(url: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=60).read()


def download(path: Path, oc: dict, season: str, fetch=_fetch, log=print) -> None:
    """Replace this season's rows (every season's, if there is no file yet). A season that comes back shorter is kept."""
    have = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=['season'])
    for s in [season] if path.exists() else _seasons(oc['first_season'], season):
        new = parse_season(fetch(oc['url'].format(season=s[2:4] + s[5:7])), s, oc['columns'])
        old = have[have['season'] == s]
        if len(new) < len(old):
            log(f"WARNING: {s}: {len(new)} matches with odds downloaded, {len(old)} in {path.name}; kept those")
            continue
        parts = [p for p in (have[have['season'] != s], new) if len(p)]
        have = pd.concat(parts, ignore_index=True) if parts else have
        log(f"Odds {s}: {len(new)} matches ({len(new) - len(old):+d})")
    path.parent.mkdir(parents=True, exist_ok=True)
    have.sort_values(['date', 'home'], kind='stable').to_csv(path, index=False, lineterminator='\n')


def load_odds(path: Path, names: dict) -> pd.DataFrame:
    """date, home, away and the market's 1X2 probabilities (margin removed proportionally)."""
    if not path.exists():
        raise DataError(f"no odds file {path}: run odds-shadow with --download")
    o = pd.read_csv(path, parse_dates=['date'])
    inv = 1 / o[ODDS].to_numpy(float)
    total = inv.sum(axis=1)
    out = pd.DataFrame({'date': o['date'], 'home': o['home'].replace(names), 'away': o['away'].replace(names)})
    out[MARKET] = inv / total[:, None]
    ok = (total >= OVERROUND[0]) & (total <= OVERROUND[1])
    return out[ok].sort_values('date', kind='stable').reset_index(drop=True)


def attach_odds(matches: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """matches (date, home, away, ...) with the market columns of the same pairing within a day (NaN if none)."""
    m = matches.reset_index(drop=True).reset_index().sort_values('date', kind='stable')
    m['date'], odds = m['date'].astype('datetime64[ns]'), odds.assign(date=odds['date'].astype('datetime64[ns]'))
    j = pd.merge_asof(m, odds, on='date', by=['home', 'away'], direction='nearest', tolerance=pd.Timedelta(days=1))
    return j.sort_values('index', kind='stable').drop(columns='index').reset_index(drop=True)


# ---------------------------------------------------------------- states and tilt
def club_states(date, home, away, gap, k: float, max_age: int = 365):
    """
    Elo on gaps, matches in date order. Returns (pre-match state(home) - state(away) of every match, {club: state},
    {club: date of its last match with odds}). A NaN gap (no odds) only reads the states.
    """
    state, last = {}, {}
    age = pd.Timedelta(days=max_age)
    now = lambda t, d: state[t] if t in state and d - last[t] <= age else 0.0
    feature = np.zeros(len(home))
    for i, (d, h, a) in enumerate(zip(pd.to_datetime(pd.Series(date)), home, away)):
        sh, sa = now(h, d), now(a, d)
        feature[i] = sh - sa
        if not np.isnan(gap[i]):
            e = gap[i] - feature[i]
            state[h], state[a] = sh + k * e, sa - k * e
            last[h] = last[a] = d
    return feature, state, last


def tilted(p1, px, p2, shift):
    """Move `shift` (logit) from the away win to the home win, the draw keeping its relative weight."""
    a, b = p1 * np.exp(shift / 2), p2 * np.exp(-shift / 2)
    total = a + px + b
    return a / total, px / total, b / total


def draw_ruled(p1, px, p2, level: float, slope: float, weight: float = 1.0, cap: float = np.inf):
    """Draws by how even the match is (module docstring); the home and away wins keep their ratio."""
    gap = np.minimum(np.abs(400 * np.log10(p1 / p2)), cap)
    draw = px * np.exp(weight * (level - slope * gap / 100))
    total = p1 + draw + p2
    return p1 / total, draw / total, p2 / total


class GoalDraws:
    """
    Draws as a Poisson goals model has them. At a rating gap g (home advantage included) total goals are
    average x exp(level + rise x g / 100), shared so that home and away wins keep the ratio the gap gives them; the
    draw's weight nu(g) = draw / sqrt(home win x away win) comes from the scores, times one factor for every match.
    """
    GAPS = np.arange(0, 801, 25)

    def __init__(self, average: float, level: float, rise: float):
        self.rise, self.factor = rise, 1.0
        self.curve = np.array([self._nu(g, average * np.exp(level + rise * g / 100)) for g in self.GAPS])

    @staticmethod
    def _nu(gap: float, total: float) -> float:
        def outcome(edge):                                   # edge: the favourite's lead in expected goals, share of the total
            m = score_matrix(total * (1 + edge) / 2, total * (1 - edge) / 2)
            return np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()
        edge = brentq(lambda e: 400 * np.log10(outcome(e)[0] / outcome(e)[2]) - gap, 0, 0.9999) if gap else 0.0
        win, draw, loss = outcome(edge)
        return draw / np.sqrt(win * loss)

    def nu(self, gap):
        return self.factor * np.interp(np.abs(gap), self.GAPS, self.curve)

    @classmethod
    def fit(cls, gap, drawn, tilt_product, goals, halflife: float = None) -> 'GoalDraws':
        """From a league's past matches in date order: rating gaps incl. home advantage, draws (0/1), goals."""
        goals = pd.Series(np.asarray(goals, float))
        if halflife:
            *average, now = recent_goals(goals, float(halflife))
        else:
            average = now = goals.mean()
        f = fit_totals(gap, tilt_product, average, goals)
        model, real = cls(now, f['level'], f['gap']), np.mean(drawn)

        def miss(factor):
            model.factor = factor
            return davidson(gap, model.nu(gap))[1].mean() - real
        model.factor = brentq(miss, 0.1, 10)
        return model

    def price(self, p1, px, p2):
        """The draw from the goals model; the home and away wins keep their ratio."""
        draw = self.nu(400 * np.log10(p1 / p2)) * np.sqrt(p1 * p2)
        total = p1 + draw + p2
        return p1 / total, draw / total, p2 / total


def corrected(live, shift, draw: dict = None, goal_draws: GoalDraws = None) -> dict:
    """{side: (prob1, probX, prob2)} of the live price and its corrections."""
    out = {'live': tuple(live), 'shadow': tilted(*live, shift)}
    if draw:
        out['draw'] = draw_ruled(*live, **draw)
        out['both'] = tilted(*out['draw'], shift)
    if goal_draws:
        out['goals'] = goal_draws.price(*live)
    return out


def model_logit(cfg: dict, results: pd.DataFrame, league: str) -> pd.DataFrame:
    """The league's played matches in date order with the live model's ln(prob1 / prob2), at today's scale and HFA,
    and `tilt_product`, the clubs' goal tilts before the match."""
    lg = cfg['leagues'][league]
    t = lg['tournament']
    params = TournamentParams(cfg, tournament_stats(results, cfg['season'], (cfg.get('prediction_params') or {}).get('hfa_halflife')))
    e = cfg['elo']
    weights = ClubEloWeights(step=int(e.get('lookup_step', 10)), cache_dir=CACHE_DIR, lambda_match=e.get('lambda_match', 'win_prob'))
    lengths = current_season_lengths(cfg, results)
    if e.get('engine', 'elo') == 'hierarchical':
        _, h = run_hierarchical(results, load_initial_elo(cfg), params, weights, cfg['hierarchical'], lengths)
    else:
        _, h = run_elo(results, load_initial_elo(cfg), params, weights, lengths=lengths)
    update = float((cfg.get('total_goals') or {}).get('tilt_update', TILT_UPDATE))
    h = h.assign(tilt_product=compute_tilts(results, params, update, history=True)[1])
    h = h[h['tournament'] == t].sort_values('date', kind='stable').reset_index(drop=True)
    pred = params.prediction(t, lg.get('predict'))
    diff = (h['home_elo'] - h['away_elo']) * scale_spread(pred['scale'], sum(season_progress(h, lengths)) / 2)
    hfa = pred['hfa']
    if t in params.hfa_fitted and 'hfa' not in (lg.get('predict') or {}):
        hfa = fit_hfa_draw(diff, h['hg_90'], h['ag_90'])[0]
    h['logit'] = (diff + hfa) * np.log(10) / 400
    return h


# ---------------------------------------------------------------- run
def side_scores(log: pd.DataFrame, results: pd.DataFrame, sides: list) -> pd.DataFrame:
    """Each correction's log loss against the live price, on the logged matches that have a result (one competition)."""
    out = []
    for side in sides:
        cols = [f'{p}_{side}' for p in PROBS]
        g = log.dropna(subset=cols)
        g = g[KEY + ['last_run'] + [f'{p}_live' for p in PROBS]].join(g[cols].set_axis([f'{p}_shadow' for p in PROBS], axis=1))
        s = score(g, results)
        s = s[s['competition'] != 'all'].drop(columns='competition').rename(columns={'shadow': 'corrected'})
        out.append(s.assign(correction=NAMES[side])[['correction'] + list(s.columns)])
    return pd.concat(out, ignore_index=True)


def market_loss(log: pd.DataFrame, results: pd.DataFrame, odds: pd.DataFrame, sides=('live', 'shadow')) -> dict:
    """Log loss of every price and of the closing odds on the logged matches that have a result, every price and odds."""
    log = log.dropna(subset=[f'{p}_{side}' for side in sides for p in PROBS]) if len(log) else log
    found = match_results(log.assign(date=pd.to_datetime(log['date'])), results, max_days=45) if len(log) else {}
    m = log.loc[list(found)].reset_index(drop=True)
    r = results.loc[list(found.values())].reset_index(drop=True)
    m = attach_odds(pd.concat([m.drop(columns='date'), r[['date', 'hg_90', 'ag_90']]], axis=1), odds) if len(m) else m
    m = m[(m['last_run'].str[:10] < m['date'].dt.strftime('%Y-%m-%d')) & m['mk1'].notna()] if len(m) else m
    if not len(m):
        return {}
    o = np.where(m['hg_90'] > m['ag_90'], 0, np.where(m['hg_90'] < m['ag_90'], 2, 1))
    loss = lambda cols: round(float(-np.log(np.clip(m[cols].to_numpy(float)[np.arange(len(m)), o], 1e-12, None)).mean()), 5)
    return {'matches with odds': len(m), **{NAMES.get(side, side): loss([f'{p}_{side}' for p in PROBS]) for side in sides},
            'closing odds': loss(MARKET)}


def odds_shadow(country_dir: Path, live_dir: Path, fetch: bool = False, log=print) -> Path:
    cfg = load_config(country_dir)
    oc = cfg.get('odds_shadow')
    if not oc:
        raise DataError("config.yaml has no `odds_shadow:` section")
    league, path = oc['league'], cfg['dir'] / oc['file']
    if fetch:
        try:
            download(path, oc, cfg['season'], log=log)
        except Exception as e:          # the shadow still runs on the odds it has
            log(f"WARNING: odds download failed ({e}); using the current file")
    odds = load_odds(path, {**cfg['aliases'], **(oc.get('names') or {})})

    results = load_results(cfg)
    h = attach_odds(model_logit(cfg, results, league), odds)
    unknown = sorted((set(odds['home']) | set(odds['away'])) - set(h['home']) - set(h['away']))
    if unknown:
        log(f"WARNING: clubs in the odds file that aren't in the results (add them to odds_shadow.names): {', '.join(unknown)}")
    missing = h[(h['season'] == cfg['season']) & h['mk1'].isna()]
    if len(missing):
        log(f"{len(missing)} matches of this season have no odds yet, latest {missing['date'].max():%Y-%m-%d}")
    gap = (np.log(h['mk1'] / h['mk2']) - h['logit']).to_numpy(float)
    _, state, last = club_states(h['date'], h['home'], h['away'], gap, float(oc['k']), int(oc['max_age_days']))
    today = results['date'].max()
    state = {t: (v if (today - last[t]).days <= int(oc['max_age_days']) else 0.0) for t, v in state.items()}

    live = _read(live_dir / league / 'predictions.csv')      # no rows: nothing left to play, but the last matches still get scored
    if 'prob1' not in live:
        raise DataError(f"no live predictions in {live_dir / league}: run `update` first")
    lp = [live[c].to_numpy(float) for c in PROBS]
    sh, sa = live['home'].map(state).astype(float).fillna(0.0), live['away'].map(state).astype(float).fillna(0.0)
    prices = live[['date', 'home', 'away']].assign(competition=league)[KEY]
    goal_draws = None
    if oc.get('goals_draw'):
        halflife = ((cfg.get('prediction_params') or {}).get('goals_halflife') or {}).get(cfg['leagues'][league]['tournament'])
        goal_draws = GoalDraws.fit(h['logit'].to_numpy() * 400 / np.log(10), (h['hg_90'] == h['ag_90']).to_numpy(),
                                   h['tilt_product'], h['hg_90'] + h['ag_90'], halflife)
    versions = corrected(lp, float(oc['tilt']) * (sh - sa).to_numpy(), oc.get('draw'), goal_draws)
    sides = [s for s in versions if s != 'live']
    for i, c in enumerate(PROBS):
        for side, p in versions.items():
            prices[f'{c}_{side}'] = np.round(p[i], 4)
    for c, o in zip(PROBS, ODDS):
        prices[f'{o}_live'] = live[o]
        for side in sides:
            prices[f'{o}_{side}'] = odds_mod.price(prices[f'{c}_{side}'], 3, cfg['margins']['three_way'])
    prices['prob1_diff'] = (prices['prob1_shadow'] - prices['prob1_live']).round(4)
    prices['state_home'], prices['state_away'] = sh.round(3), sa.round(3)

    states = pd.DataFrame({'team': list(state), 'state': [round(v, 3) for v in state.values()]})
    states['elo_points'] = (states['state'] * 400 / np.log(10)).round(0).astype(int)
    states['last_odds'] = [last[t].strftime('%Y-%m-%d') for t in state]
    states = states.sort_values(['state', 'team'], ascending=[False, True])

    out = live_dir / 'odds_shadow'
    out.mkdir(parents=True, exist_ok=True)
    run = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')
    logged = update_log(_read(out / 'log.csv'), prices, run, versions)
    own = results.assign(competition=competition_of(cfg, results))
    scores = side_scores(logged, own[own['season'] == cfg['season']], sides)
    against = market_loss(logged, own[(own['competition'] == league) & (own['season'] == cfg['season'])], odds, versions)

    prices.to_csv(out / 'prices.csv', index=False)
    states.to_csv(out / 'states.csv', index=False)
    logged.to_csv(out / 'log.csv', index=False)
    scores.to_csv(out / 'score.csv', index=False)

    playing = set(live['home']) | set(live['away'])
    big = prices.reindex(prices['prob1_diff'].abs().sort_values(ascending=False).index).head(10)
    big = big[KEY[1:] + ['odds1_live', 'oddsX_live', 'odds2_live', 'odds1_shadow', 'oddsX_shadow', 'odds2_shadow', 'prob1_diff']]
    n = int(h['mk1'].notna().sum())
    dc, draws = oc.get('draw'), ''
    if dc:
        d = prices.assign(change=prices['probX_draw'] - prices['probX_live']).sort_values('change', ascending=False, kind='stable')
        d = d.iloc[sorted({*range(len(d))[:4], *range(len(d))[-4:]})]
        d['change'] = d['change'].round(4)
        draws = (f"\n## Draw rule\n\nIn past seasons the live price gave too few draws in even matches and too many in one-sided ones. This correction "
                 f"raises the draw in even matches and lowers it in one-sided ones (level {dc['level']}, slope {dc['slope']}, "
                 f"weight {dc['weight']}" + (f", the same for every gap above {dc['cap']} points" if 'cap' in dc else '') + f"). The largest changes each way:\n\n"
                 f"{_table(d[KEY[1:] + ['probX_live', 'probX_draw', 'change', 'oddsX_live', 'oddsX_draw'] + (['probX_goals', 'oddsX_goals'] if goal_draws else [])])}")
    if goal_draws and len(live):
        draws += (f"\n## Draws from goals\n\nThe draw a goals model gives, with goals rising {100 * (np.exp(goal_draws.rise) - 1):.1f}% per 100 "
                  f"points of rating gap as in the over/under prices. The average over past matches stays at the real draw rate, and there is no setting of its own.\n\n"
                  + _table(pd.DataFrame([{'rating gap': g, 'draw live %': round(100 * float(davidson(g, live_nu)[1]), 1),
                                          'draw from goals %': round(100 * float(davidson(g, goal_draws.nu(g))[1]), 1)}
                                         for live_nu in [float(np.median(lp[1] / np.sqrt(lp[0] * lp[2])))]
                                         for g in (0, 100, 200, 300, 400, 600)])))
    text = (f"# Comparison: live prices v live prices corrected by past closing odds\n\n"
            f"{cfg['leagues'][league]['name']} only. \"Shadow\" (correction \"{NAMES['shadow']}\") moves each live price towards what bookmakers' closing odds said about "
            f"the two clubs in their earlier matches. "
            + ("A draw rule is compared as well, alone and together with it. " if dc else '')
            + ("So is the draw a goals model gives. " if goal_draws else '')
            + f"The published odds aren't affected. Run {run} UTC.\n\n"
            f"Club states from {n:,} matches with closing odds, the latest on {h.loc[h['mk1'].notna(), 'date'].max():%Y-%m-%d} "
            f"(step {oc['k']}, tilt {oc['tilt']}).\n\n"
            f"## Score so far\n\nThe last price from before the day of each match, 1X2 log loss on the 90-minute result: lower is "
            f"better, a negative change means the correction was better than the live price. A change smaller than twice its standard error (se) could be "
            f"chance.\n\n{_table(scores) if len(scores) else 'No logged match has been played yet.' + chr(10)}\n"
            + (f"Against the closing odds:\n\n{_table(pd.DataFrame([against]))}\n" if against else '')
            + f"## Club states\n\nPositive: the market has recently rated the club above the model. `elo_points` is the same in "
            f"Elo points.\n\n{_table(states[states['team'].isin(playing)])}\n"
            f"## Largest price changes from past closing odds, unplayed fixtures\n\n{_table(big)}{draws}")
    (out / 'README.md').write_text(text, encoding='utf-8', newline='\n')
    log(f"Odds shadow ({league}): {len(prices)} fixtures priced, {int(scores['matches'].iloc[0]) if len(scores) else 0} "
        f"logged matches scored -> {out}")
    return out
