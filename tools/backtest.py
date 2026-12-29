"""
Walk-forward backtests that run on any country (90-minute results; 1X2 log loss unless stated).
The hierarchical engine's settings come from the config, so its earlier seasons are in sample.

    python tools/backtest.py greece scale       # Davidson scale per league, for each rating engine
    python tools/backtest.py greece stakes      # do settled sides underperform late in the season?
    python tools/backtest.py greece hfa         # HFA fitted with the rating gaps v the config's
    python tools/backtest.py greece totals      # over/under 2.5: fitted totals v tilts v league average
    python tools/backtest.py greece simulation  # rating error in the season simulations
    python tools/backtest.py greece cup         # cup prices: home club's league v values per round
    python tools/backtest.py greece goals       # attack/defence goals model blended into the 1X2 prices
    python tools/backtest.py greece odds        # prices corrected by earlier closing odds (needs the odds file)
    python tools/backtest.py greece draws       # draws that depend on how even the match is

The country is a folder under data/ or a path to one. Every match is priced only with what was known
before it: ratings are pre-match by construction, HFA and draw rates come from earlier matches of the
same tournament, and the draw calibration is refitted at each season start on earlier matches.

Settings come from the country's config: the leagues are its `leagues` (their `tournament`), and an
optional `backtest:` block sets
  from_season   first season scored (default: the seventh-latest season)
  stakes        {zones: [...], split: [...]}: the stakes proxy per league. `zones` (default for every
                league): from the live table before each match, a side is settled when it can't reach the
                top zone or be caught by the bottom one. `split`: leagues with a play-off phase after a
                double round robin; a side is settled when every final position it can still reach has
                the same stakes.
"""

import copy
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from soccermodel.attack_defence import blend, walk_forward  # noqa: E402
from soccermodel.data import load_config, load_initial_elo, load_results  # noqa: E402
from soccermodel.elo import ClubEloWeights, run_elo, season_progress  # noqa: E402
from soccermodel.goals import compute_tilts, fit_totals  # noqa: E402
from soccermodel.hierarchical import club_tiers, tier_of  # noqa: E402
from soccermodel.params import TournamentParams, check_scale, fit_cup, fit_hfa_draw, host_hfa, recent_goals, scale_spread, tournament_stats  # noqa: E402
from soccermodel.pipeline import CACHE_DIR, current_season_lengths, goals_model  # noqa: E402
from soccermodel.poisson import calibrate_draw_rate, davidson, nu_from_draw_rate, over_prob  # noqa: E402

# Set by load(): the country's config, data and backtest settings.
cfg = results = initial = stats = weights = lengths = None
LEAGUES, FROM_SEASON, STAKES = [], None, {}


def load(country: str):
    """Load a country (folder name under data/, or a path) into the module settings."""
    global cfg, results, initial, stats, weights, lengths, LEAGUES, FROM_SEASON, STAKES
    cdir = Path(country) if Path(country).is_dir() else ROOT / 'data' / country
    cfg = load_config(cdir)
    results = load_results(cfg)
    initial = load_initial_elo(cfg)
    lengths = current_season_lengths(cfg, results)          # the current season isn't over
    stats = tournament_stats(results, cfg['season'])
    weights = ClubEloWeights(step=10, cache_dir=CACHE_DIR, lambda_match=cfg['elo'].get('lambda_match', 'win_prob'))
    LEAGUES = [lg['tournament'] for lg in cfg['leagues'].values()]
    bt = cfg.get('backtest') or {}
    seasons = sorted(results['season'].unique())
    FROM_SEASON = str(bt.get('from_season', seasons[-7]))
    st = bt.get('stakes') or {}
    split = list(st.get('split') or [])
    STAKES = {'zones': list(st.get('zones') or [t for t in LEAGUES if t not in split]), 'split': split}


def elo_history(overrides: dict = None) -> pd.DataFrame:
    """Pre-match ratings for every match; overrides: tournament -> settings replacing the config's."""
    c = copy.deepcopy(cfg)
    for t, settings in (overrides or {}).items():
        c['tournaments'].setdefault(t, {}).update(settings)
    _, hist = run_elo(results, initial, TournamentParams(c, stats), weights)
    return hist


def _outcome(df):
    return np.where(df['hg_90'] > df['ag_90'], 0, np.where(df['hg_90'] < df['ag_90'], 2, 1))


def log_loss(p1, px, p2, outcome) -> np.ndarray:
    p = np.stack([p1, px, p2], axis=1)[np.arange(len(outcome)), outcome]
    return -np.log(np.clip(p, 1e-12, None))


def league_losses(hist: pd.DataFrame, method='history', prior=300, draw_model='calibrated', bump=None, halflife=None,
                  scale=None, hfa_fitted=()):
    """
    Per-match log loss of league matches from FROM_SEASON on. bump: fixed draw-rate addition.
    halflife: HFA from exponentially weighted earlier matches (draw rate stays as `method`); a number, or
    {league: half-life}. scale: {league: Davidson scale, or {start, end}} (default 400), as in
    production: rating differences x 400 / scale, HFA unchanged, draws calibrated on the scaled differences.
    hfa_fitted: leagues whose HFA is fitted with the rating gaps at each season start (fit_hfa_draw).
    """
    out = []
    for t in LEAGUES:
        g = hist[hist['tournament'] == t].reset_index(drop=True)
        fh, fa = season_progress(g, lengths)
        spread = scale_spread(check_scale((scale or {}).get(t, 400)), pd.Series((fh + fa) / 2)) * pd.Series(1.0, g.index)
        hl = halflife.get(t) if isinstance(halflife, dict) else halflife
        hw = (g['hg_90'] > g['ag_90']).astype(float)
        aw = (g['hg_90'] < g['ag_90']).astype(float)
        dr = (g['hg_90'] == g['ag_90']).astype(float)
        before = lambda s: s.cumsum().shift(fill_value=0)       # strictly earlier matches
        c_hw, c_aw, c_dr = before(hw), before(aw), before(dr)
        c_n = pd.Series(np.arange(len(g)), dtype=float)
        first = g.groupby('season').head(1).index
        start = pd.Series(np.nan, index=g.index)
        start.loc[first] = first
        start = start.ffill().astype(int)                         # index of the season's first match
        s_hw, s_aw, s_dr, s_n = (c.values[start] for c in (c_hw, c_aw, c_dr, c_n))
        if method == 'history':
            share_h, share_a, share_d = c_hw / c_n, c_aw / c_n, c_dr / c_n
        else:  # earlier seasons count as `prior` matches, plus this season so far
            w0 = prior / np.maximum(s_n, 1)
            denom = prior + (c_n - s_n)
            share_h = (w0 * s_hw + c_hw - s_hw) / denom
            share_a = (w0 * s_aw + c_aw - s_aw) / denom
            share_d = (w0 * s_dr + c_dr - s_dr) / denom
        if hl:
            share_h, share_a = hw.shift().ewm(halflife=hl).mean(), aw.shift().ewm(halflife=hl).mean()
        hfa = 400 * np.log10(share_h / share_a)
        if t in hfa_fitted:
            fitted = {se: fit_hfa_draw((g['home_elo'] - g['away_elo'])[:i.min()] * spread[:i.min()], g['hg_90'][:i.min()],
                                       g['ag_90'][:i.min()])[0] if i.min() >= 200 else np.nan
                      for se, i in g.groupby('season').groups.items()}
            hfa = g['season'].map(fitted)
        level = share_d.copy()
        if draw_model == 'calibrated':
            bumps = {}
            for season, idx in g.groupby('season').groups.items():  # refit at season start, earlier matches only
                i0 = idx.min()
                past = g.iloc[:i0]
                if len(past) < 200:
                    bumps[season] = np.nan
                    continue
                r0 = (past['hg_90'] == past['ag_90']).mean()
                h0 = fitted[season] if t in hfa_fitted else \
                    400 * np.log10((past['hg_90'] > past['ag_90']).sum() / (past['hg_90'] < past['ag_90']).sum())
                bumps[season] = calibrate_draw_rate((past['home_elo'] - past['away_elo']) * spread.iloc[:i0] + h0, r0) - r0
            level = level + g['season'].map(bumps)
        elif bump is not None:
            level = level + bump
        keep = (g['season'] >= FROM_SEASON) & (s_n >= 200)    # same matches for every option
        g = g[keep]
        diff = ((g['home_elo'] - g['away_elo']) * spread[keep] + hfa[keep]).values
        nu = nu_from_draw_rate(level[keep].values)
        p1, px, p2 = davidson(diff, nu)
        out.append(pd.DataFrame({'tournament': t, 'season': g['season'].values, 'date': g['date'].values,
                                 'hfa': hfa[keep].values,
                                 'home': g['home'].values, 'away': g['away'].values, 'diff': diff, 'nu': nu,
                                 'outcome': _outcome(g), 'loss': log_loss(p1, px, p2, _outcome(g)),
                                 'pred_draw': px, 'draw': (g['hg_90'] == g['ag_90']).values}))
    return pd.concat(out, ignore_index=True)


def pct(loss, base):
    """Relative change in mean log loss, with the paired standard error."""
    d = np.asarray(loss) - np.asarray(base)
    return f"{100 * d.mean() / np.mean(base):+.3f}% (+/-{100 * d.std(ddof=1) / np.sqrt(len(d)) / np.mean(base):.3f})"


def short(loss, base):
    return pct(loss, base).split(' ')[0]


def per_league(df, base):
    return '  '.join(f"{t} {short(df[df.tournament == t]['loss'], base[base.tournament == t]['loss'])}" for t in LEAGUES)


def oos_cuts() -> list:
    """Seasons from which the out-of-sample checks score (each fitted on the seasons before)."""
    return sorted(results['season'].unique())[-6:-2]


# --------------------------------------------------------------------------------------------------
# Davidson scale
# --------------------------------------------------------------------------------------------------
SCALES = [275, 300, 325, 350, 375, 400, 450]


def scale_section():
    """Davidson scale per league for each engine, priced as in production (config HFA half-lives)."""
    from soccermodel.hierarchical import run_hierarchical
    pred = cfg.get('prediction_params') or {}
    current, halflife = pred.get('scale') or {}, pred.get('hfa_halflife') or {}
    print(f"Davidson scale (config: {current or 'all 400'}; HFA half-lives {halflife or 'none'})")
    print(f"   league log loss change v 400, seasons {FROM_SEASON} on; per season: the best scale in the grid")
    engines = {'elo': elo_history()}
    if cfg.get('hierarchical'):
        params = TournamentParams(cfg, tournament_stats(results, cfg['season'], halflife))
        engines['hierarchical'] = run_hierarchical(results, initial, params, weights, cfg['hierarchical'], lengths)[1]
    for name, hist in engines.items():
        print(f"\n   {name} engine" + (' (config parameters: in sample)' if name == 'hierarchical' else ''))
        runs = {sc: league_losses(hist, halflife=halflife, scale={t: sc for t in LEAGUES}) for sc in SCALES}
        base = runs[400]
        width = max(len(t) for t in LEAGUES)
        for t in LEAGUES:
            m = (base.tournament == t).values
            if not m.any():
                continue
            curve = '  '.join(f"{sc} {short(runs[sc].loss[m], base.loss[m])}" for sc in SCALES)
            loss = pd.DataFrame({sc: runs[sc].loss[m].values for sc in SCALES}, index=base.season[m].values)
            by = loss.groupby(level=0).mean()
            best = '  '.join(f"{s[2:]} {by.loc[s].idxmin()}" for s in by.index)
            mine = current.get(t, 400)
            here = league_losses(hist, halflife=halflife, scale={t: mine}) if mine not in SCALES else runs[mine]
            print(f"   {t:{width}s} n={m.sum():5d}  {curve}")
            print(f"   {'':{width}s} config {mine}: {pct(here.loss[m], base.loss[m])} | best by season: {best}")


# --------------------------------------------------------------------------------------------------
# HFA, total goals, simulations: on the live engine's ratings, priced with the config's settings
# --------------------------------------------------------------------------------------------------
def live_settings() -> dict:
    pred = cfg.get('prediction_params') or {}
    return {'halflife': pred.get('hfa_halflife') or {}, 'scale': pred.get('scale') or {}}


def live_history() -> tuple:
    """(pre-match ratings of the live engine, league_losses settings of the config without hfa_fitted)"""
    settings = live_settings()
    if cfg['elo'].get('engine') != 'hierarchical':
        return elo_history(), settings
    from soccermodel.hierarchical import run_hierarchical
    params = TournamentParams(cfg, tournament_stats(results, cfg['season'], settings['halflife']))
    return run_hierarchical(results, initial, params, weights, cfg['hierarchical'], lengths)[1], settings


def live_prices() -> pd.DataFrame:
    """League matches from FROM_SEASON on as the live model prices the next matchday, goals blend included."""
    hist, settings = live_history()
    fitted = (cfg.get('prediction_params') or {}).get('hfa_fitted') or []
    d = league_losses(hist, **settings, hfa_fitted=fitted)
    weights_by_league = (cfg.get('goals_model') or {}).get('blend') or {}
    d['rating_diff'], d['rating_nu'], d['rating_loss'] = d['diff'], d['nu'], d['loss']
    k = d['tournament'].isin(list(weights_by_league))
    if not k.any():
        return d
    g = d[k].join(walk_forward(goals_model(cfg, results, lengths), d[k], cfg['hierarchical']['tiers']))
    for t, m in g.groupby('tournament'):
        d.loc[m.index, 'diff'], d.loc[m.index, 'nu'] = blend(m['diff'], m['nu'], m['goals_diff'], m['goals_nu'],
                                                            weights_by_league[t])
    p = np.stack(davidson(d['diff'].values, d['nu'].values), axis=1)
    d['loss'], d['pred_draw'] = log_loss(*p.T, d['outcome'].values), p[:, 1]
    return d.join(g[['goals_diff', 'goals_nu']])


def _pooled_loss(w, d):
    diff, nu = blend(d['rating_diff'], d['rating_nu'], d['goals_diff'], d['goals_nu'], {'ratings': w[0], 'goals': w[1]})
    return log_loss(*davidson(diff.values, nu.values), d['outcome'].values)


def goals_section(stages=(0.05, 0.1, 0.3, 0.5, 0.7)):
    """1X2 log loss of the blend against the ratings alone: next matchday, then the rest of the season."""
    live = (cfg.get('goals_model') or {}).get('blend') or {}
    default = {'ratings': 0.5, 'goals': 0.5, 'fade': 28}
    cfg.setdefault('goals_model', {})['blend'] = {t: live.get(t, default) for t in LEAGUES}
    prices = live_prices()
    print(f"Goals model blended into 1X2, seasons {FROM_SEASON} on; change v the ratings alone")
    for t in LEAGUES:
        d = prices[prices.tournament == t]
        fit = lambda x: minimize(lambda w: _pooled_loss(w, x).mean(), [0.5, 0.5], method='Nelder-Mead').x
        out = [(te, _pooled_loss(fit(tr), te)) for tr, te in ((d[d.season < s], d[d.season == s]) for s in oos_cuts())
               if len(tr) >= 200 and len(te)]
        print(f"   {t:8s} next matchday: weights fitted on earlier seasons "
              f"{pct(np.concatenate([x for _, x in out]), pd.concat([te.rating_loss for te, _ in out]))}, "
              f"config {pct(d.loss, d.rating_loss)} | best weights ratings {fit(d)[0]:.2f}, goals {fit(d)[1]:.2f}")
    print("\n   Rest of the season priced at a stage of it (finished seasons)")
    hist, settings = live_history()
    priced = priced_matches()
    goals = goals_model(cfg, results, lengths)
    for t in LEAGUES:
        w = cfg['goals_model']['blend'][t]
        for stage in stages:
            rows = []
            for season, g in priced[priced.tournament == t].groupby('season'):
                rest, now = _rest_of_season(g, stage)
                spread = scale_spread(check_scale(settings['scale'].get(t, 400)), stage)
                goals.fit(rest['date'].min(), season)
                e = np.array([goals.edge(h, a, tier_of(cfg['hierarchical']['tiers'], t, season))
                              for h, a in zip(rest['home'], rest['away'])])
                diff = (rest['home'].map(now) - rest['away'].map(now)) * spread + rest['hfa']
                ahead = (rest['date'] - rest['date'].min()).dt.days
                loss = lambda d, nu: log_loss(*davidson(np.asarray(d), np.asarray(nu)), rest['outcome'].values)
                rows.append(pd.DataFrame({
                    'ratings': loss(diff, rest['nu']),
                    'full': loss(*blend(diff, rest['nu'], e[:, 0], e[:, 1], {**w, 'fade': None})),
                    'fade': loss(*blend(diff, rest['nu'], e[:, 0], e[:, 1], w, ahead))}))
            r = pd.concat(rows)
            print(f"   {t:8s} {100 * stage:3.0f}% played: full weight throughout {pct(r.full, r.ratings)}, "
                  f"fading {pct(r.fade, r.ratings)}")


def odds_section(steps=(0.1, 0.2, 0.3, 0.4, 0.5)):
    """The odds shadow's correction (soccermodel/odds_shadow.py), its tilt refitted before each season on earlier ones."""
    global FROM_SEASON
    from scipy.optimize import minimize_scalar
    from soccermodel.odds_shadow import attach_odds, club_states, load_odds, tilted
    oc = cfg['odds_shadow']
    path = cfg['dir'] / oc['file']
    if not path.exists():
        sys.exit(f"No odds file {path}: run `python -m soccermodel odds-shadow {cfg['dir'].name} --download` first")
    scored, FROM_SEASON = FROM_SEASON, oc['first_season']
    d = live_prices()
    FROM_SEASON = scored
    d = d[d['tournament'] == cfg['leagues'][oc['league']]['tournament']].sort_values('date', kind='stable')
    d = attach_odds(d, load_odds(path, {**cfg['aliases'], **(oc.get('names') or {})}))
    p, y = davidson(d['diff'].values, d['nu'].values), d['outcome'].values
    gap = np.log(d['mk1'] / d['mk2']).values - d['diff'].values * np.log(10) / 400
    test = (d['season'] >= FROM_SEASON).values
    print(f"{len(d)} matches from {d['season'].min()}, {np.isfinite(gap).sum()} with closing odds; {test.sum()} scored")
    for k in steps:
        f, _, _ = club_states(d['date'], d['home'], d['away'], gap, k, int(oc['max_age_days']))
        fit = lambda rows: minimize_scalar(lambda b: log_loss(*tilted(*p, b * f), y)[rows].sum(), bounds=(-1, 3), method='bounded').x
        new, tilts = d['loss'].values.copy(), []
        for s in sorted(d.loc[test, 'season'].unique()):
            now = (d['season'] == s).values
            tilts.append(fit((d['season'] < s).values))
            new[now] = log_loss(*tilted(*p, tilts[-1] * f), y)[now]
        fixed = log_loss(*tilted(*p, float(oc['tilt']) * f), y)
        seasons = [f"{s} {100 * (new[i].mean() / d['loss'].values[i].mean() - 1):+.1f}" for s, i in d[test].groupby('season').indices.items()
                   for i in [np.flatnonzero(test)[i]]]
        print(f"   k {k}: {pct(new[test], d['loss'].values[test])} | config tilt {pct(fixed[test], d['loss'].values[test])} | tilt per season "
              f"{' '.join(f'{b:.2f}' for b in tilts)}, now {fit(np.ones(len(d), bool)):.2f} | {', '.join(seasons)}")
    has = test & np.isfinite(gap)
    book = log_loss(d['mk1'].values, d['mkX'].values, d['mk2'].values, y)
    print(f"   closing odds themselves: {pct(book[has], d['loss'].values[has])}")


def _fit_draws(p, y, cap=np.inf) -> np.ndarray:
    """(level, slope) of the draw rule (soccermodel/odds_shadow.py, at full weight) that fit these matches best."""
    from soccermodel.odds_shadow import draw_ruled
    return minimize(lambda x: log_loss(*draw_ruled(*p, *x, cap=cap), y).sum(), [0.0, 0.0], method='Nelder-Mead').x


def draws_section(weights_tried=(0.25, 0.5, 0.75, 1.0)):
    """The draw rule per league, level and slope refitted before each season on earlier ones. As in a live run, home
    advantage and nu are those of the day for all past matches: only then do the fitted values suit the config, and
    leave the average draw forecast at the real rate. The config's cap is used for every league.
    Ratings only: Gamma's goals model isn't included."""
    from soccermodel.odds_shadow import GoalDraws, attach_odds, club_states, draw_ruled, load_odds, tilted
    oc = cfg.get('odds_shadow') or {}
    hist, settings = live_history()
    params = TournamentParams(cfg, tournament_stats(results, cfg['season'], settings['halflife']))
    update = float((cfg.get('total_goals') or {}).get('tilt_update', 0.04))
    hist = hist.assign(tilt_product=compute_tilts(results, params, update, history=True)[1])
    goals_halflife = (cfg.get('prediction_params') or {}).get('goals_halflife') or {}
    cap = float((oc.get('draw') or {}).get('cap', np.inf))
    for t in LEAGUES:
        d = hist[hist['tournament'] == t].sort_values('date', kind='stable').reset_index(drop=True)
        spread = scale_spread(check_scale(settings['scale'].get(t, 400)), sum(season_progress(d, lengths)) / 2)
        gaps, y, season = ((d['home_elo'] - d['away_elo']) * spread).values, _outcome(d), d['season'].values

        def price(past, rows):
            """Live-style prices of `rows` with the home advantage and nu known after `past`: probabilities, Elo gaps."""
            if t in ((cfg.get('prediction_params') or {}).get('hfa_fitted') or []):
                hfa = fit_hfa_draw(gaps[past], d['hg_90'][past], d['ag_90'][past])[0]
            else:
                share = lambda o: (lambda x: x.ewm(halflife=settings['halflife'][t]).mean().iloc[-1] if t in settings['halflife']
                                   else x.mean())(pd.Series((y[past] == o).astype(float)))
                hfa = 400 * np.log10(share(0) / share(2))
            nu = nu_from_draw_rate(calibrate_draw_rate(gaps[past] + hfa, (y[past] == 1).mean()))
            return np.stack(davidson(gaps[rows] + hfa, nu)), gaps[rows] + hfa

        seasons = [s for s in sorted(set(season)) if s >= FROM_SEASON and (season < s).sum() >= 300]
        test, every = np.isin(season, seasons), np.ones(len(d), bool)
        p, d['diff'] = price(every, every)                       # replaced season by season where scored
        now, average = _fit_draws(p, y, cap), p[1].mean()
        ruled_average = draw_ruled(*p, *now, 0.5, cap)[1].mean()
        mine = oc.get('draw') if oc.get('league') and t == cfg['leagues'][oc['league']]['tournament'] else None
        config_average = f"with the config's rule {draw_ruled(*p, **mine)[1].mean():.4f}, " if mine else ''
        fits, by_goals, rises = {}, p.copy(), []
        for s in seasons:
            past, i = season < s, season == s
            before, before_gap = price(past, past)
            fits[s] = _fit_draws(before, y[past], cap)
            p[:, i], d.loc[i, 'diff'] = price(past, i)
            model = GoalDraws.fit(before_gap, y[past] == 1, d['tilt_product'][past], (d['hg_90'] + d['ag_90'])[past], goals_halflife.get(t))
            by_goals[:, i] = model.price(*p[:, i])
            rises.append(model.rise)
        base = log_loss(*p, y)
        print(f"{t}: {test.sum()} matches scored; slope per season {' '.join(f'{fits[s][1]:.2f}' for s in seasons)}, "
              f"now level {now[0]:.2f} slope {now[1]:.3f}")
        print(f"   average draw forecast, all past matches: live {average:.4f}, with the rule at weight 0.5 {ruled_average:.4f}, "
              f"{config_average}real {(y == 1).mean():.4f}")
        ruled = {}
        for w in weights_tried:
            q = p.copy()
            for s in seasons:
                i = season == s
                q[:, i] = draw_ruled(*p[:, i], *fits[s], w, cap)
            ruled[w], loss = q, log_loss(*q, y)
            by = ', '.join(f"{s} {100 * (loss[season == s].mean() / base[season == s].mean() - 1):+.1f}" for s in seasons)
            print(f"   weight {w}: {pct(loss[test], base[test])} | {by}")
        loss = log_loss(*by_goals, y)
        by = ', '.join(f"{s} {100 * (loss[season == s].mean() / base[season == s].mean() - 1):+.1f}" for s in seasons)
        print(f"   draws from goals (rise per 100 points {' '.join(f'{r:.3f}' for r in rises)}): {pct(loss[test], base[test])} | {by}")
        print(f"   draw rule at weight 0.5 v draws from goals: {pct(log_loss(*ruled[0.5], y)[test], loss[test])}")
        path = cfg['dir'] / oc.get('file', '-')
        if oc.get('draw') and t == cfg['leagues'][oc['league']]['tournament'] and path.exists():
            m = attach_odds(d, load_odds(path, {**cfg['aliases'], **(oc.get('names') or {})}))
            gap = np.log(m['mk1'] / m['mk2']).values - d['diff'].values * np.log(10) / 400
            f, _, _ = club_states(d['date'], d['home'], d['away'], gap, float(oc['k']), int(oc['max_age_days']))
            w = float(oc['draw']['weight'])
            for name, q in (('config tilt by past closing odds alone', p), (f'the same with the draw rule at weight {w}', ruled.get(w, p))):
                print(f"   {name}: {pct(log_loss(*tilted(*q, float(oc['tilt']) * f), y)[test], base[test])}")
        bins = pd.qcut(d.loc[test, 'diff'].abs(), 5, labels=['most even', '2', '3', '4', 'most one-sided'])
        table = pd.DataFrame({'live': p[1][test], 'weight 0.5': ruled[0.5][1][test], 'goals': by_goals[1][test], 'real': (y == 1)[test]}).groupby(bins.values, observed=True).mean()
        print('   draw rate by fifth of |rating gap|:  ' + '  '.join(
            f"{k} {r['live']:.3f} -> {r['weight 0.5']:.3f}, goals {r['goals']:.3f} (real {r['real']:.3f})" for k, r in table.iterrows()))


def _cup_split(past, past_hfa, te, labels):
    """(home advantage, draw rate) fitted on the cup's own matches, separately for the rounds in `labels` and the
    others, each blended with a fit on the top two leagues that counts as 300 matches."""
    top = past[past.tournament.isin(LEAGUES[:2])]
    fit = lambda g: np.array(fit_hfa_draw(g['home_elo'] - g['away_elo'], g['hg_90'], g['ag_90']))
    anchor, hfa, draw = fit(top), np.zeros(len(te)), np.zeros(len(te))
    for part in (True, False):
        g, k = past_hfa[past_hfa.tournament.isin(labels) == part], te.tournament.isin(labels).values == part
        if k.any():
            hfa[k], draw[k] = (len(g) * fit(g) + 300 * anchor) / (len(g) + 300) if len(g) >= 20 else anchor
    return hfa, draw


def cup_section(min_past=200):
    """1X2 log loss of cup matches (no neutral ones), each season priced with values from the seasons before."""
    global FROM_SEASON
    hist, settings = live_history()
    first, FROM_SEASON = FROM_SEASON, ''
    leagues = league_losses(hist, **settings, hfa_fitted=(cfg.get('prediction_params') or {}).get('hfa_fitted') or [])
    FROM_SEASON = first
    tiers_cfg = cfg['hierarchical']['tiers']
    tiers = club_tiers(results, tiers_cfg, lengths)
    neutral = [t for t, v in cfg['tournaments'].items() if str(v.get('hfa')) == '0']
    scale = float(cfg['cup_params'].get('scale', 400))
    for cup in cfg['cups'].values():
        c = hist[hist.tournament.str.startswith(cup['results_prefix']) & ~hist.tournament.isin(neutral)].copy()
        c['th'], c['ta'] = ([tiers.get(k) or 9 for k in zip(c[s], c['season'])] for s in ('home', 'away'))
        rounds = [r['tournament'] for r in cup['rounds']]
        early = [t for t in c.tournament.unique() if t not in rounds]
        out = []
        for season in sorted(c.season.unique()):
            past, te = c[c.season < season], c[c.season == season]
            # each league's value at its first match of the season; before a league has one, the league above's
            lh, value = {}, None
            for t in LEAGUES:
                v = leagues[(leagues.tournament == t) & (leagues.season == season)]['hfa'].dropna()
                value = float(v.iloc[0]) if len(v) else value
                lh[tier_of(tiers_cfg, t, cfg['season'])] = value
            if len(past) < min_past or None in lh.values():
                continue
            gap, y = (te['home_elo'] - te['away_elo']).values, _outcome(te)
            price = lambda hfa, draw, s: log_loss(*davidson(gap * 400 / s + hfa, nu_from_draw_rate(draw)), y)
            before = hist[hist.season < season]
            row = {'early / late rounds': price(*_cup_split(before, past, te, early), 400),
                   'one value per cup': price(*_cup_split(before, past, te, list(c.tournament.unique())), 400)}
            for s in dict.fromkeys((400.0, scale)):
                f = fit_cup(past, host_hfa(past['th'], lh), s)
                row[f"home club's league, scale {s:.0f}"] = price(host_hfa(te['th'], lh), f['draw_rate'], s)
            out.append(pd.DataFrame(row).assign(season=season, th=te['th'].values, ta=te['ta'].values))
        o = pd.concat(out)
        base, *options = [x for x in o if x not in ('season', 'th', 'ta')]
        print(f"{cup['name']}: seasons {o.season.min()} on, change v separate values for early and late rounds")
        for name, k in (('all matches', o.season > ''), ('both from the top division', (o.th == 1) & (o.ta == 1)),
                        ('same division', o.th == o.ta), ('home club from a higher one', o.th < o.ta),
                        ('home club from a lower one', o.th > o.ta)):
            print(f"   {name} ({k.sum()}, loss {o[k][base].mean():.3f})")
            for x in options:
                print(f"      {x:34s} {pct(o[k][x], o[k][base])}")


def hfa_section():
    hist, settings = live_history()
    base = league_losses(hist, **settings)
    fitted = league_losses(hist, **{**settings, 'halflife': None}, hfa_fitted=LEAGUES)
    print(f"HFA fitted with the rating gaps at each season start v win ratio / half-life, seasons {FROM_SEASON} on")
    for t in LEAGUES:
        m = (base.tournament == t).values
        if m.any():
            print(f"   {t:8s} n={m.sum():5d}  {pct(fitted.loss[m], base.loss[m])} | HFA {base.hfa[m].iloc[-1]:.0f} -> "
                  f"{fitted.hfa[m].iloc[-1]:.0f} (latest)")


def _binary_loss(p, hit):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.where(hit, np.log(p), np.log(1 - p))


def totals_data(halflife: dict = None) -> pd.DataFrame:
    """Over 2.5 log loss per match; the fit is redone at each season start on the league's earlier matches.
    halflife: {league: matches} for the average goals (default: the config's goals_halflife)."""
    if halflife is None:
        halflife = (cfg.get('prediction_params') or {}).get('goals_halflife') or {}
    hist, settings = live_history()
    hist = hist.reset_index(drop=True)
    goals = hist['hg_90'] + hist['ag_90']
    n = hist.groupby('tournament').cumcount()
    before = goals.groupby(hist['tournament']).cumsum() - goals
    hist['average'] = (before / n.where(n >= 30)).fillna(2.5)                    # earlier matches only
    hist['base'] = hist['average']
    for t, h in halflife.items():
        k = hist['tournament'] == t
        hist.loc[k, 'base'] = recent_goals(goals[k], h)[:-1]

    class Average:                                                               # for compute_tilts
        avg_goals = staticmethod(lambda t: float(goals[hist['tournament'] == t].mean()))

    update = float((cfg.get('total_goals') or {}).get('tilt_update', 0.04))
    hist['tilt_old'] = compute_tilts(results, Average, history=True)[1]
    hist['tilt_new'] = compute_tilts(results, Average, update, history=True)[1]
    global FROM_SEASON
    first, FROM_SEASON = FROM_SEASON, ''                                         # earlier seasons are needed for the fit
    fitted = (cfg.get('prediction_params') or {}).get('hfa_fitted') or []
    d = league_losses(hist, **settings, hfa_fitted=fitted).merge(
        hist[['tournament', 'date', 'home', 'away', 'hg_90', 'ag_90', 'average', 'base', 'tilt_old', 'tilt_new']],
        on=['tournament', 'date', 'home', 'away'])
    FROM_SEASON = first
    d['goals'] = d['hg_90'] + d['ag_90']
    rows = []
    for t in LEAGUES:
        g = d[d.tournament == t]
        for season in sorted(g.season.unique()):
            tr, te = g[g.season < season], g[g.season == season]
            if season < FROM_SEASON or len(tr) < 200:
                continue
            f = fit_totals(tr['diff'], tr['tilt_new'], tr['base'], tr['goals'])
            total = te['base'] * np.exp(f['level'] + f['gap'] * te['diff'].abs() / 100) * te['tilt_new'] ** f['tilt']
            hit = (te['goals'] > 2.5).values
            p = {k: np.array([over_prob(x) for x in v]) for k, v in (
                ('average', te['average']), ('tilts', te['average'] * te['tilt_old']), ('fitted', total))}
            rows.append(pd.DataFrame({k: _binary_loss(v, hit) for k, v in p.items()}).assign(
                tournament=t, season=season, p_over=p['fitted'], over=hit, gap=f['gap'], tilt=f['tilt']))
    return pd.concat(rows, ignore_index=True)


def totals_section():
    d = totals_data()
    print(f"Over 2.5 goals: log loss change v the league average, seasons {FROM_SEASON} on")
    for t in LEAGUES:
        r = d[d.tournament == t]
        if len(r):
            f = r.iloc[-1]
            print(f"   {t:8s} n={len(r):5d}  tilts {pct(r.tilts, r.average)}  fitted {pct(r.fitted, r.average)} | "
                  f"latest fit: gap {f['gap']:+.3f} per 100 Elo, tilt exponent {f['tilt']:.2f}")


def _rest_of_season(g: pd.DataFrame, stage: float) -> tuple:
    """(matches from this stage of the season on, each club's rating at that point)"""
    rest, now = g[g.prog >= stage].sort_values('date'), {}
    for r in rest.itertuples():
        now.setdefault(r.home, r.home_elo)
        now.setdefault(r.away, r.away_elo)
    return rest, now


def simulated_points(t: str, sds, stages=(0.05, 0.25, 0.5, 0.75), n_sims=300, priced=None) -> pd.DataFrame:
    """
    Points over the rest of the season, simulated from the ratings at each stage of every finished season of
    league t: per club, stage and rating error (sd), the CRPS and whether the actual points fall in the 80% range.
    """
    settings = live_settings()
    priced = priced_matches() if priced is None else priced
    out = []
    for _, g in priced[priced.tournament == t].groupby('season'):
        for stage in stages:
            rest, now = _rest_of_season(g, stage)
            col = {team: i for i, team in enumerate(now)}
            h, a = rest['home'].map(col).values, rest['away'].map(col).values
            elo = np.array(list(now.values()))
            spread = scale_spread(check_scale(settings['scale'].get(t, 400)), stage)
            rng = np.random.default_rng(1)
            z, u = rng.normal(size=(n_sims, len(elo))), rng.random((n_sims, len(rest)))
            y, k = rest['outcome'].values, np.arange(len(elo))
            actual = np.bincount(h, np.array([3, 1, 0])[y], len(k)) + np.bincount(a, np.array([0, 1, 3])[y], len(k))
            for sd in sds:
                r = elo + z * sd * np.sqrt(1 - stage)
                p1, px, _ = davidson((r[:, h] - r[:, a]) * spread + rest['hfa'].values, rest['nu'].values)
                o = np.where(u < p1, 0, np.where(u < p1 + px, 1, 2))
                pts = np.zeros((n_sims, len(k)))
                for j in range(len(rest)):
                    pts[:, h[j]] += np.array([3, 1, 0])[o[:, j]]
                    pts[:, a[j]] += np.array([0, 1, 3])[o[:, j]]
                x, w = np.sort(pts, axis=0), 2 * np.arange(1, n_sims + 1) - n_sims - 1
                crps = np.abs(pts - actual).mean(axis=0) - (x * w[:, None]).sum(axis=0) / n_sims ** 2
                lo, hi = np.quantile(pts, [0.1, 0.9], axis=0)
                out.append(pd.DataFrame({'stage': stage, 'sd': sd, 'crps': crps, 'in80': (actual >= lo) & (actual <= hi)}))
    return pd.concat(out) if out else pd.DataFrame(columns=['stage', 'sd', 'crps', 'in80'])


def priced_matches() -> pd.DataFrame:
    """League matches of finished seasons with pre-match ratings, prices and season progress."""
    hist, settings = live_history()
    fitted = (cfg.get('prediction_params') or {}).get('hfa_fitted') or []
    priced = league_losses(hist, **settings, hfa_fitted=fitted).merge(
        season_fractions(hist, LEAGUES)[['tournament', 'date', 'home', 'away', 'home_elo', 'away_elo', 'fh', 'fa']],
        on=['tournament', 'date', 'home', 'away'])
    return priced[priced.season < cfg['season']].assign(prog=lambda x: (x.fh + x.fa) / 2)


def simulation_coverage(sds: dict, stages=(0.05, 0.25, 0.5, 0.75)) -> dict:
    """League -> {stage: share of clubs inside the 80% range} at each league's rating error."""
    priced = priced_matches()
    out = {t: simulated_points(t, (sds[t],), stages, priced=priced).groupby('stage')['in80'].mean() for t in LEAGUES}
    return {t: c.to_dict() for t, c in out.items() if len(c)}


def simulation_section(sds=(0, 40, 80, 120, 140, 160, 200, 240)):
    """CRPS (lower is better) relative to no rating error, and how often the actual points fall in the 80% range."""
    priced = priced_matches()
    print(f"Rating error in the season simulations (config: {(cfg.get('simulation') or {}).get('rating_error')}), "
          f"seasons {FROM_SEASON} on\n   {'':8s} CRPS v no error, mean of the stages; then share in the 80% range at "
          "5% / 25% / 50% / 75% of the season")
    for t in LEAGUES:
        out = simulated_points(t, sds, priced=priced)
        if not len(out):
            continue
        m = out.groupby(['sd', 'stage']).mean()
        for sd in sds:
            rel = (m.loc[sd, 'crps'] / m.loc[0, 'crps']).mean() - 1
            print(f"   {t if sd == sds[0] else '':8s} sd {sd:3d}  {100 * rel:+5.1f}%   "
                  + ' / '.join(f'{v:.2f}' for v in m.loc[sd, 'in80']))


# --------------------------------------------------------------------------------------------------
# Stakes: season position of each side, and the two proxies for "nothing left to play for"
# --------------------------------------------------------------------------------------------------
def season_fractions(hist: pd.DataFrame, leagues: list) -> pd.DataFrame:
    """Per league match: each side's (match number + 0.5) / matches in its tournament-season."""
    lg = hist[hist['tournament'].isin(leagues)]
    fh, fa = season_progress(lg, lengths)
    return lg.assign(fh=fh, fa=fa)


def _groups_of(season_matches: pd.DataFrame) -> dict:
    """team -> group id: connected components of first-half pairings."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for h, a, fh, fa in season_matches[['home', 'away', 'fh', 'fa']].itertuples(index=False):
        find(h), find(a)
        if fh < 0.5 and fa < 0.5:
            parent[find(h)] = find(a)
    return {t: find(t) for t in parent}


def stakes_flags(lg: pd.DataFrame, z_top: int, z_bot: int) -> pd.DataFrame:
    """
    Per league match, from the live group table before it: is each side settled, i.e. unable to
    climb into the top `z_top` places and unable to be pushed into the bottom `z_bot`?
    """
    out = []
    for _, m in lg.groupby(['tournament', 'season'], sort=False):
        grp = _groups_of(m)
        length = pd.concat([m['home'], m['away']]).value_counts().to_dict()
        pts, played = defaultdict(int), defaultdict(int)
        members = defaultdict(set)
        for team, g in grp.items():
            members[g].add(team)
        for row in m.itertuples(index=False):
            flags = []
            for team in (row.home, row.away):
                g = members[grp[team]]
                n = len(g)
                if n < z_top + z_bot + 2:
                    flags.append(np.nan)
                    continue
                table = sorted(g, key=lambda x: -pts[x])
                p = table.index(team) + 1
                mx = {x: pts[x] + 3 * (length[x] - played[x]) for x in g}
                below = [x for x in table[p:] if mx[x] >= pts[team]]          # could still overtake it
                top_line, safe_line = table[z_top - 1], table[n - z_bot - 1]
                if p <= z_top:
                    alive = len(below) >= z_top - p + 1
                elif p > n - z_bot:
                    alive = mx[team] >= pts[safe_line]
                else:
                    alive = mx[team] >= pts[top_line] or len(below) >= (n - z_bot + 1) - p
                flags.append(0.0 if alive else 1.0)
            out.append((row.date, row.home, row.away, *flags))
            pts[row.home] += 3 if row.hg > row.ag else (1 if row.hg == row.ag else 0)
            pts[row.away] += 3 if row.ag > row.hg else (1 if row.hg == row.ag else 0)
            played[row.home] += 1
            played[row.away] += 1
    return pd.DataFrame(out, columns=['date', 'home', 'away', 'home_settled', 'away_settled'])


def split_settled_flags(tournament: str, bottom=2, top_classes=5) -> pd.DataFrame:
    """
    Play-off phase after a double round robin (groups = who plays whom after it, ordered by regular-season
    points): a side is settled when every final position it can still reach has the same stakes: 1st to
    `top_classes`th each their own (title, Europe), mid-table, or the bottom `bottom` (relegation).
    Before the split nothing counts as settled, since the points carry over. How points were carried isn't
    in the data, so a side must be settled with the points carried in full and halved.
    """
    def add(pts, r):
        pts[r.home] += 3 if r.hg_90 > r.ag_90 else (1 if r.hg_90 == r.ag_90 else 0)
        pts[r.away] += 3 if r.ag_90 > r.hg_90 else (1 if r.hg_90 == r.ag_90 else 0)

    out = []
    lg = results[(results['tournament'] == tournament) & (results['season'] >= FROM_SEASON)]
    for _, g in lg.groupby('season'):
        rows = list(g.itertuples(index=False))
        teams = sorted(set(g['home']) | set(g['away']))
        n = len(teams)
        stake = {p: p if p <= top_classes else ('relegation' if p > n - bottom else 'mid') for p in range(1, n + 1)}
        played, pts, split = defaultdict(int), defaultdict(int), None
        for i, r in enumerate(rows):
            if played[r.home] >= 2 * (n - 1) and played[r.away] >= 2 * (n - 1):
                split = i
                break
            played[r.home] += 1
            played[r.away] += 1
            add(pts, r)
        if split is None:
            continue
        post = rows[split:]
        parent = {t: t for t in teams}

        def find(x):
            while parent[x] != x:
                x = parent[x]
            return x

        for r in post:
            parent[find(r.home)] = find(r.away)
        groups = defaultdict(list)
        for t in sorted({t for r in post for t in (r.home, r.away)}):
            groups[find(t)].append(t)
        offset, first = {}, 0
        for members in sorted(groups.values(), key=lambda m: -np.mean([pts[t] for t in m])):
            offset.update({t: first for t in members})
            first += len(members)
        left = defaultdict(int)
        for r in post:
            left[r.home] += 1
            left[r.away] += 1
        carried = [{t: pts[t] for t in offset}, {t: int(np.ceil(pts[t] / 2)) for t in offset}]
        for r in post:
            flags = []
            for team in (r.home, r.away):
                mates = [x for x in offset if find(x) == find(team) and x != team]
                settled = True
                for p in carried:
                    best = offset[team] + 1 + sum(p[x] > p[team] + 3 * left[team] for x in mates)
                    worst = offset[team] + 1 + sum(p[x] + 3 * left[x] >= p[team] for x in mates)
                    settled &= stake[best] == stake[min(worst, n)]
                flags.append(1.0 if settled else 0.0)
            out.append((r.date, r.home, r.away, *flags))
            for p in carried:
                add(p, r)
            left[r.home] -= 1
            left[r.away] -= 1
    return pd.DataFrame(out, columns=['date', 'home', 'away', 'home_settled', 'away_settled'])


def _nll(shift, d):
    diff = d['diff'] - shift * d['home_settled'] + shift * d['away_settled']
    p1, px, p2 = davidson(diff.values, d['nu'].values)
    return log_loss(p1, px, p2, d['outcome'].values).sum()


def fit_shift(d) -> tuple:
    """Maximum-likelihood Elo penalty for settled sides, and its standard error."""
    s = float(minimize(lambda x: _nll(x[0], d), [0.0], method='Nelder-Mead').x[0])
    h = 2.0
    curv = (_nll(s + h, d) - 2 * _nll(s, d) + _nll(s - h, d)) / h ** 2
    return s, (1 / np.sqrt(curv) if curv > 0 else np.nan)


def late_matches(hist, z_top, z_bot, late=0.6, leagues=None):
    leagues = leagues or STAKES['zones']
    fr = season_fractions(hist, leagues)
    flags = stakes_flags(fr, z_top, z_bot)
    priced = league_losses(hist)
    priced = priced[priced.tournament.isin(leagues)]
    d = priced.merge(flags, on=['date', 'home', 'away']).merge(fr[['date', 'home', 'away', 'fh', 'fa']],
                                                                on=['date', 'home', 'away'])
    d = d.dropna(subset=['home_settled', 'away_settled'])
    d = d[(d.fh >= late) | (d.fa >= late)].copy()
    d.loc[d.fh < late, 'home_settled'] = 0.0        # only a side in the late part of its season counts
    d.loc[d.fa < late, 'away_settled'] = 0.0
    return d


def _oos(d) -> str:
    out = []
    for cut in oos_cuts():
        st, _ = fit_shift(d[d.season < cut])
        te = d[d.season >= cut]
        out.append(f"{100 * (_nll(st, te) / _nll(0.0, te) - 1):+.2f}%")
    return ' '.join(out)


def stakes_section(hist):
    cuts = '/'.join(c[2:] for c in oos_cuts())
    if STAKES['zones']:
        print(f"Stakes: settled sides late in the season ({'/'.join(STAKES['zones'])}, live table zones, "
              f"seasons {FROM_SEASON} on)")
        for zt, zb in ((2, 3), (3, 3), (1, 2), (1, 3), (1, 4)):
            d = late_matches(hist, zt, zb)
            s, se = fit_shift(d)
            settled = d[(d.home_settled == 1) | (d.away_settled == 1)]
            contend = d[(d.home_settled == 0) & (d.away_settled == 0)]
            print(f"   zones top {zt} / bottom {zb}: {len(d)} late matches, penalty {s:4.0f} +/- {se:.0f} Elo | "
                  f"out of sample from {cuts}: {_oos(d)} | draws settled {settled.draw.mean():.3f} "
                  f"v {settled.pred_draw.mean():.3f}, both in contention {contend.draw.mean():.3f} v {contend.pred_draw.mean():.3f}")
            if len(STAKES['zones']) > 1 and (zt, zb) == (1, 3):
                for t in STAKES['zones']:
                    dt = d[d.tournament == t]
                    st, set_ = fit_shift(dt)
                    n_set = int(((dt.home_settled == 1) | (dt.away_settled == 1)).sum())
                    print(f"      {t}: {len(dt)} late matches, {n_set} with a settled side, penalty {st:4.0f} +/- {set_:.0f}")
    priced = league_losses(hist)
    for t in STAKES['split']:
        p = priced[priced.tournament == t]
        for bottom in (2, 3):
            d = p.merge(split_settled_flags(t, bottom), on=['date', 'home', 'away'])
            if d.empty:
                print(f"   {t}: no play-off phase found after a double round robin")
                break
            s, se = fit_shift(d)
            n_set = int(((d.home_settled == 1) | (d.away_settled == 1)).sum())
            print(f"   {t} play-off phase, relegation = bottom {bottom}: {len(d)} matches, {n_set} with a settled side, "
                  f"penalty {s:4.0f} +/- {se:.0f} Elo | out of sample from {cuts}: {_oos(d)}")


if __name__ == '__main__':
    np.seterr(divide='ignore', invalid='ignore')   # shares are 0 before a tournament's first matches
    args = [a for a in sys.argv[1:]]
    sections = {'scale': scale_section, 'hfa': hfa_section, 'totals': totals_section, 'simulation': simulation_section,
                'goals': goals_section, 'cup': cup_section, 'odds': odds_section, 'draws': draws_section,
                'stakes': lambda: stakes_section(elo_history())}
    if len(args) != 2 or args[1] not in sections:
        sys.exit(__doc__)
    load(args[0])
    print(f"{cfg['name']}: leagues {', '.join(LEAGUES)}; scored from {FROM_SEASON}\n")
    sections[args[1]]()
