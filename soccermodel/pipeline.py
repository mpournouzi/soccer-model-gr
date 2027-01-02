"""The matchday update: data -> parameters -> ratings -> tilts -> match odds -> simulations -> report."""

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import odds as odds_mod
from .attack_defence import AttackDefence, GoalsBlend
from .cup import CupSimulator, PenaltyModel, alive_from_results, bracket_problem, cup_rounds
from .data import (fixture_phase, load_config, load_cup_draw, load_fixture_file, load_initial_elo, load_results, match_results,
                   validate)
from .elo import ClubEloWeights, run_elo, season_lengths, season_progress
from .goals import TILT_UPDATE, GoalSplit, LambdaLookup, MatchModel, compute_tilts, fit_totals
from .hierarchical import club_tiers, run_hierarchical, tier_of
from .league import (DEFAULT_TIEBREAK, PairSampler, check_tiebreak, league_table, market_table, rating_errors, season_outputs,
                     simulate_final_group, simulate_season)
from .params import TournamentParams, fit_cup, fit_hfa_draw, host_hfa, recent_goals, scale_spread, tournament_stats
from .poisson import calibrate_draw_rate, over_prob
from .report import write_report

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / '.cache'
NEXT_WINDOW_DAYS = 6


def _price_matches(preds: pd.DataFrame, margins: dict) -> pd.DataFrame:
    preds = preds.copy()
    preds['over25'] = [over_prob(e1 + e2, 2.5) for e1, e2 in zip(preds['expg1'], preds['expg2'])]
    for col, p in (('odds1', 'prob1'), ('oddsX', 'probX'), ('odds2', 'prob2')):
        preds[col] = odds_mod.price(preds[p], 3, margins['three_way'])
    preds['oddsO25'] = odds_mod.price(preds['over25'], 2, margins['two_way'])
    preds['oddsU25'] = odds_mod.price(1 - preds['over25'], 2, margins['two_way'])
    return preds


def _predict(model: MatchModel, fixtures: pd.DataFrame, neutral_col: str = None, shifts: dict = None) -> pd.DataFrame:
    """shifts: team -> Elo points it loses in these prices (stakes adjustment for settled sides)."""
    shifts = shifts or {}
    rows = []
    for f in fixtures.itertuples(index=False):
        neutral = bool(getattr(f, neutral_col)) if neutral_col else False
        shift = shifts.get(f.away, 0.0) - shifts.get(f.home, 0.0)
        at = {k: getattr(f, k) for k in ('progress', 'days_ahead') if hasattr(f, k)}
        if pd.isna(at.get('days_ahead', 0)):
            at['days_ahead'] = None                          # no (new) date yet
        rows.append({'date': f.date, 'home': f.home, 'away': f.away, 'stakes_shift': shift,
                     **model.predict(f.home, f.away, neutral, shift, **at)})
    cols = ['date', 'home', 'away', 'home_elo', 'away_elo', 'stakes_shift', 'elo_diff_adj', 'home_tilt', 'away_tilt',
            'prob1', 'probX', 'prob2', 'expg1', 'expg2']
    out = pd.DataFrame(rows, columns=cols)
    return out if shifts else out.drop(columns='stakes_shift')


def settled_teams(outrights: pd.DataFrame, progress: dict, stakes: dict) -> list:
    """
    Teams with nothing left to play for: every outright market already decided (each at most
    `decided` or at least 1 - `decided` in the simulations) once they have played `from` of their season.
    """
    decided = 100 * float(stakes.get('decided', 0.01))
    if not 0 <= decided < 50:
        raise ValueError(f"stakes: `decided` is a share of the simulations, such as 0.01, not {stakes['decided']}")
    start = float(stakes.get('from', 0.6))
    pct = [c for c in outrights.columns if c.endswith(' %')]
    done = ((outrights[pct] <= decided) | (outrights[pct] >= 100 - decided)).all(axis=1)
    teams = outrights.loc[done, 'team']
    return sorted(t for t in teams if progress.get(t, 0.0) >= start)


def _outright_prices(market_probs: pd.DataFrame, margin: float) -> pd.DataFrame:
    out = market_probs[['team']].copy()
    for m in market_probs.columns[1:]:
        yes, no = odds_mod.yes_no(market_probs[m], margin)
        out[f'{m} %'] = (100 * market_probs[m]).round(1)
        out[f'{m} Yes'] = yes
        out[f'{m} No'] = no
    return out


def _next_window(preds: pd.DataFrame, latest_result) -> pd.DataFrame:
    """Matches in the next few days, plus any overdue (postponed) ones."""
    dated = preds.dropna(subset=['date'])
    upcoming = dated[dated['date'] > latest_result]
    if upcoming.empty:
        return dated
    start = upcoming['date'].min()
    return dated[dated['date'] <= start + timedelta(days=NEXT_WINDOW_DAYS)]


def _round_preds(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
    for c in ('home_elo', 'away_elo', 'elo_diff_adj'):
        df[c] = df[c].round(0).astype(int)
    for c in ('home_tilt', 'away_tilt', 'prob1', 'probX', 'prob2', 'over25'):
        df[c] = df[c].round(4)
    for c in ('expg1', 'expg2'):
        df[c] = df[c].round(3)
    return df


def _natural(s: str):
    return (0, int(s)) if str(s).isdigit() else (1, str(s))


def _known_phase(rows: pd.DataFrame, results: pd.DataFrame, model, margins: dict, shifts: dict, phase: dict, where: str,
                 warnings: list) -> dict:
    """A phase or final group whose fixtures are in the fixtures file. Only the listed matches are simulated."""
    teams = sorted(set(rows['home']) | set(rows['away']))
    full = int(phase.get('rounds', 2)) * len(teams) * (len(teams) - 1) // 2
    note = f"{where} {phase['name']}: {len(rows)} of {full} matches are in the fixtures file; the others aren't simulated"
    if len(rows) != full and note not in warnings:
        warnings.append(note)
    return {'teams': teams, 'results': results,
            'remaining': _price_matches(_predict(model, rows[~rows['played']], shifts=shifts), margins)}


def _league_phases(lg: dict, n_teams: int):
    """`phases` as a list, or a dict keyed by group size (with an optional `default`)."""
    phases = lg.get('phases')
    if isinstance(phases, dict):
        phases = phases.get(n_teams, phases.get(str(n_teams), phases.get('default')))
    return [dict(p) for p in phases or []]


def _simulate_league_group(lg, fixtures, season_res, model, sampler, margins, n_sims, rng, warnings, shifts=None):
    """One table: the regular fixture list, then any position phases (see league.py). season_res: with the `phase`
    each result belongs to."""
    n_teams = len(set(fixtures['home']) | set(fixtures['away']))
    phases = _league_phases(lg, n_teams)
    phase_rows = fixture_phase(fixtures)
    regular_fx = fixtures[phase_rows == '']
    regular_res = season_res[season_res['phase'] == '']
    phase_preds, note = [], None
    for phase in phases:
        rows = fixtures[phase_rows == phase['name']]
        if len(rows):
            phase['known'] = _known_phase(rows, season_res[season_res['phase'] == phase['name']], model, margins,
                                          shifts, phase, lg['name'], warnings)
            phase_preds.append(phase['known']['remaining'])
        elif note is None:
            carry = {'full': 'all points kept', 'half_up': 'points halved, rounded up', 'half_down': 'points halved, rounded down',
                     'half': 'points halved', 'none': 'points reset'}
            note = '; '.join(
                f"{p['name']} {p['positions'][0]}–{p['positions'][1] % (n_teams + 1)} ({carry[p.get('carry', 'full')]}, clubs meet "
                f"{'twice' if int(p.get('rounds', 2)) == 2 else 'once'})" for p in phases)

    teams = sorted(set(season_res['home']) | set(season_res['away']) | set(fixtures['home']) | set(fixtures['away']))
    tiebreak = lg.get('tiebreak', DEFAULT_TIEBREAK)
    for where, tb in [('tiebreak', tiebreak)] + [(f"phase {p['name']}", p.get('tiebreak', [])) for p in phases]:
        check_tiebreak(tb, f"{lg.get('name', '')} {where}")
    table = league_table(regular_res, teams, lg.get('adjustments'), tiebreak)
    for phase in phases:  # known phase members, best regular-season position first
        if 'known' in phase:
            phase['known']['teams'] = [t for t in table['team'] if t in phase['known']['teams']]
    remaining = regular_fx[~regular_fx['played']]
    preds = _price_matches(_predict(model, remaining, shifts=shifts), margins)
    sim = simulate_season(table, preds, n_sims, rng, phases=phases, sampler=sampler, tiebreak=tiebreak,
                          results=regular_res)
    positions, market_probs = season_outputs(sim, lg.get('markets', {'Winner': [1, 1]}), lg.get('ineligible'))
    frames = [p for p in (preds, *phase_preds) if len(p)]
    all_preds = pd.concat(frames, ignore_index=True) if len(frames) > 1 else (frames[0] if frames else preds)
    regular = None
    if sim['regular'] is not None and lg.get('regular_markets'):
        reg_positions, reg_markets = season_outputs(sim['regular'], lg['regular_markets'])
        regular = {'positions': reg_positions, 'outrights': _outright_prices(reg_markets, margins['outright'])}
    return {'table': table, 'preds': all_preds, 'positions': positions, 'sim': sim, 'phase_note': note,
            'regular': regular,
            'outrights': _outright_prices(market_probs, margins['outright'])}


def current_season_lengths(cfg: dict, results: pd.DataFrame) -> dict:
    """
    (team, tournament, season) -> matches each team plays in this season's leagues: its fixture-list
    rows, plus the expected second-phase matches while that phase isn't in the fixtures file yet
    (average over the phase groups for the team's table size). Used by the Elo season boost.
    """
    out = {}
    season = cfg['season']
    for lg in cfg['leagues'].values():
        fx = load_fixture_file(cfg['dir'] / lg['fixtures'], cfg['aliases'])
        final = fixture_phase(fx).isin([g['name'] for g in lg.get('final_groups') or []])
        final_rows, fx = fx[final], fx[~final]
        groups = fx.groupby(fx['group'].astype(str)) if 'group' in fx else [(None, fx)]
        for _, g in groups:
            teams = pd.concat([g['home'], g['away']])
            n_teams = teams.nunique()
            extra = 0.0
            if not ('phase' in g and g['phase'].notna().any()):
                phases = _league_phases(lg, n_teams)
                sizes = []
                for p in phases:
                    lo, hi = p['positions']
                    hi = hi if hi > 0 else n_teams + hi + 1
                    sizes.append(hi - lo + 1)
                if sizes:
                    extra = sum(n * int(p.get('rounds', 2)) * (n - 1) for n, p in zip(sizes, phases)) / sum(sizes)
            for team, n in teams.value_counts().items():
                out[(team, lg['tournament'], season)] = int(round(n + extra))
        for team, n in pd.concat([final_rows['home'], final_rows['away']]).value_counts().items():
            out[(team, lg['tournament'], season)] = out.get((team, lg['tournament'], season), 0) + int(n)
    played = results[results['season'] == season]
    for key, n in season_lengths(played, {k[1] for k in out}).items():
        out[key] = max(out.get(key, 0), n)
    return out


def goals_model(cfg: dict, results: pd.DataFrame, lengths: dict) -> AttackDefence:
    """The attack/defence model of the config's `goals_model`, not fitted yet."""
    neutral = [t for t, v in cfg['tournaments'].items() if str(v.get('hfa')) == '0']
    return AttackDefence(results, cfg['goals_model'], cfg['hierarchical']['tiers'], lengths, neutral)


def progress_today(teams, season_res: pd.DataFrame, lengths: dict) -> dict:
    """
    team -> how far through its season it is, counted for its next match as season_progress does for played
    ones: (matches played + 0.5) / matches in its whole season (lengths). 1 once its season is over.
    """
    count = pd.concat([season_res['home'], season_res['away']]).value_counts().to_dict()
    return {t: min((count.get(t, 0) + 0.5) / max(lengths.get(t, 0), count.get(t, 0), 1), 1.0) for t in teams}


def update(country_dir: Path, out_dir: Path, n_sims: int = None, log=print, engine: str = None) -> dict:
    """Matchday run into out_dir. engine: rating engine replacing the config's elo.engine (shadow runs)."""
    cfg = load_config(country_dir)
    season = cfg['season']
    sim_cfg = cfg.get('simulation', {})
    n_sims = n_sims or int(sim_cfg.get('n_sims', 20000))
    rng = np.random.default_rng(sim_cfg.get('seed'))
    margins = cfg['margins']
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data
    results = load_results(cfg)
    initial_elo = load_initial_elo(cfg)
    validate(results, initial_elo, cfg)
    log(f"{len(results)} results loaded, latest {results['date'].max():%Y-%m-%d}")

    # ---- parameters, Elo, tilts
    stats = tournament_stats(results, season, (cfg.get('prediction_params') or {}).get('hfa_halflife'))
    params = TournamentParams(cfg, stats)
    elo_cfg = cfg.get('elo', {})
    weights = ClubEloWeights(step=int(elo_cfg.get('lookup_step', 10)), cache_dir=CACHE_DIR,
                             lambda_match=elo_cfg.get('lambda_match', 'win_prob'))
    lengths = current_season_lengths(cfg, results)
    engine = engine or elo_cfg.get('engine', 'elo')
    if engine == 'hierarchical':
        ratings, history = run_hierarchical(results, initial_elo, params, weights, cfg['hierarchical'], lengths)
    elif engine == 'elo':
        ratings, history = run_elo(results, initial_elo, params, weights, lengths=lengths)
    else:
        raise ValueError(f"elo.engine must be elo or hierarchical, not {engine!r}")
    totals_cfg = cfg.get('total_goals') or {}
    fitted_totals = totals_cfg.get('method', 'tilts') == 'fitted'
    if totals_cfg.get('method', 'tilts') not in ('tilts', 'fitted'):
        raise ValueError(f"total_goals.method must be tilts or fitted, not {totals_cfg['method']!r}")
    tilts, tilt_product = compute_tilts(results, params, float(totals_cfg.get('tilt_update', TILT_UPDATE)), history=True)
    history['tilt_product'] = tilt_product
    split = GoalSplit() if fitted_totals else None
    log(f"Ratings ({engine}) and tilts updated")

    last = pd.concat([history[['date', 'home', 'tournament']].rename(columns={'home': 'team'}),
                      history[['date', 'away', 'tournament']].rename(columns={'away': 'team'})])
    last = last.sort_values('date').groupby('team').last()
    ratings_df = pd.DataFrame({'team': list(ratings), 'elo': [round(v) for v in ratings.values()]})
    ratings_df['tilt'] = ratings_df['team'].map(tilts).fillna(1.0).round(4)
    ratings_df['last_match'] = ratings_df['team'].map(last['date']).dt.strftime('%Y-%m-%d')
    ratings_df['last_tournament'] = ratings_df['team'].map(last['tournament'])
    ratings_df = ratings_df.dropna(subset=['last_match']).sort_values(['elo', 'team'], ascending=[False, True])
    ratings_df.to_csv(out_dir / 'ratings.csv', index=False)

    keep = [c for c in stats.columns if not c.startswith('prior_') and
            c not in ('season_home_wins', 'season_away_wins', 'season_draws', 'season_goals')]
    params_df = stats[keep].reset_index().merge(params.elo_table(), on='tournament', how='outer')
    params_df.round(3).to_csv(out_dir / 'tournament_params.csv', index=False)

    summary = {'cfg': cfg, 'results': results, 'ratings': ratings_df, 'params': params_df,
               'leagues': {}, 'cups': {}, 'warnings': []}

    # ---- leagues
    lookup_step = int(elo_cfg.get('expg_lookup_step', 5))
    blends = (cfg.get('goals_model') or {}).get('blend') or {}
    league_hfa = {}                                          # tier -> home advantage in the odds, for the cups
    club_error_sd = {}                                       # club -> rating error today, for the cups
    for key, lg in cfg['leagues'].items():
        tournament = lg['tournament']
        pred_params = params.prediction(tournament, lg.get('predict'))
        draw_model = cfg.get('prediction_params', {}).get('draw_model', 'league_rate')
        past = history[history['tournament'] == tournament]     # rating gaps as priced at the time
        gaps = (past['home_elo'] - past['away_elo']) * scale_spread(pred_params['scale'],
                                                                    sum(season_progress(past, lengths)) / 2)
        if tournament in params.hfa_fitted and 'hfa' not in (lg.get('predict') or {}):
            pred_params['hfa'] = fit_hfa_draw(gaps, past['hg_90'], past['ag_90'])[0]
        league_hfa[tier_of(cfg['hierarchical']['tiers'], tournament, season)] = pred_params['hfa']
        if draw_model == 'calibrated' and 'draw_rate' not in (lg.get('predict') or {}):
            pred_params['league_draw_rate'] = pred_params['draw_rate']
            pred_params['draw_rate'] = calibrate_draw_rate(gaps + pred_params['hfa'], pred_params['draw_rate'])
        level = pred_params['total_goals']                     # the league's average goals, at the time of each match
        if tournament in params.goals_halflife and 'total_goals' not in (lg.get('predict') or {}):
            *level, pred_params['total_goals'] = recent_goals(past['hg_90'] + past['ag_90'],
                                                              float(params.goals_halflife[tournament]))
        if fitted_totals:
            pred_params['totals'] = fit_totals(gaps + pred_params['hfa'], past['tilt_product'],
                                               level, past['hg_90'] + past['ag_90'])
        lookup = None if fitted_totals else LambdaLookup(pred_params['draw_rate'], pred_params['total_goals'], lookup_step,
                                                         CACHE_DIR)
        fixtures = load_fixture_file(cfg['dir'] / lg['fixtures'], cfg['aliases'])
        season_res = results[(results['season'] == season) & (results['tournament'] == tournament)]
        found = match_results(fixtures, season_res)
        fixtures['played'] = fixtures['played'] | fixtures.index.isin(list(found))
        phase_of = fixture_phase(fixtures)
        season_res = season_res.assign(phase='')
        season_res.loc[list(found.values()), 'phase'] = phase_of.loc[list(found)].values
        to_play = fixtures.loc[~fixtures['played'], 'date']
        next_day = to_play[to_play > results['date'].max()].min()       # not a postponed match's old date
        goals_blend = None
        if tournament in blends and pd.notna(next_day):
            goals = goals_model(cfg, results, lengths).fit(next_day, season)
            goals_blend = GoalsBlend(goals, tier_of(cfg['hierarchical']['tiers'], tournament, season), blends[tournament])
            ahead = (fixtures['date'] - next_day).dt.days
            fixtures['days_ahead'] = ahead.where(ahead >= 0)
            pred_params['goals_blend'] = True            # for the report
        model = MatchModel(ratings, tilts, pred_params, lookup, split, goals_blend)
        teams = sorted(set(fixtures['home']) | set(fixtures['away']) | set(season_res['home']) | set(season_res['away']))
        today = progress_today(teams, season_res, {team: n for (team, t, s), n in lengths.items()
                                                   if (t, s) == (tournament, season)})
        fixtures['progress'] = (fixtures['home'].map(today) + fixtures['away'].map(today)) / 2
        if isinstance(pred_params['scale'], dict):       # for the report
            pred_params['scale_now'] = 400 / scale_spread(pred_params['scale'], np.mean(list(today.values())))
        error_sd = float((sim_cfg.get('rating_error') or {}).get(tournament, 0))
        errors = rating_errors(error_sd, teams, today, n_sims, rng) if error_sd else None
        if errors is not None:
            pred_params['rating_error'] = error_sd * np.sqrt(1 - np.mean(list(today.values())))
            club_error_sd.update({t: error_sd * np.sqrt(1 - today[t]) for t in teams})
        sampler = PairSampler(teams, model, today, errors)
        final_groups = lg.get('final_groups') or []
        in_final = phase_of.isin([g['name'] for g in final_groups])
        final_fx, final_res = fixtures[in_final], season_res[season_res['phase'].isin([g['name'] for g in final_groups])]
        fixtures, season_res = fixtures[~in_final].copy(), season_res.drop(final_res.index)
        if 'group' in fixtures:
            fixtures['group'] = fixtures['group'].astype(str)
            group_of = dict(zip(fixtures['home'], fixtures['group'])) | dict(zip(fixtures['away'], fixtures['group']))
            res_group = season_res['home'].map(group_of)
            groups = {g: (fixtures[fixtures['group'] == g], season_res[res_group == g])
                      for g in sorted(fixtures['group'].unique(), key=_natural)}
        else:
            groups = {None: (fixtures, season_res)}

        def simulate(shifts):
            parts, sims = [], {}
            sampler.set_shifts(shifts)
            for g, (g_fx, g_res) in groups.items():
                part = _simulate_league_group(lg, g_fx, g_res, model, sampler, margins, n_sims, rng,
                                              summary['warnings'], shifts)
                part['group'] = g
                if g is not None:
                    part['outrights'] = part['outrights'].assign(group=g)
                parts.append(part)
                sims[g] = part['sim']
            outrights = pd.concat([p['outrights'] for p in parts], ignore_index=True)
            finals, final_preds = {}, []
            for fg in final_groups:
                rows = final_fx[final_fx['phase'].astype(str).str.strip() == fg['name']] if len(final_fx) else final_fx
                if len(rows):
                    fg = {**fg, 'known': _known_phase(rows, final_res[final_res['phase'] == fg['name']], model, margins,
                                                      shifts, fg, lg['name'], summary['warnings'])}
                    final_preds.append(fg['known']['remaining'].assign(group=fg['name']))
                fsim = simulate_final_group(sims, fg, sampler, n_sims, rng)
                fprobs = market_table(fsim['teams'], fsim['position_probs'], fg.get('markets', {'Winner': [1, 1]}))
                clash = set(fprobs.columns[1:]) & set(lg.get('markets', {'Winner': [1, 1]}))
                if clash:
                    raise ValueError(f"{lg['name']} {fg['name']}: market {', '.join(sorted(clash))} is also a market of the "
                                     "league table - give the final group's market another name")
                finals[fg['name']] = fsim
                for m in fprobs.columns[1:]:
                    yes, no = odds_mod.yes_no(fprobs[m], margins['outright'])
                    cols = pd.DataFrame({'team': fprobs['team'], f'{m} %': (100 * fprobs[m]).round(1),
                                         f'{m} Yes': yes, f'{m} No': no})
                    outrights = outrights.merge(cols, on='team', how='left', suffixes=('', '_dup'))
                    for c in (f'{m} %', f'{m} Yes', f'{m} No'):  # same market from North and South
                        if f'{c}_dup' in outrights:
                            outrights[c] = outrights[c].fillna(outrights.pop(f'{c}_dup'))
            if finals:
                pct = [c for c in outrights.columns if c.endswith(' %')]
                outrights[pct] = outrights[pct].fillna(0.0)
            return parts, outrights, final_preds

        # stakes: price the remaining matches of sides with nothing left to play for (decided in a
        # first simulation) with an Elo penalty, then simulate again with those prices
        parts, outrights, final_preds = simulate({})
        settled = []
        if lg.get('stakes'):
            progress = {}
            for team in set(fixtures['home']) | set(fixtures['away']):
                n = sum(((x['home'] == team) | (x['away'] == team)).sum() for x in (season_res, final_res))
                progress[team] = n / lengths.get((team, tournament, season), max(n, 1))
            settled = settled_teams(outrights, progress, lg['stakes'])
            if settled:
                shift = float(lg['stakes'].get('shift', 70))
                parts, outrights, final_preds = simulate({t: shift for t in settled})

        def joined(name):
            frames = [p[name].assign(group=p['group']) if p['group'] is not None else p[name] for p in parts]
            df = pd.concat(frames, ignore_index=True)
            return df[['group'] + [c for c in df.columns if c != 'group']] if 'group' in df else df

        table, preds, positions = joined('table'), joined('preds'), joined('positions')
        if any(len(p) for p in final_preds):
            preds = pd.concat([p for p in (preds, *final_preds) if len(p)], ignore_index=True)
        if 'group' in outrights:
            outrights = outrights[['group'] + [c for c in outrights.columns if c != 'group']]
        lg_dir = out_dir / key
        lg_dir.mkdir(exist_ok=True)
        table.to_csv(lg_dir / 'table.csv', index=False)
        _round_preds(preds).to_csv(lg_dir / 'predictions.csv', index=False)
        positions.round(4).to_csv(lg_dir / 'positions.csv', index=False)
        outrights.to_csv(lg_dir / 'outrights.csv', index=False)
        regular = parts[0]['regular'] if len(parts) == 1 else None
        if regular:
            regular['positions'].round(4).to_csv(lg_dir / 'regular_positions.csv', index=False)
            regular['outrights'].to_csv(lg_dir / 'regular_outrights.csv', index=False)
        summary['leagues'][key] = {'name': lg['name'], 'table': table,
                                   'next': _round_preds(_next_window(preds, results['date'].max())),
                                   'positions': positions, 'outrights': outrights, 'params': pred_params,
                                   'remaining': len(preds), 'grouped': 'group' in fixtures, 'regular': regular,
                                   'final_markets': list(dict.fromkeys(
                                       f'{m} %' for fg in lg.get('final_groups', []) or []
                                       for m in fg.get('markets', {'Winner': [1, 1]}))),
                                   'phases': list(dict.fromkeys(p['phase_note'] for p in parts if p['phase_note'])),
                                   'settled': settled, 'stakes': lg.get('stakes')}
        log(f"{lg['name']}: {len(season_res) + len(final_res)} played, {len(preds)} to play"
            f"{f' in {len(groups)} groups' if len(groups) > 1 else ''}, simulated {n_sims}x")

    # ---- cups
    penalties = PenaltyModel(cfg.get('penalties'), cfg['dir'])
    cup_cfg = cfg.get('cup_params') or {}
    cup_method = cup_cfg.get('method', 'first_round')
    if cup_method not in ('host_league', 'first_round'):
        raise ValueError(f"cup_params.method: {cup_method} (use host_league or first_round)")
    neutral_labels = [t for t, v in cfg['tournaments'].items() if str(v.get('hfa')) == '0']
    tiers = club_tiers(results, cfg['hierarchical']['tiers'], lengths)
    cup_fits = []
    for key, cup in cfg['cups'].items():
        overrides = cup.get('predict') or {}
        cup_past = history[history['tournament'].str.startswith(cup['results_prefix'])
                           & ~history['tournament'].isin(neutral_labels)]
        if cup_method == 'host_league':
            past_hfa = host_hfa([tiers.get(k) for k in zip(cup_past['home'], cup_past['season'])], league_hfa)
            pp = fit_cup(cup_past, past_hfa, float(cup_cfg.get('scale', 400)))
            cup_fits.append({'cup': cup['name'], **pp, **{f'hfa_tier{t}': v for t, v in sorted(league_hfa.items())}})
            clubs = sorted(ratings)
            pp['hfa_by_club'] = dict(zip(clubs, host_hfa([tiers.get((c, season)) for c in clubs], league_hfa)))
            pp['hfa'] = league_hfa[max(league_hfa)]
            pp.update({k: float(x) for k, x in overrides.items()})
            if 'hfa' in overrides:                           # one fixed value for every host
                pp['hfa_by_club'], past_hfa = {}, pp['hfa']
        else:  # one parameter set from the first remaining round's label
            pp = params.prediction(cup_rounds(cup)[0]['tournament'], overrides)
            past_hfa = pp['hfa']
        if fitted_totals:
            gaps = (cup_past['home_elo'] - cup_past['away_elo']) * scale_spread(pp.get('scale', 400)) + past_hfa
            pp['totals'] = fit_totals(gaps, cup_past['tilt_product'], pp['total_goals'], cup_past['hg_90'] + cup_past['ag_90'])
        lookup = None if fitted_totals else LambdaLookup(pp['draw_rate'], pp['total_goals'], lookup_step, CACHE_DIR)
        model = MatchModel(ratings, tilts, pp, lookup, split)
        models = {r['name']: model for r in cup_rounds(cup)}

        draw = load_cup_draw(cfg, cup, results)
        first_round = cup_rounds(cup)[0]['name']
        first_rows = draw[draw['round'] == first_round]
        if cup.get('league_phase') and first_rows.empty:
            summary['warnings'].append(f"{cup['name']}: no {first_round} fixtures in {cup['draw']} yet, so it isn't simulated")
            for old in (out_dir / key).glob('*.csv'):
                old.unlink()
            continue
        if len(first_rows):
            start = sorted(set(first_rows['home']) | set(first_rows['away']))
        else:
            start = alive_from_results(results, cup['results_prefix'], season, summary['warnings'])
        problem = None if cup.get('league_phase') else bracket_problem(start, cup['rounds'])
        if problem:
            summary['warnings'].append(f"{cup['name']}: {len(start)} teams in the first round; {problem}")

        sim = CupSimulator(cup, draw, start, models, rng, penalties,
                           club_error_sd if sim_cfg.get('cup_rating_error') else None)
        probs = sim.run(n_sims)
        outrights = _outright_prices(probs, margins['outright'])
        lp_table = None
        if cup.get('league_phase'):  # current league-phase table + projection and markets
            lp_played = draw[(draw['round'] == cup['league_phase']['round']) & draw['played']]
            lp_now = league_table(lp_played.astype({'hg': int, 'ag': int}), start)
            lp_sim = sim.league_phase
            lp_prices = _outright_prices(lp_sim.drop(columns=['exp_pts', 'exp_pos']), margins['outright'])
            lp_table = lp_now.merge(lp_sim[['team', 'exp_pts', 'exp_pos']], on='team').merge(lp_prices, on='team')

        upcoming = draw[~draw['played'] & ~draw['home'].str.startswith('W:') & ~draw['away'].str.startswith('W:')]
        neutral_rounds = {r['name'] for r in cup['rounds'] if r.get('neutral')}
        upcoming = upcoming.assign(neutral=upcoming['round'].isin(neutral_rounds))
        parts = [_predict(models[rnd], grp, 'neutral') for rnd, grp in upcoming.groupby('round', sort=False)
                 if rnd in models]
        preds = _price_matches(pd.concat(parts, ignore_index=True), margins) if parts else None

        cup_dir = out_dir / key
        cup_dir.mkdir(exist_ok=True)
        outrights.to_csv(cup_dir / 'outrights.csv', index=False)
        if lp_table is not None:
            lp_table.to_csv(cup_dir / 'league_phase.csv', index=False)
        if preds is not None:
            _round_preds(preds).to_csv(cup_dir / 'predictions.csv', index=False)
        else:                        # next round not drawn or dated yet: don't leave the last one's prices
            (cup_dir / 'predictions.csv').unlink(missing_ok=True)
        summary['cups'][key] = {'name': cup['name'], 'start': start, 'outrights': outrights, 'league_phase': lp_table,
                                'next': _round_preds(preds) if preds is not None else None,
                                'params': pp, 'league_hfa': league_hfa, 'drawn': bool(len(first_rows))}
        log(f"{cup['name']}: {len(start)} teams left, simulated {n_sims}x")

    if cup_fits:
        pd.DataFrame(cup_fits).round(3).to_csv(out_dir / 'cup_params.csv', index=False)
    summary['warnings'] = params.warnings + summary['warnings']
    write_report(summary, out_dir)
    for w in summary['warnings']:
        log(f"WARNING: {w}")
    return summary
