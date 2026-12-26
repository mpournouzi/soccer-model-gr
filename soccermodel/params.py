"""
Per-tournament parameters, recomputed from the results on every run.

  hfa_elo     = 400 * log10(home wins / away wins), using 90-minute scores
  draw_rate   = draws / matches
  avg_goals   = mean of hg_90 + ag_90

Prediction parameters can either use all history (method: history) or shrink this
season's rates towards earlier seasons (method: shrink):

  rate = (prior_matches * rate_before_this_season + n * rate_this_season) / (prior_matches + n)

applied to the home-win, away-win and draw shares and to goals per game, so a handful of
early-season matches moves the estimate only a little and a full season moves it a lot.

`hfa_halflife: {tournament: h}` replaces the prediction HFA of those tournaments (either method) with
one from exponentially weighted matches: the latest match counts 1, a match h matches earlier 1/2:

  hfa_recent = 400 * log10(sum w * home win / sum w * away win),   w = 0.5 ** (matches since / h)

`goals_halflife: {tournament: h}` does the same for goals per match (recent_goals).

`scale: {tournament: s}` sets the Davidson scale used to price those tournaments (default 400, the Elo
scale): the rating difference counts 400 / s times as much, while HFA and price shifts keep their meaning,
so level teams still get the observed home/away win ratio. The Elo update always uses 400.
`{start: s0, end: s1}` instead of a number changes the scale with the season: 400 / s moves in a straight line
from 400 / s0 at a side's first match to 400 / s1 at its last (a match uses the mean progress of its two sides
today, however far ahead it is: the scale says how much today's ratings can be trusted).

`hfa_fitted: [tournament, ...]` fits the prediction HFA of those tournaments together with the scaled rating gaps
(fit_hfa_draw). The home/away win ratio reads HFA too low when many matches are uneven: a strong side
wins most matches home or away, which pulls the ratio towards 1.
"""

import numpy as np
import pandas as pd

from .poisson import calibrate_draw_rate

MIN_MATCHES_FOR_AUTO = 20


def check_scale(scale):
    """A Davidson scale as a number, or {'start': number, 'end': number}."""
    if isinstance(scale, dict):
        if set(scale) != {'start', 'end'} or min(float(v) for v in scale.values()) <= 0:
            raise ValueError(f"scale must be a positive number or {{start: s, end: s}}, not {scale}")
        return {k: float(scale[k]) for k in ('start', 'end')}
    return float(scale)


def scale_spread(scale, progress=None):
    """400 / scale: how much a rating difference counts in prices. progress (0 to 1) is needed when it ramps."""
    if not isinstance(scale, dict):
        return 400 / scale
    if progress is None:
        raise ValueError(f"scale {scale} changes with the season: the match's season progress is needed")
    first, last = 400 / scale['start'], 400 / scale['end']
    return first + (last - first) * np.clip(progress, 0, 1)


def _counts(df: pd.DataFrame) -> dict:
    return {
        'matches': len(df),
        'home_wins': int((df['hg_90'] > df['ag_90']).sum()),
        'away_wins': int((df['hg_90'] < df['ag_90']).sum()),
        'draws': int((df['hg_90'] == df['ag_90']).sum()),
        'goals': int((df['hg_90'] + df['ag_90']).sum()),
    }


def _derived(c: dict) -> dict:
    n, hw, aw = c['matches'], c['home_wins'], c['away_wins']
    return {
        'matches': n,
        'hfa_elo': 400 * np.log10(hw / aw) if hw and aw else np.nan,
        'draw_rate': c['draws'] / n if n else np.nan,
        'avg_goals': c['goals'] / n if n else np.nan,
    }


def _recent_hfa(grp: pd.DataFrame, halflife: float) -> float:
    g = grp[grp['hg_90'].notna()]
    w = 0.5 ** (np.arange(len(g))[::-1] / halflife)        # results are in date order: last match weight 1
    hw, aw = (w * (g['hg_90'] > g['ag_90'])).sum(), (w * (g['hg_90'] < g['ag_90'])).sum()
    return 400 * np.log10(hw / aw) if hw and aw else np.nan


def recent_goals(goals, halflife: float) -> np.ndarray:
    """
    Average goals before each match, a match counting half as much `halflife` matches later; one value more than
    matches, the last for the matches to come. The first MIN_MATCHES_FOR_AUTO use the average of those matches.
    """
    g = pd.Series(np.asarray(goals, dtype=float))
    out = np.append(np.nan, g.ewm(halflife=halflife).mean().to_numpy())
    out[:MIN_MATCHES_FOR_AUTO] = g.iloc[:MIN_MATCHES_FOR_AUTO].mean()
    return out


def tournament_stats(results: pd.DataFrame, season: str, hfa_halflife: dict = None) -> pd.DataFrame:
    """hfa_halflife: {tournament: half-life in matches} adds hfa_recent for those tournaments."""
    hfa_halflife = hfa_halflife or {}
    rows = []
    for name, grp in results.groupby('tournament'):
        current = grp['season'] == season
        overall, now, before = _counts(grp), _counts(grp[current]), _counts(grp[~current])
        recent = {'hfa_recent': _recent_hfa(grp, float(hfa_halflife[name]))} if name in hfa_halflife else {}
        rows.append({'tournament': name, **_derived(overall), **recent,
                     **{f'season_{k}': v for k, v in _derived(now).items()},
                     **{f'season_{k}': v for k, v in now.items() if k != 'matches'},
                     **{f'prior_{k}': v for k, v in before.items()}})
    return pd.DataFrame(rows).set_index('tournament')


class TournamentParams:
    """Resolves Elo (k, hfa) and prediction (hfa, draw_rate, total_goals) settings."""

    def __init__(self, cfg: dict, stats: pd.DataFrame):
        self.cfg = cfg
        self.stats = stats
        self.elo_cfg = cfg.get('elo', {})
        self.tournaments = cfg.get('tournaments', {}) or {}
        self.default_k = self.elo_cfg.get('default_k', 30)
        self.default_goals = float(stats['avg_goals'].mean()) if len(stats) else 2.5
        pred_cfg = cfg.get('prediction_params', {}) or {}
        self.pred_method = pred_cfg.get('method', 'history')
        self.prior_matches = float(pred_cfg.get('prior_matches', 300))
        if self.pred_method not in ('history', 'shrink'):
            raise ValueError(f"prediction_params.method must be history or shrink, not {self.pred_method!r}")
        self.hfa_halflife = pred_cfg.get('hfa_halflife') or {}
        self.goals_halflife = pred_cfg.get('goals_halflife') or {}
        self.scale = pred_cfg.get('scale') or {}
        self.hfa_fitted = list(pred_cfg.get('hfa_fitted') or [])
        both = sorted(set(self.hfa_fitted) & set(self.hfa_halflife))
        if both:
            raise ValueError(f"prediction_params: {', '.join(both)} can't have both hfa_fitted and hfa_halflife")
        self.warnings = []

    def _auto(self, tournament: str, field: str, fallback: float, min_matches: int = MIN_MATCHES_FOR_AUTO) -> float:
        if tournament in self.stats.index:
            row = self.stats.loc[tournament]
            if row['matches'] >= min_matches and not np.isnan(row[field]):
                return float(row[field])
        warning = f"{tournament}: too few matches for auto {field}, using {fallback:.3f}"
        if warning not in self.warnings:
            self.warnings.append(warning)
        return fallback

    def k(self, tournament: str) -> float:
        return float(self.tournaments.get(tournament, {}).get('k', self.default_k))

    def season_boost(self, tournament: str):
        """(k_mult, share) from `season_boost: {k_mult, share}`, or None."""
        b = self.tournaments.get(tournament, {}).get('season_boost')
        return (float(b['k_mult']), float(b.get('share', 0.5))) if b else None

    def elo_hfa(self, tournament: str) -> float:
        value = self.tournaments.get(tournament, {}).get('hfa', 'auto')
        return self._auto(tournament, 'hfa_elo', 0.0) if value == 'auto' else float(value)

    def avg_goals(self, tournament: str) -> float:
        # Only selects which ClubElo goal-weight table is used, so any sample will do.
        return self._auto(tournament, 'avg_goals', self.default_goals, min_matches=1)

    def _shrunk(self, tournament: str):
        """(hfa, draw_rate, total_goals) blending this season into earlier seasons, or None."""
        if tournament not in self.stats.index:
            return None
        r = self.stats.loc[tournament]
        n0, n = r['prior_matches'], r['season_matches']
        if n0 < MIN_MATCHES_FOR_AUTO:
            return None
        w0 = self.prior_matches / n0  # each earlier match counts w0, so the prior totals prior_matches
        denom = self.prior_matches + n

        def share(prior_count, season_count):
            return (w0 * prior_count + season_count) / denom

        hw = share(r['prior_home_wins'], r['season_home_wins'])
        aw = share(r['prior_away_wins'], r['season_away_wins'])
        return (400 * np.log10(hw / aw),
                share(r['prior_draws'], r['season_draws']),
                share(r['prior_goals'], r['season_goals']))

    def prediction(self, tournament: str, overrides: dict = None) -> dict:
        """hfa / draw_rate / total_goals / scale for predicting fixtures in one competition."""
        overrides = overrides or {}
        shrunk = self._shrunk(tournament) if self.pred_method == 'shrink' else None
        if shrunk:
            auto = dict(zip(('hfa', 'draw_rate', 'total_goals'), shrunk))
        else:
            auto = {'hfa': lambda: self._auto(tournament, 'hfa_elo', 0.0),
                    'draw_rate': lambda: self._auto(tournament, 'draw_rate', 0.25),
                    'total_goals': lambda: self.avg_goals(tournament)}
        if tournament in self.hfa_halflife:
            if 'hfa_recent' not in self.stats.columns:
                raise ValueError(f"prediction_params.hfa_halflife set for {tournament}: pass it to tournament_stats")
            auto['hfa'] = lambda: self._auto(tournament, 'hfa_recent', 0.0)
        out = {}
        for key in ('hfa', 'draw_rate', 'total_goals'):
            if key in overrides:
                out[key] = float(overrides[key])
            else:
                out[key] = float(auto[key]() if callable(auto[key]) else auto[key])
        out['scale'] = check_scale(overrides.get('scale', self.scale.get(tournament, 400)))
        return out

    def elo_table(self) -> pd.DataFrame:
        names = sorted(self.stats.index)
        return pd.DataFrame([{'tournament': t, 'k': self.k(t), 'elo_hfa': round(self.elo_hfa(t), 1),
                              'avg_goals': round(self.avg_goals(t), 3)} for t in names])


# --------------------------
# Home advantage fitted with the rating gaps; cup parameters
# --------------------------
def fit_hfa_draw(elo_diffs, hg, ag):
    """
    Maximum-likelihood (hfa, level-teams draw rate) of the Davidson model given each match's
    pre-match Elo difference (home - away, without HFA) and 90-minute score.

    Unlike 400*log10(home wins / away wins), this separates home advantage from team strength,
    which matters in cups where the home side is systematically stronger (pro clubs hosting
    amateurs) or weaker (lower-division clubs hosting).
    """
    from scipy.optimize import minimize
    d = np.asarray(elo_diffs, dtype=float)
    outcome = np.where(np.asarray(hg) > np.asarray(ag), 0, np.where(np.asarray(hg) < np.asarray(ag), 1, 2))

    def nll(x):
        hfa, log_nu = x
        theta = 10 ** ((d + hfa) / 400)
        root = np.sqrt(theta)
        nu = np.exp(log_nu)
        den = theta + 1 + nu * root
        p = np.stack([theta / den, 1 / den, nu * root / den], axis=1)[np.arange(len(d)), outcome]
        return -np.log(np.clip(p, 1e-12, None)).sum()

    hfa, log_nu = minimize(nll, [30.0, np.log(0.6)], method='Nelder-Mead').x
    nu = np.exp(log_nu)
    return float(hfa), float(nu / (2 + nu))


def host_hfa(home_tiers, league_hfa: dict) -> np.ndarray:
    """
    Home advantage of cup matches: that of the home club's own league. league_hfa: tier -> Elo points.
    Clubs outside those leagues (no tier, or a lower one) get the lowest league's.
    """
    lowest = league_hfa[max(league_hfa)]
    return np.array([league_hfa.get(t, lowest) for t in home_tiers], dtype=float)


def fit_cup(past: pd.DataFrame, hfa, scale: float) -> dict:
    """
    One draw rate and goals per match for a whole cup, from its past matches (home_elo, away_elo, hg_90, ag_90).
    The draw rate is the level-teams one whose average forecast equals the cup's real draw rate; hfa is each
    match's home advantage.
    """
    draws = float((past['hg_90'] == past['ag_90']).mean())
    diff = (past['home_elo'] - past['away_elo']) * scale_spread(scale) + hfa
    return {'matches': len(past), 'scale': scale, 'cup_draw_rate': draws, 'draw_rate': calibrate_draw_rate(diff, draws),
            'total_goals': float((past['hg_90'] + past['ag_90']).mean())}
