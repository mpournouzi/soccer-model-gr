"""
Attack/defence goals model (Maher 1982, with Dixon & Coles' time weighting): the second opinion that is
blended into the 1X2 prices of the leagues listed under `goals_model.blend`.

    home goals ~ Poisson(exp(mean + home + attack_home - defence_away))
    away goals ~ Poisson(exp(mean        + attack_away - defence_home))

`mean` and `home` (home advantage) are per division, and one of each for all cup matches. A club's attack is its
division's average plus its own deviation, and so is its defence. Fitted by penalised maximum likelihood on the
90-minute scores of all competitions before a date:
  * a match counts half as much for every `half_life` days of age;
  * `prior` pulls each club's deviations to zero (a Normal prior with variance 1 / prior), so a club with few
    recent matches is taken to be average for its division.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .hierarchical import club_tiers, tier_of
from .poisson import davidson_from_probs, outcome_probs

WINDOW = 4                         # half-lives of matches used in a fit (older ones weigh under 6%)


class AttackDefence:
    def __init__(self, results: pd.DataFrame, settings: dict, tiers: dict, lengths: dict = None, neutral=()):
        """neutral: tournaments played at a neutral venue (no home advantage). lengths: as in club_tiers."""
        self.half_life = float(settings.get('half_life', 150))
        self.prior = float(settings.get('prior', 3))
        r = results.sort_values('date', kind='stable')
        teams = sorted(set(r['home']) | set(r['away']) | {t for t, _, _ in lengths or {}})
        self.index = {t: i for i, t in enumerate(teams)}
        by_season = club_tiers(r, tiers, lengths)
        self.seasons = sorted({s for _, s in by_season})
        self.n_div = max(by_season.values())
        self.division = {}                            # season -> division (0-based) of every club, last known one kept
        now = np.full(len(teams), self.n_div - 1)
        for s in self.seasons:
            now = now.copy()
            for (team, season), tier in by_season.items():
                if season == s and tier is not None:
                    now[self.index[team]] = tier - 1
            self.division[s] = now
        self.home, self.away = (r[c].map(self.index).to_numpy() for c in ('home', 'away'))
        self.hg, self.ag = (r[c].to_numpy(float) for c in ('hg_90', 'ag_90'))
        self.date = r['date'].to_numpy('datetime64[D]')
        league = r['tournament'].isin(list(tiers)).to_numpy()
        club_div = np.array([by_season.get((t, s)) or self.n_div for t, s in zip(r['home'], r['season'])]) - 1
        self.pool = np.where(league, club_div, self.n_div)              # division of a league match, last = cups
        self.has_home = ~r['tournament'].isin(list(neutral)).to_numpy()
        self.x = None                                 # last solution: the next fit starts from it

    def fit(self, before, season: str) -> 'AttackDefence':
        """Fit on the matches before a date; clubs are placed in their divisions of `season`."""
        before = np.datetime64(pd.Timestamp(before), 'D')
        age = (before - self.date).astype(int)
        k = np.where((age > 0) & (age < WINDOW * self.half_life))[0]
        w = 0.5 ** (age[k] / self.half_life)
        h, a, p, hg, ag, home = self.home[k], self.away[k], self.pool[k], self.hg[k], self.ag[k], self.has_home[k] * 1.0
        n, d, div = len(self.index), self.n_div, self.division[season]
        cut = np.cumsum([n, n, d + 1, d + 1, d])      # attack, defence, mean, home, division attack | division defence

        def unpack(x):
            att, dfn, mean, adv, div_att, div_dfn = np.split(x, cut)
            return att, dfn, mean, adv, div_att, div_dfn

        def objective(x):
            att, dfn, mean, adv, div_att, div_dfn = unpack(x)
            attack, defence = att + div_att[div], dfn + div_dfn[div]
            e1, e2 = mean[p] + adv[p] * home + attack[h] - defence[a], mean[p] + attack[a] - defence[h]
            l1, l2 = np.exp(e1), np.exp(e2)
            r1, r2 = w * (l1 - hg), w * (l2 - ag)
            g_att = np.bincount(h, r1, n) + np.bincount(a, r2, n)
            g_dfn = -np.bincount(a, r1, n) - np.bincount(h, r2, n)
            grad = np.concatenate([g_att + self.prior * att, g_dfn + self.prior * dfn,
                                   np.bincount(p, r1 + r2, d + 1) + (mean - 0.2), np.bincount(p, r1 * home, d + 1) + (adv - 0.25),
                                   np.bincount(div, g_att, d) + div_att, np.bincount(div, g_dfn, d) + div_dfn])
            value = (w * (l1 - hg * e1 + l2 - ag * e2)).sum() + 0.5 * (
                self.prior * (att @ att + dfn @ dfn) + ((mean - 0.2) ** 2).sum() + ((adv - 0.25) ** 2).sum()
                + div_att @ div_att + div_dfn @ div_dfn)
            return value, grad

        start = self.x if self.x is not None else np.zeros(2 * n + 4 * d + 2)
        self.x = minimize(objective, start, jac=True, method='L-BFGS-B', options={'maxiter': 100}).x
        att, dfn, self.mean, self.adv, div_att, div_dfn = unpack(self.x)
        self.attack, self.defence = att + div_att[div], dfn + div_dfn[div]
        return self

    def rates(self, home: str, away: str, tier: int) -> tuple:
        """Expected goals of a league match in a division (1 = top)."""
        h, a, p = self.index[home], self.index[away], tier - 1
        return (float(np.exp(self.mean[p] + self.adv[p] + self.attack[h] - self.defence[a])),
                float(np.exp(self.mean[p] + self.attack[a] - self.defence[h])))

    def edge(self, home: str, away: str, tier: int) -> tuple:
        """The model's 1X2 as a Davidson (Elo difference incl. home advantage, draw parameter)."""
        return davidson_from_probs(*outcome_probs(*self.rates(home, away, tier)))


def blend(elo_diff_adj, nu, goals_diff, goals_nu, weights: dict, days_ahead=0) -> tuple:
    """
    Pooled 1X2 probabilities P ~ P_ratings^a x P_goals^b, rescaled to add up to 1, as (Elo difference, nu). For
    Davidson probabilities that is the same weighted sum of the Elo differences and of log(nu).
    a and b are weights['ratings'] and weights['goals'] for the next matchday. The goals model follows recent form,
    which says little about a match months away: its weight halves every weights['fade'] days, while a goes to 1.
    """
    left = 0.5 ** (np.maximum(days_ahead, 0) / float(weights['fade'])) if weights.get('fade') else 1.0
    a, b = 1 - (1 - float(weights['ratings'])) * left, float(weights['goals']) * left
    return a * elo_diff_adj + b * goals_diff, np.exp(a * np.log(nu) + b * np.log(goals_nu))


class GoalsBlend:
    """A fitted AttackDefence with one league's division and blend weights, for MatchModel."""

    def __init__(self, model: AttackDefence, tier: int, weights: dict):
        self.model, self.tier, self.weights = model, tier, weights

    def __call__(self, home: str, away: str, elo_diff_adj: float, nu: float, days_ahead: float) -> tuple:
        return blend(elo_diff_adj, nu, *self.model.edge(home, away, self.tier), self.weights, days_ahead)


def walk_forward(model: AttackDefence, matches: pd.DataFrame, tiers: dict) -> pd.DataFrame:
    """goals_diff / goals_nu for each league match (tournament, date, season, home, away), refitted every week on
    earlier matches."""
    week = matches['date'].dt.to_period('W').dt.start_time
    out = pd.DataFrame(index=matches.index, columns=['goals_diff', 'goals_nu'], dtype=float)
    for (start, season), g in matches.groupby([week, 'season']):
        model.fit(start, season)
        out.loc[g.index] = [model.edge(m.home, m.away, tier_of(tiers, m.tournament, season)) for m in g.itertuples()]
    return out
