"""
Fit the hierarchical engine's settings (`hierarchical.params` in the config) by maximum likelihood.

    python tools/fit_hierarchical.py greece                    # fit on the seasons before the config's
    python tools/fit_hierarchical.py greece --before 2024-25   # fit on earlier seasons only (rolling origin)
    python tools/fit_hierarchical.py greece --loss             # just score the config's settings

The objective is the mean 1X2 log loss (90 minutes) of league *and* cup matches in the fit seasons. League
matches alone can't tell where the divisions sit; cup ties between divisions can.
  * league matches are priced from earlier matches only: HFA and draw rate are the tournament's so far, and
    its first 200 matches aren't scored;
  * cup matches use one HFA and draw rate, fitted together for all of them (`backtest.fit_cups`).
Nelder-Mead from START, then restarted once, because it stalls with this many settings. Settings the config
doesn't use (q_top and s_top with `plain_top`) stay at 0. Takes 10 to 20 minutes for Greece. Nothing is written:
copy the printed values into the config if you want them live.
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from soccermodel.data import load_config, load_initial_elo, load_results  # noqa: E402
from soccermodel.elo import ClubEloWeights  # noqa: E402
from soccermodel.hierarchical import run_hierarchical  # noqa: E402
from soccermodel.params import TournamentParams, fit_hfa_draw, tournament_stats  # noqa: E402
from soccermodel.pipeline import CACHE_DIR, current_season_lengths  # noqa: E402
from soccermodel.poisson import davidson, nu_from_draw_rate  # noqa: E402

# setting: (start value, first step of the search)
START = {'q_top': (14, 5), 'q_low': (14, 5), 's_top': (50, 20), 's_low': (50, 20), 'rho': (0.1, 0.1),
         'up': (20, 20), 'down': (20, 20), 'move': (50, 30), 'new': (10, 20), 'new_sd': (100, 30),
         'init_sd': (80, 30), 'p_init': (30, 15), 'p_summer': (20, 10)}
SIGNED = ('up', 'down', 'new')          # the others are standard deviations, except rho (0 to 1)


def clean(p: dict) -> dict:
    p = {k: float(v) if k in SIGNED else abs(float(v)) for k, v in p.items()}
    return {**p, 'rho': min(p['rho'], 1.0)}


def _loss(diff, draw_rate, hg, ag) -> np.ndarray:
    p1, px, p2 = davidson(diff, nu_from_draw_rate(draw_rate))
    return -np.log(np.clip(np.where(hg > ag, p1, np.where(hg == ag, px, p2)), 1e-12, None))


class Fit:
    def __init__(self, country: str, before: str = None):
        self.cfg = load_config(ROOT / 'data' / country)
        self.before = before or self.cfg['season']
        self.results = load_results(self.cfg)
        self.initial = load_initial_elo(self.cfg)
        self.lengths = current_season_lengths(self.cfg, self.results)
        self.params = TournamentParams(self.cfg, tournament_stats(self.results, self.cfg['season']))
        self.weights = ClubEloWeights(step=self.cfg['elo'].get('lookup_step', 10), cache_dir=CACHE_DIR,
                                      lambda_match=self.cfg['elo'].get('lambda_match', 'win_prob'))
        self.hcfg = copy.deepcopy(self.cfg['hierarchical'])
        self.leagues = list(self.hcfg['tiers'])
        self.cups = list((self.cfg.get('backtest') or {}).get('fit_cups') or [])
        self.fixed = {'q_top': 0.0, 's_top': 0.0} if self.hcfg.get('plain_top') else {}

    def loss(self, p: dict) -> float:
        hist = run_hierarchical(self.results, self.initial, self.params, self.weights,
                                {**self.hcfg, 'params': clean(p)}, self.lengths)[1]
        hist = hist[hist['season'] < self.before]
        diff, hg, ag = hist['home_elo'] - hist['away_elo'], hist['hg_90'], hist['ag_90']
        out = []
        for t in self.leagues:
            m = (hist['tournament'] == t).values
            h, a, n = hg[m].values, ag[m].values, np.arange(m.sum())
            won, lost, drawn = (np.cumsum(x) - x for x in ((h > a) * 1.0, (h < a) * 1.0, (h == a) * 1.0))
            k = n >= 200
            if k.any():
                out.append(_loss(diff[m].values[k] + 400 * np.log10(won[k] / lost[k]), drawn[k] / n[k], h[k], a[k]))
        m = hist['tournament'].isin(self.cups).values
        if m.any():
            hfa, draw = fit_hfa_draw(diff[m].values, hg[m], ag[m])
            out.append(_loss(diff[m].values + hfa, draw, hg[m].values, ag[m].values))
        return float(np.concatenate(out).mean())

    def fit(self, log=print) -> tuple:
        free = [k for k in START if k not in self.fixed]
        steps = np.array([START[k][1] for k in free], dtype=float)
        calls, t0 = [0], time.time()

        def objective(z):
            calls[0] += 1
            val = self.loss({**self.fixed, **dict(zip(free, z))})
            if calls[0] % 100 == 0:
                log(f"   {calls[0]:4d} runs, {time.time() - t0:4.0f}s, loss {val:.5f}", flush=True)
            return val

        z = np.array([START[k][0] for k in free], dtype=float)
        for maxfev in (1500, 800):
            simplex = np.vstack([z, z + np.diag(steps)])
            res = minimize(objective, z, method='Nelder-Mead',
                           options={'maxfev': maxfev, 'adaptive': True, 'xatol': 0.5, 'fatol': 1e-6,
                                    'initial_simplex': simplex})
            z = res.x
        return clean({**self.fixed, **dict(zip(free, z))}), float(res.fun)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Fit the hierarchical engine\'s settings')
    parser.add_argument('country')
    parser.add_argument('--before', help="first season left out of the fit (default: the config's season)")
    parser.add_argument('--loss', action='store_true', help="only score the config's settings")
    args = parser.parse_args(argv)
    f = Fit(args.country, args.before)
    live = f.hcfg['params']
    print(f"{f.cfg['name']}, seasons before {f.before}: loss with the config's settings {f.loss(live):.5f}")
    if args.loss:
        return
    p, loss = f.fit()
    print(f"fitted loss {loss:.5f}\n\n{'':10s}{'config':>8s}{'fitted':>8s}")
    for k in START:
        print(f"{k:10s}{float(live[k]):8.1f}{p[k]:8.1f}")


if __name__ == '__main__':
    main()
