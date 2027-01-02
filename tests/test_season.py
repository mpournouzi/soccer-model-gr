"""A small made-up country taken through a whole season, one stage at a time."""

import itertools

import numpy as np
import pandas as pd
import pytest
import yaml

from soccermodel.data import DataError, load_config, load_initial_elo, load_results, validate
from soccermodel.odds_shadow import odds_shadow
from soccermodel.pipeline import update
from soccermodel.shadow import KEY, PROBS, shadow

TOP = [f'T{i}' for i in range(1, 7)]
LOW = {'1': [f'L{i}' for i in range(1, 5)], '2': [f'M{i}' for i in range(1, 5)]}
CUP = ['T1', 'T2', 'T3', 'L1']
CONFIG = {
    'name': 'Testland', 'season': '2024-25',
    'elo': {'engine': 'hierarchical', 'lambda_match': 'expected_score'},
    'hierarchical': {'plain_top': True, 'tiers': {'TOP': 1, 'LOW': 2},
                     'params': {'q_top': 0, 'q_low': 20, 's_top': 0, 's_low': 130, 'rho': 0, 'up': 0, 'down': 100, 'move': 100,
                                'new': 0, 'new_sd': 200, 'init_sd': 230, 'p_init': 20, 'p_summer': 1}},
    'prediction_params': {'method': 'history', 'draw_model': 'calibrated', 'scale': {'LOW': {'start': 540, 'end': 270}},
                          'goals_halflife': {'TOP': 100}},
    'total_goals': {'method': 'fitted', 'tilt_update': 0.04},
    'goals_model': {'half_life': 100, 'prior': 3, 'blend': {'LOW': {'ratings': 0.45, 'goals': 0.7, 'fade': 28}}},
    'cup_params': {'method': 'host_league', 'scale': 350},
    'tournaments': {'TOP': {'k': 30, 'hfa': 'auto'}, 'LOW': {'k': 30, 'hfa': 'auto'},
                    'CUP LP': {'k': 20, 'hfa': 50}, 'CUP SF': {'k': 20, 'hfa': 50}, 'CUP F': {'k': 20, 'hfa': 0}},
    'margins': {'three_way': 1.08, 'two_way': 1.08, 'outright': 1.08},
    'simulation': {'n_sims': 200, 'seed': 1, 'rating_error': {'TOP': 80, 'LOW': 160}, 'cup_rating_error': True},
    'leagues': {
        'top': {'name': 'Top', 'tournament': 'TOP', 'fixtures': 'top.csv', 'tiebreak': ['h2h_pts', 'GD'],
                'phases': [{'name': 'Title', 'positions': [1, 3], 'rounds': 2, 'carry': 'half_up'},
                           {'name': 'Drop', 'positions': [4, 6], 'rounds': 2, 'carry': 'full'}],
                'markets': {'Winner': [1, 1], 'Relegation': [-1, -1]}},
        'low': {'name': 'Low', 'tournament': 'LOW', 'fixtures': 'low.csv', 'tiebreak': ['h2h_pts', 'h2h_gd'],
                'stakes': {'shift': 70, 'decided': 0.01, 'from': 0.6},
                'phases': [{'name': 'Upper', 'positions': [1, 2], 'rounds': 1}, {'name': 'Lower', 'positions': [3, 4], 'rounds': 1}],
                'markets': {'Group winner': [1, 1]},
                'final_groups': [{'name': 'Final', 'groups': ['1', '2'], 'position': 1, 'rounds': 2, 'markets': {'Promoted': [1, 1]}}]}},
    'cups': {'cup': {'name': 'Cup', 'results_prefix': 'CUP', 'draw': 'cup.csv',
                     'league_phase': {'round': 'LP', 'tournament': 'CUP LP', 'tiebreak': ['GD'], 'markets': {'Top': [1, 1]}},
                     'rounds': [{'name': 'SF', 'tournament': 'CUP SF', 'legs': 2, 'ties': [[1, 4], [2, 3]]},
                                {'name': 'Final', 'tournament': 'CUP F', 'neutral': True, 'ties': [['W:SF-1', 'W:SF-2']]}]}}}


def round_robin(teams, start, gap=3, **extra):
    days = pd.date_range(start, periods=len(teams) * (len(teams) - 1), freq=f'{gap}D')
    return pd.DataFrame([{**extra, 'date': f'{d:%Y-%m-%d}', 'home': h, 'away': a}
                         for d, (h, a) in zip(days, itertools.permutations(teams, 2))])


class Country:
    """The data folder of the made-up country; its clubs win in the order of their number."""

    def __init__(self, folder):
        self.dir, self.rng = folder, np.random.default_rng(0)
        self.files = {'top.csv': round_robin(TOP, '2024-08-20'),
                      'low.csv': pd.concat([round_robin(t, '2024-08-21', group=g) for g, t in LOW.items()]),
                      'cup.csv': round_robin(CUP, '2024-08-22', round='LP').assign(tie=range(1, 13), leg=1)}
        old = [round_robin(t, '2023-08-20', tournament=n) for n, t in (('TOP', TOP), ('LOW', LOW['1']), ('LOW', LOW['2']),
                                                                      ('CUP LP', CUP))]
        self.results = self.play(pd.concat(old)).assign(season='2023-24')
        self.config = yaml.safe_load(yaml.safe_dump(CONFIG))

    def play(self, fixtures):
        edge = fixtures['away'].str[1:].astype(int) - fixtures['home'].str[1:].astype(int)
        return fixtures.assign(hg=self.rng.poisson(np.exp(.4 + .15 * edge)), ag=self.rng.poisson(np.exp(.1 - .15 * edge)))

    def add(self, name, rows):
        self.files[name] = pd.concat([self.files[name], rows], ignore_index=True)

    def score(self, name, rows=slice(None)):
        f = self.files[name].reset_index(drop=True)
        played = self.play(f.loc[rows])
        f.loc[played.index, ['hg', 'ag']] = played[['hg', 'ag']]
        self.files[name] = f

    def enter(self, tournament, *rows):
        """rows: (date, home, away, hg, ag) typed into results.csv"""
        new = pd.DataFrame(rows, columns=['date', 'home', 'away', 'hg', 'ag']).assign(tournament=tournament, season='2024-25')
        self.results = pd.concat([self.results, new], ignore_index=True)

    def save(self):
        for name, f in self.files.items():
            f.to_csv(self.dir / name, index=False)
        self.results.reindex(columns=['tournament', 'season', 'date', 'home', 'away', 'hg', 'ag', 'hg_90', 'ag_90']).to_csv(
            self.dir / 'results.csv', index=False)
        teams = TOP + LOW['1'] + LOW['2']
        pd.DataFrame({'team': teams, 'ini_elo': [1500 - 200 * (t[0] != 'T') for t in teams]}).to_csv(
            self.dir / 'initial_elo.csv', index=False)
        (self.dir / 'config.yaml').write_text(yaml.safe_dump(self.config), encoding='utf-8')

    def check(self):
        self.save()
        cfg = load_config(self.dir)
        results = load_results(cfg)
        validate(results, load_initial_elo(cfg), cfg)
        return results

    def update(self):
        self.save()
        return update(self.dir, self.dir / 'out', log=lambda m: None)


@pytest.fixture
def country(tmp_path):
    return Country(tmp_path)


def test_whole_season(country):
    c = country
    new = c.update()                                                           # nothing played yet
    assert new['leagues']['top']['remaining'] == 30
    for name in c.files:
        c.score(name)
    done = c.update()                                                          # lists finished, no phase fixtures yet
    assert done['leagues']['top']['remaining'] == 0 and done['leagues']['low']['remaining'] == 0
    assert done['leagues']['top']['outrights']['Winner %'].sum() == pytest.approx(100, abs=0.5)

    title = list(done['leagues']['top']['table']['team'][:3])
    drop = [t for t in TOP if t not in title]
    c.add('top.csv', round_robin(title, '2025-01-01', phase='Title'))
    c.add('top.csv', round_robin(drop, '2025-01-02', phase='Drop'))
    order = done['leagues']['low']['table'].groupby('group')['team'].apply(list)
    for g, teams in order.items():
        for name, (h, a) in (('Upper', teams[:2]), ('Lower', teams[2:])):
            c.add('low.csv', pd.DataFrame([{'group': g, 'phase': name, 'date': '2025-01-03', 'home': h, 'away': a}]))
    phase = c.update()
    assert phase['leagues']['top']['remaining'] == 12 and phase['leagues']['low']['remaining'] == 4
    assert phase['leagues']['low']['params']['goals_blend']                    # the goals model still counts in the phase
    assert not phase['warnings']

    # play-off scores count wherever they are typed, although the clubs met in the regular season
    before = phase['leagues']['top']['positions'].set_index('team')['exp_pts']
    f = c.files['top.csv']
    wins = f.index[(f['phase'] == 'Title') & (f['home'] == title[2])]
    n = len(phase['results'])
    f.loc[wins, ['hg', 'ag']] = [5, 0]
    typed = c.update()
    f.loc[wins, ['hg', 'ag']] = np.nan
    c.enter('TOP', *[(f.loc[i, 'date'], f.loc[i, 'home'], f.loc[i, 'away'], 5, 0) for i in wins])
    in_results = c.update()
    for s in (typed, in_results):
        assert len(s['results']) == n + 2 and s['leagues']['top']['remaining'] == 10
        assert s['leagues']['top']['table']['P'].eq(10).all()                  # the regular table stays as it was
    exp = [s['leagues']['top']['positions'].set_index('team')['exp_pts'] for s in (typed, in_results)]
    pd.testing.assert_series_equal(*exp)
    assert exp[0][title[2]] > before[title[2]] + 1

    for g, teams in order.items():                                             # group winners stay first
        c.enter('LOW', ('2025-01-03', teams[0], teams[1], 9, 0), ('2025-01-03', teams[2], teams[3], 1, 1))
    a, b = order['1'][0], order['2'][0]
    c.add('low.csv', round_robin([a, b], '2025-02-01', phase='Final'))
    assert c.update()['leagues']['low']['remaining'] == 2
    c.enter('LOW', ('2025-02-01', a, b, 4, 0), ('2025-02-04', b, a, 0, 0))
    low = c.update()['leagues']['low']
    promoted = low['outrights'].set_index('team')['Promoted %']
    assert promoted[a] == 100 and promoted.drop(a).eq(0).all()
    assert low['table'].groupby('group').size().tolist() == [4, 4]

    c.score('top.csv')                                                         # the rest of the season
    c.files['top.csv'].loc[wins, ['hg', 'ag']] = [5, 0]
    end = c.update()['leagues']['top']
    assert end['remaining'] == 0 and set(end['outrights']['Winner %']) == {0.0, 100.0}


def test_last_matches_are_scored_once_nothing_is_left_to_play(country):
    c = country
    c.config['odds_shadow'] = {'league': 'top', 'k': 0.3, 'tilt': 0.8, 'max_age_days': 365, 'file': 'odds.csv', 'goals_draw': True,
                               'draw': {'level': 0.37, 'slope': 0.28, 'weight': 0.5, 'cap': 250}}
    for name in c.files:
        c.score(name)
    c.update()
    old = c.results[c.results['tournament'] == 'TOP']
    old[['season', 'date', 'home', 'away']].assign(odds1=2.5, oddsX=3.2, odds2=2.9).to_csv(c.dir / 'odds.csv', index=False)
    m = c.files['top.csv'].iloc[-1]
    row = {**dict(zip(KEY, ('top', m['date'], m['home'], m['away']))), 'last_run': '2024-01-01 09:00', 'first_run': '2024-01-01 09:00'}
    for side in ('live', 'shadow', 'draw', 'both', 'goals'):
        row |= {f'{p}_{side}': v for p, v in zip(PROBS, (.4, .3, .3))}
    for folder, run in (('shadow', shadow), ('odds_shadow', odds_shadow)):
        (c.dir / 'out' / folder).mkdir()
        pd.DataFrame([row]).to_csv(c.dir / 'out' / folder / 'log.csv', index=False)
        run(c.dir, c.dir / 'out', log=lambda m: None)
        assert pd.read_csv(c.dir / 'out' / folder / 'prices.csv').empty
        assert pd.read_csv(c.dir / 'out' / folder / 'score.csv')['matches'].eq(1).all()
        assert 'nan' not in (c.dir / 'out' / folder / 'README.md').read_text(encoding='utf-8').lower()


def test_settings_that_would_silently_spoil_a_forecast_are_refused(country):
    low, top = country.config['leagues']['low'], country.config['leagues']['top']
    for league, change, message in ((low, {'markets': {'Promoted': [1, 1]}}, 'another name'),
                                    (low, {'stakes': {'decided': 5}}, 'share of the simulations'),
                                    (top, {'phases': top['phases'][:1]}, 'exactly once')):
        before = dict(league)
        league.update(change)
        with pytest.raises(ValueError, match=message):
            country.update()
        league.update(before)


def test_cup_without_a_draw_is_skipped(country):
    country.files['cup.csv'] = country.files['cup.csv'].iloc[:0]
    out = country.update()
    assert 'cup' not in out['cups'] and any('Cup' in w for w in out['warnings'])


def cup_level(c, winner, leg2=(1, 1)):
    c.score('cup.csv')
    c.add('cup.csv', pd.DataFrame([{'round': 'SF', 'tie': 1, 'leg': leg, 'date': f'2025-02-0{leg}', 'home': h, 'away': a,
                                    'hg': leg2[0] if leg == 2 else 1, 'ag': leg2[1] if leg == 2 else 1, 'winner': winner if leg == 2 else None}
                                   for leg, h, a in ((1, 'T1', 'T2'), (2, 'T2', 'T1'))]))


def swap(c):
    c.score('top.csv')
    f = c.files['top.csv']
    f.loc[0, ['hg', 'ag']] = np.nan
    c.enter('TOP', (f.loc[0, 'date'], f.loc[0, 'away'], f.loc[0, 'home'], 1, 0))


MISTAKES = {
    'phase name': (lambda c: c.add('top.csv', round_robin(TOP[:3], '2025-01-01', phase='title')), "unknown phase 'title'"),
    'level cup tie': (lambda c: cup_level(c, None), 'finished level'),
    'cup winner': (lambda c: cup_level(c, 'T9'), "winner 'T9' is not one of the two clubs"),
    'cup winner who lost': (lambda c: cup_level(c, 'T1', (3, 1)), "winner 'T1' lost on the score"),
    'infinite score': (lambda c: c.enter('TOP', ('2024-08-20', 'T1', 'T2', np.inf, 1)), 'whole numbers'),
    'blank club': (lambda c: c.enter('TOP', ('2024-08-20', None, 'T2', 1, 0)), 'club name is missing'),
    'half a score': (lambda c: c.files['top.csv'].reset_index(drop=True).pipe(
        lambda f: c.files.update({'top.csv': f.assign(hg=[1] + [None] * 29, ag=None)})), 'line 2'),
    'deduction': (lambda c: c.config['leagues']['top'].update(adjustments={'T01': -3}), "did you mean 'T1'"),
    'wrong league': (lambda c: c.enter('TOP', ('2024-09-01', 'L1', 'L2', 1, 0)), 'L1-L2 1-0'),
    'entered twice': (lambda c: c.enter('TOP', ('2024-08-20', 'T1', 'T2', 1, 0), ('2024-08-27', 'T1', 'T2', 1, 0)),
                      'T1-T2 1-0'),
    'home and away swapped': (swap, 'swapped'),
    'date': (lambda c: c.files.update({'top.csv': c.files['top.csv'].replace('2024-08-20', '20/8/2024')}), 'must look like'),
    'blank score': (lambda c: c.enter('TOP', ('2024-08-20', 'T1', 'T2', 1, None)), 'whole numbers'),
    'text score': (lambda c: c.enter('TOP', ('2024-08-20', 'T1', 'T2', '2-1', None)), 'whole numbers'),
}


@pytest.mark.parametrize('name', MISTAKES)
def test_entry_mistakes_stop_the_run(country, name):
    mistake, message = MISTAKES[name]
    country.check()                                                            # fine without it
    mistake(country)
    with pytest.raises(DataError, match=message):
        country.check()


def test_correct_cup_winner_and_rescheduled_match_pass(country):
    cup_level(country, 'T2')
    country.enter('TOP', ('2024-10-30', 'T1', 'T2', 1, 0))                     # played two months late
    assert len(country.check()) > 0
