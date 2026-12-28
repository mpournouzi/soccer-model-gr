"""The odds shadow (soccermodel/odds_shadow.py), without network or the real odds file."""

import numpy as np
import pandas as pd
import pytest

from soccermodel.odds_shadow import attach_odds, club_states, download, load_odds, market_loss, parse_season, tilted

COLUMNS = [['AvgCH', 'AvgCD', 'AvgCA'], ['PSCH', 'PSCD', 'PSCA']]
OC = {'first_season': '2025-26', 'url': 'x/{season}/G1.csv', 'columns': COLUMNS}


def season_file(rows, cols='AvgCH,AvgCD,AvgCA'):
    return ('\ufeffDiv,Date,HomeTeam,AwayTeam,' + cols + '\n' + '\n'.join(rows) + '\n').encode('utf-8')


def test_states_use_earlier_matches_only():
    dates = ['2026-09-01', '2026-09-08', '2026-09-15']
    f, state, _ = club_states(dates, ['A', 'A', 'B'], ['B', 'B', 'A'], np.array([1.0, np.nan, 5.0]), 0.3)
    assert f == pytest.approx([0, 0.6, -0.6])               # the match being priced never counts, whatever its odds
    assert state['B'] == pytest.approx(-0.3 + 0.3 * 5.6) and state['A'] == pytest.approx(-state['B'])


def test_states_lapse_without_odds():
    f, _, last = club_states(['2024-01-01', '2026-01-01'], ['A', 'A'], ['B', 'C'], np.array([1.0, np.nan]), 0.3, max_age=365)
    assert f[1] == 0 and last['A'] == pd.Timestamp('2024-01-01')


def test_tilt_moves_the_logit_and_keeps_a_distribution():
    p = tilted(0.5, 0.3, 0.2, 0.4)
    assert sum(p) == pytest.approx(1)
    assert np.log(p[0] / p[2]) == pytest.approx(np.log(0.5 / 0.2) + 0.4)
    assert tilted(0.5, 0.3, 0.2, 0.0) == pytest.approx((0.5, 0.3, 0.2))


def test_season_file_uses_the_first_closing_columns_there_are():
    r = parse_season(season_file(['G1,22/08/26,AEK,Aris,1.5,4,7', 'G1,23/08/2026,PAOK,OFI,,,'], 'PSCH,PSCD,PSCA'), '2026-27', COLUMNS)
    assert r.to_dict('records') == [{'season': '2026-27', 'date': '2026-08-22', 'home': 'AEK', 'away': 'Aris',
                                     'odds1': 1.5, 'oddsX': 4.0, 'odds2': 7.0}]


def test_download_fills_every_season_once_then_only_this_one_and_never_shrinks(tmp_path):
    path, asked = tmp_path / 'odds' / 'SL1.csv', []

    def source(files):
        def fetch(url):
            asked.append(url)
            return files[url]
        return fetch
    one = 'G1,22/08/2026,AEK,Aris,1.5,4,7'
    files = {'x/2526/G1.csv': season_file(['G1,20/08/2025,AEK,OFI,1.4,4,8']), 'x/2627/G1.csv': season_file([one])}
    download(path, OC, '2026-27', source(files), log=lambda m: None)
    assert asked == ['x/2526/G1.csv', 'x/2627/G1.csv'] and len(pd.read_csv(path)) == 2
    files['x/2627/G1.csv'] = season_file([one, 'G1,29/08/2026,OFI,AEK,6,4,1.6'])
    download(path, OC, '2026-27', source(files), log=lambda m: None)
    assert asked[2:] == ['x/2627/G1.csv'] and len(pd.read_csv(path)) == 3
    files['x/2627/G1.csv'] = season_file([one])
    download(path, OC, '2026-27', source(files), log=lambda m: None)
    assert len(pd.read_csv(path)) == 3


def test_odds_are_renamed_cleaned_and_joined_within_a_day(tmp_path):
    path = tmp_path / 'o.csv'
    path.write_text('season,date,home,away,odds1,oddsX,odds2\n2026-27,2026-09-06,AEK,Aris,1.9,3.8,3.8\n'
                    '2026-27,2026-09-07,OFI,PAOK,24,34,30\n')                                     # broken quote
    o = load_odds(path, {'AEK': 'AEK Athens'})
    assert o['home'].tolist() == ['AEK Athens'] and o[['mk1', 'mkX', 'mk2']].sum(axis=1).tolist() == pytest.approx([1])
    m = pd.DataFrame({'date': pd.to_datetime(['2026-12-01', '2026-09-07']), 'home': 'AEK Athens', 'away': 'Aris'})
    assert attach_odds(m, o)['mk1'].isna().tolist() == [True, False]


def test_market_loss_scores_only_predictions_from_before_the_match():
    log = pd.DataFrame([{'competition': 'sl1', 'date': '2027-01-10', 'home': 'A', 'away': 'B', 'last_run': '2027-01-08 09:00',
                         'prob1_live': .4, 'probX_live': .3, 'prob2_live': .3, 'prob1_shadow': .5, 'probX_shadow': .3, 'prob2_shadow': .2}])
    res = pd.DataFrame({'date': pd.to_datetime(['2027-01-09']), 'home': ['A'], 'away': ['B'], 'hg_90': [2], 'ag_90': [0]})
    odds = pd.DataFrame({'date': pd.to_datetime(['2027-01-09']), 'home': ['A'], 'away': ['B'], 'mk1': [.6], 'mkX': [.25], 'mk2': [.15]})
    s = market_loss(log, res, odds)
    assert s['matches with odds'] == 1
    assert (s['live'], s['shadow'], s['closing odds']) == pytest.approx(tuple(-np.log([.4, .5, .6])), abs=1e-5)
    assert market_loss(log, res.assign(date=pd.Timestamp('2027-01-08')), odds) == {}
    assert market_loss(log.iloc[:0], res, odds) == {}
