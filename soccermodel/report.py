"""Matchday report: README.md (rendered by GitHub) and one Excel workbook with every table."""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def _md(df: pd.DataFrame) -> str:
    """Minimal markdown table (avoids the optional `tabulate` dependency)."""
    def fmt(v):
        if isinstance(v, float):
            return '' if pd.isna(v) else f'{v:g}'
        return str(v)
    header = '| ' + ' | '.join(map(str, df.columns)) + ' |'
    sep = '|' + '|'.join('---' for _ in df.columns) + '|'
    rows = ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join([header, sep, *rows])


def _odds_view(next_df: pd.DataFrame) -> pd.DataFrame:
    cols = (['group'] if 'group' in next_df else []) + ['date', 'home', 'away', 'odds1', 'oddsX', 'odds2', 'oddsO25', 'oddsU25', 'expg1', 'expg2']
    view = next_df[cols].rename(columns={'odds1': '1', 'oddsX': 'X', 'odds2': '2',
                                         'oddsO25': 'O2.5', 'oddsU25': 'U2.5'})
    # non-breaking hyphens: GitHub otherwise wraps dates in wide tables
    return view.assign(date=view['date'].astype(str).str.replace('-', '‑'))


def _outright_view(outrights: pd.DataFrame) -> pd.DataFrame:
    return outrights[['team'] + [c for c in outrights.columns if c.endswith(' %') or c.endswith(' Yes')]]


def _scale_note(p: dict) -> str:
    s = p.get('scale', 400)
    if isinstance(s, dict):
        return f"scale {p['scale_now']:.0f} now ({s['start']:.0f} at the season's start, {s['end']:.0f} at its end) · "
    return f"scale {s:.0f} · " if s != 400 else ''


def write_report(summary: dict, out_dir: Path):
    cfg = summary['cfg']
    results = summary['results']
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    lines = [f"# {cfg['name']} {cfg['season']} — matchday report", '',
             f"Results up to **{results['date'].max():%Y-%m-%d}** ({len(results):,} matches). "
             f"Generated {stamp}. Full tables are in the CSV files next to this report and in `report.xlsx`.", '']

    lines += ['<details>', '<summary>How to read this page</summary>', '',
              '- **1, X, 2**: odds of a home win, a draw and an away win after 90 minutes. **O2.5 / U2.5**: more or fewer than 2.5 '
              'goals. All odds include a margin of about 8%.',
              '- **expg1, expg2**: goals the model expects from the home and the away side (not the shot-based xG).',
              '- **P W D L GF GA GD Pts**: played, won, drawn, lost, goals for, goals against, goal difference, points. '
              '**exp_pts, exp_pos**: average points and position at the end of the simulated seasons.',
              '- **"Winner %"** and similar: the share of simulated seasons in which it happened. **Yes** and **No** are the odds.',
              '- **Elo**: the rating. **Tilt**: above 1, the club\'s matches have more goals than average. **HFA**: home advantage in '
              'Elo points. **Scale**: how much a rating gap counts (smaller = more).', '',
              'How it all works: [docs/PIPELINE.md](../../docs/PIPELINE.md). This is a statistical model, not betting advice; '
              '[bookmakers forecast better](../../docs/ACCURACY.md#against-a-bookmaker).', '', '</details>', '']

    if summary['warnings']:
        lines += ['> **Warnings**', *[f'> - {w}' for w in summary['warnings']], '']

    for lg in summary['leagues'].values():
        p = lg['params']
        lines += [f"## {lg['name']}", '',
                  f"HFA {p['hfa']:.1f} Elo · draw rate {p['draw_rate']:.3f}"
                  + (f" (level teams; league average {p['league_draw_rate']:.3f})" if 'league_draw_rate' in p else '')
                  + f" · goals/game {p['total_goals']:.2f} · "
                  + _scale_note(p)
                  + (f"rating error in the simulations ±{p['rating_error']:.0f} Elo · " if p.get('rating_error') else '')
                  + ('goals model blended into the 1X2 odds · ' if p.get('goals_blend') else '')
                  + f"{lg['remaining']} matches left in the fixture list", '']
        if lg.get('phases'):
            if lg.get('grouped') and len(lg['phases']) > 1:             # groups of different sizes
                lines += ['After the fixture list each group splits by position (the split depends on its size):', '',
                          *[f'- {p}' for p in lg['phases']], '']
            else:
                lines += [f"After the fixture list the table splits: {lg['phases'][0]}.", '']
        if lg.get('stakes'):
            shift = lg['stakes'].get('shift', 70)
            names = lg['settled']
            if not names:
                lines += ["Stakes: every side still has something to play for, so no prices are adjusted.", '']
            elif len(names) <= 10:
                lines += [f"Stakes: {', '.join(names)} have nothing left to play for and are priced −{shift:g} Elo "
                          "in their remaining matches.", '']
            else:
                lines += ['<details>', f"<summary>Stakes: {len(names)} sides have nothing left to play for and are priced "
                          f"−{shift:g} Elo in their remaining matches</summary>", '', ', '.join(names), '', '</details>', '']
        if len(lg['next']):
            lines += ['### Next matches', '', _md(_odds_view(lg['next'])), '']
        table = lg['table'].merge(lg['positions'][['team', 'exp_pts', 'exp_pos']], on='team')
        if not lg.get('grouped'):
            lines += ['### Table and projection', '', _md(table), '',
                      '### Outrights', '', _md(_outright_view(lg['outrights'])), '']
            if lg.get('regular'):
                reg = lg['regular']
                view = lg['table'][['team', 'P', 'Pts']].merge(
                    reg['positions'][['team', 'exp_pts', 'exp_pos']], on='team').merge(
                    _outright_view(reg['outrights']), on='team').sort_values('exp_pos')
                lines += ['### Regular season (before the play-off split)', '', _md(view), '']
            continue
        if lg.get('final_markets'):
            m = lg['final_markets'][0]
            top = lg['outrights'].sort_values(m, ascending=False).head(12)
            lines += [f"### {m[:-2]} (group winners' play-off groups)", '',
                      _md(top[['group', 'team'] + [c for c in top.columns if c in lg['final_markets'] or
                                                   c.replace(' Yes', ' %') in lg['final_markets']]]), '']
        lines += ['### Tables, projections and outrights by group', '']
        for g, grp in table.groupby('group', sort=False):
            outr = lg['outrights'][lg['outrights']['group'] == g].drop(columns='group')
            lines += ['<details>', f'<summary>Group {g} — leader {grp.iloc[0]["team"]}</summary>', '',
                      _md(grp.drop(columns='group')), '', _md(_outright_view(outr)), '', '</details>', '']

    for cup in summary['cups'].values():
        source = 'draw from cup file' if cup['drawn'] else 'random draw (draw not entered yet)'
        p = cup['params']
        by_league = cup['league_hfa'] if p.get('hfa_by_club') else {}
        hfa = ' / '.join(f"{v:.1f}" for _, v in sorted(by_league.items())) or f"{p['hfa']:.1f}"
        phases = (f"HFA {hfa} Elo" + (' (home club from division ' + ' / '.join(map(str, sorted(by_league))) + ')' if by_league else '')
                  + f" · draw rate {p['draw_rate']:.3f} (level teams) · goals/game {p['total_goals']:.2f} · "
                  + _scale_note(p)).removesuffix(' · ')
        lines += [f"## {cup['name']}", '', (f"League phase of {len(cup['start'])} teams, then knockout" if cup.get('league_phase') is not None else
                                           f"{len(cup['start'])} teams in the first remaining round") + f" · {source}", '',
                  f"{phases}", '']
        if cup['next'] is not None and len(cup['next']):
            lines += ['### Next matches', '', _md(_odds_view(cup['next'])), '']
        if cup.get('league_phase') is not None:
            lp = cup['league_phase']
            keep = [c for c in lp.columns if not c.endswith(' No')]
            lines += ['### League phase', '', _md(lp[keep]), '']
        lines += ['### Outrights', '', _md(_outright_view(cup['outrights'])), '']

    top = summary['ratings'].head(30)[['team', 'elo', 'tilt', 'last_tournament']]
    lines += ['## Top 30 Elo ratings', '', _md(top), '']
    (out_dir / 'README.md').write_text('\n'.join(lines), encoding='utf-8')

    with pd.ExcelWriter(out_dir / 'report.xlsx') as xl:
        summary['ratings'].to_excel(xl, sheet_name='Ratings', index=False)
        summary['params'].to_excel(xl, sheet_name='Parameters', index=False)
        for key, lg in summary['leagues'].items():
            for part, df in (('table', lg['table']), ('next', lg['next']),
                             ('outrights', lg['outrights']), ('positions', lg['positions'])):
                df.to_excel(xl, sheet_name=f'{key} {part}'[:31], index=False)
            if lg.get('regular'):
                lg['regular']['outrights'].to_excel(xl, sheet_name=f'{key} regular season'[:31], index=False)
        for key, cup in summary['cups'].items():
            cup['outrights'].to_excel(xl, sheet_name=f'{key} outrights'[:31], index=False)
            if cup.get('league_phase') is not None:
                cup['league_phase'].to_excel(xl, sheet_name=f'{key} league phase'[:31], index=False)
            if cup['next'] is not None:
                cup['next'].to_excel(xl, sheet_name=f'{key} next'[:31], index=False)
