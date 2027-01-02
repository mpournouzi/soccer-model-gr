"""
Loading and validating the country data folder.

Scores can be entered in two places, and either works:
  * a new row in results.csv, or
  * the hg/ag columns of a row in a league fixtures file or a cup draw file.
Rows scored in fixture/draw files are merged into the results on load (skipping any
match already present in results.csv, see match_results), so nothing has to be copied around by hand.
"""

import difflib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .cup import cup_rounds

RESULT_COLS = ['tournament', 'season', 'date', 'home', 'away', 'hg', 'ag', 'hg_90', 'ag_90']
SCORE_COLS = ['hg', 'ag', 'hg_90', 'ag_90']


class DataError(Exception):
    pass


def load_config(country_dir: Path) -> dict:
    with open(country_dir / 'config.yaml', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['dir'] = Path(country_dir)
    cfg['season'] = str(cfg['season'])
    cfg.setdefault('aliases', {})
    cfg.setdefault('leagues', {})
    cfg.setdefault('cups', {})
    cfg['aliases'] = cfg['aliases'] or {}
    name = lambda t: cfg['aliases'].get(t, t)                     # clubs named in the config follow the aliases too
    for lg in cfg['leagues'].values():
        lg['adjustments'] = {name(t): v for t, v in (lg.get('adjustments') or {}).items()}
        lg['ineligible'] = {m: [name(t) for t in ts] for m, ts in (lg.get('ineligible') or {}).items()}
    return cfg


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={'season': str}, keep_default_na=True, encoding='utf-8')
    df.columns = [c.strip() for c in df.columns]
    clubs = [c for c in ('home', 'away') if c in df]
    blank = df[clubs].isna().any(axis=1) | df[clubs].astype(str).apply(lambda s: s.str.strip().eq('')).any(axis=1)
    if blank.any():
        raise DataError(f"{path.name}: a club name is missing:\n{_list_rows(df[blank])}")
    for col in clubs:
        df[col] = df[col].astype(str).str.strip()
    if 'winner' in df:
        df['winner'] = df['winner'].astype(object).map(lambda v: v if pd.isna(v) else str(v).strip() or None)
    return df


def _apply_aliases(df: pd.DataFrame, aliases: dict) -> pd.DataFrame:
    if aliases:
        for col in ('home', 'away', 'winner'):
            if col in df:
                df[col] = df[col].replace(aliases)
    return df


def _list_rows(rows: pd.DataFrame) -> str:
    """Rows with their line number in the file (header = line 1)."""
    return "\n".join(f"  line {i + 2}: " + ', '.join('' if pd.isna(v) else str(v) for v in r)
                     for i, r in zip(rows.index[:10], rows.head(10).itertuples(index=False)))


def _complete_scores(df: pd.DataFrame, where: str, required: bool = False) -> pd.DataFrame:
    """Whole-number scores; hg_90/ag_90 are only needed when they differ from the final score."""
    raw = df.copy()
    for col in SCORE_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce') if col in df else np.nan
    typed = pd.concat([raw[c].notna() & raw[c].astype(str).str.strip().ne('') if c in raw else df[c].notna()
                       for c in SCORE_COLS], axis=1, keys=SCORE_COLS)
    odd = ((df[SCORE_COLS].isna() & typed) | (df[SCORE_COLS] < 0) | (df[SCORE_COLS] % 1 > 0)
           | np.isinf(df[SCORE_COLS])).any(axis=1)
    half = (df['hg'].isna() != df['ag'].isna()) | (df['hg'].isna() & typed.any(axis=1))
    bad = raw[odd | half | (required & df['hg'].isna())]
    if len(bad):
        raise DataError(f"{where}: scores must be whole numbers, one in hg and one in ag:\n{_list_rows(bad)}")
    df['hg_90'] = df['hg_90'].fillna(df['hg'])
    df['ag_90'] = df['ag_90'].fillna(df['ag'])
    return df


def _dates(raw: pd.Series, where: str, rows: pd.DataFrame, blank_ok: bool = False) -> pd.Series:
    """YYYY-MM-DD dates; blank or TBD -> NaT where allowed."""
    text = raw.astype('string').str.strip().fillna('')
    blank = text.str.upper().isin(['', 'TBD', 'TBA', 'NAT', 'NAN'])
    out = pd.to_datetime(text.where(~blank), format='ISO8601', errors='coerce')
    bad = out.isna() & ~(blank if blank_ok else False)
    if bad.any():
        raise DataError(f"{where}: dates must look like 2027-01-31:\n{_list_rows(rows[bad])}")
    return out


def load_fixture_file(path: Path, aliases: dict) -> pd.DataFrame:
    df = _apply_aliases(_read_csv(path), aliases)
    if 'winner' in df:
        has_score = df[[c for c in ('hg', 'ag') if c in df]].notna().any(axis=1)
        bad = df[df['winner'].notna() & ~has_score]
        if len(bad):
            raise DataError(f"{path.name}: a `winner` needs the score too:\n{_list_rows(bad)}")
    df['date'] = _dates(df['date'] if 'date' in df else pd.Series(pd.NA, df.index), path.name, df, blank_ok=True)
    df = _complete_scores(df, path.name)
    df['played'] = df['hg'].notna()
    if 'group' in df:                               # one blank group makes pandas read 1 as 1.0
        df['group'] = df['group'].map(lambda g: '' if pd.isna(g) else f'{g:g}' if isinstance(g, float) else str(g).strip())
    return df


def fixture_phase(fixtures: pd.DataFrame) -> pd.Series:
    """The `phase` of every fixture row, '' for the regular fixture list."""
    if 'phase' not in fixtures:
        return pd.Series('', index=fixtures.index, dtype=object)
    return fixtures['phase'].fillna('').astype(str).str.strip()


def match_results(fixtures: pd.DataFrame, results: pd.DataFrame, max_days: float = None) -> dict:
    """
    fixture row -> result row (index labels) of the same home and away club in one competition and season.
    The same pair can meet twice (regular season and play-off phase): each result goes to the fixture nearest
    in date, one result per fixture. max_days: leave a result without a fixture that near unmatched.
    """
    by_pair, out = {}, {}
    for r in results[['home', 'away', 'date']].itertuples():
        by_pair.setdefault((r.home, r.away), []).append((r.Index, r.date))
    rows = {}
    for f in fixtures[['home', 'away', 'date']].itertuples():
        rows.setdefault((f.home, f.away), []).append((f.Index, f.date))
    for pair, found in by_pair.items():
        gaps = sorted((abs((d - fd).days) if pd.notna(fd) else 60, n, m)      # no date yet: behind a near fixture
                      for n, (_, fd) in enumerate(rows.get(pair, [])) for m, (_, d) in enumerate(found))
        used_f, used_r = set(), set()
        for gap, n, m in gaps:
            if n not in used_f and m not in used_r and (max_days is None or gap <= max_days):
                used_f.add(n)
                used_r.add(m)
                out[rows[pair][n][0]] = found[m][0]
    return out


def load_results(cfg: dict) -> pd.DataFrame:
    """results.csv plus any scores entered in fixture and cup draw files."""
    base = cfg['dir']
    name = cfg.get('results', 'results.csv')
    results = _apply_aliases(_read_csv(base / name), cfg['aliases'])
    results['date'] = _dates(results['date'], name, results)
    results = _complete_scores(results, name, required=True)

    entered = []

    def add(fixtures, tournament):
        own = results[(results['season'] == cfg['season']) & (results['tournament'] == tournament)]
        known = match_results(fixtures, own)
        new = fixtures[fixtures['played'] & ~fixtures.index.isin(list(known))]
        entered.append(new.assign(tournament=tournament, season=cfg['season']))

    for lg in cfg['leagues'].values():
        add(load_fixture_file(base / lg['fixtures'], cfg['aliases']), lg['tournament'])
    for cup in cfg['cups'].values():
        draw = load_fixture_file(base / cup['draw'], cfg['aliases'])
        for r in cup_rounds(cup):
            add(draw[draw['round'] == r['name']], r['tournament'])

    entered = [e for e in entered if len(e)]
    if entered:
        entered = pd.concat(entered, ignore_index=True)
        missing_date = entered['date'].isna()
        if missing_date.any():
            raise DataError("A scored fixture has no date - add the match date:\n"
                            f"{entered.loc[missing_date, ['tournament', 'home', 'away']].to_string()}")
        results = pd.concat([results, entered[RESULT_COLS]], ignore_index=True)

    for col in SCORE_COLS:
        results[col] = results[col].astype(int)
    results['season'] = results['season'].astype(str)
    return results[RESULT_COLS].sort_values('date', kind='stable').reset_index(drop=True)


def load_cup_draw(cfg: dict, cup: dict, results: pd.DataFrame) -> pd.DataFrame:
    """The cup's draw file, with the scores that were entered in results.csv instead."""
    draw = load_fixture_file(cfg['dir'] / cup['draw'], cfg['aliases'])
    draw['tie'] = draw.get('tie', pd.Series(range(1, len(draw) + 1))).fillna(0).astype(int)
    draw['leg'] = draw['leg'].fillna(1).astype(int) if 'leg' in draw else 1
    draw['winner'] = draw['winner'].astype(object) if 'winner' in draw else None
    season = results[results['season'] == cfg['season']]
    for r in cup_rounds(cup):
        rows = draw[(draw['round'] == r['name'])]
        for i, k in match_results(rows, season[season['tournament'] == r['tournament']]).items():
            if not draw.loc[i, 'played']:
                draw.loc[i, SCORE_COLS] = season.loc[k, SCORE_COLS].astype(float).values
                draw.loc[i, 'played'] = True
    return draw


def load_initial_elo(cfg: dict) -> dict:
    """
    Starting ratings. A team with aliases starts from the rating of whichever of its names
    appears first in results.csv (e.g. Iraklis Thessaloniki 2013 -> shown as Iraklis 1908 later).
    """
    df = _read_csv(cfg['dir'] / cfg.get('initial_elo', 'initial_elo.csv'))
    df['team'] = df['team'].astype(str).str.strip()
    ini = dict(zip(df['team'], df['ini_elo'].astype(float)))
    if cfg['aliases']:
        raw = _read_csv(cfg['dir'] / cfg.get('results', 'results.csv'))
        raw['date'] = pd.to_datetime(raw['date'], errors='coerce')
        long = pd.concat([raw[['date', 'home']].set_axis(['date', 'team'], axis=1),
                          raw[['date', 'away']].set_axis(['date', 'team'], axis=1)])
        first_seen = long.groupby('team')['date'].min()
        names = {}
        for src, dst in cfg['aliases'].items():
            names.setdefault(dst, {dst}).add(src)
        for dst, group in names.items():
            seen = [n for n in group if n in first_seen.index and n in ini]
            if seen:
                ini[dst] = ini[min(seen, key=lambda n: first_seen[n])]
    return ini


def check_team_names(names, known: set, where: str):
    """Fail loudly on unknown team names (usually a typo) and suggest the closest match."""
    unknown = sorted(set(names) - known)
    if not unknown:
        return
    lines = []
    for team in unknown:
        close = difflib.get_close_matches(team, known, n=3, cutoff=0.6)
        hint = f" - did you mean {', '.join(repr(c) for c in close)}?" if close else \
               " - if this is a new club, add it to initial_elo.csv"
        lines.append(f"  '{team}'{hint}")
    raise DataError(f"Unknown team name(s) in {where}:\n" + "\n".join(lines))


def check_alias_overlap(cfg: dict):
    """
    An alias joins one club's names. Two names are two clubs if they played each other, or if
    joining them would give the club two matches on the same day (e.g. Chania and AOX Kissamikos,
    both in the Football League 2013-17). Using both names in one season is fine (Panionios2 in
    old rows, Panionios in new ones).
    """
    if not cfg['aliases']:
        return
    raw = _read_csv(cfg['dir'] / cfg.get('results', 'results.csv'))
    raw['date'] = pd.to_datetime(raw['date'], errors='coerce')
    groups = {}
    for src, dst in cfg['aliases'].items():
        groups.setdefault(dst, {dst}).add(src)
    problems = []
    for dst, names in groups.items():
        names = sorted(names)
        dates = {n: set(raw.loc[(raw['home'] == n) | (raw['away'] == n), 'date']) for n in names}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                met = ((raw['home'] == a) & (raw['away'] == b)) | ((raw['home'] == b) & (raw['away'] == a))
                both = sorted(dates[a] & dates[b])
                if met.any():
                    problems.append(f"  '{a}' and '{b}' played each other ({raw.loc[met, 'date'].min():%Y-%m-%d})")
                elif both:
                    problems.append(f"  '{a}' and '{b}' both played on {both[0]:%Y-%m-%d}"
                                    + (f" (+{len(both) - 1} more days)" if len(both) > 1 else ''))
    if problems:
        raise DataError("Aliased names look like different clubs - remove the alias or fix the names:\n"
                        + "\n".join(problems))


def check_labels(results: pd.DataFrame, cfg: dict, today: pd.Timestamp = None):
    """Competition labels, season labels and dates that can't be right (e.g. tournament and season swapped)."""
    known = set(cfg.get('tournaments') or {})
    if known:
        odd = results.loc[~results['tournament'].isin(known), 'tournament']
        if len(odd):
            swapped = odd.astype(str).str.fullmatch(r'\d{4}(-\d{2})?')
            counts = odd.astype(str).value_counts()
            lines = [f"  '{label}' ({n} rows)" for label, n in counts.head(10).items()]
            hint = 'tournament and season look swapped' if swapped.any() else \
                'fix the label, or add a new competition under `tournaments` in config.yaml'
            raise DataError(f"Unknown competition label(s) in the results - {hint}:\n" + "\n".join(lines))
    bad = results[~results['season'].str.fullmatch(r'\d{4}(-\d{2})?')]
    if len(bad):
        raise DataError(f"Season labels must look like 2026-27 or 2026:\n{bad.head().to_string()}")
    split = results[results['season'].str.contains('-')]
    start = split['season'].str[:4].astype(int)
    months = (split['date'].dt.year - start) * 12 + split['date'].dt.month        # 7 = July of the first year
    bad = split[(months < 7) | (months > 21)]                                     # to September: 2019-20 ended late
    if len(bad):
        raise DataError(f"Match dates outside their season:\n{bad.head().to_string()}")
    today = today or pd.Timestamp.now().normalize()
    bad = results[results['date'] > today + pd.Timedelta(days=1)]                 # a day's slack for time zones
    if len(bad):
        raise DataError(f"Results dated in the future:\n{bad.head().to_string()}")


def same_day_doubles(results: pd.DataFrame) -> pd.DataFrame:
    """Matches of a club that has two or more on one day: one of them has a wrong date or a wrong club."""
    side = pd.concat([results.assign(team=results['home']), results.assign(team=results['away'])])
    return side[side.duplicated(['team', 'date'], keep=False)].sort_values(['date', 'team'], kind='stable')


def _describe_doubles(doubles: pd.DataFrame) -> list:
    return [f"{team} on {date:%Y-%m-%d}: " + ' and '.join(
                f"{m.home}-{m.away} {m.hg}-{m.ag}" for m in g.itertuples())
            for (date, team), g in doubles.groupby(['date', 'team'])]


def data_warnings(results: pd.DataFrame, cfg: dict) -> list:
    """Doubts about past seasons, which don't stop a run (in the current season they are errors, see validate)."""
    doubles = same_day_doubles(results)
    return [f"two matches in a day, {d}" for d in _describe_doubles(doubles[doubles['season'] != cfg['season']])]


def validate(results: pd.DataFrame, initial_elo: dict, cfg: dict):
    check_labels(results, cfg)
    check_alias_overlap(cfg)
    doubles = same_day_doubles(results[results['season'] == cfg['season']])
    if len(doubles):
        raise DataError("A club can't play twice in a day - fix the date or the club name:\n  "
                        + "\n  ".join(_describe_doubles(doubles)))
    known = set(initial_elo)
    check_team_names(pd.concat([results['home'], results['away']]), known, 'results')
    bad = results[(results['hg_90'] > results['hg']) | (results['ag_90'] > results['ag'])]
    if len(bad):
        raise DataError(f"hg_90/ag_90 cannot exceed the final score:\n{bad.to_string()}")
    season = results[results['season'] == cfg['season']]
    for lg in cfg['leagues'].values():
        fx = load_fixture_file(cfg['dir'] / lg['fixtures'], cfg['aliases'])
        check_team_names(pd.concat([fx['home'], fx['away']]), known, lg['fixtures'])
        check_league(lg, fx, season[season['tournament'] == lg['tournament']])
    for cup in cfg['cups'].values():
        draw = load_cup_draw(cfg, cup, results)
        names = pd.concat([draw['home'], draw['away']])
        check_team_names(names[~names.str.startswith('W:')], known, cup['draw'])
        entrants = [t for r in cup['rounds'] for t in (r.get('entrants') or [])]
        check_team_names(entrants, known, f"{cup['name']} entrants in config.yaml")
        check_cup_draw(cup, draw)


def check_league(lg: dict, fixtures: pd.DataFrame, played: pd.DataFrame):
    """The config's club names, the phase names and this season's results against one league's fixture list."""
    clubs = set(fixtures['home']) | set(fixtures['away'])
    check_team_names(lg.get('adjustments') or {}, clubs, f"{lg['name']} adjustments in config.yaml")
    check_team_names([t for ts in (lg.get('ineligible') or {}).values() for t in ts], clubs,
                     f"{lg['name']} ineligible in config.yaml")
    phases = lg.get('phases') or []
    phases = [p for ps in phases.values() for p in ps] if isinstance(phases, dict) else phases
    allowed = {p['name'] for p in phases} | {g['name'] for g in lg.get('final_groups') or []}
    odd = sorted(set(fixture_phase(fixtures)) - allowed - {''})
    if odd:
        raise DataError(f"{lg['fixtures']}: unknown phase {', '.join(map(repr, odd))} - use {', '.join(sorted(allowed)) or 'none'}")
    found = match_results(fixtures, played)
    extra = played[~played.index.isin(list(found.values()))]
    if len(extra):
        rows = "\n".join(f"  {m.date:%Y-%m-%d} {m.home}-{m.away} {m.hg}-{m.ag}" for m in extra.head(10).itertuples())
        raise DataError(f"{lg['name']} results without a match in {lg['fixtures']}. Entered twice, home and away swapped, "
                        f"wrong competition label, or a play-off match whose fixtures aren't in that file yet:\n{rows}")

    # a result far from its own fixture's date, on the date of the same clubs' unplayed match the other way round
    open_rows = fixtures[~fixtures['played'] & ~fixtures.index.isin(list(found))]
    reverse = {(f.away, f.home): f.date for f in open_rows.itertuples() if pd.notna(f.date)}
    for i, k in found.items():
        m, planned = played.loc[k], fixtures.loc[i, 'date']
        other = reverse.get((m['home'], m['away']))
        if other is not None and abs((m['date'] - other).days) <= 3 and not abs((m['date'] - planned).days) <= 3:
            raise DataError(f"{lg['name']}: {m['date']:%Y-%m-%d} {m['home']}-{m['away']} looks like home and away are swapped: "
                            f"{lg['fixtures']} has {m['away']}-{m['home']} then. If the clubs did swap venues, swap the dates "
                            "of their two matches there")


def check_cup_draw(cup: dict, draw: pd.DataFrame):
    """Every finished knockout tie must say who went through, and `winner` must agree with the score."""
    for r in cup['rounds']:
        for tie, legs in draw[draw['round'] == r['name']].groupby('tie'):
            legs = legs.sort_values('leg')
            for m in legs[legs['winner'].notna()].itertuples():
                if m.winner not in (m.home, m.away):
                    raise DataError(f"{cup['draw']}: {r['name']} {m.home}-{m.away}: winner '{m.winner}' is not one of the two clubs")
            if tie == 0 or len(legs) < int(r.get('legs', 1)) or not legs['played'].all():
                continue
            goals = {}
            for m in legs.itertuples():
                goals[m.home] = goals.get(m.home, 0) + m.hg
                goals[m.away] = goals.get(m.away, 0) + m.ag
            for w in legs['winner'].dropna():
                if goals[w] < max(goals.values()):
                    raise DataError(f"{cup['draw']}: {r['name']} tie {tie}: winner '{w}' lost on the score - fix the score or `winner`")
            if len(set(goals.values())) == 1 and not legs['winner'].notna().any():
                last = legs.iloc[-1]
                raise DataError(f"{cup['draw']}: {r['name']} {last['home']}-{last['away']} finished level - put the club that "
                                "went through in `winner`, or give it one extra goal in hg/ag")
