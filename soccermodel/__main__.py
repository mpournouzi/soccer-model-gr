"""
Command line:

    python -m soccermodel update greece           # full matchday run
    python -m soccermodel update greece --sims 2000  # quicker run while checking
    python -m soccermodel check greece            # validate data only (names, labels, dates, scores)
    python -m soccermodel shadow greece           # after update: price with the other engine, compare
    python -m soccermodel odds-shadow greece --download  # after update: prices corrected by past closing odds, compare
"""

import argparse
import sys
from pathlib import Path

from .data import DataError, data_warnings, load_config, load_initial_elo, load_results, validate
from .odds_shadow import odds_shadow
from .pipeline import ROOT, update
from .shadow import shadow


def main(argv=None):
    parser = argparse.ArgumentParser(prog='soccermodel')
    parser.add_argument('command', choices=['update', 'check', 'shadow', 'odds-shadow'])
    parser.add_argument('country', help='folder name under data/, e.g. greece')
    parser.add_argument('--sims', type=int, default=None, help='override number of simulations')
    parser.add_argument('--engine', default=None, help='shadow: rating engine to compare (default: the one that is not live)')
    parser.add_argument('--download', action='store_true', help="odds-shadow: fetch this season's closing odds first")
    args = parser.parse_args(argv)

    country_dir = ROOT / 'data' / args.country
    if not (country_dir / 'config.yaml').exists():
        parser.error(f"no data/{args.country}/config.yaml")
    if args.engine and args.command != 'shadow':
        parser.error('--engine only works with shadow (the live engine is elo.engine in config.yaml)')
    if args.download and args.command != 'odds-shadow':
        parser.error('--download only works with odds-shadow')
    if args.sims is not None and args.sims < 1:
        parser.error('--sims must be at least 1')
    try:
        if args.command == 'check':
            cfg = load_config(country_dir)
            results = load_results(cfg)
            validate(results, load_initial_elo(cfg), cfg)
            for w in data_warnings(results, cfg):
                print(f"WARNING: {w}")
            print(f"OK: {len(results)} results, latest {results['date'].max():%Y-%m-%d}")
        elif args.command == 'shadow':
            shadow(country_dir, ROOT / 'output' / args.country, engine=args.engine, n_sims=args.sims)
        elif args.command == 'odds-shadow':
            odds_shadow(country_dir, ROOT / 'output' / args.country, fetch=args.download)
        else:
            update(country_dir, ROOT / 'output' / args.country, n_sims=args.sims)
    except DataError as e:
        print(f"DATA ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
