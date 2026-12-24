"""The noise of the aircraft around Lisbon airport, on any day, from the tracks that they broadcast."""

import argparse
import datetime
import sys
import webbrowser
from dataclasses import replace
from pathlib import Path

from lisnoise.fetch import NotAvailable
from lisnoise.report import MEANINGS, DayFiles, describe, make_map
from lisnoise.settings import load_settings

METRICS = {name.lower(): name for name in MEANINGS}


def day(text: str) -> datetime.date:
    return datetime.date.fromisoformat(text)


def positive(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lisnoise", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    with_date = argparse.ArgumentParser(add_help=False)
    with_date.add_argument("date", type=day, help="the day (UTC), like 2026-12-02")

    commands.add_parser("fetch", parents=[with_date], help="download what's missing for a day")
    commands.add_parser("flights", parents=[with_date], help="what flew, and on which runway")
    make = commands.add_parser("map", parents=[with_date], help="calculate the noise and make a map")
    make.add_argument("--metric", choices=METRICS, default="lden", help="what the map shows first (default: lden)")
    make.add_argument("--html", type=Path, help="the file to write (default: maps/DATE.html)")
    make.add_argument("--workers", type=positive, help="how many processes calculate")
    make.add_argument("--open", action="store_true", help="show the map in the browser afterwards")
    return parser


def run(args: argparse.Namespace) -> None:
    settings = load_settings()
    if args.command == "fetch":
        DayFiles(args.date).fetch()
    elif args.command == "flights":
        print(describe(DayFiles(args.date).load()))
    elif args.command == "map":
        if args.workers:
            settings = replace(settings, workers=args.workers)
        page = args.html or settings.maps / f"{args.date}.html"
        make_map(args.date, page, METRICS[args.metric], settings)
        if args.open:
            webbrowser.open(page.resolve().as_uri())


def main() -> None:
    args = build_parser().parse_args()
    try:
        run(args)
    except (NotAvailable, ValueError, OSError) as error:  # OSError: no internet, no space, a missing file...
        sys.exit(f"lisnoise: {error}")
