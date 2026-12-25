"""Command line: ``pyrocb --help``."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd


def _bbox(text):
    values = tuple(float(x) for x in text.split(","))
    if len(values) != 4 or values[0] >= values[2] or values[1] >= values[3]:
        raise argparse.ArgumentTypeError("expected west,south,east,north")
    return values


def _numbers(kind):
    return lambda text: [kind(x) for x in text.split(",")]


def _fires(args):
    """Fires from a manifest or NGFS file, or from the incident feeds."""
    from .fires import fires_from_ngfs, parse_ngfs_filename, read_manifest
    from .incidents import active_fires
    if getattr(args, "fires", None):
        if not parse_ngfs_filename(args.fires):
            return read_manifest(args.fires)
        return fires_from_ngfs(args.fires, args.location)
    return active_fires(getattr(args, "date", None), bbox=args.bbox)


def _clients(args):
    from .clients import list_clients
    print(list_clients().to_string(index=False))


def _fire_list(args):
    from .fires import write_manifest
    fires = _fires(args)
    write_manifest(fires, args.out)
    print(f"{len(fires)} fires written to {args.out}")


def _fire_pft(args):
    from .fires import write_manifest
    from .forecast import fire_pft_for_day
    from .io import write_table
    args.date = args.day
    fires = _fires(args)
    if not fires:
        sys.exit("no fires found")
    table = fire_pft_for_day(fires, args.day, args.model, bbox=args.bbox, workers=args.workers, cache=args.cache,
                             plume_top_temperatures=args.plume_tops, coarsen=args.coarsen, progress=True)
    write_table(table, args.out, mat=args.mat)
    manifest = Path(args.out).with_name(Path(args.out).stem + "_fires.csv")
    write_manifest(fires, manifest)
    print(f"{len(table)} rows for {table['fire_idx'].nunique()} of {len(fires)} fires: {args.out}, {manifest}")
    if args.map:
        from .plotting import fire_map
        fire_map(fires, table, args.map, workers=args.workers)
        print(f"map: {args.map}")


def _map(args):
    from .dashboard import NORTH_AMERICA, make_dashboard
    from .fires import read_manifest
    hours, step = args.hours or (10 if args.realtime else 72), args.step or (1 if args.realtime else 2)
    page = make_dashboard(args.out, client=args.model, run=args.run_time, hours=hours, step=step,
                          bbox=args.bbox or NORTH_AMERICA, fires=read_manifest(args.fires) if args.fires else None,
                          grid=not args.realtime, grid_coarsen=args.coarsen, clouds=args.realtime,
                          plume_top_temperatures=args.plume_tops, icon=args.icon, publish_to=args.publish,
                          workers=args.workers)
    print(f"map: {page}")


def _point(args):
    from .aggregate import fire_pft
    from .clients import open_client
    from .fires import Fire
    fire = Fire.from_point("point", args.lat, args.lon, elevation=args.elevation)
    box = (args.lon - 1.5, args.lat - 1.5, args.lon + 1.5, args.lat + 1.5)
    ds = open_client(args.model).fetch(args.time, args.lead, box)
    print(fire_pft(ds, [fire], workers=1, plume_top_temperatures=args.plume_tops)
          .drop(columns=["fire_name", "fire_idx"]).to_string(index=False))


def _era5(args):
    from . import era5
    days = pd.date_range(args.start, args.end)
    if args.months:
        days = days[days.month.isin(args.months)]
    days = days[::args.stride] if not args.months else \
        [d for d in days if (d.day - 1) % args.stride == 0]
    failed = era5.run(days, args.out, index=args.index, hours=args.hours, bbox=args.bbox, coarsen=args.coarsen,
                      elevation=args.elevation, plume_top_temperatures=args.plume_tops, workers=args.workers,
                      prefetch=args.prefetch, keep_raw=args.keep_raw)
    if failed:
        sys.exit(f"{len(failed)} days failed; run the same command again to retry them")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pyrocb", description="PyroCb Firepower Threshold (PFT) and fire-weather tools")
    p.add_argument("-v", "--verbose", action="store_true", help="show progress messages")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, run, text):
        s = sub.add_parser(name, help=text, description=text)
        s.set_defaults(run=run)
        return s

    def common(s, bbox=True):
        s.add_argument("--plume-tops", type=_numbers(float), default=[-40.0, -20.0], metavar="C,C",
                       help="plume-top temperatures; write --plume-tops=-40,-20 (default)")
        if bbox:
            s.add_argument("--bbox", type=_bbox, metavar="W,S,E,N", help="write --bbox=-125,32,-104,49")
            s.add_argument("--workers", type=int, help="processes (default: PYROCB_MAX_WORKERS)")
            s.add_argument("--coarsen", type=int, default=1, help="average n x n grid cells")

    add("clients", _clients, "list the data sources")

    s = add("fires", _fire_list, "save the fires burning now or on a date (US and Canada)")
    s.add_argument("--date", help="YYYY-MM-DD; default: now")
    s.add_argument("--bbox", type=_bbox, metavar="W,S,E,N")
    s.add_argument("-o", "--out", default="fires.csv")

    s = add("fire-pft", _fire_pft, "PFT at every fire for a 06-06 UTC day")
    s.add_argument("day", help="YYYY-MM-DD, the date on which the day starts")
    s.add_argument("--fires", help="manifest or NGFS daily summary CSV; default: the incident feeds")
    s.add_argument("--location", choices=("centroid", "max_elevation"), default="centroid",
                   help="which position to use from an NGFS file")
    s.add_argument("--model", default="gfs", help="gfs, fnl, nam, rrfs, ...; see 'pyrocb clients'")
    s.add_argument("--cache", help="also keep the soundings in this SQLite file")
    s.add_argument("--map", help="write an interactive HTML map here")
    s.add_argument("--mat", action="store_true", help="also write a MATLAB .mat file")
    s.add_argument("-o", "--out", default="fire_pft.csv")
    common(s)

    s = add("map", _map, "interactive map of PFT at the fires burning now, from the newest forecast")
    s.add_argument("--realtime", action="store_true",
                   help="only the next 10 hours, hourly, with current clouds and without the PFT layer")
    s.add_argument("--run", dest="run_time", metavar="TIME", help="start of the model run, UTC; default: the newest")
    s.add_argument("--hours", type=int, help="forecast length (72; with --realtime 10)")
    s.add_argument("--step", type=int, help="hours between forecast steps (2; with --realtime 1; gfs needs 3)")
    s.add_argument("--model", default="rrfs", help="rrfs or gfs; others need --run")
    s.add_argument("--fires", help="manifest CSV; default: the incident feeds")
    s.add_argument("--icon", help="image for the browser tab")
    s.add_argument("--publish", metavar="TARGET", help="also copy the page to a folder or user@host:/folder")
    s.add_argument("-o", "--out", default="fire_maps", help="output directory; one folder per run")
    common(s)
    s.set_defaults(coarsen=2)

    s = add("point", _point, "PFT at one place and time")
    s.add_argument("lat", type=float)
    s.add_argument("lon", type=float)
    s.add_argument("time", help="start of the model run, UTC, e.g. '2026-08-01 18:00'")
    s.add_argument("--lead", type=int, default=0, help="forecast hour")
    s.add_argument("--model", default="gfs")
    s.add_argument("--elevation", type=float, help="surface height in m; default ETOPO")
    common(s, bbox=False)

    s = add("era5", _era5, "gridded daily PFT and HDW from ERA5")
    s.add_argument("start")
    s.add_argument("end")
    s.add_argument("-o", "--out", required=True, help="output directory")
    s.add_argument("--months", type=_numbers(int), metavar="6,7,8")
    s.add_argument("--stride", type=int, default=1, help="every n-th day; with --months counted from the 1st")
    s.add_argument("--hours", type=_numbers(int), default=list(range(0, 24, 3)), metavar="18,21")
    s.add_argument("--index", type=_numbers(str), default=["pft"], metavar="pft,hdw")
    s.add_argument("--elevation", choices=("mean", "max"), default="mean")
    s.add_argument("--prefetch", type=int, default=2, help="days to download ahead")
    s.add_argument("--keep-raw", action="store_true", help="keep the downloads (7 GB per day)")
    common(s)
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    args.run(args)


if __name__ == "__main__":
    main()
