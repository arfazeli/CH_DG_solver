"""Command line for running cases and converting saved solutions."""
import argparse
import logging
from pathlib import Path

import yaml

from phasefield_dg.config import load_yaml


def main():
    parser = argparse.ArgumentParser(prog="phasefield_dg")
    commands = parser.add_subparsers(dest="command", required=True)
    solve = commands.add_parser("run", help="run a YAML case")
    solve.add_argument("case", type=Path)
    solve.add_argument("--out", type=Path)
    solve.add_argument("--max-steps", type=int, help="limit attempted steps")
    solve.add_argument("--set", dest="overrides", action="extend", nargs="+",
                       default=[], metavar="KEY=VALUE")
    solve.add_argument("--gui", action="store_true")
    post = commands.add_parser("post", help="convert saved states to VTU")
    post.add_argument("run_dir", type=Path)
    post.add_argument("--subdivision", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.command == "run":
            cfg = load_yaml(args.case, args.overrides)
            from phasefield_dg.runner import run
            print(run(cfg, out_dir=args.out, max_steps=args.max_steps, gui=args.gui))
        else:
            from phasefield_dg import io
            from phasefield_dg.models import get_model
            if args.subdivision < 0:
                raise ValueError("subdivision must be nonnegative")
            model = get_model(load_yaml(args.run_dir / "config.yaml"))
            io.sol_to_vtu(args.run_dir, model, mesh=io.load_mesh(args.run_dir),
                          subdivision=args.subdivision)
    except (ValueError, OSError, RuntimeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
