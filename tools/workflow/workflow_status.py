"""Show the status of an exported GWAITH workflow.

Node states come from the markers node scripts write (running, done,
failed), whichever runner executed them. Lists the pending, running and
failed nodes of the first unfinished round (every node with ``--long``,
every round with ``--all-rounds``), then a per-round summary and a
"Round X of Y" line. ``--slurm`` adds queued jobs and jobs killed before
recording a result.
"""

import argparse
import getpass
import os
import sys
import time
from pathlib import Path

from gwaith import add_gwaith_common_options, init_logging
from gwaith.workflow.status import (
    node_statuses,
    query_sacct,
    query_squeue,
    render,
    slurm_available,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "workflow_dir", nargs="?", default="submitdir", type=Path,
        help="Exported workflow directory (default: submitdir)",
    )
    parser.add_argument("-l", "--long", action="store_true",
                        help="List every node of the listed rounds, not only pending, "
                             "running and failed ones")
    parser.add_argument("--all-rounds", action="store_true",
                        help="List nodes from every round, not only the first "
                             "unfinished one")
    parser.add_argument("--summary", action="store_true",
                        help="Show only the per-round summary and the "
                             "\"Round X of Y\" line, without the job list")
    parser.add_argument("--hide-pending", action="store_true",
                        help="Leave pending nodes out of the job list (still counted "
                             "in the summary)")
    parser.add_argument("-w", "--watch", type=float, metavar="SECONDS",
                        help="Refresh every SECONDS until interrupted")
    slurm = parser.add_argument_group("Slurm")
    slurm.add_argument("--slurm", action="store_true",
                       help="Also query squeue and sacct: show queued jobs and jobs "
                            "that ended without recording a result")
    slurm.add_argument("-u", "--user", default=os.environ.get("USER") or getpass.getuser(),
                       help="Slurm user whose jobs to query (default: current user)")
    slurm.add_argument("--since", default="now-7days",
                       help="Earliest sacct start time to search (default: now-7days)")
    add_gwaith_common_options(parser)
    args = parser.parse_args(argv)
    init_logging(args.verbose)

    if not args.workflow_dir.is_dir():
        parser.error(f"Workflow directory not found: {args.workflow_dir}")

    if args.slurm and not slurm_available():
        parser.error("--slurm given but squeue is not on PATH")
    use_slurm = args.slurm
    while True:
        if use_slurm:
            queued, history = query_squeue(args.user), query_sacct(args.user, args.since)
        else:
            queued = history = None
        statuses, rounds = node_statuses(args.workflow_dir, queued, history)
        checked_at = time.strftime("%Y-%m-%d %H:%M:%S")
        text = render(statuses, rounds, long=args.long, hide_pending=args.hide_pending,
                      all_rounds=args.all_rounds, summary_only=args.summary,
                      checked_at=checked_at)
        if args.watch:
            # Clear the terminal and redraw, like ``watch``. The check time
            # also ends the last line, which stays in view in terminals that
            # leave the top of the redraw scrolled out of sight.
            sys.stdout.write("\033[2J\033[H")
            sys.stdout.write(f"{checked_at}  {args.workflow_dir.resolve()}\n\n")
        print(text, flush=True)
        if not args.watch:
            return 0
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
