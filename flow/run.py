"""Run from the project environment, with the same OpenMP runtime as phase two."""

import os

from signals import setup_openmp


def command(args):
    os.environ["PYTHONNOUSERSITE"] = "1"
    setup_openmp()
    from flow.archive import review, run
    from flow.history_source import MANIFEST
    from flow.residual import merged
    from flow.residual import run as correction

    if args.action == "audit-history":
        from flow.history_source import early_check

        early_check()
        return
    if args.action == "history":
        from flow.history import reproduce, seal
        from flow.history_source import build
        from flow.history_verify import verify as verify_history

        build()
        seal()
        print("融资扩展复算", reproduce())
        verify_history(review()[0])

    if args.action in ("run", "compute"):
        scores, _ = run()
        correction(scores)
        if MANIFEST.is_file():
            from flow.history import seal

            seal()
        if args.action == "compute":
            return
    if args.action in ("verify", "replay"):
        from flow.verify import verify

        verify(replay=args.action == "replay")
        return
    from flow.report import generate, status

    z, accounts = merged(*review())
    if args.action in ("report", "run", "history"):
        generate(z, accounts)
    status(z, accounts, args.code if args.action == "inspect" else None)
