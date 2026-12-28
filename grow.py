"""Development history only. Use 'quant.py growth' from this project's Python environment."""

import argparse
import os

if __name__ == "__main__":
    os.environ["PYTHONNOUSERSITE"] = "1"
    from signals import setup_openmp

    setup_openmp()
    from growth import study

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", nargs="?", default="run", choices=["run", "verify", "replay", "report", "status"]
    )
    action = p.parse_args().action
    if action == "status":
        study.status()
    else:
        output = {
            "verify": study.verify,
            "report": study.completed,
            "run": study.run,
            "replay": study.replay,
        }[action]()
        from growth import delivery, minutes

        if minutes.REPORT.is_file() or all(
            (minutes.STORE / f"{code}.json").is_file() for code in minutes.CODES
        ):
            minutes.inspect_books(*output[:2])
        if action != "verify":
            from growth.report import publish

            publish(*output)
        delivery.saved(output[1])
        study.status()
