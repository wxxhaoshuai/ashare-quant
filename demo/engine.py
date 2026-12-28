"""Run the project's weekly selection and matching engine on invented inputs only."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from forward import BENCH
from forward.clock_cn import parse, shift
from forward.drill import fake_batch
from forward.journal import Journal
from forward.strategy import NAMES, policy
from forward.util import check, encode, read
from ledger import price_limits

HERE = Path(__file__).resolve().parent


def plan_for(scene):
    """Scores describe the signal day only. They never use the simulated price paths."""
    cfg = policy()
    cfg["capital_cny"] = scene["capital_cny"]
    rows = {}
    for sector, names in scene["sectors"].items():
        for name in names:
            i = len(rows)
            code = f"sh.{605800 + i}"
            trend = 35 + (i * 41 + 43) % 64
            flow = 32 + (i * 17 + 55) % 67
            stability = 35 + (i * 29 + 9) % 65
            rows[code] = {
                "code": code,
                "name": name,
                "industry": sector,
                "adv20": 120_000_000,
                "close": 1080 + (i * 1877 + 48) % 5465,
                "price": trend,
                "flow": flow,
                "stability": stability,
                "combined": (4 * trend + 4 * flow + 2 * stability) / 10,
                "defensive": (3 * trend + 7 * stability) / 10,
                # Observe every candidate, including those outside all three books.
                "both": True,
            }
    signal = scene["signal"]
    return {
        "signal": signal,
        "session": shift(signal),
        "policy": cfg,
        "stocks": rows,
        "marks": rows,
        "details": {
            "fit": shift(signal, -5),
            "index_close": 400000,
            "index_above_ma120": scene["index_above_ma120"],
            "membership_day": signal,
            "industry_day": signal,
        },
        "credit": {"last": shift(signal, -1)},
    }


def batches(scene, plan):
    """Daily reference prices roll over only after the prior synthetic close."""
    day = plan["session"]
    refs = {c: row["close"] for c, row in plan["stocks"].items()}
    refs[BENCH] = plan["details"]["index_close"]
    for d, path in enumerate(scene["market_bps"]):
        check(len(path) == len(scene["times"]), "行情步数与时刻数不一致")
        opening, high, low = {}, {}, {}
        turnover = {code: 0 for code in refs}
        for j, (tm, market) in enumerate(zip(scene["times"], path)):
            stamp = parse(f"{day}T{tm}+08:00")
            batch = fake_batch({"refs": refs}, stamp, volume=300_000 * (j + 1))
            for i, (code, prev) in enumerate(refs.items()):
                if code == BENCH:
                    last, spread = prev + round(prev * market / 10000), 0
                else:
                    # An independent, deterministic market tape. No link to account ranks.
                    drift = (i * 67 + d * 89 + 82) % 419 - 195
                    sector = ((i // 6) * 31 + d * 49) % 147 - 69
                    noise = (i * 59 + j * 37 + d * 41) % 69 - 34
                    change = market + (drift + sector) * j // (len(path) - 1) + noise
                    floor, ceiling = price_limits(code, day, prev, False)
                    last = max(
                        floor + 1, min(ceiling - 1, prev + round(prev * change / 10000))
                    )
                    spread = 1
                opening.setdefault(code, last)
                low[code] = min(low.get(code, last), last)
                high[code] = max(high.get(code, last), last)
                q = batch[code]
                batch[code] = replace(
                    q,
                    last=last,
                    bid=last - spread if spread else 0,
                    ask=last + spread if spread else 0,
                    low=low[code],
                    high=high[code],
                    open=opening[code],
                    ask_size=300 if j == 1 else 500_000,
                    amount=turnover[code] + 3000 * last,
                )
                turnover[code] = batch[code].amount
            yield stamp, batch
        refs = {c: q.last for c, q in batch.items()}
        day = shift(day)


def run(scene=None):
    scene = read(HERE / "scenario.json") if scene is None else scene
    plan = plan_for(scene)
    codes = list(plan["stocks"])
    ids = {c: f"D{i + 1:03d}" for i, c in enumerate(codes)}
    stocks = {
        ids[c]: {
            k: row[k]
            for k in (
                "name",
                "industry",
                "close",
                "price",
                "flow",
                "stability",
                "combined",
                "defensive",
            )
        }
        for c, row in plan["stocks"].items()
    }
    with TemporaryDirectory(prefix="ashare-demo-") as folder:
        db = Journal(Path(folder) / "replay.sqlite3", create=True)
        initial, _ = db.append(
            "install", plan, when=parse(plan["signal"] + "T18:00:00+08:00")
        )
        accounts = {
            arm: {
                "name": NAMES[arm],
                "cap": b["cap"],
                "targets": {ids[o["code"]]: o["requested"] for o in b["orders"]},
            }
            for arm, b in initial["books"].items()
        }
        frames, trades = [], []
        for at, quotes in batches(scene, plan):
            state, fills = db.tick(quotes, when=at)
            check(
                not state["bad"] and not state["holds"] and state["benchmark_ok"],
                "演示行情未通过模拟盘检查",
            )
            for f in fills:
                check(f["side"] == "buy", "一周样例只包含首次建仓")
                trades.append(
                    {
                        "step": len(frames),
                        "arm": f["arm"],
                        "code": ids[f["code"]],
                        "qty": f["qty"],
                        "price": f["price"],
                        "fees": f["cost"],
                    }
                )
            books = {}
            for arm, b in state["books"].items():
                books[arm] = {
                    k: b[k] for k in ("equity", "market", "cash", "fees", "fills")
                }
                books[arm]["drawdown"] = round(b["max_dd"], 8)
                books[arm]["locked"] = sum(
                    pos["locked"] for pos in b["positions"].values()
                )
            frames.append(
                {
                    "at": at.isoformat()[:19],
                    "benchmark": quotes[BENCH].last,
                    "quotes": {ids[c]: quotes[c].last for c in codes},
                    "books": books,
                }
            )
        check(db.verify()["fills"] == len(trades) > 0, "临时账本重放不一致")
        check(state["daily_close"] == frames[-1]["at"][:10], "最后收盘未核对")
    return {
        "synthetic": True,
        "signal": plan["signal"],
        "capital": initial["start"],
        "aboveMA": plan["details"]["index_above_ma120"],
        "reference": plan["details"]["index_close"],
        "accounts": accounts,
        "stocks": stocks,
        "trades": trades,
        "frames": frames,
    }


def javascript(replay):
    return (
        b"/* Generated from demo/scenario.json by python -m demo --bundle */\nwindow.ASHARE_DEMO="
        + encode(replay)
        + b";\n"
    )
