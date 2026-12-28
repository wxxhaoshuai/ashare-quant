"""Read-only Shanghai and Shenzhen snapshots. No accounts, trading APIs or caching.

Providers timestamp their own snapshots, not our receipt. The caller must check the
exchange calendar, age, monotonicity and session before evaluating any simulated fill.
Prices use integer fen (index in hundredths), turnover whole yuan, stocks in shares.
"""

import re
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from http.client import HTTPException
from threading import Lock, Thread
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

SHANGHAI = timezone(timedelta(hours=8))
BATCH = 85
MAX_BYTES = 1_048_576
INDEX = "sh.000300"


@dataclass(frozen=True)
class Quote:
    code: str
    name: str
    stamp: str
    last: int
    prev: int
    bid: int
    ask: int
    volume: int
    amount: int
    upper: int
    lower: int
    source: str
    bid_size: int = 0
    ask_size: int = 0
    open: int = 0
    high: int = 0
    low: int = 0
    limit_estimated: bool = False


# The URL and referer are constants. The only user-controlled text sent is the
# validated public code list. Do not interpolate names, errors, positions or cash.
_SOURCES = {
    "tencent": ("https://qt.gtimg.cn/q=", "https://gu.qq.com/"),
    "sina": ("https://hq.sinajs.cn/list=", "https://finance.sina.com.cn/"),
}
_INFLIGHT = {name: Lock() for name in _SOURCES}
_RECORDS = {
    "tencent": re.compile(r'v_((?:sh|sz)[0-9]{6})\s*=\s*"([^"\r\n]*)"'),
    "sina": re.compile(r'var\s+hq_str_((?:sh|sz)[0-9]{6})\s*=\s*"([^"\r\n]*)"'),
}
_CODE = re.compile(
    r"sh\.(?:000300|60[0135][0-9]{3}|688[0-9]{3})|sz\.(?:00[0-3]|30[012])[0-9]{3}"
)
_NUM = re.compile(r"[0-9]{1,16}(?:\.[0-9]{1,8})?")


def _number(raw: str, scale=1, *, rounded=False) -> int:
    """No exponents, negative quantities, sub-cent share prices or nonfinite input."""
    if not _NUM.fullmatch(raw):
        raise ValueError("数值格式异常")
    v = Decimal(raw) * scale
    integer = v.to_integral_value(rounding=ROUND_HALF_UP)
    if integer != v and not rounded:
        raise ValueError("价格或数量精度异常")
    return int(integer)


def _stamp(date: str, fmt: str) -> str:
    try:
        dt = datetime.strptime(date, fmt)
    except ValueError:
        raise ValueError("行情时间无效") from None
    if dt.strftime(fmt) != date:
        raise ValueError("时间格式异常")
    return dt.replace(tzinfo=SHANGHAI).isoformat(timespec="seconds")


def _band(code: str, prev: int) -> tuple[int, int]:
    """Normal mature non-risk listed stocks only. Never infer tradability from this."""
    if code == INDEX:
        return 0, 0
    pct = 20 if code.startswith(("sz.30", "sh.688")) else 10
    return (prev * (100 + pct) + 50) // 100, (prev * (100 - pct) + 50) // 100


def _price(code: str, value: str) -> int:
    return _number(value, 100, rounded=code == INDEX)


def _book(code, price, size, *, lots):
    if code == INDEX:
        return 0, 0
    value = _price(code, price or "0")
    count = _number(size or "0")
    if not value:
        if count:
            raise ValueError("盘口缺价")
        return 0, 0
    # The Tencent web feed rounds to whole lots on *both* boards. An order
    # cannot assume 100 available shares just because the feed reports one lot.
    return value, max(count * 100 - 50, 0) if lots else count


def _tencent(code, f):
    if (
        len(f) < 62
        or f[2] != code[3:]
        or f[0] != ("1" if code.startswith("sh.") else "51")
    ):
        raise ValueError("腾讯字段不全或市场、代码不符")
    if code == INDEX:
        category = "ZS"
    elif code.startswith("sh.688"):
        category = "GP-A-KCB"
    elif code.startswith("sz.30"):
        category = "GP-A-CYB"
    else:
        category = "GP-A"
    if f[61] != category:
        raise ValueError("市场板别不符")
    stamp = _stamp(f[30], "%Y%m%d%H%M%S")
    last, prev, opening, high, low = [_price(code, f[i]) for i in (3, 4, 5, 33, 34)]
    raw = _number(f[6])
    # Tencent: ordinary/ChiNext stock turnover volume in rounded lots, STAR
    # volume in individual shares. Both providers give index volume in lots.
    volume = raw if category == "GP-A-KCB" else raw * 100
    if _number(f[36]) != raw:
        raise ValueError("累计量核对异常")
    # f[37] rounds to ten-thousands of CNY. f[57] keeps four more decimals.
    amount = _number(f[57], 10000, rounded=True)
    if abs(amount - _number(f[37], 10000, rounded=True)) > 5000:
        raise ValueError("累计额单位异常")
    if f[35]:
        group = f[35].split("/")
        if (
            len(group) != 3
            or _price(code, group[0]) != last
            or _number(group[1]) != raw
            or abs(_number(group[2], rounded=True) - amount) > 1
        ):
            raise ValueError("价量额核对异常")
    bid, bid_size = _book(code, f[9], f[10], lots=True)
    ask, ask_size = _book(code, f[19], f[20], lots=True)
    upper, lower = (
        (0, 0) if code == INDEX else (_price(code, f[47]), _price(code, f[48]))
    )
    return Quote(
        code,
        f[1].strip(),
        stamp,
        last,
        prev,
        bid,
        ask,
        volume,
        amount,
        upper,
        lower,
        "tencent",
        bid_size,
        ask_size,
        opening,
        high,
        low,
    )


def _sina(code, f):
    if len(f) < 33 or f[32] != "00":
        raise ValueError("新浪字段不全或证券状态异常")
    stamp = _stamp(f[30] + " " + f[31], "%Y-%m-%d %H:%M:%S")
    opening, prev, last, high, low = [_price(code, f[i]) for i in (1, 2, 3, 4, 5)]
    volume = _number(f[8]) * (100 if code == INDEX else 1)
    amount = _number(f[9], rounded=True)
    bid, bid_size = _book(code, f[11], f[10], lots=False)
    ask, ask_size = _book(code, f[21], f[20], lots=False)
    if code != INDEX and (
        bid != _price(code, f[6] or "0") or ask != _price(code, f[7] or "0")
    ):
        raise ValueError("新浪盘口价格核对异常")
    # Sina has no explicit bands. Flag the estimate and permit a caller to
    # require direct price-limit evidence for every simulated fill.
    upper, lower = _band(code, prev)
    return Quote(
        code,
        f[0].strip(),
        stamp,
        last,
        prev,
        bid,
        ask,
        volume,
        amount,
        upper,
        lower,
        "sina",
        bid_size,
        ask_size,
        opening,
        high,
        low,
        limit_estimated=code != INDEX,
    )


def _checked(q):
    if (
        not q.name
        or len(q.name) > 48
        or not q.name.isprintable()
        or any(mark in q.name for mark in "<>&")
    ):
        raise ValueError("证券简称异常")
    if not 0 < q.prev <= 10_000_000:
        raise ValueError("参考价无效")
    if q.code != INDEX:
        name = q.name.upper().replace(" ", "")
        if name.startswith(("N", "C", "ST", "*ST", "SST", "S*ST")) or "退" in name:
            raise ValueError("证券需单独检查交易规则")
        if (
            _band(q.code, q.prev) != (q.upper, q.lower)
            or not 0 < q.lower < q.prev < q.upper
        ):
            raise ValueError("涨跌停价偏离普通股票规则")
        if any(
            v and not q.lower <= v <= q.upper
            for v in (q.last, q.bid, q.ask, q.open, q.high, q.low)
        ):
            raise ValueError("超出价格区间")
        if q.bid and q.ask and q.bid >= q.ask:
            raise ValueError("买卖报价交叉或锁定")
    if q.volume > 0:
        if not (
            0 < q.low <= q.last <= q.high and q.low <= q.open <= q.high and q.amount > 0
        ):
            raise ValueError("开高低、成交价或累计量额异常")
        # Catch a changed lot/shares multiplier while tolerating rounding and
        # reporting differences on almost-empty books.
        if q.code != INDEX:
            min_cash = q.low * max(0, q.volume - 100) - 100
            max_cash = q.high * (q.volume + 100) + 100
            if not min_cash <= q.amount * 100 <= max_cash:
                raise ValueError("成交量与成交额单位不符")
    return q


def _validated(codes, provider):
    if not isinstance(provider, str) or provider not in _SOURCES:
        raise ValueError("仅支持 tencent 和 sina")
    if isinstance(codes, (str, bytes)):
        raise TypeError("请提供证券代码列表")
    codes = list(codes)
    if any(not isinstance(code, str) or not _CODE.fullmatch(code) for code in codes):
        raise ValueError("仅支持带 sh. 或 sz. 前缀的沪深 A 股及 sh.000300")
    if len(codes) != len(set(codes)):
        raise ValueError("代码重复")
    return codes


def parse(
    data: bytes, codes: list[str], provider="tencent"
) -> tuple[dict[str, Quote], list[str]]:
    """Isolate a bad row to its symbol. Duplicate identities invalidate both records."""
    wanted = {code.replace(".", ""): code for code in _validated(codes, provider)}
    if not data or len(data) > MAX_BYTES:
        return {}, [f"{provider} 报文为空或过大"]
    if not isinstance(data, bytes):
        raise TypeError("快照须为原始字节")
    records = {}
    errors = []
    seen = set()
    rejected = 0
    segments = data.split(b";")
    if segments[-1].strip() or len(segments) > 2 * len(wanted) + 8:
        return {}, [f"{provider} 响应格式异常或截断"]
    for raw in segments:
        if not raw.strip():
            continue
        hit = _RECORDS[provider].fullmatch(
            raw.decode("gb18030", errors="replace").strip()
        )
        if not hit or hit[1] not in wanted:
            rejected += 1
            continue
        code = wanted[hit[1]]
        if code in seen:
            records.pop(code, None)
            errors.append(f"{provider} {code} 重复行情")
            continue
        seen.add(code)
        try:
            if "\ufffd" in hit[2]:
                raise ValueError("行情编码无效")
            q = (
                _tencent(code, hit[2].split("~"))
                if provider == "tencent"
                else _sina(code, hit[2].split(","))
            )
            records[code] = _checked(q)
        except ValueError as exc:
            errors.append(f"{provider} {code} {exc}")
    if rejected:
        errors.append(f"{provider} 非预期或格式异常记录 {rejected} 条")
    missing = [code for code in wanted.values() if code not in seen]
    if missing:
        errors.append(
            f"{provider} 缺少 {len(missing)} 只行情，含 {', '.join(missing[:3])}"
        )
    return records, errors


def _download(codes: list[str], timeout: float, provider: str) -> bytes:
    prefix, ref = _SOURCES[provider]
    url = prefix + ",".join(s.replace(".", "") for s in codes)
    request = Request(
        url,
        headers={
            "User-Agent": "AsharePaper/1.0",
            "Referer": ref,
            "Cache-Control": "no-cache",
        },
    )
    with urlopen(request, timeout=timeout) as response:
        if response.status != 200 or response.geturl() != url:
            raise ValueError("响应状态或地址异常")
        return response.read(MAX_BYTES + 1)


def _bounded_download(batch, deadline, provider):
    """One private reply per request. DNS or slow reads cannot stall the caller.

    A socket timeout alone need not bound DNS or multiple reads. A late worker
    only owns its private Future. Hold a provider slot until it exits, so a stuck
    server cannot accumulate threads. A different provider remains available.
    """
    gate = _INFLIGHT[provider]
    if not gate.acquire(blocking=False):
        raise BlockingIOError
    reply = Future()

    def receive():
        failure = None
        try:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            raw = _download(batch, remaining, provider)
        except (OSError, HTTPException, ValueError) as exc:
            failure = exc
        finally:
            gate.release()
        if failure is not None:
            reply.set_exception(failure)
        else:
            reply.set_result(raw)

    try:
        Thread(target=receive, name=f"quotes-{provider}", daemon=True).start()
    except RuntimeError:
        gate.release()
        raise OSError("无法启动行情读取线程") from None
    result = reply.result(timeout=max(0.0, deadline - monotonic()))
    if monotonic() >= deadline:
        raise TimeoutError
    return result


def fetch(
    codes: list[str], timeout=4.0, provider="tencent"
) -> tuple[dict[str, Quote], list[str]]:
    """One snapshot from one provider, splitting requests without retries or fallback.

    One network time budget for all batches. Report missing/invalid rows explicitly.
    Callers choose when to switch providers and re-establish a volume baseline.
    """
    codes = _validated(codes, provider)
    if type(timeout) not in (int, float) or not 0 < timeout <= 30:
        raise ValueError("整轮网络超时须在 0 到 30 秒之间")
    deadline = monotonic() + timeout
    result = {}
    errors = []
    for start in range(0, len(codes), BATCH):
        current = codes[start : start + BATCH]
        try:
            raw = _bounded_download(current, deadline, provider)
            records, issues = parse(raw, current, provider)
        except TimeoutError:
            errors.append(f"{provider} 第 {start // BATCH + 1} 批网络超时，停止本轮")
            break
        except BlockingIOError:
            errors.append(f"{provider} 上次请求尚未结束，跳过本轮")
            break
        except HTTPError as exc:
            errors.append(f"{provider} 第 {start // BATCH + 1} 批 HTTP {exc.code}")
            if exc.code in (401, 403, 429):
                break
        except (OSError, HTTPException, URLError, ValueError) as exc:
            # Network errors may contain addresses and proxy information. Keep
            # the status limited to a provider, a batch and the exception type.
            errors.append(
                f"{provider} 第 {start // BATCH + 1} 批请求失败 {type(exc).__name__}"
            )
        else:
            result.update(records)
            errors.extend(issues)
    return {code: result[code] for code in codes if code in result}, errors
