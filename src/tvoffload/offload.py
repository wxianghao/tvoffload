import asyncio
import hashlib
import json
import os
import re
from collections import OrderedDict
from itertools import islice

from tvclient import ToolCall, TvcacheToolExecutor

# Policy configuration
OFFLOAD_THRESHOLD_LINES = int(os.getenv("TVOFFLOAD_OFFLOAD_THRESHOLD_LINES", "200"))
OFFLOAD_THRESHOLD_CHARS = int(os.getenv("TVOFFLOAD_OFFLOAD_THRESHOLD_CHARS", "20000"))
MAX_LINE_CHARS = int(os.getenv("TVOFFLOAD_MAX_LINE_CHARS", "2000"))
EXCERPT_LINES = int(os.getenv("TVOFFLOAD_EXCERPT_LINES", "20"))
EXCERPT_CHARS = int(os.getenv("TVOFFLOAD_EXCERPT_CHARS", "2000"))
MAX_FETCH_LINES = int(os.getenv("TVOFFLOAD_MAX_FETCH_LINES", "2000"))
MAX_FETCH_CHARS = int(os.getenv("TVOFFLOAD_MAX_FETCH_CHARS", "8000"))
SAMPLE_ITEMS = int(os.getenv("TVOFFLOAD_SAMPLE_ITEMS", "3"))
MAX_GREP_MATCHES = int(os.getenv("TVOFFLOAD_MAX_GREP_MATCHES", "50"))
TEXT_STRATEGY = os.getenv("TVOFFLOAD_TEXT_STRATEGY", "head_tail")
JSON_STRATEGY = os.getenv("TVOFFLOAD_JSON_STRATEGY", "skeleton")
OUTLINE_PATTERN = re.compile(
    os.getenv(
        "TVOFFLOAD_OUTLINE_PATTERN",
        # Definitions, also behind a `cat -n` / `nl` line number
        r"^\s*(?:\d+[\s:|-]+)?(?:export\s+|pub\s+)?(?:async\s+)?"
        r"(?:def|class|function|func|fn|interface|struct|enum|impl|trait)\b",
    )
)
ERROR_PATTERN = re.compile(
    os.getenv(
        "TVOFFLOAD_ERROR_PATTERN",
        r"(?i)\b(?:error|exception|traceback|fail(?:ed|ure)?|fatal|panic|warn(?:ing)?|"
        r"assert(?:ion)?)\b|^E\s",
    )
)
# A JSON object shows all keys only when each can get min(its size, MIN_SHARE)
MIN_SHARE = 200
# Values shorter than a <...> marker are always shown in full
MARKER_CHARS = 80
# Chars of a JSON value shown in a grep match
GREP_VALUE_CHARS = 200
# Text excerpt layout
OUTLINE_HEAD_LINES = 3
SUMMARY_LINES = 5
ERROR_CONTEXT = 2
# About the JSON size of starting a new segment
SEGMENT_CHARS = 50

ENCODER = json.JSONEncoder(separators=(",", ":"), ensure_ascii=False)
TEXT_COMMENT = (
    "Use `fetch(ref, start_line, num_lines)` to read lines, `grep(ref, pattern, start)` "
    "to search them by regex, or `excerpt(ref, strategy, max_lines, max_chars)` for another "
    "excerpt or a larger budget"
)
JSON_COMMENT = (
    "Parts shown as <...> are omitted. Use `fetch_json(ref, path, start)` to read them, "
    "path is a JSON pointer such as /items/0 and start skips items, keys or chars; "
    "`grep(ref, pattern, start)` to search keys and values by regex; "
    "or `excerpt(ref, strategy, max_lines, max_chars)` for another excerpt or a larger budget"
)

if EXCERPT_LINES >= OFFLOAD_THRESHOLD_LINES:
    raise ValueError(
        "TVOFFLOAD_EXCERPT_LINES must be smaller than TVOFFLOAD_OFFLOAD_THRESHOLD_LINES"
    )
if EXCERPT_CHARS >= OFFLOAD_THRESHOLD_CHARS:
    raise ValueError(
        "TVOFFLOAD_EXCERPT_CHARS must be smaller than TVOFFLOAD_OFFLOAD_THRESHOLD_CHARS"
    )


def split_lines(text: str) -> list[str]:
    """Split the text into lines while keeping \\n"""
    parts = text.split("\n")
    lines = [part + "\n" for part in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    # Break very long lines so one line cannot hold the whole output.
    return [
        line[i : i + MAX_LINE_CHARS]
        for line in lines
        for i in range(0, len(line), MAX_LINE_CHARS)
    ]


def parse_json(text: str) -> dict | list | None:
    """JSON object or array in the text, None if the text is not one"""
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, (dict, list)) else None


def to_json(value) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def json_size(value, limit: int) -> int:
    """Length of to_json(value), stops counting once it exceeds limit"""
    size = 0
    for chunk in ENCODER.iterencode(value):
        size += len(chunk)
        if size > limit:
            break
    return size


def child_path(path: str, key) -> str:
    return f"{path}/{str(key).replace('~', '~0').replace('/', '~1')}"


def resolve(value, path: str):
    """Value at a JSON pointer, raise LookupError if there is none"""
    if path == "":
        return value
    if not path.startswith("/"):
        raise LookupError("path must be empty or start with /")
    for token in path[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and token in value:
            value = value[token]
        elif isinstance(value, list) and token.isdigit() and int(token) < len(value):
            value = value[int(token)]
        else:
            raise LookupError(f"no value at path '{path}'")
    return value


def water_fill(sizes: list[int], room: int) -> list[int]:
    """Max-min fair split of room, entries smaller than their share keep their size"""
    shares = [0] * len(sizes)
    left = max(room, 0)
    for n, i in enumerate(sorted(range(len(sizes)), key=sizes.__getitem__)):
        shares[i] = min(sizes[i], left // (len(sizes) - n))
        left -= shares[i]
    return shares


def plan_shares(entries: list[tuple], room: int, is_dict: bool) -> list[int]:
    """Budget of each shown entry, the entries after them are cut.

    An object shows all keys when each can get min(its size, MIN_SHARE). Otherwise
    show the leading entries that fit in full, or SAMPLE_ITEMS entries sharing room.
    """
    overhead = [len(to_json(key)) + 2 if is_dict else 1 for key, _ in entries]
    if is_dict:
        child_room = room - sum(overhead)
        sizes = []
        needed = 0
        for _, item in entries:
            sizes.append(json_size(item, child_room))
            needed += min(sizes[-1], MIN_SHARE)
            if needed > child_room:
                break
        else:
            return water_fill(sizes, child_room)

    shares = []
    used = 0
    for (_, item), extra in zip(entries, overhead):
        size = json_size(item, room)
        if used + extra + size > room:
            break
        shares.append(size)
        used += extra + size
    count = min(SAMPLE_ITEMS, len(entries))
    if len(shares) >= count:
        return shares
    child_room = room - sum(overhead[:count])
    return water_fill(
        [json_size(item, child_room) for _, item in entries[:count]], child_room
    )


def render(value, budget: int, path: str, start: int = 0):
    """View of value from start in about budget chars, omitted parts become <...> markers"""
    if not isinstance(value, (dict, list, str)):
        return value
    limit = max(budget, MARKER_CHARS)
    if start == 0 and json_size(value, limit) <= limit:
        return value

    if isinstance(value, str):
        text = value[start:]
        if json_size(text, limit) <= limit:
            return text
        # Marker of the longest possible cut, so the real one always fits
        reserve = len(
            to_json(f"<+{len(text)} chars at path '{path}' from start={len(value)}>")
        )
        keep = max(budget - reserve, 0)
        while keep and (excess := len(to_json(text[:keep])) + reserve - 2 - budget) > 0:
            keep = max(keep - excess, 0)
        rest = len(text) - keep
        return (
            text[:keep] + f"<+{rest} chars at path '{path}' from start={start + keep}>"
        )

    is_dict = isinstance(value, dict)
    kind = "keys" if is_dict else "items"
    entries = list(islice(value.items() if is_dict else enumerate(value), start, None))
    longest = f"<+{len(entries)} more {kind} at path '{path}' from start={len(value)}>"
    room = (
        budget - 2 - len(to_json(longest)) - (len(to_json("…")) + 2 if is_dict else 1)
    )
    if room < MARKER_CHARS:
        return f"<{len(value)} {kind} at path '{path}'>"

    shares = plan_shares(entries, room, is_dict)
    children = [
        (key, render(item, share, child_path(path, key)))
        for (key, item), share in zip(entries, shares)
    ]
    rest = len(entries) - len(shares)
    marker = f"<+{rest} more {kind} at path '{path}' from start={start + len(shares)}>"
    if is_dict:
        view = dict(children)
        if rest:
            view["…"] = marker
        return view
    view = [child for _, child in children]
    if rest:
        view.append(marker)
    return view


def pick(
    lines: list[str],
    candidates,
    max_lines: int,
    max_chars: int,
    picked: set[int] | None = None,
) -> set[int]:
    """Indices of candidates in priority order within max_lines and max_chars.

    Each call adds at least one line, so head_tail always shows both ends.
    """
    picked = set() if picked is None else picked
    size = sum(len(lines[i]) for i in picked)
    added = 0
    for i in candidates:
        if i in picked:
            continue
        if added and len(picked) >= max_lines:
            break
        cost = len(lines[i]) + (
            0 if i - 1 in picked or i + 1 in picked else SEGMENT_CHARS
        )
        if added and size + cost > max_chars:
            break
        picked.add(i)
        size += cost
        added += 1
    return picked


def to_segments(lines: list[str], picked: set[int]) -> list[dict]:
    """Group picked lines into runs of consecutive lines"""
    segments = []
    for i in sorted(picked):
        if segments and segments[-1]["line_end"] == i:
            segments[-1]["line_end"] = i + 1
        else:
            segments.append({"line_start": i, "line_end": i + 1})
    for s in segments:
        s["content"] = "".join(lines[s["line_start"] : s["line_end"]])
    return segments


def excerpt_head(lines: list[str], max_lines: int, max_chars: int) -> dict:
    picked = pick(lines, range(len(lines)), max_lines, max_chars)
    return {"segments": to_segments(lines, picked)}


def excerpt_tail(lines: list[str], max_lines: int, max_chars: int) -> dict:
    picked = pick(lines, range(len(lines) - 1, -1, -1), max_lines, max_chars)
    return {"segments": to_segments(lines, picked)}


def excerpt_head_tail(lines: list[str], max_lines: int, max_chars: int) -> dict:
    """Head and tail sharing the budget, e.g. a command's banner and its final errors"""
    picked = pick(lines, range(len(lines)), max(max_lines // 2, 1), max_chars // 2)
    picked = pick(lines, range(len(lines) - 1, -1, -1), max_lines, max_chars, picked)
    return {"segments": to_segments(lines, picked)}


def excerpt_outline(lines: list[str], max_lines: int, max_chars: int) -> dict:
    """First lines, then definitions, a map of where to fetch in code"""
    matched = [i for i, line in enumerate(lines) if OUTLINE_PATTERN.search(line)]
    candidates = [*range(min(OUTLINE_HEAD_LINES, len(lines))), *matched]
    picked = pick(
        lines, candidates if matched else range(len(lines)), max_lines, max_chars
    )
    return {"matched": len(matched), "segments": to_segments(lines, picked)}


def excerpt_errors(lines: list[str], max_lines: int, max_chars: int) -> dict:
    """Final summary lines, then error lines from the end with ERROR_CONTEXT lines around them.

    Logs end with what matters, e.g. pytest failures come after the install warnings.
    """
    matched = [i for i, line in enumerate(lines) if ERROR_PATTERN.search(line)]
    candidates = list(range(max(len(lines) - SUMMARY_LINES, 0), len(lines)))
    for i in reversed(matched):
        candidates.append(i)
        candidates.extend(range(max(i - ERROR_CONTEXT, 0), i))
        candidates.extend(range(i + 1, min(i + ERROR_CONTEXT + 1, len(lines))))
    picked = pick(lines, candidates, max_lines, max_chars)
    return {"matched": len(matched), "segments": to_segments(lines, picked)}


def excerpt_skeleton(value: dict | list, max_lines: int, max_chars: int):
    return render(value, max_chars, "")


TEXT_STRATEGIES = {
    "head": excerpt_head,
    "tail": excerpt_tail,
    "head_tail": excerpt_head_tail,
    "outline": excerpt_outline,
    "errors": excerpt_errors,
}
JSON_STRATEGIES = {"skeleton": excerpt_skeleton}

if TEXT_STRATEGY not in TEXT_STRATEGIES:
    raise ValueError(
        f"TVOFFLOAD_TEXT_STRATEGY must be one of {', '.join(TEXT_STRATEGIES)}"
    )
if JSON_STRATEGY not in JSON_STRATEGIES:
    raise ValueError(
        f"TVOFFLOAD_JSON_STRATEGY must be one of {', '.join(JSON_STRATEGIES)}"
    )


def json_matches(value, regex: re.Pattern, path: str = ""):
    """(path, value, start) of keys or scalar values that match, in document order.

    A matched key stands for its whole value, start is the char offset of a matched string.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            item_path = child_path(path, key)
            if regex.search(key):
                yield item_path, item, 0
            else:
                yield from json_matches(item, regex, item_path)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from json_matches(item, regex, child_path(path, i))
    elif isinstance(value, str):
        if match := regex.search(value):
            yield path, value, max(match.start() - GREP_VALUE_CHARS // 2, 0)
    elif regex.search(to_json(value)):
        yield path, value, 0


def json_match(path: str, value, start: int) -> dict:
    match = {"path": path, "value": render(value, GREP_VALUE_CHARS, path, start)}
    if start:
        match["start"] = start
    return match


def take_matches(matches) -> list[dict]:
    """Leading matches within MAX_GREP_MATCHES and MAX_FETCH_CHARS, at least one"""
    shown = []
    size = 0
    for match in matches:
        size += len(to_json(match)) + 1
        if len(shown) == MAX_GREP_MATCHES or (shown and size > MAX_FETCH_CHARS):
            break
        shown.append(match)
    return shown


class OutputStore:
    """LRU output cache, an item is sized by the length of its raw output"""

    def __init__(self, max_chars: int = 50 * 1024 * 1024):
        self.max_chars = max_chars
        self.size = 0
        self.items: OrderedDict[str, tuple[object, int]] = OrderedDict()

    def put(self, ref: str, content, size: int) -> None:
        if ref in self.items:
            self.size -= self.items.pop(ref)[1]
        self.items[ref] = (content, size)
        self.size += size
        while self.size > self.max_chars and len(self.items) > 1:
            _, (_, old_size) = self.items.popitem(last=False)
            self.size -= old_size

    def get(self, ref: str):
        if ref not in self.items:
            return None
        self.items.move_to_end(ref)
        return self.items[ref][0]


class OffloadExecutor:  # tvcache offload
    def __init__(
        self,
        executor: TvcacheToolExecutor,  # tvcache client
        text_comment: str = TEXT_COMMENT,
        json_comment: str = JSON_COMMENT,
    ):
        """The comments tell the model how to fetch, which depends on how fetch is exposed"""
        self.executor = executor
        self.text_comment = text_comment
        self.json_comment = json_comment
        self.store = OutputStore()
        # ref -> (task_id, path, digest of the output the model saw, is JSON)
        self.refs: dict[str, tuple[str, list[str], str, bool]] = {}
        self.lock = asyncio.Lock()

    async def run_tool(self, history: list[ToolCall]) -> str:
        async with self.lock:
            output = await self.executor.lookup_or_execute(
                history
            )  # communicate with either tool executor or tvcache server
        value = parse_json(output)

        if value is not None:
            # Directly return small content
            compact = to_json(value)
            if len(compact) <= OFFLOAD_THRESHOLD_CHARS:
                return compact
            ref = self.offload(history, output, value, True)
            return self.excerpt_response(
                ref, value, True, JSON_STRATEGY, EXCERPT_LINES, EXCERPT_CHARS
            )

        lines = split_lines(output)
        # Directly return small content
        if (
            len(lines) <= OFFLOAD_THRESHOLD_LINES
            and len(output) <= OFFLOAD_THRESHOLD_CHARS
        ):
            return output

        ref = self.offload(history, output, lines, False)
        return self.excerpt_response(
            ref, lines, False, TEXT_STRATEGY, EXCERPT_LINES, EXCERPT_CHARS
        )

    def excerpt_response(
        self,
        ref: str,
        content,
        is_json: bool,
        strategy: str,
        max_lines: int,
        max_chars: int,
    ) -> str:
        strategies = JSON_STRATEGIES if is_json else TEXT_STRATEGIES
        excerpt = strategies[strategy](content, max_lines, max_chars)
        budget = {"max_chars": max_chars}
        if not is_json:
            excerpt = {"total_lines": len(content), **excerpt}
            budget = {"max_lines": max_lines, **budget}

        # Construct response
        response = {
            "ref": ref,
            "strategy": strategy,
            "strategies": list(strategies),
            "budget": budget,
            "excerpt": excerpt,
            "comment": self.json_comment if is_json else self.text_comment,
        }
        return to_json({"tvoffload": response})

    def offload(
        self, history: list[ToolCall], output: str, content, is_json: bool
    ) -> str:
        ref = f"out-{len(self.refs) + 1}"
        self.refs[ref] = (
            self.executor.task_name,
            cache_path(history),
            digest(output),
            is_json,
        )
        self.store.put(ref, content, len(output))
        return ref

    async def load(self, ref: str):
        """Lines or JSON value of ref from the local cache or the server, None if gone"""
        content = self.store.get(ref)
        if content is not None:
            return content
        task_id, path, expected_digest, is_json = self.refs[ref]
        # Get saved output from the server
        async with (
            self.lock,
            await self.executor.client.find(task_id, path) as found,
        ):
            value = found.value
        if value is None or digest(value) != expected_digest:
            return None
        content = parse_json(value) if is_json else split_lines(value)
        self.store.put(ref, content, len(value))
        return content

    async def fetch(self, ref: str, start_line: int, num_lines: int) -> str:
        if ref not in self.refs:
            return error_response(ref, "unknown ref")
        if self.refs[ref][3]:
            return error_response(
                ref, "ref is JSON; use `fetch_json(ref, path, start)`"
            )

        try:
            start_line = int(start_line)
            num_lines = int(num_lines)
        except TypeError, ValueError:
            return error_response(ref, "start_line and num_lines must be integers")

        lines = await self.load(ref)
        if lines is None:
            return gone_response(ref)

        start = max(start_line, 0)
        chunk = lines[start : start + min(max(num_lines, 0), MAX_FETCH_LINES)]
        end = start + len(chunk)

        # Construct response
        response = {
            "ref": ref,
            "result": {
                "total_lines": len(lines),
                "line_start": start,
                "line_end": end,
                "content": "".join(chunk),
            },
            "comment": self.text_comment,
        }
        return to_json({"tvoffload": response})

    async def fetch_json(self, ref: str, path: str = "", start: int = 0) -> str:
        if ref not in self.refs:
            return error_response(ref, "unknown ref")
        if not self.refs[ref][3]:
            return error_response(
                ref, "ref is not JSON; use `fetch(ref, start_line, num_lines)`"
            )

        try:
            start = max(int(start), 0)
        except TypeError, ValueError:
            return error_response(ref, "start must be an integer")
        path = "" if path in (None, "", "/") else str(path)

        value = await self.load(ref)
        if value is None:
            return gone_response(ref)
        try:
            node = resolve(value, path)
        except LookupError as e:
            return error_response(ref, str(e))

        # Construct response
        response = {"ref": ref, "path": path, "start": start}
        if isinstance(node, (dict, list, str)):
            response["length"] = len(node)
        response["result"] = render(node, MAX_FETCH_CHARS, path, start)
        response["comment"] = self.json_comment
        return to_json({"tvoffload": response})

    async def excerpt(
        self,
        ref: str,
        strategy: str,
        max_lines: int | None = None,
        max_chars: int | None = None,
    ) -> str:
        """Another excerpt of ref, the budget is chosen by the model and capped like fetch"""
        if ref not in self.refs:
            return error_response(ref, "unknown ref")
        is_json = self.refs[ref][3]
        strategies = JSON_STRATEGIES if is_json else TEXT_STRATEGIES
        if strategy not in strategies:
            return error_response(
                ref, f"unknown strategy; use one of {', '.join(strategies)}"
            )
        try:
            max_lines = EXCERPT_LINES if max_lines is None else int(max_lines)
            max_chars = EXCERPT_CHARS if max_chars is None else int(max_chars)
        except TypeError, ValueError:
            return error_response(ref, "max_lines and max_chars must be integers")
        max_lines = min(max(max_lines, 1), MAX_FETCH_LINES)
        max_chars = min(max(max_chars, 1), MAX_FETCH_CHARS)

        content = await self.load(ref)
        if content is None:
            return gone_response(ref)
        return self.excerpt_response(
            ref, content, is_json, strategy, max_lines, max_chars
        )

    async def grep(self, ref: str, pattern: str, start: int = 0) -> str:
        if ref not in self.refs:
            return error_response(ref, "unknown ref")
        try:
            regex = re.compile(pattern)
        except (re.error, TypeError) as e:
            return error_response(ref, f"invalid pattern: {e}")
        try:
            start = max(int(start), 0)
        except TypeError, ValueError:
            return error_response(ref, "start must be an integer")

        content = await self.load(ref)
        if content is None:
            return gone_response(ref)
        if self.refs[ref][3]:
            matches = list(json_matches(content, regex))
            shown = take_matches(json_match(*match) for match in matches[start:])
        else:
            matches = [i for i, line in enumerate(content) if regex.search(line)]
            shown = take_matches(
                {"line": i, "content": content[i]} for i in matches[start:]
            )

        # Construct response
        response = {
            "ref": ref,
            "pattern": pattern,
            "total_matches": len(matches),
            "start": start,
            "matches": shown,
        }
        if start + len(shown) < len(matches):
            response["next_start"] = start + len(shown)
        return to_json({"tvoffload": response})


def error_response(ref: str, message: str) -> str:
    return to_json({"tvoffload": {"ref": ref, "error": message}})


def gone_response(ref: str) -> str:
    # No matching output on the server side, ask AI to re-run
    return error_response(ref, "ref is no longer available; re-run the tool if needed")


def cache_path(history: list[ToolCall]) -> list[str]:
    """Only track the calls which mutate the state"""
    *previous, current = history
    return [c.serialize() for c in previous if c.will_mutate_state()] + [
        current.serialize()
    ]


def digest(output: str) -> str:
    """Fingerprint of an output, to check that a refetched value is the one the model saw"""
    return hashlib.sha256(output.encode("utf-8", "surrogatepass")).hexdigest()
