"""Budgeted views of a JSON document, the shape every offloaded MCP output is read in"""

import json
import re
from collections.abc import Iterator

# Children shown, cut to fit, when not even one fits whole
SAMPLE_ITEMS = 3
# Room kept for the <...> marker of a cut value
MARKER_CHARS = 48
# Chars of a value shown in a search match
MATCH_CHARS = 200

ENCODER = json.JSONEncoder(separators=(",", ":"), ensure_ascii=False)


def to_json(value) -> str:
    return ENCODER.encode(value)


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
    """Value at a JSON pointer, LookupError if there is none"""
    if path in ("", "/"):
        return value
    if not path.startswith("/"):
        raise LookupError("path must be empty or a JSON pointer starting with /")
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


def render(value, budget: int, path: str = "", start: int = 0):
    """View of value from start in about budget chars, cut parts become <...> markers.

    A marker says how much is cut and the path and start that read it.
    """
    if not isinstance(value, (dict, list, str)):
        return value
    if start == 0 and json_size(value, budget) <= budget:
        return value

    if isinstance(value, str):
        text = value[start:]
        if json_size(text, budget) <= budget:
            return text
        keep = max(budget - MARKER_CHARS, 0)
        return (
            text[:keep]
            + f"<+{len(text) - keep} chars path='{path}' start={start + keep}>"
        )

    is_dict = isinstance(value, dict)
    kind = "keys" if is_dict else "items"
    entries = list(value.items()) if is_dict else list(enumerate(value))
    entries = entries[start:]
    room = budget - MARKER_CHARS - 2
    if room < MARKER_CHARS:
        return f"<{len(value)} {kind} path='{path}'>"

    # Leading children that fit whole, else a few children sharing the room
    overhead = [len(to_json(str(key))) + 2 if is_dict else 1 for key, _ in entries]
    shares = []
    used = 0
    for (_, child), extra in zip(entries, overhead):
        size = json_size(child, room)
        if used + extra + size > room:
            break
        shares.append(size)
        used += extra + size
    count = min(SAMPLE_ITEMS, len(entries))
    if len(shares) < count:
        child_room = room - sum(overhead[:count])
        shares = water_fill(
            [json_size(child, child_room) for _, child in entries[:count]], child_room
        )

    children = [
        (key, render(child, share, child_path(path, key)))
        for (key, child), share in zip(entries, shares)
    ]
    rest = len(entries) - len(children)
    marker = f"<+{rest} {kind} path='{path}' start={start + len(children)}>"
    if is_dict:
        view = {str(key): child for key, child in children}
        if rest:
            view["…"] = marker
        return view
    view = [child for _, child in children]
    if rest:
        view.append(marker)
    return view


def search(value, regex: re.Pattern, path: str = "") -> Iterator[tuple[str, object]]:
    """(path, value) of the keys and scalar values that match, in document order.

    A matching key stands for its whole value.
    """
    if isinstance(value, dict):
        for key, child in value.items():
            if regex.search(str(key)):
                yield child_path(path, key), child
            else:
                yield from search(child, regex, child_path(path, key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from search(child, regex, child_path(path, i))
    elif isinstance(value, str):
        if regex.search(value):
            yield path, value
    elif value is not None and regex.search(to_json(value)):
        yield path, value


def page_matches(value, regex: re.Pattern, path: str, start: int, budget: int) -> dict:
    """Matches from start that fit in budget, at least one"""
    matches = list(search(value, regex, path))
    shown = []
    size = 0
    for match_path, match in matches[start:]:
        item = {"path": match_path, "value": render(match, MATCH_CHARS, match_path)}
        size += len(to_json(item)) + 1
        if shown and size > budget:
            break
        shown.append(item)
    page = {"total": len(matches), "matches": shown}
    if start + len(shown) < len(matches):
        page["next_start"] = start + len(shown)
    return page
