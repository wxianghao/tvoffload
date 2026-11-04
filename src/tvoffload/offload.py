import asyncio
import hashlib
import json
import os
from collections import OrderedDict

from tvclient import ToolCall, TvcacheToolExecutor

# Policy configuration
OFFLOAD_THRESHOLD_LINES = int(os.getenv("TVOFFLOAD_OFFLOAD_THRESHOLD_LINES", "200"))
OFFLOAD_THRESHOLD_CHARS = int(os.getenv("TVOFFLOAD_OFFLOAD_THRESHOLD_CHARS", "20000"))
MAX_LINE_CHARS = int(os.getenv("TVOFFLOAD_MAX_LINE_CHARS", "2000"))
EXCERPT_LINES = int(os.getenv("TVOFFLOAD_EXCERPT_LINES", "20"))
EXCERPT_CHARS = int(os.getenv("TVOFFLOAD_EXCERPT_CHARS", "2000"))
MAX_FETCH_LINES = int(os.getenv("TVOFFLOAD_MAX_FETCH_LINES", "2000"))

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


def compact_json(text: str) -> str | None:
    """Compact form of a JSON object or array, None if the text is not one"""
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if not isinstance(value, (dict, list)):
        return None
    return to_json(value)


def to_json(value) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def take_excerpt(lines: list[str]) -> list[str]:
    """First lines of the output, bounded by EXCERPT_LINES and EXCERPT_CHARS"""
    excerpt = []
    size = 0
    for line in lines[:EXCERPT_LINES]:
        if excerpt and size + len(line) > EXCERPT_CHARS:
            break
        excerpt.append(line)
        size += len(line)
    return excerpt


class OutputStore:
    """LRU output cache"""

    def __init__(self, max_chars: int = 50 * 1024 * 1024):
        self.max_chars = max_chars
        self.size = 0
        self.items: OrderedDict[str, list[str]] = OrderedDict()

    def put(self, ref: str, lines: list[str]) -> None:
        if ref in self.items:
            self.size -= sum(len(line) for line in self.items.pop(ref))
        self.items[ref] = lines
        self.size += sum(len(line) for line in lines)
        while self.size > self.max_chars and len(self.items) > 1:
            _, old = self.items.popitem(last=False)
            self.size -= sum(len(line) for line in old)

    def get(self, ref: str) -> list[str] | None:
        if ref in self.items:
            self.items.move_to_end(ref)
        return self.items.get(ref)


class OffloadExecutor:
    def __init__(self, executor: TvcacheToolExecutor):
        self.executor = executor
        self.store = OutputStore()
        # ref -> (task_id, path, digest of the output the model saw)
        self.refs: dict[str, tuple[str, list[str], str]] = {}
        self.lock = asyncio.Lock()

    async def run_tool(self, history: list[ToolCall]) -> str:
        async with self.lock:
            output = await self.executor.lookup_or_execute(history)
        lines = split_lines(output)

        # Directly return small content
        compact = compact_json(output)
        if compact is not None and len(compact) <= OFFLOAD_THRESHOLD_CHARS:
            return compact
        if (
            len(lines) <= OFFLOAD_THRESHOLD_LINES
            and len(output) <= OFFLOAD_THRESHOLD_CHARS
        ):
            return output

        ref = f"out-{len(self.refs) + 1}"
        self.refs[ref] = (self.executor.task_name, cache_path(history), digest(output))
        self.store.put(ref, lines)
        excerpt = take_excerpt(lines)

        # Construct response
        response = {
            "ref": ref,
            "excerpt": {
                "total_lines": len(lines),
                "line_start": 0,
                "line_end": len(excerpt),
                "content": "".join(excerpt),
            },
            "comment": "Use `fetch(ref, start_line, num_lines)` to get more content",
        }
        return to_json({"tvoffload": response})

    async def fetch(self, ref: str, start_line: int, num_lines: int) -> str:
        if ref not in self.refs:
            return error_response(ref, "unknown ref")

        try:
            start_line = int(start_line)
            num_lines = int(num_lines)
        except TypeError, ValueError:
            return error_response(ref, "start_line and num_lines must be integers")

        lines = self.store.get(ref)
        if lines is None:  # Local cache is evicted
            task_id, path, expected_digest = self.refs[ref]
            # Get saved output from the server
            async with (
                self.lock,
                await self.executor.client.find(task_id, path) as found,
            ):
                value = found.value
            if value is None or digest(value) != expected_digest:
                # No matching output on the server side, ask AI to re-run
                return error_response(
                    ref, "ref is no longer available; re-run the tool if needed"
                )
            lines = split_lines(value)
            self.store.put(ref, lines)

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
            "comment": "Use `fetch(ref, start_line, num_lines)` to get more content",
        }
        return to_json({"tvoffload": response})


def error_response(ref: str, message: str) -> str:
    return to_json({"tvoffload": {"ref": ref, "error": message}})


def cache_path(history: list[ToolCall]) -> list[str]:
    """Only track the calls which mutate the state"""
    *previous, current = history
    return [c.serialize() for c in previous if c.will_mutate_state()] + [
        current.serialize()
    ]


def digest(output: str) -> str:
    """Fingerprint of an output, to check that a refetched value is the one the model saw"""
    return hashlib.sha256(output.encode("utf-8", "surrogatepass")).hexdigest()
