"""tvoffload for MCP: excerpts of long tools/call results, and fetches of the rest.

A long CallToolResult is stored under a ref and replaced by an excerpt; fetch reads
the parts it omits. An output is read as one JSON document: its structuredContent,
the JSON in its text, or its text as an array of lines. A structuredContent that only
wraps a text, such as fastmcp's {"result": text}, is read as that text.
"""

import hashlib
import json
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable

from tvoffload.mcp.view import page_matches, render, resolve, to_json

# Reads the CallToolResult offloaded with a key back, None if it is gone
Loader = Callable[[object], Awaitable[dict | None]]


class MCPOffload:
    """Excerpts long CallToolResults and fetches the parts they omit.

    comment: ends each excerpt and tells the model how to fetch, which depends on
        how fetch is exposed.
    threshold: results whose text is longer are offloaded.
    excerpt: chars of the view that replaces an offloaded result.
    page: chars a fetch returns at most.
    load: refetches an offloaded result by the key given to offload(), for refs
        no longer in the local store of at most store_chars.
    """

    def __init__(
        self,
        comment: str = "Fetch them by the ref.",
        threshold: int = 20000,
        excerpt: int = 2000,
        page: int = 8000,
        load: Loader | None = None,
        store_chars: int = 50 * 1024 * 1024,
    ):
        if excerpt >= threshold:
            raise ValueError("excerpt must be smaller than threshold")
        self.comment = comment
        self.threshold = threshold
        self.excerpt = excerpt
        self.page = page
        self.load = load
        self.store = Store(store_chars)
        # ref -> (key for load, digest of the result)
        self.refs: dict[str, tuple[object, str]] = {}

    def offload(self, result: dict, key=None) -> dict | None:
        """Excerpt CallToolResult that replaces a long result, None to keep the result.

        key is passed to load to refetch the result once the local copy is gone.
        """
        if result.get("isError") or text_size(result) <= self.threshold:
            return None
        document = to_document(result)
        if document is None:
            return None
        ref = f"out-{len(self.refs) + 1}"
        self.refs[ref] = (key, digest(result))
        self.store.put(ref, document, text_size(result))
        note = (
            f"tvoffload: this output ({text_size(result)} chars) is offloaded as ref "
            f"{ref}, the parts marked <...> are omitted. {self.comment}"
        )
        view = to_json(render(document, self.excerpt))
        return {"content": [{"type": "text", "text": f"{note}\n{view}"}]}

    async def fetch(
        self, ref: str, path: str = "", start: int = 0, pattern: str | None = None
    ) -> dict:
        """CallToolResult with ref at path from start, or the matches of pattern under path"""
        try:
            start = max(int(start or 0), 0)
        except TypeError, ValueError:
            return error("start must be an integer")
        path = path or ""
        if ref not in self.refs:
            return error(f"unknown ref {ref!r}")
        document = await self.document(ref)
        if document is None:
            return error(f"ref {ref} is no longer available, run the tool again")
        try:
            node = resolve(document, path)
        except LookupError as e:
            return error(str(e))

        view = {"ref": ref, "path": path}
        if pattern:
            try:
                regex = re.compile(pattern)
            except re.error as e:
                return error(f"invalid pattern: {e}")
            view.update(page_matches(node, regex, path, start, self.page))
        else:
            if isinstance(node, (dict, list, str)):
                view["length"] = len(node)
            view["value"] = render(node, self.page, path, start)
        return {"content": [{"type": "text", "text": to_json(view)}]}

    async def document(self, ref: str):
        """Document of ref from the local store or load, None if it is gone"""
        document = self.store.get(ref)
        if document is not None or self.load is None:
            return document
        key, expected = self.refs[ref]
        result = await self.load(key)
        if result is None or digest(result) != expected:
            return None
        document = to_document(result)
        self.store.put(ref, document, text_size(result))
        return document


class Store:
    """LRU of offloaded documents, an item is sized by the text of its result"""

    def __init__(self, max_chars: int):
        self.max_chars = max_chars
        self.size = 0
        self.items: OrderedDict[str, tuple[object, int]] = OrderedDict()

    def put(self, ref: str, document, size: int) -> None:
        if ref in self.items:
            self.size -= self.items.pop(ref)[1]
        self.items[ref] = (document, size)
        self.size += size
        while self.size > self.max_chars and len(self.items) > 1:
            _, (_, old_size) = self.items.popitem(last=False)
            self.size -= old_size

    def get(self, ref: str):
        if ref not in self.items:
            return None
        self.items.move_to_end(ref)
        return self.items[ref][0]


def text_size(result: dict) -> int:
    """Chars of text the result shows, its structuredContent if it has no text"""
    size = sum(len(block.get("text", "")) for block in result.get("content") or [])
    if not size and result.get("structuredContent") is not None:
        size = len(to_json(result["structuredContent"]))
    return size


def to_document(result: dict):
    """The result as one JSON value, None if it has non-text content"""
    structured = result.get("structuredContent")
    if isinstance(structured, dict) and len(structured) == 1:
        (value,) = structured.values()
        # A text wrapped in an object, like fastmcp's {"result": text} for tools that
        # return a str, or {"content": text} of the reference filesystem server
        if isinstance(value, str):
            return parse(value)
    if structured is not None:
        return structured
    blocks = result.get("content") or []
    if not blocks or any(block.get("type") != "text" for block in blocks):
        return None
    values = [parse(block["text"]) for block in blocks]
    return values[0] if len(values) == 1 else values


def parse(text: str):
    """JSON object or array in text, else its lines"""
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if isinstance(value, (dict, list)):
        return value
    return text.splitlines()


def error(message: str) -> dict:
    return {"content": [{"type": "text", "text": message}], "isError": True}


def digest(result: dict) -> str:
    """Fingerprint of a result, to check that a refetched one is the one offloaded"""
    canonical = to_json([result.get("content"), result.get("structuredContent")])
    return hashlib.sha256(canonical.encode("utf-8", "surrogatepass")).hexdigest()
