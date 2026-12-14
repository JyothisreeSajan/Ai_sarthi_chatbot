"""Link checks for the model's answer: remove links the search results do not support, and render the rest."""
import re

LINK_LABEL = "Open course"

_MD_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_BARE_URL = re.compile(r"https?://[^\s)\]>]+")
_LINK_OR_URL = re.compile(r"\[[^\]]+\]\(https?://[^)\s]+\)|https?://[^\s)\]>]+")


def _norm(text: object) -> str:
    return " ".join(str(text or "").lower().split())


def enforce_links(answer: str, docs: list[dict]) -> tuple[str, int]:
    """The model must only use links from the search results, but it can invent one for an item that has none,
    or put one item's link on another. Remove any link that is not the retrieved artifactUrl of the item it is
    written for (the item's name stays). Returns the cleaned answer and how many links were removed."""
    urls: set[str] = set()
    names: dict[str, set[str]] = {}  # normalised item name -> its artifactUrls ("" when it has none)
    for d in docs:
        p = d["payload"]
        url = str(p.get("artifactUrl") or "").strip()
        if url:
            urls.add(url)
        if _norm(p.get("name")):
            names.setdefault(_norm(p["name"]), set()).add(url)
    removed = 0

    def md(m: re.Match) -> str:
        nonlocal removed
        text, url = m.group(1), m.group(2).rstrip(".,;")
        text_n = _norm(text)
        owners = [u for n, us in names.items() if n in text_n or text_n in n for u in us]
        # keep only a link the results have, and (when the text names a known item) that item's own link
        if url in urls and (not owners or url in owners):
            return m.group(0)
        removed += 1
        return text

    def bare(m: re.Match) -> str:
        nonlocal removed
        if m.group(0).rstrip(".,;") in urls:
            return m.group(0)
        removed += 1
        return ""

    return _BARE_URL.sub(bare, _MD_LINK.sub(md, answer)), removed


def linkify_urls(answer: str) -> str:
    """Turn each bare URL into a markdown link `[Open course](url)` so the frontend renders a clickable
    link under the course name. Links already written as markdown are left alone. Run this after
    enforce_links, so only retrieved artifactUrls are left to convert."""
    def repl(m: re.Match) -> str:
        text = m.group(0)
        if text.startswith("["):
            return text
        url = text.rstrip(".,;")  # sentence punctuation stays outside the link
        return f"[{LINK_LABEL}]({url}){text[len(url):]}"

    return _LINK_OR_URL.sub(repl, answer)
