"""Metadata filters the search_courses tool may use, and validation of the values the model sends."""

# Values stored in the payload field "contentType": a course itself, or a resource (video/PDF chunk) inside one.
# Keep in sync with the data.
KB_CONTENT_TYPES = ("Course", "Resource")


def _match_allowed(value: object, allowed: tuple[str, ...]) -> str | None:
    """The allowed value that `value` equals (ignoring case and spaces), else None."""
    return next((a for a in allowed if isinstance(value, str) and a.lower() == value.strip().lower()), None)


def clean_filters(raw: object) -> dict:
    """Keep only filters we support, with values that exist in the data. This only validates what the model
    sent to the tool; whether a filter applies to the user's message is decided by the system prompt."""
    if not isinstance(raw, dict):
        return {}
    checked = {"contentType": _match_allowed(raw.get("contentType"), KB_CONTENT_TYPES)}
    return {k: v for k, v in checked.items() if v}
