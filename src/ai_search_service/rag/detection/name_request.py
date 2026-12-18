"""Does the message ask for the user's own name? Only then does the profile text sent to the LLM contain it.

Rule-based, like route.py: English and Indian languages written in English letters. Only an explicit request counts
("what is my name", "who am I", "mera naam kya hai"); "my details" does not. A request in another language or in
native script ("मेरा नाम क्या है") is not recognised, so the bot would say it does not have the name.
"""
import re

from ai_search_service.rag.detection.route import normalize

NAME_REQUEST = re.compile(
    r"\bmy (?:(?:full|first|complete|whole) )?name\b"
    r"|\bwho am i\b"
    r"|\b(?:mera|meri|mere) (?:(?:poora|pura|full) )?(?:naam|nam)\b"
)


def asks_for_name(text: str) -> bool:
    return bool(NAME_REQUEST.search(normalize(text)))
