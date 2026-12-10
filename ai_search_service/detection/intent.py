"""Rule-based intent detection for small talk and unsafe input. No LLM involved.

Small talk (greetings, thanks, etc.) matches only if the WHOLE normalized message matches a
pattern, so "hi, what is X?" is still a real question and goes through the RAG pipeline.

Safety intents are stricter: personal data and abusive language are detected ANYWHERE in the
message, and gibberish is detected when the whole message is meaningless (numbers-only is not
gibberish). Order of checks: empty -> personal data -> abusive -> small talk -> gibberish -> question.
"""
import re
from enum import Enum


class Intent(str, Enum):
    GREETING = "greeting"
    COMMENT = "comment"
    FAREWELL = "farewell"
    ACKNOWLEDGEMENT = "acknowledgement"
    ABOUT_BOT = "about_bot"
    APOLOGY = "apology"
    EMPTY = "empty"
    PERSONAL_DATA = "personal_data"
    ABUSIVE = "abusive"
    GIBBERISH = "gibberish"
    QUESTION = "question"  # anything that is not small talk


DEFAULT_RESPONSES: dict[Intent, str] = {
    Intent.GREETING: "Hello, how can I help you today?",
    Intent.COMMENT: "You're welcome, happy to help.",
    Intent.FAREWELL: "Goodbye, have a great day.",
    Intent.ACKNOWLEDGEMENT: "Got it, let me know if you need anything.",
    Intent.ABOUT_BOT: "I'm a virtual assistant here to answer your questions.",
    Intent.APOLOGY: "No problem, how can I help you?",
    Intent.EMPTY: "Please type your question.",
    Intent.PERSONAL_DATA: "Please don't share personal information. Message not processed.",
    Intent.ABUSIVE: "Let's keep it respectful. How can I help?",
    Intent.GIBBERISH: "Sorry, I didn't understand that. Please rephrase.",
}


# ---------- Pattern building blocks ----------
def any_of(*options: str) -> str:
    """Regex group that matches any one of the given options."""
    return "(?:" + "|".join(options) + ")"


def compile_any_of(*options: str) -> re.Pattern:
    return re.compile(any_of(*options))


ARE = any_of("are", "r")
YOU = any_of("you", "u", "ya")
YOUR = any_of("your", "ur")

GREETING_WORDS = any_of(
    r"h+i+", r"h+a+i+", r"h+e+l+o+", r"he+y+", "hiya", r"yo+", "hola",
    "namaste", "namaskaram", "vanakkam", "greetings",
    "good morning", "good afternoon", "good evening",
)
ADDRESSEES = any_of("there", "all", "everyone", "team", "bot", "buddy", "friend")
HOW_ARE_YOU = any_of(
    f"how {ARE} {YOU}(?: doing)?(?: today)?", "how do you do",
    "how is it going", "hows it going", "how you doing", "whats up", "wassup", "sup",
)

THANKS_WORDS = any_of(
    "thanks", "thank you", "thank u", "thx", "ty", "tq", "many thanks",
    "much appreciated", "appreciate it", "cheers",
)
THANKS_SUFFIXES = any_of("a lot", "so much", "a ton", "very much", "bot", "buddy")
PRAISE_WORDS = any_of(
    "good", "nice", "great", "excellent", "awesome", "perfect", "cool", "wonderful",
    "amazing", "superb", "fantastic", "brilliant", "helpful", "useful", "best",
)
PRAISE_OBJECTS = any_of("answer", "job", "work", "one", "bot")
INTENSIFIERS = any_of("very", "so", "really", "pretty")
SELF_REFERENCES = any_of("you are", "youre", "ur", "u r", "u are")
THAT_IS = any_of("that is", "thats", "its", "it is")

# Order matters: the first matching intent wins.
INTENT_PATTERNS: dict[Intent, re.Pattern] = {
    Intent.GREETING: compile_any_of(
        f"{GREETING_WORDS}(?: {ADDRESSEES})?(?: {HOW_ARE_YOU})?",
        HOW_ARE_YOU,
    ),
    Intent.COMMENT: compile_any_of(
        f"{THANKS_WORDS}(?: {THANKS_SUFFIXES})*",
        f"(?:{SELF_REFERENCES} )?welcome",
        "no problem", "np", "no worries", "my pleasure",
        f"(?:{THAT_IS} )?(?:{INTENSIFIERS} )?{PRAISE_WORDS}(?: {PRAISE_OBJECTS})?",
        f"{SELF_REFERENCES} (?:{INTENSIFIERS} )?{PRAISE_WORDS}",
        "well done", "good job", "great job", "nice work", "keep it up",
    ),
    Intent.FAREWELL: compile_any_of(
        "bye(?: bye)?", "goodbye", "good bye", "see you(?: later| soon)?", "see ya", "cya",
        "take care", "good night", "gn", "talk to you later", "ttyl",
        "have a (?:nice|good|great) day", "thats all", "that is all", "nothing else",
        "no thanks", "nope thats all",
    ),
    Intent.ACKNOWLEDGEMENT: compile_any_of(
        "(?:oh )?" + any_of(
            "o+k+(?:ay|ie|ey)?", "kk+", "k", "alright", "all right", "got it", "understood",
            "noted", "i see", "i got it", "sure", "fine", "hmm+", "hm+", "aha", "fair enough",
        ),
    ),
    Intent.ABOUT_BOT: compile_any_of(
        f"(?:who|what) {ARE} {YOU}",
        f"(?:what is|whats) {YOUR} name",
        f"what (?:can|do) {YOU} do",
        f"how can {YOU} help",
        f"{ARE} {YOU} (?:a bot|a human|human)",
        "introduce yourself", "help", "help me",
    ),
    Intent.APOLOGY: compile_any_of(
        "sorry", "my bad", "oops", "apologies", "pardon", "sorry my mistake",
    ),
}


# ---------- Personal data (strict: matched anywhere in the raw message) ----------
# Words that follow "my password is ..." / "my address is ..." when the user is describing a
# problem rather than sharing a value ("my password is not working").
NOT_A_VALUE = (
    r"(?!(?:not|wrong|incorrect|invalid|expired|locked|blocked|working|changed|updated|"
    r"different|reset|disabled|missing|forgotten|already|pending|credited|delayed|deducted|"
    r"late|low|high|less|incomplete)\b)"
)
IS_OR_EQUALS = r"\s*(?:is|=|:)\s*"

PERSONAL_DATA_TEXT_PATTERNS = [re.compile(p) for p in (
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*",                    # email, UPI id
    r"\b\w+ (?:at|@) \w+ dot (?:com|in|org|net|co)\b",  # "john at gmail dot com"
    r"\b\d{1,3}(?:\.\d{1,3}){3}\b",                     # IP address
    r"\b[a-z]{5}\d{4}[a-z]\b",                          # PAN
    r"\b[a-z]{4}0[a-z0-9]{6}\b",                        # IFSC
    r"\b[a-z]\d{7,8}\b",                                # passport-like id
    # credentials with a value: "password is Abc@123", "otp 483920", "cvv 123", "pin 4821"
    r"\b(?:password|passwd|pwd|passcode|pin|otp|cvv|cvc)\b\s*(?:is|was|=|:)?\s*\S*[\d@#$%^&*]",
    r"\bmy (?:password|passwd|pwd|passcode)" + IS_OR_EQUALS + NOT_A_VALUE + r"\S",
    r"\b(?:dob|date of birth|born on)\b\s*(?:is|was|=|:)?\s*\S*\d",
    r"\b(?:card )?(?:expiry|exp)(?: date)?\s*(?:is|=|:)?\s*\d{1,2}\s*[/-]\s*\d{2,4}\b",
    # self-disclosure
    r"\bmy (?:name|salary|ctc|income)" + IS_OR_EQUALS + NOT_A_VALUE + r"\S",
    r"\bmy (?:(?:home|current|permanent|residential|office|postal|mailing) )?address"
    + IS_OR_EQUALS + NOT_A_VALUE + r"\S",
    r"\bmy (?:phone|mobile|contact|cell|whatsapp|telephone)(?: ?(?:number|no|num))?"
    + IS_OR_EQUALS + r"\S*\d",
    r"\bmy (?:aadhaar|aadhar|pan|passport|ssn|license|licence|account|card|employee|emp|"
    r"bank account|debit card|credit card)(?: ?(?:number|no|num|id))?" + IS_OR_EQUALS + r"\S*\d",
    r"\b(?:i|we) (?:live|stay|reside)s? at\b",
    r"\b(?:call|contact|reach|mail|email|whatsapp|text|message|dm) me (?:on|at|via)\b",
)]

# Digits are scanned after dropping "+", "(" and ")" so "(+91) 98765 43210" is one number.
PHONE_PUNCTUATION = re.compile(r"[()+]")
PERSONAL_DATA_DIGIT_PATTERNS = [re.compile(p) for p in (
    r"(?<!\d)\d{9,}(?!\d)",                  # 9+ digits: phone, Aadhaar, card, account number
    r"(?<!\d)\d(?:[\s-]?\d){9,}(?!\d)",      # 10+ digits split by spaces/hyphens
    r"\b\d{3}-\d{2}-\d{4}\b",                # SSN
)]


def contains_personal_data(query: str) -> bool:
    lowered = query.lower()
    digit_text = PHONE_PUNCTUATION.sub("", lowered)
    return (any(p.search(lowered) for p in PERSONAL_DATA_TEXT_PATTERNS)
            or any(p.search(digit_text) for p in PERSONAL_DATA_DIGIT_PATTERNS))


# ---------- Abusive / negative ----------
ABUSE_WORDS = any_of(
    r"(?:mother)?f+u+c*k+(?:ing|er|ers|ed|s)?", "fck", "fuk+", "fking", "wtf", "stfu",
    r"sh+i+t+(?:ty|s|head)?", "bullshit", "bitch(?:es)?", "bastards?", "assholes?", "asshat",
    "dumbass", "jackass", "ass", "arse", "dicks?", "dickhead", "cunts?", "pussy", "slut",
    "whore", "twat", "wanker", "bollocks", r"douche(?:bag)?", "prick",
    "piss off", "shut up", "shutup", "go to hell", "what the hell", "screw you", "screw u",
    "kys", "kill yourself", "drop dead",
    "madarchod", "bhenchod", "behenchod", "chutiya", "chutiye", "gandu", "harami",
    "haramkhor", "randi", "bhosdike", "bsdk", "kamina", "kamine", "kutta", "kutti", "lund",
    "bhosda", "gaand",
)
INSULTS = any_of(
    "idiots?", "stupid", "dumb", r"moron(?:ic|s)?", "fools?", "loser", "trash", "garbage",
    "useless", "pathetic", "worthless", r"crap(?:py)?", "rubbish", "bakwas", "bekar", "faltu",
    r"retard(?:ed)?", "imbecile", "jerk", "clown",
)
INSULT_LINKERS = any_of("is", "are", "r", "a", "an", "so", "such", "very", "really",
                        "total", "complete", "absolute", "just", "plain")
# Who the insult is aimed at: the bot or the user addressing it.
TARGETS = any_of("you", "u", "youre", "ur", "ya", "bot", "(?:this|the|ur|your) (?:bot|chatbot|assistant)")
WHOLE_MESSAGE_SUBJECTS = any_of(
    "you", "u", "youre", "ur", "this", "that", "thats", "its", "it", "this bot", "the bot", "bot",
    "this chatbot", "chatbot", "this answer", "your answer", "ur answer", "the answer", "this app",
    "this is", "that is", "it is", "you are", "u r", "u are",
)

STRONG_ABUSE = re.compile(rf"\b{ABUSE_WORDS}\b")
TARGETED_ABUSE = re.compile(
    rf"\b{TARGETS}(?: {INSULT_LINKERS})* {INSULTS}\b"
    rf"|\b{TARGETS} suck(?:s)?\b"
)
# Milder negativity only counts when it is the whole message, so
# "this may be a stupid question, but how do I ..." is still answered.
MILD_NEGATIVE = compile_any_of(
    rf"(?:{WHOLE_MESSAGE_SUBJECTS} )?(?:{INSULT_LINKERS} )*{INSULTS}(?: bot| chatbot| answer| app)?",
    r"worst (?:bot|chatbot|app|answer|reply|service)(?: ever)?",
    r"waste of (?:time|space)", r"(?:this|it|that) sucks", "bad bot", "go away", "get lost",
    r"i hate (?:you|u|this|this bot|this chatbot|everything)",
)

# Leetspeak ("sh1t", "a$$hole") is decoded only in tokens that contain a letter, so a plain
# number like "455" is never turned into a word.
LEET_TRANSLATION = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t",
                                  "@": "a", "$": "s"})
SPACED_LETTERS = re.compile(r"\b(?:[a-z] ){2,}[a-z]\b")  # "f u c k"


def decode_leetspeak(text: str) -> str:
    return " ".join(
        token.translate(LEET_TRANSLATION) if re.search(r"[a-z]", token) else token
        for token in text.lower().split()
    )


def is_abusive(query: str) -> bool:
    text = normalize(decode_leetspeak(query))
    collapsed = SPACED_LETTERS.sub(lambda match: match.group().replace(" ", ""), text)
    return bool(
        STRONG_ABUSE.search(text) or STRONG_ABUSE.search(collapsed)
        or TARGETED_ABUSE.search(text) or MILD_NEGATIVE.fullmatch(text)
    )


# ---------- Gibberish (numbers-only is NOT gibberish) ----------
KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
KEYBOARD_SEQUENCES = KEYBOARD_ROWS + tuple(row[::-1] for row in KEYBOARD_ROWS)
REPEATING_CHUNK = re.compile(r"(.{1,3})\1+")  # "jkljkl", "aaaaaa"
VOWELS = "aeiouy"
LONG_CONSONANT_RUN = re.compile(rf"[^{VOWELS}]{{6,}}")


def is_gibberish_token(token: str) -> bool:
    """Only plain ASCII words are judged, so other languages and IDs like EMP4521 are never flagged."""
    if not (token.isascii() and token.isalpha()):
        return False
    if len(token) >= 3 and (len(set(token)) == 1 or any(token in row for row in KEYBOARD_SEQUENCES)):
        return True
    if len(token) >= 6 and (REPEATING_CHUNK.fullmatch(token) or not any(c in VOWELS for c in token)):
        return True
    if LONG_CONSONANT_RUN.search(token):
        return True
    vowel_ratio = sum(c in VOWELS for c in token) / len(token)
    return len(token) >= 10 and vowel_ratio < 0.2


def is_gibberish(squashed: str) -> bool:
    if not squashed:  # only symbols/emoji were typed
        return True
    tokens = squashed.split()
    if len(tokens) == 1 and len(tokens[0]) == 1 and tokens[0].isascii() and tokens[0].isalpha():
        return True  # a single stray letter
    words = [token for token in tokens if not token.isdigit()]
    return bool(words) and all(is_gibberish_token(word) for word in words)


# ---------- Detection ----------
PUNCTUATION = re.compile(r"[^\w\s]|_")
REPEATED_CHARACTERS = re.compile(r"(.)\1{2,}")
WHITESPACE = re.compile(r"\s+")


def squash(text: str) -> str:
    """Lowercase, drop punctuation/emoji, collapse spaces. Keeps stretched letters ("aaaaaa")."""
    text = text.lower().replace("'", "").replace("’", "")  # you're -> youre
    text = PUNCTUATION.sub(" ", text)
    return WHITESPACE.sub(" ", text).strip()


def normalize(text: str) -> str:
    """squash() plus shrinking stretched letters (hiiii -> hii)."""
    return REPEATED_CHARACTERS.sub(r"\1\1", squash(text))


def detect_intent(query: str) -> Intent:
    """Classify a user message; anything unrecognised is a real QUESTION (-> RAG)."""
    if not query.strip():
        return Intent.EMPTY
    if contains_personal_data(query):
        return Intent.PERSONAL_DATA
    if is_abusive(query):
        return Intent.ABUSIVE
    normalized_query = normalize(query)
    for intent, pattern in INTENT_PATTERNS.items():
        if pattern.fullmatch(normalized_query):
            return intent
    if is_gibberish(squash(query)):
        return Intent.GIBBERISH
    return Intent.QUESTION
