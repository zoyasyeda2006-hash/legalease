import re


LANGUAGE_NAMES = {
    "auto": "Automatic detection",
    "en": "English",
    "kn": "Kannada",
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "ml": "Malayalam",
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
    "pa": "Punjabi",
}

LANGUAGE_LOCALES = {
    "en": "en-IN",
    "kn": "kn-IN",
    "hi": "hi-IN",
    "te": "te-IN",
    "ta": "ta-IN",
    "ml": "ml-IN",
    "mr": "mr-IN",
    "bn": "bn-IN",
    "gu": "gu-IN",
    "pa": "pa-IN",
}

SCRIPT_RANGES = {
    "kn": (0x0C80, 0x0CFF),
    "te": (0x0C00, 0x0C7F),
    "ta": (0x0B80, 0x0BFF),
    "ml": (0x0D00, 0x0D7F),
    "bn": (0x0980, 0x09FF),
    "gu": (0x0A80, 0x0AFF),
    "pa": (0x0A00, 0x0A7F),
    "hi": (0x0900, 0x097F),
}

ROMANIZED_HINTS = {
    "kn": {"nanna", "hege", "enu", "illa", "beku", "maadi", "yenu", "tilisi", "dayavittu"},
    "hi": {"mujhe", "kaise", "hai", "mera", "meri", "aap", "kripya", "chahiye", "batao", "nahi"},
    "te": {"naaku", "naku", "ela", "enti", "ledu", "kavali", "meeru", "cheppandi"},
    "ta": {"enakku", "epadi", "epdi", "enna", "illa", "venum", "ungal", "sollunga"},
    "ml": {"enikku", "engane", "entha", "alla", "venam", "ningal", "parayamo"},
    "mr": {"mala", "majha", "majhi", "maza", "kay", "kasa", "ahe", "tumhi", "sanga"},
    "bn": {"amar", "kemon", "kothay", "hobe", "bhalo", "korun", "bolun"},
    "gu": {"mane", "shu", "kem", "nathi", "chhe", "tame", "karjo", "kaho"},
    "pa": {"mainu", "tusi", "kiven", "karo", "haan", "dasso"},
}

LANGUAGE_NAME_ALIASES = {
    "en": {"english"},
    "kn": {"kannada", "kananda", "kanada", "kannad"},
    "hi": {"hindi", "hindhi"},
    "te": {"telugu", "telgu"},
    "ta": {"tamil"},
    "ml": {"malayalam", "malaylam"},
    "mr": {"marathi"},
    "bn": {"bengali", "bangla"},
    "gu": {"gujarati"},
    "pa": {"punjabi", "panjabi"},
}

WHISPER_LANGUAGE_NAMES = {
    "english": "en",
    "kannada": "kn",
    "hindi": "hi",
    "telugu": "te",
    "tamil": "ta",
    "malayalam": "ml",
    "marathi": "mr",
    "bengali": "bn",
    "gujarati": "gu",
    "punjabi": "pa",
}


def detect_requested_language(text: str) -> str | None:
    words = list(re.finditer(r"[a-z]+", text.casefold()))
    if not words:
        return None

    matches = [
        (match.start(), code)
        for code, aliases in LANGUAGE_NAME_ALIASES.items()
        for alias in aliases
        for match in re.finditer(rf"\b{re.escape(alias)}\b", text.casefold())
    ]
    if not matches:
        return None

    last_match = max(matches, key=lambda match: match[0])
    if len(words) <= 4:
        return last_match[1]

    explicit_intents = []
    for position, code in matches:
        prefix = text.casefold()[max(0, position - 50):position]
        if re.search(r"\b(answer|reply|respond|speak|write|switch|use|language|prefer|want|in)\b", prefix):
            explicit_intents.append((position, code))
    if explicit_intents:
        return max(explicit_intents, key=lambda match: match[0])[1]
    return None


def detect_language(text: str, fallback: str = "en") -> str:
    fallback = fallback if fallback in LANGUAGE_NAMES else "en"
    counts = {code: 0 for code in SCRIPT_RANGES}
    for character in text:
        point = ord(character)
        for code, (start, end) in SCRIPT_RANGES.items():
            if start <= point <= end:
                counts[code] += 1
                break

    devanagari_count = counts["hi"]
    if devanagari_count:
        tokens = set(re.findall(r"[\u0900-\u097f]+", text.lower()))
        marathi_markers = {"मला", "माझा", "माझी", "माझे", "तुम्ही", "आहे", "आहेत"}
        hindi_markers = {"मुझे", "मेरा", "मेरी", "मैं", "आपका", "हूँ", "हैं"}
        marathi_score = len(tokens & marathi_markers)
        hindi_score = len(tokens & hindi_markers)
        if marathi_score > hindi_score:
            return "mr"
        if hindi_score > marathi_score:
            return "hi"
        return fallback if fallback in ("hi", "mr") else "hi"

    strongest_script = max(counts, key=counts.get)
    if counts[strongest_script] >= 2:
        return strongest_script

    words = set(re.findall(r"[a-z]+", text.lower()))
    scores = {
        code: len(words & hints)
        for code, hints in ROMANIZED_HINTS.items()
    }
    if scores:
        best = max(scores, key=scores.get)
        ordered = sorted(scores.values(), reverse=True)
        if scores[best] >= 2 and scores[best] - (ordered[1] if len(ordered) > 1 else 0) >= 2:
            return best
    if re.search(r"[a-z]", text, re.IGNORECASE):
        return "en"
    return fallback


def whisper_detected_language(provider_name: str | None) -> str | None:
    if not provider_name:
        return None
    return WHISPER_LANGUAGE_NAMES.get(provider_name.strip().casefold())
