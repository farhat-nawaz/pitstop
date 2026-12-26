"""Shared US geographic constants and place-name normalization helpers."""

import re

US_STATE_CODE_TO_NAME: dict[str, str] = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "DC": "District of Columbia",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}

US_STATE_CODES: frozenset[str] = frozenset(US_STATE_CODE_TO_NAME.keys())

US_STATE_NAME_TO_CODE: dict[str, str] = {
    name.lower(): code for code, name in US_STATE_CODE_TO_NAME.items()
}
US_STATE_NAME_TO_CODE["washington dc"] = "DC"
US_STATE_NAME_TO_CODE["washington d c"] = "DC"

_WORD_ABBREVIATIONS: dict[str, str] = {
    "st": "saint",
    "ste": "sainte",
    "ft": "fort",
    "mt": "mount",
    "pt": "port",
    "hts": "heights",
    "jct": "junction",
    "spgs": "springs",
    "spg": "spring",
    "ctr": "center",
    "twp": "township",
    "vlg": "village",
    "bch": "beach",
    "pk": "park",
    "est": "estates",
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
}

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_state(raw: str) -> str | None:
    """Return canonical 2-letter US state/DC code, or None if not a US state."""
    cleaned = _MULTI_SPACE_RE.sub(" ", _NON_ALNUM_RE.sub(" ", raw.strip().lower())).strip()
    if not cleaned:
        return None
    upper = cleaned.upper()
    if upper in US_STATE_CODES:
        return upper
    return US_STATE_NAME_TO_CODE.get(cleaned)


def normalize_place_name(raw: str) -> str:
    """Normalize a US city/place name for reliable exact-index lookups."""
    lowered = raw.strip().lower().replace("'", "").replace("\u2019", "")
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    tokens = [_WORD_ABBREVIATIONS.get(tok, tok) for tok in cleaned.split()]
    return " ".join(tokens)
