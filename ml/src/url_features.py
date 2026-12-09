"""Extract URL-string features without making network requests."""

import ipaddress
import re
from typing import Dict, Tuple
from urllib.parse import SplitResult, urlsplit


FEATURE_COLUMNS = (
    "url_length",
    "host_length",
    "subdomain_count",
    "is_https",
    "is_ip_address",
    "digit_count",
    "digit_ratio",
    "letter_count",
    "letter_ratio",
    "special_char_count",
    "special_char_ratio",
    "dot_count",
    "hyphen_count",
    "at_symbol_count",
    "question_mark_count",
    "equals_count",
    "ampersand_count",
    "percent_count",
    "path_length",
    "query_parameter_count",
    "has_fragment",
    "has_punycode",
)

_SCHEME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def _parse_http_url(value: str) -> Tuple[str, SplitResult]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Enter a non-empty URL.")

    candidate = value.strip()
    if candidate.startswith("//"):
        candidate = "https:" + candidate
    elif not _SCHEME_PATTERN.match(candidate):
        explicit_scheme = re.match(
            r"^(https?|javascript|data|file|ftp|mailto):",
            candidate,
            flags=re.IGNORECASE,
        )
        if explicit_scheme:
            raise ValueError("Only complete HTTP and HTTPS URLs are supported.")
        candidate = "https://" + candidate

    try:
        parsed = urlsplit(candidate)
        hostname = parsed.hostname
        parsed.port
    except ValueError as exc:
        raise ValueError(f"Could not parse URL: {exc}") from exc

    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("Only HTTP and HTTPS URLs are supported.")
    if not hostname:
        raise ValueError("The URL must contain a hostname.")
    if any(character.isspace() for character in candidate):
        raise ValueError("The URL cannot contain whitespace characters.")

    return candidate, parsed


def extract_url_features(value: str) -> Dict[str, float]:
    """Return a fixed set of numeric features derived only from URL text."""
    normalized, parsed = _parse_http_url(value)
    hostname = (parsed.hostname or "").rstrip(".").lower()
    labels = [label for label in hostname.split(".") if label]
    try:
        ipaddress.ip_address(hostname)
        is_ip_address = 1
    except ValueError:
        is_ip_address = 0

    digits = sum(character.isdigit() for character in normalized)
    letters = sum(character.isalpha() for character in normalized)
    special_characters = sum(
        not character.isalnum() for character in normalized
    )
    query_parameters = (
        parsed.query.count("&") + 1 if parsed.query else 0
    )

    return {
        "url_length": float(len(normalized)),
        "host_length": float(len(hostname)),
        "subdomain_count": float(max(0, len(labels) - 2)),
        "is_https": float(parsed.scheme.lower() == "https"),
        "is_ip_address": float(is_ip_address),
        "digit_count": float(digits),
        "digit_ratio": digits / len(normalized),
        "letter_count": float(letters),
        "letter_ratio": letters / len(normalized),
        "special_char_count": float(special_characters),
        "special_char_ratio": special_characters / len(normalized),
        "dot_count": float(normalized.count(".")),
        "hyphen_count": float(normalized.count("-")),
        "at_symbol_count": float(normalized.count("@")),
        "question_mark_count": float(normalized.count("?")),
        "equals_count": float(normalized.count("=")),
        "ampersand_count": float(normalized.count("&")),
        "percent_count": float(normalized.count("%")),
        "path_length": float(len(parsed.path)),
        "query_parameter_count": float(query_parameters),
        "has_fragment": float(bool(parsed.fragment)),
        "has_punycode": float("xn--" in hostname),
    }
