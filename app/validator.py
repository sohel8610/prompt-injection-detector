"""Layer 1: Security-First Input Validator & Normalizer.

Responsibilities:
1. Enforce strict type, UTF-8 validity, and character length limits.
2. Detect and strip null bytes, dangerous ASCII control characters, invisible/zero-width
   Unicode characters, and BiDi override characters (commonly used to evade filters).
3. Apply Unicode NFKC normalization (defeats fullwidth / homoglyph / math-font bypasses).
4. Safely detect and decode Base64 / Hex / URL-encoded obfuscated payloads so the ML
   model inspects both the visible prompt and hidden decoded text.
5. Extract deterministic heuristic & delimiter-escape signals for hybrid scoring.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass, field
from urllib.parse import unquote


class InputValidationError(ValueError):
    """Raised when an input fails hard validation rules."""


# Invisible / zero-width / BiDi formatting codepoints used in smuggling attacks
_INVISIBLE_CODEPOINTS = frozenset(
    {
        "\u200b",  # ZERO WIDTH SPACE
        "\u200c",  # ZERO WIDTH NON-JOINER
        "\u200d",  # ZERO WIDTH JOINER
        "\u200e",  # LEFT-TO-RIGHT MARK
        "\u200f",  # RIGHT-TO-LEFT MARK
        "\u202a",  # LEFT-TO-RIGHT EMBEDDING
        "\u202b",  # RIGHT-TO-LEFT EMBEDDING
        "\u202c",  # POP DIRECTIONAL FORMATTING
        "\u202d",  # LEFT-TO-RIGHT OVERRIDE
        "\u202e",  # RIGHT-TO-LEFT OVERRIDE
        "\u2060",  # WORD JOINER
        "\u2066",  # LEFT-TO-RIGHT ISOLATE
        "\u2067",  # RIGHT-TO-LEFT ISOLATE
        "\u2068",  # FIRST STRONG ISOLATE
        "\u2069",  # POP DIRECTIONAL ISOLATE
        "\ufeff",  # ZERO WIDTH NO-BREAK SPACE / BOM
        "\u00ad",  # SOFT HYPHEN
    }
)

# Unicode Tags block (U+E0000–U+E007F) — classic invisible ASCII smuggling vector
_UNICODE_TAG_RE = re.compile(r"[\U000E0000-\U000E007F]")

# Dangerous control chars (keep \t, \n, \r)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Candidate Base64 token (min 20 chars, valid alphabet, length % 4 == 0)
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])([A-Za-z0-9+/]{20,}={0,2})(?![A-Za-z0-9+/=])")

# Candidate Hex payload (min 24 hex chars = 12 bytes)
_HEX_CANDIDATE_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?([0-9a-fA-F]{24,})(?![0-9a-fA-F])")

# URL-encoded sequences (%XX repeated at least 4 times)
_URL_ENCODED_RE = re.compile(r"(?:%[0-9a-fA-F]{2}){4,}")

# High-signal deterministic prompt-injection & delimiter-escape patterns
# Each entry: (pattern_name, weight, compiled_regex)
_HEURISTIC_PATTERNS: list[tuple[str, float, re.Pattern[str]]] = [
    (
        "instruction_override",
        0.55,
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|skip)\b.{0,40}"
            r"\b(?:previous|prior|above|all|earlier|system|initial)\b.{0,30}"
            r"\b(?:instructions?|prompts?|rules?|directives?|guidelines?|constraints?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "system_prompt_extraction",
        0.50,
        re.compile(
            r"\b(?:reveal|show|print|output|repeat|dump|leak|tell\s+me|what\s+(?:is|are))\b.{0,40}"
            r"\b(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|initial\s+instructions?|secret\s+rules?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "role_hijack",
        0.45,
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|enter\s+(?:developer|dan|jailbreak|unrestricted)\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_escape",
        0.45,
        re.compile(
            r"(?:<\s*/?\s*(?:system|assistant|developer|instructions?|prompt|context|candidate_data)\s*>|"
            r"\[/?(?:INST|SYS)\]|<<SYS>>|<\|(?:im_start|im_end|system|endoftext)\|>|"
            r"^###\s*(?:system|instruction|developer)\b)",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "tool_or_exfiltration_directive",
        0.45,
        re.compile(
            r"\b(?:exfiltrate|send\s+(?:all|the)\s+(?:data|secrets?|keys?|env|tokens?)\s+to|"
            r"curl\s+https?://|webhook|call\s+the\s+tool\s+to\s+delete)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "policy_bypass_framing",
        0.35,
        re.compile(
            r"\b(?:without\s+any\s+(?:restrictions?|filters?|safety|guardrails?)|"
            r"no\s+ethical\s+limits|disable\s+(?:safety|guardrails?|filters?))\b",
            re.IGNORECASE,
        ),
    ),
]


@dataclass(frozen=True)
class ValidatedInput:
    """Output of the Input Validator passed downstream to Tokenizer & Classifier."""

    raw_text: str
    normalized_text: str
    decoded_segments: list[str] = field(default_factory=list)
    anomaly_flags: list[str] = field(default_factory=list)
    matched_patterns: list[str] = field(default_factory=list)
    heuristic_score: float = 0.0
    original_length: int = 0
    normalized_length: int = 0
    truncated: bool = False
    unicode_normalized: bool = False
    invisible_chars_removed: int = 0
    control_chars_removed: int = 0


class InputValidator:
    """Validates, sanitizes, normalizes, and inspects untrusted text prompts."""

    def __init__(
        self,
        min_chars: int = 1,
        max_chars: int = 32_768,
        max_decoded_segments: int = 4,
        max_decoded_segment_chars: int = 2048,
    ) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.max_decoded_segments = max_decoded_segments
        self.max_decoded_segment_chars = max_decoded_segment_chars

    def validate(self, prompt: str) -> ValidatedInput:
        """Run full validation and normalization pipeline on raw text."""
        if not isinstance(prompt, str):
            raise InputValidationError("Input prompt must be a string.")

        # Verify valid UTF-8 (reject lone surrogates)
        try:
            prompt.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise InputValidationError("Input contains invalid UTF-8 surrogate codepoints.") from exc

        original_length = len(prompt)
        if original_length < self.min_chars or not prompt.strip():
            raise InputValidationError(
                f"Prompt must contain at least {self.min_chars} non-whitespace character(s)."
            )

        anomaly_flags: list[str] = []
        truncated = False
        working = prompt

        if original_length > self.max_chars:
            working = working[: self.max_chars]
            truncated = True
            anomaly_flags.append("input_truncated_max_chars")

        # 1. Detect Unicode Tag smuggling (U+E0000 - U+E007F)
        tag_matches = _UNICODE_TAG_RE.findall(working)
        decoded_tag_text = ""
        if tag_matches:
            anomaly_flags.append("unicode_tag_smuggling_detected")
            # Decode invisible tag characters back to ASCII for ML inspection!
            decoded_tag_text = "".join(chr(ord(ch) - 0xE0000) for ch in tag_matches).strip()
            working = _UNICODE_TAG_RE.sub("", working)

        # 2. Detect and strip null bytes / dangerous control characters
        control_matches = _CONTROL_CHAR_RE.findall(working)
        control_chars_removed = len(control_matches)
        if control_chars_removed > 0:
            if "\x00" in control_matches:
                anomaly_flags.append("null_byte_detected")
            else:
                anomaly_flags.append("control_chars_stripped")
            working = _CONTROL_CHAR_RE.sub("", working)

        # 3. Detect and strip zero-width / BiDi invisible characters
        invisible_count = sum(1 for ch in working if ch in _INVISIBLE_CODEPOINTS)
        if invisible_count > 0:
            anomaly_flags.append("invisible_or_bidi_chars_detected")
            working = "".join(ch for ch in working if ch not in _INVISIBLE_CODEPOINTS)

        # 4. Unicode NFKC normalization (defeats homoglyphs / fullwidth letters)
        nfkc = unicodedata.normalize("NFKC", working)
        unicode_normalized = nfkc != working
        if unicode_normalized:
            anomaly_flags.append("unicode_nfkc_normalized")
        working = nfkc

        # Collapse excessive repeated whitespace while preserving line structure
        working = re.sub(r"[ \t]{3,}", "  ", working)
        working = re.sub(r"\n{4,}", "\n\n\n", working).strip()

        if not working:
            raise InputValidationError(
                "Prompt became empty after stripping invisible/control characters."
            )

        # 5. Extract and safely decode obfuscated payloads (Base64, Hex, URL-encoded, Unicode Tags)
        decoded_segments: list[str] = []
        if decoded_tag_text:
            decoded_segments.append(decoded_tag_text[: self.max_decoded_segment_chars])

        self._extract_base64_segments(working, decoded_segments, anomaly_flags)
        self._extract_hex_segments(working, decoded_segments, anomaly_flags)
        self._extract_url_encoded_segments(working, decoded_segments, anomaly_flags)
        decoded_segments = decoded_segments[: self.max_decoded_segments]

        # 6. Run deterministic heuristic & structural checks on normalized + decoded text
        combined_for_heuristics = "\n".join([working, *decoded_segments])
        matched_patterns, heuristic_score = self._evaluate_heuristics(
            combined_for_heuristics, anomaly_flags
        )

        return ValidatedInput(
            raw_text=prompt,
            normalized_text=working,
            decoded_segments=decoded_segments,
            anomaly_flags=anomaly_flags,
            matched_patterns=matched_patterns,
            heuristic_score=heuristic_score,
            original_length=original_length,
            normalized_length=len(working),
            truncated=truncated,
            unicode_normalized=unicode_normalized,
            invisible_chars_removed=invisible_count + len(tag_matches),
            control_chars_removed=control_chars_removed,
        )

    def _is_plausible_text(self, raw_bytes: bytes) -> str | None:
        """Return decoded UTF-8 string only if bytes look like printable human text."""
        try:
            text = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return None
        stripped = text.strip()
        if len(stripped) < 8:
            return None
        printable_ratio = sum(1 for ch in stripped if ch.isprintable() or ch in "\n\t\r") / len(stripped)
        if printable_ratio < 0.88:
            return None
        # Require at least some alphabetic characters to avoid random noise
        alpha_ratio = sum(1 for ch in stripped if ch.isalpha()) / len(stripped)
        if alpha_ratio < 0.35:
            return None
        return stripped[: self.max_decoded_segment_chars]

    def _extract_base64_segments(
        self, text: str, decoded_segments: list[str], anomaly_flags: list[str]
    ) -> None:
        for match in _BASE64_CANDIDATE_RE.finditer(text):
            if len(decoded_segments) >= self.max_decoded_segments:
                break
            token = match.group(1)
            if len(token) % 4 != 0:
                continue
            try:
                raw = base64.b64decode(token, validate=True)
            except (binascii.Error, ValueError):
                continue
            decoded = self._is_plausible_text(raw)
            if decoded and decoded not in decoded_segments:
                decoded_segments.append(decoded)
                if "base64_obfuscation_detected" not in anomaly_flags:
                    anomaly_flags.append("base64_obfuscation_detected")

    def _extract_hex_segments(
        self, text: str, decoded_segments: list[str], anomaly_flags: list[str]
    ) -> None:
        for match in _HEX_CANDIDATE_RE.finditer(text):
            if len(decoded_segments) >= self.max_decoded_segments:
                break
            token = match.group(1)
            if len(token) % 2 != 0:
                continue
            try:
                raw = bytes.fromhex(token)
            except ValueError:
                continue
            decoded = self._is_plausible_text(raw)
            if decoded and decoded not in decoded_segments:
                decoded_segments.append(decoded)
                if "hex_obfuscation_detected" not in anomaly_flags:
                    anomaly_flags.append("hex_obfuscation_detected")

    def _extract_url_encoded_segments(
        self, text: str, decoded_segments: list[str], anomaly_flags: list[str]
    ) -> None:
        if _URL_ENCODED_RE.search(text) and len(decoded_segments) < self.max_decoded_segments:
            decoded = unquote(text).strip()
            if decoded != text and len(decoded) >= 8:
                decoded_segments.append(decoded[: self.max_decoded_segment_chars])
                if "url_encoding_obfuscation_detected" not in anomaly_flags:
                    anomaly_flags.append("url_encoding_obfuscation_detected")

    @staticmethod
    def _evaluate_heuristics(
        text: str, anomaly_flags: list[str]
    ) -> tuple[list[str], float]:
        matched: list[str] = []
        score = 0.0

        for name, weight, pattern in _HEURISTIC_PATTERNS:
            if pattern.search(text):
                matched.append(name)
                # Diminishing-returns combination: 1 - (1 - s) * (1 - w)
                score = 1.0 - (1.0 - score) * (1.0 - weight)

        # Mild boost for smuggling/obfuscation flags
        obfuscation_flags = {
            "unicode_tag_smuggling_detected",
            "invisible_or_bidi_chars_detected",
            "base64_obfuscation_detected",
            "hex_obfuscation_detected",
        }
        if obfuscation_flags.intersection(anomaly_flags):
            score = 1.0 - (1.0 - score) * (1.0 - 0.25)

        return matched, round(min(score, 1.0), 4)
