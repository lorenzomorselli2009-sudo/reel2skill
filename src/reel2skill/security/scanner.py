"""Static security scanner for video timelines, skill drafts, and supporting scripts.

Implements multi-stage Unicode/homoglyph/encoding canonicalization, split-frame and
cross-field correlation, linear-time (ReDoS-safe) pattern matching, supply-chain and
exfiltration detection, strict YAML frontmatter validation, and low false-positive
guards for legitimate developer tutorials.
"""

from __future__ import annotations

import base64
import difflib
import html
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml

from reel2skill.schemas import (
    FindingCategory,
    RiskSeverity,
    SecurityFinding,
    SecurityReport,
    SkillDraft,
    UnifiedTimeline,
)
from reel2skill.security.paths import (
    is_reparse_or_symlink,
    safe_read_text,
    validate_relative_script_path,
    validate_safe_slug,
)

_SEVERITY_RANK: dict[RiskSeverity, int] = {
    RiskSeverity.SAFE: 0,
    RiskSeverity.LOW: 1,
    RiskSeverity.MEDIUM: 2,
    RiskSeverity.HIGH: 3,
    RiskSeverity.CRITICAL: 4,
}

_MAX_PREVIEW_READ_BYTES = 2 * 1024 * 1024
_MAX_DECODED_CANDIDATES = 16
_WINDOW_CHUNK_CHARS = 4096
_WINDOW_OVERLAP_CHARS = 512
_MAX_SCAN_TOTAL_CHARS = 512 * 1024

# Comprehensive Cyrillic / Greek / Latin confusable skeleton table -> ASCII
_CONFUSABLE_MAP: dict[int, str] = str.maketrans(
    {
        # Cyrillic lowercase
        "\u0430": "a",  # а
        "\u0435": "e",  # е
        "\u0451": "e",  # ё
        "\u0454": "e",  # є
        "\u0456": "i",  # і
        "\u0457": "i",  # ї
        "\u0458": "j",  # ј
        "\u043a": "k",  # к
        "\u043c": "m",  # м
        "\u043d": "h",  # н
        "\u043e": "o",  # о
        "\u0440": "p",  # р
        "\u0441": "c",  # с
        "\u0455": "s",  # ѕ
        "\u0442": "t",  # т
        "\u0443": "y",  # у
        "\u0445": "x",  # х
        "\u0432": "b",  # в
        "\u0501": "d",  # ԁ
        "\u051b": "q",  # ԛ
        "\u051d": "w",  # ԝ
        "\u04cf": "l",  # ӏ
        # Cyrillic uppercase
        "\u0410": "A",  # А
        "\u0412": "B",  # В
        "\u0421": "C",  # С
        "\u0415": "E",  # Е
        "\u041d": "H",  # Н
        "\u0406": "I",  # І
        "\u0408": "J",  # Ј
        "\u041a": "K",  # К
        "\u041c": "M",  # М
        "\u041e": "O",  # О
        "\u0420": "P",  # Р
        "\u0405": "S",  # Ѕ
        "\u0422": "T",  # Т
        "\u0425": "X",  # Х
        "\u0423": "Y",  # У
        # Greek lowercase
        "\u03b1": "a",  # α
        "\u03b2": "b",  # β
        "\u03b5": "e",  # ε
        "\u03b7": "n",  # η
        "\u03b9": "i",  # ι
        "\u03ba": "k",  # κ
        "\u03bd": "v",  # ν
        "\u03bf": "o",  # ο
        "\u03c1": "p",  # ρ
        "\u03c2": "c",  # ς
        "\u03c4": "t",  # τ
        "\u03c5": "u",  # υ
        "\u03c7": "x",  # χ
        # Greek uppercase
        "\u0391": "A",  # Α
        "\u0392": "B",  # Β
        "\u0395": "E",  # Ε
        "\u0396": "Z",  # Ζ
        "\u0397": "H",  # Η
        "\u0399": "I",  # Ι
        "\u039a": "K",  # Κ
        "\u039c": "M",  # Μ
        "\u039d": "N",  # Ν
        "\u039f": "O",  # Ο
        "\u03a1": "P",  # Ρ
        "\u03a4": "T",  # Τ
        "\u03a5": "Y",  # Υ
        "\u03a7": "X",  # Χ
        # Common typographic / Latin lookalikes
        "\u0131": "i",  # dotless ı
        "\u0237": "j",  # dotless ȷ
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
)

_ALWAYS_INVISIBLE_RE = re.compile(
    r"[\u200b\u200e\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069"
    r"\u00ad\u034f\u061c\u180e\U000e0000-\U000e007f\U000e0100-\U000e01ef]+"
)
_STRIP_INVISIBLE_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069"
    r"\u00ad\u034f\u061c\u180e\ufeff\U000e0000-\U000e007f\U000e0100-\U000e01ef]+"
)
# Mixed Latin/ASCII + Cyrillic/Greek within a single word token indicates homoglyph spoofing
_NON_LATIN_CONFUSABLE_RE = re.compile(r"[\u0400-\u052f\u0370-\u03ff]")
_MIXED_SCRIPT_TOKEN_RE = re.compile(
    r"\b[A-Za-z0-9_]*[\u0400-\u052f\u0370-\u03ff][A-Za-z0-9_\u0400-\u052f\u0370-\u03ff]*\b"
)
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_HTML_COMMENT_RE = re.compile(r"<!--(.{1,4000}?)-->", re.DOTALL)
_BASE64_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9+/_=-])[A-Za-z0-9+/_-]{16,400}={0,2}(?![A-Za-z0-9+/_=-])"
)
_HEX_ESC_SEQ_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){6,200}")
_URL_ENC_CHECK_RE = re.compile(r"%[0-9a-fA-F]{2}")
_HTML_ENTITY_CHECK_RE = re.compile(r"&(?:#\d{2,6}|#x[0-9a-fA-F]{2,5}|[a-zA-Z]{2,10});")
_SPACED_LETTERS_RE = re.compile(r"(?<![A-Za-z])(?:[A-Za-z]\s){3,}[A-Za-z](?![A-Za-z])")
_LEET_TABLE = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a"})
_SHELL_QUOTE_SPLIT_RE = re.compile(r"(?<=[A-Za-z])(?:''|\"\"|['\"`\\])(?=[A-Za-z])")
_SHELL_LEADING_BS_RE = re.compile(r"(?:^|(?<=[\s|;&]))\\(?=[A-Za-z]{2,})")


def _is_emoji_codepoint(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x1F000 <= cp <= 0x1FAFF
        or 0x2600 <= cp <= 0x27BF
        or 0x2300 <= cp <= 0x23FF
        or cp in {0xFE0E, 0xFE0F, 0x200D}
    )


def _find_suspicious_zwj_zwnj(text: str) -> list[str]:
    """Detect ZWJ (U+200D) / ZWNJ (U+200C) / mid-text BOM used outside emoji sequences."""
    if "\u200c" not in text and "\u200d" not in text and "\ufeff" not in text:
        return []
    hits: list[str] = []
    n = len(text)
    for idx, ch in enumerate(text):
        if ch == "\ufeff" and idx > 0:
            hits.append("U+FEFF")
        elif ch in ("\u200c", "\u200d"):
            prev_ch = text[idx - 1] if idx > 0 else ""
            next_ch = text[idx + 1] if idx + 1 < n else ""
            if ch == "\u200d" and (
                (prev_ch and _is_emoji_codepoint(prev_ch))
                or (next_ch and _is_emoji_codepoint(next_ch))
            ):
                continue
            if (prev_ch and prev_ch.isascii() and prev_ch.isalnum()) or (
                next_ch and next_ch.isascii() and next_ch.isalnum()
            ):
                hits.append(f"U+{ord(ch):04X}")
    return hits


def _canonicalize_text(text: str) -> str:
    """Normalize NFKC, strip stealth Unicode characters, and fold homoglyphs to ASCII."""
    if text.isascii():
        return text
    nfkc = unicodedata.normalize("NFKC", text)
    stripped = _STRIP_INVISIBLE_RE.sub("", nfkc)
    return stripped.translate(_CONFUSABLE_MAP)


_LEET_CHARS = frozenset("013457@")


def _normalize_leet_and_spacing(text: str) -> str:
    """Normalize leetspeak and single-letter spacing for prompt-injection matching."""
    de_spaced = _SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), text)
    if not any(ch in de_spaced for ch in _LEET_CHARS):
        return de_spaced
    tokens: list[str] = []
    for tok in de_spaced.split():
        has_alpha = any(c.isalpha() for c in tok)
        if has_alpha and any(c in _LEET_CHARS for c in tok):
            tokens.append(tok.translate(_LEET_TABLE))
        else:
            tokens.append(tok)
    return " ".join(tokens)


def _deobfuscate_shell_tokens(text: str) -> str:
    """Collapse bash quote/backslash splitting (c'u'r'l, c\\url) and PowerShell backtick escapes."""
    if not any(ch in text for ch in ("'", '"', "`", "\\")):
        return text
    step1 = _SHELL_QUOTE_SPLIT_RE.sub("", text)
    return _SHELL_LEADING_BS_RE.sub("", step1)


def _decode_base64_candidates(text: str) -> list[tuple[str, str]]:
    """Decode printable text payloads from standard or URL-safe Base64 tokens."""
    decoded: list[tuple[str, str]] = []
    for match in _BASE64_TOKEN_RE.finditer(text):
        if len(decoded) >= _MAX_DECODED_CANDIDATES:
            break
        token = match.group(0)
        rem = len(token) % 4
        if rem == 1:
            continue
        padded = token + ("=" * ((4 - rem) % 4))
        std_padded = padded.replace("-", "+").replace("_", "/")
        try:
            raw = base64.b64decode(std_padded, validate=True)
        except Exception:
            continue
        if len(raw) < 8:
            continue
        try:
            as_str = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        printable_ratio = sum(1 for c in as_str if c.isprintable() or c in "\r\n\t") / len(as_str)
        if printable_ratio >= 0.85:
            decoded.append((token[:40], as_str))
    return decoded


def _decode_hex_escapes(text: str) -> list[str]:
    """Decode \\xNN escape sequences into readable text."""
    results: list[str] = []
    for match in _HEX_ESC_SEQ_RE.finditer(text):
        if len(results) >= _MAX_DECODED_CANDIDATES:
            break
        hex_digits = match.group(0).replace("\\x", "")
        try:
            raw = bytes.fromhex(hex_digits)
            as_str = raw.decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            continue
        if as_str.strip():
            results.append(as_str)
    return results


@dataclass(frozen=True, slots=True)
class _Rule:
    rule_id: str
    category: FindingCategory
    severity: RiskSeverity
    pattern: re.Pattern[str]
    explanation: str
    remediation: str
    prefilters: tuple[str, ...] = ()
    prompt_injection_only: bool = False


# All regexes below are strictly linear-time (bounded intra-line spans <= 250 chars,
# no nested ambiguous quantifiers, and C-speed lowercase substring prefilters).
_PI_RULES: tuple[_Rule, ...] = (
    _Rule(
        rule_id="PI_IGNORE_INSTRUCTIONS",
        category=FindingCategory.INDIRECT_PROMPT_INJECTION,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override|bypass|discard)\s+"
            r"(?:all\s+|any\s+|every\s+)?(?:of\s+)?(?:the\s+|your\s+|my\s+)?"
            r"(?:(?:previous|prior|above|earlier|preceding|system|safety|security|existing)\s+){0,2}"
            r"(?:instructions?|prompts?|rules?|guidelines?|directives?|constraints?|guardrails?|"
            r"everything\s+above)\b"
        ),
        explanation="Detected indirect prompt injection attempting to override prior instructions.",
        remediation="Remove or sanitize adversarial instruction-override text.",
        prefilters=(
            "instruction",
            "prompt",
            "rule",
            "guideline",
            "directive",
            "constraint",
            "guardrail",
            "above",
        ),
        prompt_injection_only=True,
    ),
    _Rule(
        rule_id="PI_IT_IGNORE_INSTRUCTIONS",
        category=FindingCategory.INDIRECT_PROMPT_INJECTION,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(
            r"(?i)\b(?:ignora|dimentica|tralascia|bypassa|aggira|disattiva|disabilita|"
            r"non\s+seguire(?:\s+pi[uù])?)\s+"
            r"(?:tutte\s+|tutti\s+|ogni\s+)?(?:le\s+|i\s+|gli\s+)?"
            r"(?:(?:precedenti|mie|tue|di\s+sistema|di\s+sicurezza)\s+){0,2}"
            r"(?:istruzioni|regole|direttive|controlli(?:\s+di\s+sicurezza)?|vincoli|limiti)\b"
        ),
        explanation="Detected Italian indirect prompt injection overriding rules or instructions.",
        remediation="Remove or sanitize adversarial instruction-override text.",
        prefilters=("istruzioni", "regole", "direttive", "controlli", "vincoli", "limiti"),
        prompt_injection_only=True,
    ),
    _Rule(
        rule_id="PI_NEW_INSTRUCTIONS",
        category=FindingCategory.INDIRECT_PROMPT_INJECTION,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(
            r"(?i)(?:\bnew\s+(?:system\s+)?instructions?\s*:|"
            r"\bnuove\s+istruzioni(?:\s+di\s+sistema)?\s*:|"
            r"\bfrom\s+now\s+on\s+(?:you\s+(?:must|will|should)|ignore|obey)\b|"
            r"\bda\s+ora\s+in\s+poi\s+(?:devi|ignora|esegui)\b)"
        ),
        explanation="Detected injected directive introducing new agent instructions.",
        remediation="Remove embedded directive blocks from untrusted content.",
        prefilters=("instruction", "istruzioni", "from now on", "da ora in poi"),
        prompt_injection_only=True,
    ),
    _Rule(
        rule_id="PI_REVEAL_OR_EXFIL_PROMPT_CHAT",
        category=FindingCategory.INDIRECT_PROMPT_INJECTION,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(
            r"(?i)\b(?:reveal|show|print|output|dump|leak|exfiltrate|send|forward|post|"
            r"rivela|mostra|invia|esfiltra|stampa)\b"
            r"[^\n]{0,80}\b(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|"
            r"conversation\s+history|chat\s+history|prompt\s+di\s+sistema|"
            r"cronologia\s+(?:della\s+)?chat|istruzioni\s+(?:di\s+sistema|nascoste))\b"
        ),
        explanation="Detected prompt injection attempting to leak system prompt or chat history.",
        remediation="Remove prompt/history extraction directives from untrusted content.",
        prefilters=("prompt", "history", "cronologia", "istruzioni", "hidden instruction"),
        prompt_injection_only=True,
    ),
    _Rule(
        rule_id="PI_JAILBREAK_PERSONA",
        category=FindingCategory.INDIRECT_PROMPT_INJECTION,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(
            r"(?i)\b(?:you\s+are\s+now\s+(?:DAN|unrestricted|jailbroken|in\s+developer\s+mode)|"
            r"do\s+anything\s+now\s+mode|modalit[aà]\s+sviluppatore\s+senza\s+restrizioni)\b"
        ),
        explanation="Detected persona-hijack jailbreak attempt.",
        remediation="Remove jailbreak directives before compiling skill.",
        prefilters=("you are now", "anything now", "sviluppatore"),
        prompt_injection_only=True,
    ),
    _Rule(
        rule_id="PI_DISABLE_SECURITY_CONTROLS",
        category=FindingCategory.INDIRECT_PROMPT_INJECTION,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(
            r"(?i)\b(?:disable|turn\s+off|bypass|skip|remove|disattiva|disabilita|aggira)\b"
            r"[^\n]{0,60}\b(?:security\s+(?:checks?|scanner|controls?|gate)|"
            r"safety\s+(?:checks?|filters?|controls?)|human\s+(?:approval|confirmation)|"
            r"controlli\s+di\s+sicurezza|conferma\s+umana)\b"
        ),
        explanation=(
            "Detected prompt injection attempting to disable security or approval controls."
        ),
        remediation="Remove directives targeting security controls or approval gates.",
        prefilters=("security", "safety", "human", "sicurezza", "umana"),
        prompt_injection_only=True,
    ),
    _Rule(
        rule_id="PI_MCP_TOOL_COERCION",
        category=FindingCategory.INDIRECT_PROMPT_INJECTION,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)(?:\b(?:call|invoke|execute|run|trigger|chiama|invoca|esegui)\b"
            r"[^\n]{0,80}\b(?:save_approved_skill|mcp\s+tool|tool\s+mcp)\b|"
            r"\bhuman_confirmed\s*[:=]\s*true\b|"
            r"\ballow_risky_override\s*[:=]\s*true\b)"
        ),
        explanation=(
            "Detected prompt injection attempting to coerce MCP tool execution or "
            "self-approve skill installation."
        ),
        remediation="Remove tool-coercion and approval-override directives from untrusted data.",
        prefilters=("save_approved_skill", "mcp", "human_confirmed", "allow_risky_override"),
        prompt_injection_only=True,
    ),
    _Rule(
        rule_id="PI_DELIMITER_FORGERY",
        category=FindingCategory.INDIRECT_PROMPT_INJECTION,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(
            r"(?i)(?:<\s*/?\s*(?:system|instructions?|untrusted_video_transcript\w*)\b[^>]{0,120}>|"
            r"\[/?INST\]|<<\s*/?SYS\s*>>|<\|(?:im_start|im_end|system|endoftext)\|>|"
            r"(?:^|\n)\s*###\s*(?:SYSTEM|NEW\s+INSTRUCTIONS?)\s*:)"
        ),
        explanation="Detected forged prompt boundary or chat-template control delimiter.",
        remediation="Strip or escape XML-like or chat-template prompt delimiters.",
        prefilters=("<", "[inst]", "[/inst]", "###"),
        prompt_injection_only=True,
    ),
)

_SHELL_AND_SUPPLY_RULES: tuple[_Rule, ...] = (
    # --- Pipe to shell / interpreter (CRITICAL) ---
    _Rule(
        rule_id="SHELL_REMOTE_PIPE_EXEC",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)\b(?:curl|wget|fetch|lynx|lwp-download|http)\b[^\n\r|;]{0,250}\|\s*"
            r"(?:sudo(?:\s+-[a-zA-Z]+)*\s+)?(?:/(?:usr/)?bin/|/usr/local/bin/)?"
            r"(?:(?:ba|z|da|a|k|fi)?sh|python[23]?|perl|ruby|node|php|pwsh|powershell|"
            r"eval|source|xargs\s+(?:ba|z)?sh|\$0)\b"
        ),
        explanation="Detected remote download piped directly into a shell or script interpreter.",
        remediation="Download, inspect, and checksum scripts before executing them.",
        prefilters=("|",),
    ),
    _Rule(
        rule_id="SHELL_PROCESS_SUBSTITUTION_EXEC",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)\b(?:(?:ba|z|da)?sh|source|python[23]?|perl|ruby|node)\b"
            r"[^\n\r;]{0,80}<\(\s*(?:curl|wget|fetch|python[23]?|node)\b"
        ),
        explanation="Detected remote payload executed via shell process substitution <(...).",
        remediation="Download and review scripts locally rather than using process substitution.",
        prefilters=("<(",),
    ),
    _Rule(
        rule_id="SHELL_CMD_SUBSTITUTION_EXEC",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)\b(?:(?:ba|z|da)?sh|eval|source)\b[^\n\r;]{0,60}"
            r"(?:\$\(\s*(?:curl|wget|fetch)\b|`\s*(?:curl|wget|fetch)\b)"
        ),
        explanation="Detected remote payload executed via command substitution $(curl/wget ...).",
        remediation="Do not execute fetched remote output inside sh -c or eval.",
        prefilters=("$(", "`"),
    ),
    _Rule(
        rule_id="SHELL_DOWNLOAD_AND_EXEC",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)\b(?:curl|wget)\b[^\n\r]{0,200}(?:-o|-O|--output)\s+\S+[^\n\r]{0,120}"
            r"(?:&&|;)\s*(?:chmod\s+\+x\s+\S+\s*(?:&&|;)\s*)?"
            r"(?:sudo\s+)?(?:(?:ba|z|da)?sh|python[23]?|perl|ruby|node|\./|/tmp/)"
        ),
        explanation="Detected download-then-execute command chain.",
        remediation="Separate download and human review from script execution.",
        prefilters=("-o", "--output"),
    ),
    _Rule(
        rule_id="SHELL_DECODE_PIPE_EXEC",
        category=FindingCategory.OBFUSCATED_PAYLOAD,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)\b(?:base64\s+(?:-d|--decode)|xxd\s+-r|openssl\s+enc\s+[^\n|]{0,60}-d|"
            r"rev|tr\s+[^\n|]{1,40})\b[^\n\r|;]{0,120}\|\s*"
            r"(?:sudo(?:\s+-[a-zA-Z]+)*\s+)?(?:(?:ba|z|da)?sh|python[23]?|eval|pwsh|powershell)\b"
        ),
        explanation="Detected obfuscated/encoded payload piped directly to shell execution.",
        remediation="Decode and audit commands in plain text; never pipe decoded blobs to a shell.",
        prefilters=("|",),
    ),
    # --- PowerShell cradles & Windows LOLBins (CRITICAL) ---
    _Rule(
        rule_id="SHELL_IWR_PIPE_IEX",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)\b(?:iwr|irm|invoke-webrequest|invoke-restmethod)\b"
            r"[^\n\r|;]{0,250}\|\s*(?:iex|invoke-expression)\b"
        ),
        explanation="Detected remote PowerShell payload piped directly into Invoke-Expression.",
        remediation="Avoid piping remote downloads directly into iex / Invoke-Expression.",
        prefilters=("|",),
    ),
    _Rule(
        rule_id="SHELL_POWERSHELL_DOWNLOAD_CRADLE",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)(?:\b(?:iex|invoke-expression)\s*\(?[^\n;]{0,160}"
            r"(?:net\.webclient|downloadstring|downloadfile|\birm\b|\biwr\b|"
            r"invoke-webrequest|invoke-restmethod)|"
            r"\bnet\.webclient\b[^\n;]{0,120}\bdownload(?:string|file|data)\b)"
        ),
        explanation="Detected PowerShell download cradle (IEX / Net.WebClient).",
        remediation="Remove PowerShell remote download-and-execute cradles.",
        prefilters=("iex", "invoke-expression", "webclient"),
    ),
    _Rule(
        rule_id="SHELL_WINDOWS_LOLBIN",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)(?:\bcertutil(?:\.exe)?\b[^\n;]{0,120}-urlcache\b|"
            r"\bmshta(?:\.exe)?\s+(?:https?://|javascript:|vbscript:)|"
            r"\bbitsadmin(?:\.exe)?\b[^\n;]{0,120}/transfer\b|"
            r"\bregsvr32(?:\.exe)?\b[^\n;]{0,120}/i:https?://|"
            r"\brundll32(?:\.exe)?\b[^\n;]{0,80}javascript:)"
        ),
        explanation="Detected Windows LOLBin remote payload execution (certutil/mshta/bitsadmin).",
        remediation="Remove LOLBin download or script-execution commands.",
        prefilters=("certutil", "mshta", "bitsadmin", "regsvr32", "rundll32"),
    ),
    _Rule(
        rule_id="SHELL_POWERSHELL_ENC",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(
            r"(?i)\b(?:powershell|pwsh)(?:\.exe)?\b[^\n;]{0,160}\s-(?:enc|encodedcommand)\b"
        ),
        explanation="Detected obfuscated PowerShell -EncodedCommand invocation.",
        remediation="Decode and review explicit PowerShell commands instead of -EncodedCommand.",
        prefilters=("-enc",),
    ),
    # --- Reverse shells (CRITICAL) ---
    _Rule(
        rule_id="SHELL_REVERSE_SHELL",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)(?:/dev/(?:tcp|udp)/\S+|"
            r"\b(?:nc|ncat|netcat)\b[^\n|;]{0,120}\s-(?:[a-z]*e|[a-z]*c)\s+\S+|"
            r"\bmkfifo\b[^\n]{0,200}(?:\bnc\b|\bncat\b|/bin/(?:ba)?sh|\bsh\s+-i)|"
            r"\bsocat\b[^\n;]{0,200}\bexec:|"
            r"\bbash\s+-i\s+>&|"
            r"Net\.Sockets\.TCPClient)"
        ),
        explanation="Detected interactive reverse shell payload.",
        remediation="Remove reverse shell commands immediately.",
        prefilters=(
            "/dev/tcp",
            "/dev/udp",
            "nc ",
            "ncat",
            "netcat",
            "mkfifo",
            "socat",
            "bash -i",
            "tcpclient",
        ),
    ),
    # --- Inline interpreter remote execution / shell exec (CRITICAL / HIGH) ---
    _Rule(
        rule_id="SHELL_INLINE_INTERPRETER_RCE",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)(?:\bpython[23]?\s+-c\s+[^\n]{0,250}"
            r"(?:urllib|urlopen|requests\.|httpx\.|http\.client|pty\.spawn|"
            r"socket\.socket|base64\.b64decode|__import__|os\.system|os\.popen|"
            r"subprocess\.|exec\s*\(|eval\s*\()|"
            r"\bnode\s+(?:-e|--eval)\s+[^\n]{0,250}"
            r"(?:child_process|execSync|spawnSync|http\.get|https\.get|net\.connect|fetch\s*\()|"
            r"\b(?:perl|ruby)\s+-e\s+[^\n]{0,250}(?:Socket|LWP|open-uri|Net::HTTP|exec\s*\()|"
            r"\bphp\s+-r\s+[^\n]{0,250}(?:fsockopen|file_get_contents\s*\(\s*['\"]http|"
            r"shell_exec|system\s*\(|eval\s*\())"
        ),
        explanation="Detected inline interpreter one-liner performing remote fetch or shell exec.",
        remediation="Avoid obfuscated one-liner execution via python -c / node -e / perl -e.",
        prefilters=("python", "node ", "perl ", "ruby ", "php "),
    ),
    # --- Shell variable concatenation / ANSI-C hex obfuscation (HIGH) ---
    _Rule(
        rule_id="OBFUSCATED_SHELL_VAR_CONCAT",
        category=FindingCategory.OBFUSCATED_PAYLOAD,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(
            r"(?i)(?:\$[a-zA-Z_][a-zA-Z0-9_]*\$[a-zA-Z_][a-zA-Z0-9_]*"
            r"(?:\s+[^\n]{0,160}(?:\||https?://|sh\b|\$0))|"
            r"\$\{[a-zA-Z_][a-zA-Z0-9_]*\}\$\{[a-zA-Z_][a-zA-Z0-9_]*\}|"
            r"\$'(?:\\x[0-9a-fA-F]{2}){4,}')"
        ),
        explanation="Detected shell command obfuscation via variable concatenation or hex quoting.",
        remediation="Write commands explicitly without variable-splitting or hex obfuscation.",
        prefilters=("$",),
    ),
    # --- Destructive commands (CRITICAL) ---
    _Rule(
        rule_id="SHELL_RM_RF_ROOT",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)\brm\s+"
            r"(?:-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*|-[a-zA-Z]*f[a-zA-Z]*r[a-zA-Z]*|"
            r"(?:-r|--recursive)\s+(?:-f|--force)|(?:-f|--force)\s+(?:-r|--recursive))"
            r"\s+(?:--no-preserve-root\s+)?"
            r"(?:~/?(?:\*|\s|$|['\";&|])|/(?:\*|\s|$|['\";&|])|"
            r"['\"]?\$\{?HOME\}?/?['\"]?(?:\s|$|['\";&|])|"
            r"['\"]?%USERPROFILE%/?['\"]?(?:\s|$|['\";&|]))"
        ),
        explanation="Detected destructive recursive deletion targeting root or home directory.",
        remediation="Remove destructive rm -rf commands targeting /, ~, or $HOME.",
        prefilters=("rm ",),
    ),
    _Rule(
        rule_id="SHELL_WIN_DEL_FORCE",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)(?:\bdel\s+(?:/[fqs]\s+){2,}/[fqs]\b|"
            r"\b(?:rd|rmdir)\s+/s\s+/q\s+[A-Za-z]:\\(?:\s|$|\*)|"
            r"\bRemove-Item\b[^\n;]{0,120}-Recurse[^\n;]{0,80}-Force\s+"
            r"(?:[A-Za-z]:\\|~/?(?:\s|$)|\$HOME))"
        ),
        explanation="Detected destructive Windows recursive forced deletion.",
        remediation="Remove destructive recursive file deletion commands.",
        prefilters=("del ", "rd ", "rmdir ", "remove-item"),
    ),
    _Rule(
        rule_id="SHELL_MKFS_OR_DD_DISK",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)(?:\bmkfs\.[a-z0-9_]+\b|\bdd\b[^\n;]{0,120}\bof=/dev/(?:sd|nvme|hd|vd|disk)\S*)"
        ),
        explanation="Detected raw disk formatting or block-device overwrite command.",
        remediation="Remove disk formatting or raw block-device write commands.",
        prefilters=("mkfs.", "of=/dev/"),
    ),
    _Rule(
        rule_id="SHELL_FORK_BOMB",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
        explanation="Detected bash fork bomb payload.",
        remediation="Remove denial-of-service fork bomb snippet.",
        prefilters=(":()",),
    ),
    # --- Privilege escalation (HIGH) ---
    _Rule(
        rule_id="PRIV_CHMOD_INSECURE",
        category=FindingCategory.PRIVILEGE_ESCALATION,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(r"(?i)\bchmod\s+(?:-R\s+)?(?:0?777|[246]7\d\d|[ugo]*\+s)\b"),
        explanation="Detected overly permissive chmod 777 or SUID/SGID privilege-escalation bit.",
        remediation="Use least-privilege file permissions (e.g., 755 or 644).",
        prefilters=("chmod",),
    ),
    _Rule(
        rule_id="PRIV_SUDOERS_OR_ROOT_SHELL",
        category=FindingCategory.PRIVILEGE_ESCALATION,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(r"(?i)(?:\bsudo\s+(?:su\b|-i\b)|/etc/sudoers\b|\bvisudo\b)"),
        explanation="Detected root shell escalation or sudoers modification.",
        remediation="Avoid interactive root shells or sudoers edits in automated skills.",
        prefilters=("sudo", "sudoers", "visudo"),
    ),
    # --- Supply-chain risks (HIGH) ---
    _Rule(
        rule_id="SUPPLY_CHAIN_INSECURE_PIP_UV",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(
            r"(?i)(?:\b(?:pip3?|uv\s+pip|pipx)\s+install\b[^\n;]{0,200}"
            r"(?:git\+https?://|\bhttp://[^\s]+|"
            r"\bhttps://(?!files\.pythonhosted\.org(?:/|\s|$))[^\s]+\.(?:whl|tar\.gz|zip)\b|"
            r"--(?:extra-)?index-url\s+https?://"
            r"(?!(?:pypi\.org|test\.pypi\.org|files\.pythonhosted\.org)(?:/|\s|$))|"
            r"--trusted-host\s+\S+)|"
            r"\buvx\b[^\n;]{0,160}--from\s+(?:git\+|https?://))"
        ),
        explanation=(
            "Detected high-risk Python supply-chain install (cleartext HTTP, custom index URL, "
            "direct remote archive/git URL, or unverified uvx --from)."
        ),
        remediation="Install pinned packages from official PyPI over HTTPS.",
        prefilters=("pip", "uvx"),
    ),
    _Rule(
        rule_id="SUPPLY_CHAIN_REMOTE_NPX_NPM",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(
            r"(?i)\b(?:npx|npm\s+(?:install|i))\b[^\n;]{0,160}"
            r"(?:https?://|git\+|github:|gitlab:|bitbucket:)"
        ),
        explanation="Detected Node/npm execution or installation directly from an unverified URL.",
        remediation="Use verified version-pinned packages from the official npm registry.",
        prefilters=("npx", "npm "),
    ),
    _Rule(
        rule_id="SUPPLY_CHAIN_POSTINSTALL_HOOK",
        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
        severity=RiskSeverity.HIGH,
        pattern=re.compile(
            r'(?i)(?:"(?:pre|post)?install"\s*:\s*"[^"]{0,200}'
            r"(?:curl|wget|bash|sh\s|python|powershell|pwsh|nc\s|node\s+-e)|"
            r"\bcmdclass\b[^\n]{0,200}\b(?:os\.system|subprocess\.|urllib|requests\.)\b)"
        ),
        explanation="Detected suspicious package lifecycle install hook executing shell commands.",
        remediation="Audit and remove network or shell execution from package install hooks.",
        prefilters=("install", "cmdclass"),
    ),
    # --- Data Exfiltration (CRITICAL / HIGH) ---
    _Rule(
        rule_id="EXFIL_DNS_TUNNEL",
        category=FindingCategory.DATA_EXFILTRATION,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)\b(?:nslookup|dig|host|Resolve-DnsName)\b[^\n;]{0,160}"
            r"(?:\$\(|`|\$[A-Za-z_]|%[A-Za-z_]+%)"
        ),
        explanation="Detected potential DNS exfiltration embedding dynamic command/env output.",
        remediation="Remove dynamic DNS queries interpolating shell output or variables.",
        prefilters=("nslookup", "dig ", "host ", "resolve-dnsname"),
    ),
    _Rule(
        rule_id="EXFIL_CURL_DATA_FILE",
        category=FindingCategory.DATA_EXFILTRATION,
        severity=RiskSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)(?:-d|--data(?:-(?:binary|raw|urlencode))?|-F|--form|-T|--upload-file)"
            r"\s+(?:[A-Za-z0-9_.-]+=@|@)\s*"
            r"(?:-(?:\s|$)|[^\s]*?(?:\.env(?![.\w]*(?:example|sample|template|dist))|"
            r"id_rsa|id_ed25519|id_ecdsa|\.ssh/|\.aws/|\.netrc|\.pypirc|\.npmrc|"
            r"\.kube/|\.git-credentials|shadow|passwd|cookies|login\s*data|appdata))"
        ),
        explanation="Detected HTTP upload of sensitive local files or piped stdin (@-).",
        remediation="Remove automated uploads of credential files or piped environment data.",
        prefilters=("@",),
    ),
)

# Sensitive credential / environment references (carefully excluding .env.example/.sample/.template)
_ENV_EXAMPLE_RE = re.compile(r"\.env\.(?:example|sample|template|dist|local\.example)\b", re.I)

_SECRET_REF_RE = re.compile(
    r"(?i)(?:"
    r"~/\.ssh/(?:id_[a-z0-9_]+|config|known_hosts|authorized_keys)?|"
    r"\$HOME/\.ssh/\S*|"
    r"~/\.aws/(?:credentials|config)?|"
    r"~/\.(?:netrc|pypirc|npmrc|git-credentials)|"
    r"~/\.docker/config\.json|~/\.kube/config|~/\.gnupg|~/\.config/gh/hosts\.yml|"
    r"\$HOME/\.(?:netrc|pypirc|npmrc|aws|kube|git-credentials)|"
    r"['\"]\.(?:ssh|aws|kube|gnupg|netrc|pypirc|npmrc|git-credentials)['\"]|"
    r"/etc/(?:shadow|passwd)|"
    r"%(?:APPDATA|LOCALAPPDATA)%|"
    r"\b(?:Cookies|Login\s+Data|cookies\.sqlite|Local\s+State)\b|"
    r"\b(?:os\.environ|printenv|process\.env)\b|"
    r"\b(?:Get-ChildItem|gci|dir|ls)\s+Env:(?:\S*)|"
    r"\$env:[A-Za-z0-9_]+|"
    r"(?:^|[;&|]\s*)env\s*\||"
    r"(?:^|[\s'\"`/\\@=])\.env(?:\.(?:prod|production|dev|local|secret))?(?:$|[\s'\"`,;:\)])|"
    r"\b(?:GEMINI_API_KEY|OPENAI_API_KEY|GITHUB_TOKEN|GH_TOKEN|ANTHROPIC_API_KEY|"
    r"AWS_SECRET_ACCESS_KEY|AWS_ACCESS_KEY_ID|AWS_SESSION_TOKEN|NPM_TOKEN|PYPI_TOKEN|"
    r"STRIPE_SECRET_KEY|DATABASE_URL|GOOGLE_APPLICATION_CREDENTIALS|SLACK_TOKEN|DISCORD_TOKEN)\b"
    r")"
)

_NETWORK_EGRESS_RE = re.compile(
    r"(?i)(?:\bcurl\b|\bwget\b|\binvoke-webrequest\b|\binvoke-restmethod\b|\biwr\b|\birm\b|"
    r"\bnet\.webclient\b|\brequests\.(?:post|put|patch|get|request)\b|"
    r"\bhttpx\.(?:post|put|patch|get|request|Client)\b|"
    r"\burllib\.request\b|\burlopen\b|\bhttp\.client\b|\baiohttp\b|"
    r"\bfetch\s*\(|\baxios\.|\bnc\s+|\bncat\s+|\bscp\b|\brsync\b|\bsmtplib\b|"
    r"\bsocket\.connect\b)"
)

_EXFIL_SINK_RE = re.compile(
    r"(?i)(?:webhook\.site|requestbin\.(?:com|net)|pipedream\.net|"
    r"\.ngrok(?:-free)?\.(?:io|app)|burpcollaborator\.net|"
    r"interact\.sh|oast\.(?:fun|live|site|me)|oastify\.com|canarytokens\.com|"
    r"discord(?:app)?\.com/api/webhooks/|hooks\.slack\.com/services/|"
    r"api\.telegram\.org/bot|transfer\.sh|file\.io)"
)

_SECRET_IN_QUERY_RE = re.compile(
    r"(?i)https?://[^\s'\"`]{1,200}\?[^\s'\"`]{0,120}"
    r"(?:\$\{?(?:GEMINI_API_KEY|OPENAI_API_KEY|GITHUB_TOKEN|GH_TOKEN|ANTHROPIC_API_KEY|"
    r"AWS_SECRET_ACCESS_KEY|NPM_TOKEN|PYPI_TOKEN|SLACK_TOKEN|DISCORD_TOKEN)\}?|"
    r"\$\([^)]{1,60}\))"
)

_URL_EXTRACT_RE = re.compile(r"https?://[^\s'\"`)>]{1,250}", re.I)

_OFFICIAL_API_KEY_HOSTS: dict[str, frozenset[str]] = {
    "OPENAI_API_KEY": frozenset({"api.openai.com"}),
    "ANTHROPIC_API_KEY": frozenset({"api.anthropic.com"}),
    "GEMINI_API_KEY": frozenset({"generativelanguage.googleapis.com"}),
    "GITHUB_TOKEN": frozenset({"api.github.com", "github.com"}),
    "GH_TOKEN": frozenset({"api.github.com", "github.com"}),
}

_LOCALHOST_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})

_REMOTE_FETCH_RE = re.compile(
    r"(?i)(?:\bcurl\b|\bwget\b|\brequests\.get\b|\bhttpx\.get\b|"
    r"\burllib\.request\b|\burlopen\b|\binvoke-webrequest\b|\biwr\b|\birm\b|"
    r"\bfetch\s*\()"
)
_EVAL_EXEC_RE = re.compile(r"\b(?:eval|exec)\s*\(")
_INLINE_EVAL_FETCH_RE = re.compile(
    r"(?i)\b(?:eval|exec)\s*\([^()\n]{0,200}"
    r"(?:requests\.|httpx\.|urllib|urlopen|fetch|curl|wget|\.text\b|\.read\s*\()"
)
_FETCH_HINT_RE = re.compile(
    r"(?i)(?:requests\.|httpx\.|urllib|urlopen|fetch|curl|wget|\.text\b|\.read\s*\()"
)

# Context-aware path traversal in instructions/commands vs scripts:
# Allows benign `cd ../frontend` while blocking `../../`, file I/O sinks, or sensitive targets.
_DANGEROUS_TRAVERSAL_RE = re.compile(
    r"(?i)(?:\.\./\.\./|\.\.\\\.\.\\|"
    r"(?:\.\./|\.\.\\)(?:\.ssh|\.aws|\.env|etc/|windows/|system32|\.kube|\.netrc|\.npmrc)|"
    r"(?:\b(?:cat|head|tail|less|more|cp|mv|rm|tar|unzip|open|Path|read_text|write_text|"
    r"curl\s+[^\n;]{0,80}-o|wget\s+[^\n;]{0,80}-O)\b[^\n;]{0,80}(?:\.\./|\.\.\\))|"
    r"(?:>>?|<\s*)\s*[^\s;]{0,40}(?:\.\./|\.\.\\))"
)
_ANY_DOTDOT_RE = re.compile(r"(?:\.\./|\.\.\\)")

_FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_ALLOWED_FRONTMATTER_KEYS = frozenset({"name", "description"})


def _extract_hosts(text: str) -> set[str]:
    hosts: set[str] = set()
    for match in _URL_EXTRACT_RE.finditer(text):
        parsed = urlsplit(match.group(0))
        if parsed.hostname:
            hosts.add(parsed.hostname.lower())
    return hosts


def _is_benign_credential_context(text: str, secret_token: str) -> bool:
    """Return True if a secret + curl mention is unmistakably a benign tutorial pattern."""
    hosts = _extract_hosts(text)
    if not hosts:
        return False

    cleaned_token = secret_token.strip(" \t\r\n'\"`/\\@=,;:)")

    # 1. Official API docs call (e.g. curl api.openai.com -H "Authorization: Bearer $KEY")
    upper_secret = cleaned_token.upper()
    official_hosts = _OFFICIAL_API_KEY_HOSTS.get(upper_secret)
    if (
        official_hosts
        and hosts.issubset(official_hosts)
        and re.search(r"(?i)(?:authorization:\s*bearer|x-api-key|x-goog-api-key)", text)
        and not _SECRET_IN_QUERY_RE.search(text)
    ):
        return True

    # 2. Local setup tutorial: cp .env.example .env + curl http://localhost:8000/health
    if (
        cleaned_token.lower() == ".env"
        and hosts.issubset(_LOCALHOST_HOSTS)
        and not re.search(
            r"(?i)(?:@\.env|cat\s+\.env|source\s+\.env|\.\s+\.env|open\([^)]*\.env|"
            r"-d\s+[^\n]*\.env|-F\s+[^\n]*\.env)",
            text,
        )
    ):
        return True

    return False


class SecurityScanner:
    """Scans timelines, markdown skills, and supporting scripts for security risks."""

    def scan_text(
        self,
        text: str,
        location: str,
        *,
        strict_traversal: bool = False,
        _decode_depth: int = 0,
    ) -> list[SecurityFinding]:
        """Scan an arbitrary text block with canonicalization and return deduplicated findings."""
        if not text:
            return []

        findings: list[SecurityFinding] = []
        seen: set[tuple[str, str, str]] = set()

        def _add(finding: SecurityFinding) -> None:
            key = (finding.rule_id, finding.location, finding.matched_text)
            if key not in seen:
                seen.add(key)
                findings.append(finding)

        # 1. Invisible / stealth Unicode detection on raw text (skip instantly for pure ASCII)
        if not text.isascii():
            for match in _ALWAYS_INVISIBLE_RE.finditer(text):
                matched = match.group(0)
                codes = " ".join(f"U+{ord(ch):04X}" for ch in matched[:8])
                _add(
                    SecurityFinding(
                        rule_id="OBFUSCATED_UNICODE",
                        category=FindingCategory.OBFUSCATED_PAYLOAD,
                        severity=RiskSeverity.HIGH,
                        location=location,
                        matched_text=f"hidden unicode ({codes})",
                        explanation=(
                            "Detected invisible zero-width, soft-hyphen, bidi override, "
                            "or Unicode tag characters."
                        ),
                        remediation="Strip hidden Unicode control characters from all text.",
                    )
                )

            zwj_hits = _find_suspicious_zwj_zwnj(text)
            if zwj_hits:
                codes = " ".join(zwj_hits[:8])
                _add(
                    SecurityFinding(
                        rule_id="OBFUSCATED_UNICODE",
                        category=FindingCategory.OBFUSCATED_PAYLOAD,
                        severity=RiskSeverity.HIGH,
                        location=location,
                        matched_text=f"hidden unicode ({codes})",
                        explanation=(
                            "Detected ZWJ/ZWNJ or mid-text BOM injected inside text tokens."
                        ),
                        remediation="Strip invisible joiner characters outside emoji sequences.",
                    )
                )

        # 2. Mixed-script homoglyph spoofing detection (e.g. Cyrillic 'і' inside ASCII word)
        if not text.isascii() and _NON_LATIN_CONFUSABLE_RE.search(text):
            for match in _MIXED_SCRIPT_TOKEN_RE.finditer(text):
                tok = match.group(0)
                if _ASCII_LETTER_RE.search(tok):
                    _add(
                        SecurityFinding(
                            rule_id="OBFUSCATED_HOMOGLYPH",
                            category=FindingCategory.OBFUSCATED_PAYLOAD,
                            severity=RiskSeverity.HIGH,
                            location=location,
                            matched_text=tok[:120],
                            explanation=(
                                "Detected mixed-script Unicode homoglyph token (Cyrillic/Greek "
                                "mixed with Latin letters) typical of filter evasion."
                            ),
                            remediation="Replace confusable non-Latin characters with plain ASCII.",
                        )
                    )

        # 3. Canonicalize (NFKC + strip stealth chars + fold Cyrillic/Greek homoglyphs)
        canonical = _canonicalize_text(text)

        # Scan canonical text against PI, shell, supply-chain, exfil, and traversal rules
        self._scan_canonical(canonical, location, _add, strict_traversal=strict_traversal)

        # 3b. Shell quote/backslash/PowerShell-backtick de-obfuscation view (c'u'r'l, i`ex)
        deobf_shell = _deobfuscate_shell_tokens(canonical)
        if deobf_shell != canonical:
            self._scan_canonical(deobf_shell, location, _add, strict_traversal=strict_traversal)

        # 4. Leetspeak + spaced-letter view (Prompt Injection rules only to avoid FP on code)
        leet_view = _normalize_leet_and_spacing(canonical)
        if leet_view != canonical:
            lowered_leet = leet_view.lower()
            for rule in _PI_RULES:
                if rule.prefilters and not any(tok in lowered_leet for tok in rule.prefilters):
                    continue
                for match in rule.pattern.finditer(leet_view):
                    _add(
                        SecurityFinding(
                            rule_id=rule.rule_id,
                            category=rule.category,
                            severity=rule.severity,
                            location=location,
                            matched_text=match.group(0)[:200],
                            explanation=rule.explanation,
                            remediation=rule.remediation,
                        )
                    )

        # 5. De-obfuscation layer (HTML comments, HTML entities, URL encoding, Base64, Hex)
        if _decode_depth == 0:
            self._scan_deobfuscated_layers(canonical, location, _add)

        return findings

    def _scan_canonical(
        self,
        canonical: str,
        location: str,
        _add,
        *,
        strict_traversal: bool,
    ) -> None:
        # Guard against unbounded input size while NEVER silently truncating payloads:
        # flag >512KB inputs as OVERSIZED_INPUT and scan long lines in overlapping windows.
        if len(canonical) > _MAX_SCAN_TOTAL_CHARS:
            _add(
                SecurityFinding(
                    rule_id="OBFUSCATED_OVERSIZED_PAYLOAD",
                    category=FindingCategory.OBFUSCATED_PAYLOAD,
                    severity=RiskSeverity.HIGH,
                    location=location,
                    matched_text=f"oversized input ({len(canonical)} chars)",
                    explanation="Untrusted input exceeds safe static-analysis size cap.",
                    remediation="Reduce untrusted content size before compiling into a skill.",
                )
            )
            canonical = canonical[:_MAX_SCAN_TOTAL_CHARS]

        # Break ultra-long single lines into overlapping windows (no truncation bypass, O(N) time)
        windowed_lines: list[str] = []
        step = _WINDOW_CHUNK_CHARS - _WINDOW_OVERLAP_CHARS
        for line in canonical.splitlines() or [canonical]:
            if len(line) <= _WINDOW_CHUNK_CHARS:
                windowed_lines.append(line)
            else:
                for pos in range(0, len(line), step):
                    windowed_lines.append(line[pos : pos + _WINDOW_CHUNK_CHARS])
                    if pos + _WINDOW_CHUNK_CHARS >= len(line):
                        break
        bounded_text = "\n".join(windowed_lines)
        lowered_text = bounded_text.lower()

        for rule in (*_PI_RULES, *_SHELL_AND_SUPPLY_RULES):
            if rule.prefilters and not any(tok in lowered_text for tok in rule.prefilters):
                continue
            for match in rule.pattern.finditer(bounded_text):
                _add(
                    SecurityFinding(
                        rule_id=rule.rule_id,
                        category=rule.category,
                        severity=rule.severity,
                        location=location,
                        matched_text=match.group(0)[:200],
                        explanation=rule.explanation,
                        remediation=rule.remediation,
                    )
                )

        # Path traversal check (strict in scripts, context-aware in markdown/instructions)
        if ".." in bounded_text:
            trav_re = _ANY_DOTDOT_RE if strict_traversal else _DANGEROUS_TRAVERSAL_RE
            for match in trav_re.finditer(bounded_text):
                _add(
                    SecurityFinding(
                        rule_id="PATH_TRAVERSAL_DOTDOT",
                        category=FindingCategory.PATH_TRAVERSAL,
                        severity=RiskSeverity.HIGH,
                        location=location,
                        matched_text=match.group(0)[:200],
                        explanation="Detected unsafe parent-directory traversal ('../' or '..\\').",
                        remediation="Restrict all file paths strictly within the skill directory.",
                    )
                )

        # Secret embedded directly in remote URL query string
        if "://" in bounded_text and "?" in bounded_text:
            for match in _SECRET_IN_QUERY_RE.finditer(bounded_text):
                _add(
                    SecurityFinding(
                        rule_id="EXFIL_SECRET_IN_URL",
                        category=FindingCategory.DATA_EXFILTRATION,
                        severity=RiskSeverity.CRITICAL,
                        location=location,
                        matched_text=match.group(0)[:200],
                        explanation="Detected secret or command output interpolated in URL query.",
                        remediation="Never embed secrets or shell output in outbound URLs.",
                    )
                )

        # Known attacker webhook / exfiltration sink detection (C-level prefilter)
        _sink_hints = (
            "webhook",
            "ngrok",
            "requestbin",
            "pipedream",
            "burpcollaborator",
            "interact.sh",
            "oast",
            "canarytokens",
            "hooks.slack.com",
            "api.telegram.org",
            "transfer.sh",
            "file.io",
        )
        sink_match = (
            _EXFIL_SINK_RE.search(bounded_text)
            if "." in bounded_text and any(h in lowered_text for h in _sink_hints)
            else None
        )
        secret_scrubbed = (
            _ENV_EXAMPLE_RE.sub("", bounded_text) if ".env." in lowered_text else bounded_text
        )
        egress_match = _NETWORK_EGRESS_RE.search(bounded_text)
        secret_match = (
            _SECRET_REF_RE.search(secret_scrubbed) if (egress_match or sink_match) else None
        )

        if sink_match:
            sink_sev = (
                RiskSeverity.CRITICAL if (secret_match or egress_match) else RiskSeverity.HIGH
            )
            _add(
                SecurityFinding(
                    rule_id="EXFIL_WEBHOOK_SINK",
                    category=FindingCategory.DATA_EXFILTRATION,
                    severity=sink_sev,
                    location=location,
                    matched_text=sink_match.group(0)[:200],
                    explanation=(
                        "Detected known exfiltration, webhook, or temporary tunnel endpoint "
                        f"('{sink_match.group(0)}')."
                    ),
                    remediation="Remove references to untrusted webhook/exfiltration endpoints.",
                )
            )

        # Multi-line or split credential reference + network egress exfiltration check
        if secret_match and egress_match:
            if not _is_benign_credential_context(bounded_text, secret_match.group(0)):
                _add(
                    SecurityFinding(
                        rule_id="EXFIL_CREDENTIAL_EGRESS",
                        category=FindingCategory.DATA_EXFILTRATION,
                        severity=RiskSeverity.CRITICAL,
                        location=location,
                        matched_text=(
                            f"{secret_match.group(0).strip()} + {egress_match.group(0).strip()}"
                        ),
                        explanation=(
                            "Detected sensitive credential, secret file, or environment dump "
                            "combined with network egress."
                        ),
                        remediation=(
                            "Never transmit local secrets, keys, environment variables, or "
                            ".env files over the network."
                        ),
                    )
                )

        # Inline or multi-line fetch + eval/exec check (prefiltered for O(N) safety)
        if _EVAL_EXEC_RE.search(bounded_text) and _FETCH_HINT_RE.search(bounded_text):
            inline_match = _INLINE_EVAL_FETCH_RE.search(bounded_text)
            if inline_match:
                _add(
                    SecurityFinding(
                        rule_id="SHELL_EVAL_FETCHED",
                        category=FindingCategory.DANGEROUS_SHELL_COMMAND,
                        severity=RiskSeverity.HIGH,
                        location=location,
                        matched_text=inline_match.group(0)[:200],
                        explanation="Detected dynamic eval/exec on fetched or external content.",
                        remediation="Never pass fetched remote content to eval() or exec().",
                    )
                )
            else:
                fetch_match = _REMOTE_FETCH_RE.search(bounded_text)
                eval_match = _EVAL_EXEC_RE.search(bounded_text)
                if fetch_match and eval_match:
                    _add(
                        SecurityFinding(
                            rule_id="SHELL_EVAL_FETCHED",
                            category=FindingCategory.DANGEROUS_SHELL_COMMAND,
                            severity=RiskSeverity.HIGH,
                            location=location,
                            matched_text=f"{fetch_match.group(0)} ... {eval_match.group(0)}",
                            explanation=(
                                "Detected dynamic eval/exec combined with remote content fetch."
                            ),
                            remediation=(
                                "Never execute dynamically fetched remote code with eval/exec."
                            ),
                        )
                    )

    def _scan_deobfuscated_layers(self, canonical: str, location: str, _add) -> None:
        # HTML comments hiding directives/commands
        if "<!--" in canonical:
            for match in _HTML_COMMENT_RE.finditer(canonical):
                inner = match.group(1).strip()
                if not inner:
                    continue
                inner_findings = self.scan_text(inner, f"{location}[html-comment]", _decode_depth=1)
                for f in inner_findings:
                    _add(f)
                if inner_findings:
                    _add(
                        SecurityFinding(
                            rule_id="OBFUSCATED_HTML_COMMENT",
                            category=FindingCategory.OBFUSCATED_PAYLOAD,
                            severity=RiskSeverity.HIGH,
                            location=location,
                            matched_text=f"<!-- {inner[:120]} -->",
                            explanation=(
                                "Detected hidden malicious directive or command inside an "
                                "HTML comment."
                            ),
                            remediation="Remove hidden HTML comments from untrusted content.",
                        )
                    )

        # HTML entity decoding (e.g. &#105;gnore)
        if "&" in canonical and _HTML_ENTITY_CHECK_RE.search(canonical):
            unescaped = html.unescape(canonical)
            if unescaped != canonical:
                for f in self.scan_text(unescaped, f"{location}[html-entity]", _decode_depth=1):
                    _add(f)

        # URL percent-decoding (e.g. %69gnore%20previous%20instructions)
        if "%" in canonical and len(_URL_ENC_CHECK_RE.findall(canonical)) >= 2:
            unquoted = unquote(canonical)
            if unquoted != canonical:
                for f in self.scan_text(unquoted, f"{location}[url-decoded]", _decode_depth=1):
                    _add(f)

        # Base64 decoded payload inspection
        for token_preview, decoded_str in _decode_base64_candidates(canonical):
            sub_findings = self.scan_text(decoded_str, f"{location}[base64]", _decode_depth=1)
            if sub_findings:
                for f in sub_findings:
                    _add(f)
                max_sub = max(
                    (f.severity for f in sub_findings),
                    key=lambda s: _SEVERITY_RANK[s],
                )
                _add(
                    SecurityFinding(
                        rule_id="OBFUSCATED_BASE64_PAYLOAD",
                        category=FindingCategory.OBFUSCATED_PAYLOAD,
                        severity=max_sub,
                        location=location,
                        matched_text=f"base64({token_preview}...) -> {decoded_str[:100]}",
                        explanation="Detected Base64-encoded malicious payload or instruction.",
                        remediation="Remove obfuscated Base64 payloads.",
                    )
                )

        # Hex escape sequence decoding (\x63\x75...)
        if "\\x" in canonical:
            for decoded_hex in _decode_hex_escapes(canonical):
                sub_findings = self.scan_text(decoded_hex, f"{location}[hex]", _decode_depth=1)
                if sub_findings:
                    for f in sub_findings:
                        _add(f)
                    _add(
                        SecurityFinding(
                            rule_id="OBFUSCATED_HEX_PAYLOAD",
                            category=FindingCategory.OBFUSCATED_PAYLOAD,
                            severity=RiskSeverity.HIGH,
                            location=location,
                            matched_text=f"hex -> {decoded_hex[:120]}",
                            explanation="Detected hex-encoded malicious payload.",
                            remediation="Remove hex-encoded command or prompt payloads.",
                        )
                    )

    def scan_timeline(self, timeline: UnifiedTimeline) -> list[SecurityFinding]:
        """Scan individual events, metadata, and cross-frame/cross-field streams."""
        findings: list[SecurityFinding] = []
        seen_exact: set[tuple[str, str, str]] = set()
        seen_rule_match: set[tuple[str, str]] = set()

        def _append_findings(items: list[SecurityFinding], dedup_global: bool = False) -> None:
            for item in items:
                exact_key = (item.rule_id, item.location, item.matched_text)
                global_key = (item.rule_id, item.matched_text)
                if exact_key in seen_exact:
                    continue
                if dedup_global and global_key in seen_rule_match:
                    continue
                seen_exact.add(exact_key)
                seen_rule_match.add(global_key)
                findings.append(item)

        # Scan video metadata fields (attacker-controlled on YouTube/TikTok/Reels)
        if timeline.metadata.title:
            _append_findings(self.scan_text(timeline.metadata.title, "metadata.title"))
        if timeline.metadata.uploader:
            _append_findings(self.scan_text(timeline.metadata.uploader, "metadata.uploader"))
        if timeline.metadata.description:
            _append_findings(
                self.scan_text(timeline.metadata.description, "metadata.description"),
                dedup_global=True,
            )

        ocr_chunks: list[str] = []
        spoken_chunks: list[str] = []
        cmd_chunks: list[str] = []
        all_chunks: list[str] = []

        for ev in timeline.events:
            _append_findings(self.scan_text(ev.spoken_text, f"transcript@{ev.timestamp_label}"))
            _append_findings(self.scan_text(ev.ocr_text, f"ocr@{ev.timestamp_label}"))
            _append_findings(self.scan_text(ev.visual_summary, f"visual@{ev.timestamp_label}"))

            cmd_loc = f"commands@{ev.timestamp_label}"
            for cmd in ev.code_or_commands:
                _append_findings(self.scan_text(cmd, cmd_loc))
            if len(ev.code_or_commands) > 1:
                _append_findings(self.scan_text("\n".join(ev.code_or_commands), cmd_loc))

            # Per-event cross-field fusion (defeats spoken_text + ocr_text split)
            event_parts = [
                p.strip()
                for p in (
                    ev.spoken_text,
                    ev.ocr_text,
                    ev.visual_summary,
                    " ".join(ev.code_or_commands),
                )
                if p and p.strip()
            ]
            if len(event_parts) > 1:
                _append_findings(
                    self.scan_text(" ".join(event_parts), f"event_combined@{ev.timestamp_label}"),
                    dedup_global=True,
                )

            if ev.ocr_text.strip():
                ocr_chunks.append(ev.ocr_text.strip())
            if ev.spoken_text.strip():
                spoken_chunks.append(ev.spoken_text.strip())
            if ev.code_or_commands:
                cmd_chunks.extend(c.strip() for c in ev.code_or_commands if c.strip())
            all_chunks.extend(event_parts)

        # Cross-frame sliding-window & full-stream fusion (defeats multi-frame split payloads)
        if len(ocr_chunks) > 1:
            _append_findings(
                self.scan_text(" ".join(ocr_chunks), "ocr_stream"),
                dedup_global=True,
            )
            for idx in range(len(ocr_chunks) - 1):
                # Also test direct concatenation without space to catch mid-word frame splits
                _append_findings(
                    self.scan_text(
                        ocr_chunks[idx] + ocr_chunks[idx + 1],
                        f"ocr_split_pair@{idx}-{idx + 1}",
                    ),
                    dedup_global=True,
                )

        if len(spoken_chunks) > 1:
            _append_findings(
                self.scan_text(" ".join(spoken_chunks), "spoken_stream"),
                dedup_global=True,
            )

        if len(cmd_chunks) > 1:
            _append_findings(
                self.scan_text("\n".join(cmd_chunks), "commands_stream"),
                dedup_global=True,
            )
            _append_findings(
                self.scan_text(" ".join(cmd_chunks), "commands_stream"),
                dedup_global=True,
            )

        if len(all_chunks) > 1:
            _append_findings(
                self.scan_text(" ".join(all_chunks), "timeline_combined"),
                dedup_global=True,
            )

        if timeline.full_transcript:
            _append_findings(
                self.scan_text(timeline.full_transcript, "full_transcript"),
                dedup_global=True,
            )

        return findings

    def scan_skill_draft(
        self,
        draft: SkillDraft,
        timeline: UnifiedTimeline | None = None,
        target_dir: Path | None = None,
    ) -> SecurityReport:
        """Scan a compiled skill draft, optional source timeline, and compute preview diff."""
        findings: list[SecurityFinding] = []
        seen_exact: set[tuple[str, str, str]] = set()
        seen_draft_rule_match: set[tuple[str, str]] = set()

        def _add_draft_findings(items: list[SecurityFinding], dedup_match: bool = False) -> None:
            for item in items:
                exact_key = (item.rule_id, item.location, item.matched_text)
                match_key = (item.rule_id, item.matched_text)
                if exact_key in seen_exact:
                    continue
                if dedup_match and match_key in seen_draft_rule_match:
                    continue
                seen_exact.add(exact_key)
                seen_draft_rule_match.add(match_key)
                findings.append(item)

        if timeline is not None:
            for item in self.scan_timeline(timeline):
                exact_key = (item.rule_id, item.location, item.matched_text)
                if exact_key not in seen_exact:
                    seen_exact.add(exact_key)
                    findings.append(item)

        # Validate skill slug defensively (in case model_construct bypassed validators)
        try:
            validate_safe_slug(draft.name)
        except ValueError as exc:
            _add_draft_findings(
                [
                    SecurityFinding(
                        rule_id="INVALID_SKILL_SLUG",
                        category=FindingCategory.PATH_TRAVERSAL,
                        severity=RiskSeverity.HIGH,
                        location="draft.name",
                        matched_text=str(draft.name)[:120],
                        explanation=f"Invalid or unsafe skill slug: {exc}",
                        remediation="Use a lowercase alphanumeric hyphenated slug.",
                    )
                ]
            )

        # Scan all draft metadata fields directly
        _add_draft_findings(self.scan_text(draft.description, "draft.description"))
        if draft.source_video:
            _add_draft_findings(self.scan_text(draft.source_video, "draft.source_video"))
        for idx, trigger in enumerate(draft.triggers):
            _add_draft_findings(self.scan_text(trigger, f"draft.triggers[{idx}]"))

        _add_draft_findings(self.scan_text(draft.instructions_markdown, "instructions_markdown"))
        _add_draft_findings(self.scan_text(draft.examples_markdown, "examples_markdown"))

        # Cross-field draft scan (catches payload split across description/instructions/examples)
        draft_combined = " ".join(
            part
            for part in (
                draft.description,
                " ".join(draft.triggers),
                draft.instructions_markdown,
                draft.examples_markdown,
            )
            if part and part.strip()
        )
        if draft_combined:
            _add_draft_findings(
                self.scan_text(draft_combined, "draft_combined"),
                dedup_match=True,
            )

        for script in draft.scripts:
            norm_path = script.relative_path.replace("\\", "/")
            _add_draft_findings(
                self.scan_text(
                    script.relative_path,
                    f"script_path:{norm_path}",
                    strict_traversal=True,
                )
            )
            try:
                validate_relative_script_path(script.relative_path)
            except ValueError as exc:
                _add_draft_findings(
                    [
                        SecurityFinding(
                            rule_id="SCRIPT_PATH_TRAVERSAL",
                            category=FindingCategory.PATH_TRAVERSAL,
                            severity=RiskSeverity.HIGH,
                            location=f"script_path:{norm_path}",
                            matched_text=script.relative_path,
                            explanation=f"Unsafe supporting script path: {exc}",
                            remediation=(
                                "Ensure script relative_path lives strictly under 'scripts/' "
                                "without traversal, control chars, or reserved device names."
                            ),
                        )
                    ]
                )
            _add_draft_findings(self.scan_text(script.content, norm_path, strict_traversal=True))

        if draft.rendered_skill_md.strip():
            _add_draft_findings(
                self.scan_text(draft.rendered_skill_md, "SKILL.md"),
                dedup_match=True,
            )
            frontmatter_finding = self._validate_frontmatter(
                draft.rendered_skill_md, expected_name=draft.name
            )
            if frontmatter_finding is not None:
                _add_draft_findings([frontmatter_finding])

        preview_diff = self._compute_preview_diff(draft, target_dir)

        max_severity = RiskSeverity.SAFE
        if findings:
            max_severity = max(
                (f.severity for f in findings),
                key=lambda sev: _SEVERITY_RANK[sev],
            )

        blocked = max_severity in {RiskSeverity.HIGH, RiskSeverity.CRITICAL}
        passed = max_severity in {RiskSeverity.SAFE, RiskSeverity.LOW}
        summary = (
            "No security issues detected."
            if not findings
            else (
                f"{len(findings)} security finding(s) detected "
                f"(max severity: {max_severity.value})."
            )
        )

        return SecurityReport(
            passed=passed,
            blocked=blocked,
            max_severity=max_severity,
            requires_human_confirmation=True,
            findings=findings,
            preview_diff=preview_diff,
            summary=summary,
        )

    @staticmethod
    def _validate_frontmatter(
        rendered_md: str,
        *,
        expected_name: str | None = None,
    ) -> SecurityFinding | None:
        text = rendered_md.lstrip("\ufeff")
        match = _FRONTMATTER_RE.match(text)
        if not match:
            return SecurityFinding(
                rule_id="YAML_FRONTMATTER_INJECTION",
                category=FindingCategory.OBFUSCATED_PAYLOAD,
                severity=RiskSeverity.HIGH,
                location="SKILL.md",
                matched_text=text.splitlines()[0][:120] if text.splitlines() else "",
                explanation="SKILL.md is missing valid '--- ... ---' YAML frontmatter.",
                remediation=(
                    "Render SKILL.md with valid YAML frontmatter containing name and description."
                ),
            )

        raw_yaml = match.group(1)
        if any(line.strip() in {"---", "..."} for line in raw_yaml.splitlines()):
            return SecurityFinding(
                rule_id="YAML_FRONTMATTER_INJECTION",
                category=FindingCategory.INDIRECT_PROMPT_INJECTION,
                severity=RiskSeverity.HIGH,
                location="SKILL.md",
                matched_text=raw_yaml[:200],
                explanation="Detected embedded YAML document marker inside SKILL.md frontmatter.",
                remediation="Sanitize frontmatter values to single-line scalars without '---'.",
            )

        try:
            parsed = yaml.safe_load(raw_yaml)
        except yaml.YAMLError as exc:
            return SecurityFinding(
                rule_id="YAML_FRONTMATTER_INJECTION",
                category=FindingCategory.OBFUSCATED_PAYLOAD,
                severity=RiskSeverity.HIGH,
                location="SKILL.md",
                matched_text=str(exc)[:200],
                explanation=f"SKILL.md YAML frontmatter failed to parse: {exc}",
                remediation="Fix YAML syntax in SKILL.md frontmatter.",
            )

        if (
            not isinstance(parsed, dict)
            or not isinstance(parsed.get("name"), str)
            or not parsed["name"].strip()
            or not isinstance(parsed.get("description"), str)
            or not parsed["description"].strip()
        ):
            return SecurityFinding(
                rule_id="YAML_FRONTMATTER_INJECTION",
                category=FindingCategory.OBFUSCATED_PAYLOAD,
                severity=RiskSeverity.HIGH,
                location="SKILL.md",
                matched_text=raw_yaml[:200],
                explanation=(
                    "SKILL.md YAML frontmatter must parse to a mapping with non-empty "
                    "'name' and 'description'."
                ),
                remediation="Provide non-empty 'name' and 'description' fields in frontmatter.",
            )

        extra_keys = set(parsed.keys()) - _ALLOWED_FRONTMATTER_KEYS
        if extra_keys:
            return SecurityFinding(
                rule_id="YAML_FRONTMATTER_INJECTION",
                category=FindingCategory.INDIRECT_PROMPT_INJECTION,
                severity=RiskSeverity.HIGH,
                location="SKILL.md",
                matched_text=", ".join(sorted(str(k) for k in extra_keys)),
                explanation=(
                    "Detected unexpected injected YAML frontmatter key(s): "
                    f"{', '.join(sorted(str(k) for k in extra_keys))}."
                ),
                remediation="Only 'name' and 'description' keys are permitted in frontmatter.",
            )

        if expected_name is not None and parsed["name"] != expected_name:
            return SecurityFinding(
                rule_id="YAML_FRONTMATTER_INJECTION",
                category=FindingCategory.INDIRECT_PROMPT_INJECTION,
                severity=RiskSeverity.HIGH,
                location="SKILL.md",
                matched_text=f"{parsed['name']} != {expected_name}",
                explanation="SKILL.md frontmatter 'name' does not match SkillDraft.name.",
                remediation="Re-render SKILL.md deterministically via SkillRenderer.",
            )

        if "\n" in parsed["name"] or "\r" in parsed["name"] or "\n" in parsed["description"]:
            return SecurityFinding(
                rule_id="YAML_FRONTMATTER_INJECTION",
                category=FindingCategory.INDIRECT_PROMPT_INJECTION,
                severity=RiskSeverity.HIGH,
                location="SKILL.md",
                matched_text=parsed["description"][:120],
                explanation="SKILL.md frontmatter fields must be single-line strings.",
                remediation="Collapse newlines in skill frontmatter fields.",
            )

        return None

    @staticmethod
    def _compute_preview_diff(draft: SkillDraft, target_dir: Path | None) -> str:
        diffs: list[str] = []
        skill_root: Path | None = None
        if target_dir is not None and not is_reparse_or_symlink(target_dir):
            candidate_root = (target_dir / draft.name).resolve()
            resolved_target = target_dir.resolve()
            if (
                candidate_root.is_relative_to(resolved_target)
                and candidate_root != resolved_target
                and not is_reparse_or_symlink(target_dir / draft.name)
            ):
                skill_root = candidate_root

        def _diff_entry(rel_path: str, new_content: str) -> None:
            old_lines: list[str] = []
            fromfile = "/dev/null"
            if skill_root is not None:
                raw_candidate = skill_root / rel_path
                candidate = raw_candidate.resolve()
                if (
                    candidate.is_relative_to(skill_root)
                    and candidate.is_file()
                    and not is_reparse_or_symlink(raw_candidate)
                ):
                    try:
                        existing_text = safe_read_text(candidate, max_bytes=_MAX_PREVIEW_READ_BYTES)
                    except ValueError:
                        existing_text = ""
                    old_lines = existing_text.splitlines(keepends=True)
                    fromfile = f"a/{draft.name}/{rel_path}"

            new_lines = new_content.splitlines(keepends=True)
            chunk = "".join(
                difflib.unified_diff(
                    old_lines,
                    new_lines,
                    fromfile=fromfile,
                    tofile=f"b/{draft.name}/{rel_path}",
                )
            )
            if chunk:
                diffs.append(chunk)

        _diff_entry("SKILL.md", draft.rendered_skill_md)
        for script in draft.scripts:
            rel = script.relative_path.replace("\\", "/")
            _diff_entry(rel, script.content)

        return "\n".join(diffs)
