"""Network and SSRF validation helpers for remote downloads and entity verification."""

from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urlsplit

_URI_SCHEME_RE = re.compile(r"^(?P<scheme>[A-Za-z][A-Za-z0-9+.-]{1,15}):")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_CONTROL_OR_SPACE_RE = re.compile(r"[\x00-\x20\x7f]")

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)
_BLOCKED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".home.arpa",
)


def extract_uri_scheme(raw: str) -> str | None:
    """Return lowercase URI scheme if raw looks like a URI, ignoring Windows drive paths."""
    stripped = raw.strip()
    if _WIN_DRIVE_RE.match(stripped):
        return None
    match = _URI_SCHEME_RE.match(stripped)
    if not match:
        return None
    return match.group("scheme").lower()


def is_public_ip(ip_str: str) -> bool:
    """Return True strictly if ip_str parses as a globally routable public IP address."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return is_public_ip(str(addr.ipv4_mapped))

    return bool(
        addr.is_global
        and not addr.is_private
        and not addr.is_loopback
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_reserved
        and not addr.is_unspecified
    )


def _looks_like_obfuscated_ip(host: str) -> bool:
    """Detect decimal, hex, octal, or shortened numeric IPv4 literals (e.g. 2130706433)."""
    if not host:
        return False
    # Single integer or hex IPv4 like 2130706433 or 0x7f000001
    if re.fullmatch(r"(?:0x[0-9a-f]+|0[0-7]+|\d+)", host, re.IGNORECASE):
        return True
    # Dotted numeric forms with hex/octal/shortened octets (e.g. 127.1, 0177.0.0.1, 0x7f.0.0.1)
    parts = host.split(".")
    if 2 <= len(parts) <= 4 and all(
        re.fullmatch(r"(?:0x[0-9a-f]+|0[0-7]+|\d+)", p, re.IGNORECASE) for p in parts
    ):
        # Standard 4-part decimal without leading zeros is handled by ipaddress.ip_address
        if len(parts) != 4 or any(
            p.lower().startswith("0x") or (len(p) > 1 and p.startswith("0")) for p in parts
        ):
            return True
    return False


def validate_remote_url(
    url: str,
    *,
    allowed_hosts: frozenset[str] | None = None,
    require_https: bool = False,
    resolve_dns: bool = True,
) -> str:
    """Validate a remote URL against scheme abuse, userinfo tricks, and SSRF to private IPs.

    Raises ValueError on any unsafe URL.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string.")

    cleaned = url.strip()
    if _CONTROL_OR_SPACE_RE.search(cleaned):
        raise ValueError("URL contains whitespace or control characters.")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    allowed_schemes = {"https"} if require_https else {"http", "https"}
    if scheme not in allowed_schemes:
        raise ValueError(f"URL scheme '{scheme or '<none>'}' is not permitted.")

    if not parsed.netloc or not parsed.hostname:
        raise ValueError("URL is missing a valid host.")

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("URLs containing embedded credentials or userinfo ('@') are forbidden.")

    host = parsed.hostname.lower().rstrip(".")
    if not host:
        raise ValueError("URL hostname is empty.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"URL contains an invalid port: {exc}") from exc

    if allowed_hosts is not None:
        if host not in allowed_hosts:
            raise ValueError(f"Host '{host}' is not in the allowed host list.")
        if port is not None and port != 443:
            raise ValueError(f"Non-standard port {port} is not permitted for '{host}'.")

    if host in _BLOCKED_HOSTNAMES or any(host.endswith(sfx) for sfx in _BLOCKED_HOST_SUFFIXES):
        raise ValueError(f"Access to internal or loopback hostname '{host}' is blocked (SSRF).")

    if _looks_like_obfuscated_ip(host):
        raise ValueError(f"Obfuscated numeric IP literal '{host}' is blocked (SSRF).")

    # Check direct IP literal
    try:
        ipaddress.ip_address(host)
    except ValueError:
        is_literal_ip = False
    else:
        is_literal_ip = True

    if is_literal_ip:
        if not is_public_ip(host):
            raise ValueError(
                f"Access to private, loopback, or link-local IP '{host}' is blocked (SSRF)."
            )
        return cleaned

    if resolve_dns:
        target_port = port or (443 if scheme == "https" else 80)
        try:
            infos = socket.getaddrinfo(host, target_port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ValueError(f"DNS resolution failed for '{host}': {exc}") from exc

        if not infos:
            raise ValueError(f"DNS resolution returned no addresses for '{host}'.")

        for info in infos:
            sockaddr = info[4]
            ip_str = str(sockaddr[0])
            if not is_public_ip(ip_str):
                raise ValueError(
                    f"Hostname '{host}' resolved to non-public IP '{ip_str}' (SSRF blocked)."
                )

    return cleaned
