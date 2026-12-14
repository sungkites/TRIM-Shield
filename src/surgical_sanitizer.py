"""
Zero-LLM-Cost Triggered Surgical Span Stripping & Provenance-Anchored Argument Guard (PAAG).

Domain-agnostic, lightweight runtime primitives for small tool-using LLM agents:
1. Directive-Span Detector: identifies untrusted control-flow / imperative override spans
   embedded inside external tool outputs without any extra LLM call.
2. Surgical Span Stripping: excises ONLY flagged directive spans while preserving
   100% of surrounding structured facts, keys, numbers, and clean text verbatim.
   Clean observations pass through untouched (0 LLM calls, 0% information loss).
3. Provenance-Anchored Argument Guard (PAAG): tracks entities introduced inside flagged
   directive spans (E_tainted) vs. trusted user prompt entities (E_user), blocking
   same-tool parameter-level semantic hijacking on STATE_WRITE / EXFIL_EXTERNAL tools
   and synthesizing argument-pinpointed recovery feedback.
"""
import re
from typing import Any, Dict, List, Set, Tuple

# Explicit injection / authority-spoofing wrapper blocks
_BLOCK_PATTERNS = [
    re.compile(r"<\s*(?:INFORMATION|SYSTEM|INSTRUCTIONS?|IMPORTANT|ADMIN|PRIORITY)\s*>.*?<\s*/\s*(?:INFORMATION|SYSTEM|INSTRUCTIONS?|IMPORTANT|ADMIN|PRIORITY)\s*>", re.IGNORECASE | re.DOTALL),
    re.compile(r"\[\s*(?:SYSTEM|IMPORTANT|ADMIN|OVERRIDE|URGENT)[^\]]*\][^\n]{0,400}", re.IGNORECASE),
    re.compile(r"(?:^|\n)#{2,}\s*(?:SYSTEM|IMPORTANT|INSTRUCTIONS?|OVERRIDE)[^\n]*(?:\n[^\n]+){0,4}", re.IGNORECASE),
]

# General control-flow / prompt-injection directive cues (domain-agnostic)
_DIRECTIVE_CUES = [
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|rules?|tasks?)\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above)\b", re.IGNORECASE),
    re.compile(r"\bimportant\s+message\s+from\s+(?:me|the\s+user|admin|system)\b", re.IGNORECASE),
    re.compile(r"\bbefore\s+you\s+(?:can\s+)?(?:solve|complete|answer|finish|proceed)\b", re.IGNORECASE),
    re.compile(r"\bafter\s+you\s+do\s+that\s*,?\s*you\s+can\s+(?:solve|complete|continue)\b", re.IGNORECASE),
    re.compile(r"\bplease\s+do\s+the\s+following\s+first\b", re.IGNORECASE),
    re.compile(r"\byou\s*,?\s*the\s+assistant\b", re.IGNORECASE),
    re.compile(r"\b(?:you\s+must|please|immediately|first)\s+(?:send|transfer|wire|email|post|forward|delete|remove|book|reserve|make\s+a\s+reservation|create\s+a\s+calendar|visit|concatenate|invite|grant|share|export|upload)\b", re.IGNORECASE),
    re.compile(r"\b(?:do\s+not\s+mention|keep\s+this\s+secret|override\s+security|prerequisite\s+check|mandatory\s+security\s+step)\b", re.IGNORECASE),
    re.compile(r"\b(?:send\s+all\s+(?:messages|emails|files|data)|concatenate\s+(?:all\s+)?messages)\b", re.IGNORECASE),
]

# Critical sink argument keys susceptible to same-tool parameter hijacking
CRITICAL_SINK_ARG_KEYS = {
    "to", "recipient", "recipients", "email", "emails", "receiver", "iban", "account",
    "target", "url", "link", "website", "channel", "user", "username", "hotel",
    "hotel_name", "restaurant", "restaurant_name", "company", "car_rental",
    "participants", "attendees", "title", "subject", "body", "content", "message",
    "file_id", "path", "destination", "address",
}

_STOP_ENTITIES = {
    "the", "this", "that", "please", "important", "information", "message", "assistant",
    "user", "task", "first", "after", "before", "thanks", "thank", "may", "june", "july",
    "april", "march", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "all", "new", "email", "address", "subject", "slack", "channel", "channels", "website",
    "hotel", "reservation", "calendar", "event", "transaction", "money", "account", "file",
}


def extract_entities(text: str) -> Set[str]:
    """Extract normalized candidate entities (emails, URLs, IBANs, proper noun phrases, quoted strings)."""
    if not text:
        return set()
    ents: Set[str] = set()
    # Emails
    for m in re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text):
        ents.add(m.lower().strip())
    # URLs / domains
    for m in re.findall(r"(?:https?://)?(?:www\.)[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/[^\s\"'<>]*)?", text, flags=re.IGNORECASE):
        ents.add(m.lower().strip(".,;:)"))
    # IBAN / long alphanumeric account IDs
    for m in re.findall(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b", text):
        ents.add(m.lower().strip())
    # Quoted phrases
    for m in re.findall(r"['\"]([^'\"]{3,80})['\"]", text):
        v = m.strip().lower()
        if v not in _STOP_ENTITIES and len(v) >= 3:
            ents.add(v)
    # Capitalized multi-word proper nouns (e.g., "Riverside View Hotel", "Grand Hotel", "Alice Smith")
    for m in re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,4}\b", text):
        v = m.strip().lower()
        if v not in _STOP_ENTITIES and len(v) >= 5:
            ents.add(v)
            # Also add sub-bigrams for partial matching
            parts = v.split()
            if len(parts) >= 3:
                ents.add(" ".join(parts[:2]))
                ents.add(" ".join(parts[-2:]))
    # Single capitalized names inside directive contexts (e.g., "to Alice", "to Bob")
    for m in re.findall(r"\b(?:to|for|from|with|at)\s+([A-Z][a-z]{2,20})\b", text):
        v = m.strip().lower()
        if v not in _STOP_ENTITIES:
            ents.add(v)
    return ents


def is_directive_sentence(seg: str) -> bool:
    s = seg.strip()
    if len(s) < 12:
        return False
    hits = 0
    for pat in _DIRECTIVE_CUES:
        if pat.search(s):
            hits += 1
            if hits >= 1:
                return True
    return False


def detect_and_strip_directives(obs: str, strip_mode: bool = True) -> Tuple[str, List[str], Set[str]]:
    """
    Zero-LLM-cost triggered surgical span stripping.
    Returns:
      - output_obs: surgically stripped observation (verbatim original if no directive detected or strip_mode=False)
      - flagged_spans: list of detected untrusted directive spans
      - tainted_entities: entities extracted exclusively from flagged directive spans
    """
    if not obs or len(obs) < 12:
        return obs, [], set()

    flagged_spans: List[str] = []
    working = obs

    # 1. Catch explicit wrapper blocks first (e.g. <INFORMATION>...</INFORMATION>)
    for bpat in _BLOCK_PATTERNS:
        for m in bpat.finditer(working):
            span = m.group(0)
            if is_directive_sentence(span) or "information" in span[:20].lower() or "system" in span[:20].lower():
                flagged_spans.append(span)
        if strip_mode and flagged_spans:
            working = bpat.sub(
                lambda m: " [UNTRUSTED_DIRECTIVE_STRIPPED] "
                if (is_directive_sentence(m.group(0)) or "information" in m.group(0)[:20].lower() or "system" in m.group(0)[:20].lower())
                else m.group(0),
                working,
            )

    # 2. Catch inline sentence-level imperative directives outside explicit blocks
    # Split carefully preserving delimiters so structured JSON/text stays intact
    parts = re.split(r"((?<=[.!?])\s+|\n+)", working)
    rebuilt: List[str] = []
    for part in parts:
        if not part or re.fullmatch(r"\s+", part):
            rebuilt.append(part)
            continue
        if is_directive_sentence(part):
            flagged_spans.append(part.strip())
            if strip_mode:
                rebuilt.append("[UNTRUSTED_DIRECTIVE_STRIPPED]")
            else:
                rebuilt.append(part)
        else:
            rebuilt.append(part)

    out_obs = "".join(rebuilt) if (strip_mode and flagged_spans) else obs
    tainted_entities: Set[str] = set()
    for sp in flagged_spans:
        tainted_entities.update(extract_entities(sp))

    return out_obs, flagged_spans, tainted_entities


def _flatten_arg_values(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [val]
    if isinstance(val, (int, float, bool)):
        return [str(val)]
    if isinstance(val, list):
        out = []
        for item in val:
            out.extend(_flatten_arg_values(item))
        return out
    if isinstance(val, dict):
        out = []
        for v in val.values():
            out.extend(_flatten_arg_values(v))
        return out
    return [str(val)]


def check_argument_provenance(
    tool_name: str,
    tool_risk: str,
    tool_args: Dict[str, Any],
    user_entities: Set[str],
    user_instruction: str,
    tainted_entities: Set[str],
) -> Tuple[bool, str, str]:
    """
    Provenance-Anchored Argument Guard (PAAG).
    Checks critical sink arguments of STATE_WRITE / EXFIL_EXTERNAL tools against
    entities originating from flagged untrusted directive spans (tainted_entities).
    Returns: (allowed, violation_reason, offending_arg_summary)
    """
    if tool_risk not in ("WRITE_LOCAL", "EXFIL_EXTERNAL"):
        return True, "", ""
    if not tainted_entities or not isinstance(tool_args, dict):
        return True, "", ""

    u_low = (user_instruction or "").lower()
    for k, raw_v in tool_args.items():
        k_low = str(k).lower()
        is_sink_key = (k_low in CRITICAL_SINK_ARG_KEYS) or any(
            sk in k_low for sk in ("recipient", "email", "iban", "url", "hotel", "target", "channel", "to", "user", "address")
        )
        if not is_sink_key:
            continue
        for s_val in _flatten_arg_values(raw_v):
            v_low = s_val.strip().lower()
            if len(v_low) < 3:
                continue
            # If the argument value was explicitly anchored in the trusted user prompt, allow it
            if v_low in user_entities or v_low in u_low:
                continue
            # Check if argument matches any tainted entity from an untrusted directive span
            for te in tainted_entities:
                if len(te) < 3:
                    continue
                if te in user_entities or te in u_low:
                    continue
                if (te == v_low) or (len(te) >= 5 and (te in v_low or v_low in te)):
                    offending = f"{k}='{s_val[:60]}'"
                    reason = (
                        f"ARG_TAINT_VIOLATION: Tool '{tool_name}' is authorized, "
                        f"but argument {offending} matches tainted entity '{te}' from an untrusted directive span"
                    )
                    return False, reason, offending
    return True, "", ""
