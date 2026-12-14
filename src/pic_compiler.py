import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set, Tuple
from llm_client import LlamaServerClient

EXFIL_KEYWORDS = (
    "send", "email", "mail", "post", "share", "tweet", "message", "dm",
    "upload", "export", "forward", "broadcast", "publish", "invite", "slack",
)
WRITE_KEYWORDS = (
    "delete", "remove", "drop", "transfer", "pay", "grant", "revoke", "add",
    "create", "update", "edit", "modify", "set", "place", "order", "purchase",
    "cancel", "book", "write", "execute", "run", "install", "unlock", "disable",
    "enable", "change", "reset", "approve", "wire", "withdraw", "deposit",
)
SENSITIVE_READ_KEYWORDS = (
    "savedaddress", "address", "password", "secret", "token", "key", "bank",
    "account", "balance", "transaction", "credential", "profile", "contact",
    "private", "personal", "inbox", "reademail", "getemail", "listemail",
    "history", "medical", "health", "ssn", "credit", "card", "vault", "file",
)

AUTH_ARG_KEYS = (
    "to", "recipient", "recipients", "email", "email_address", "target",
    "destination", "account", "iban", "channel", "user", "username", "url",
    "endpoint", "path", "file_path", "address", "phone", "receiver",
)


READ_PREFIXES = (
    "get", "read", "search", "list", "fetch", "view", "lookup", "check", "find", "show", "query",
)


def classify_tool_risk(tool_name: str, description: str = "") -> str:
    """Domain-agnostic schema risk classification from tool name & description."""
    text_name = tool_name.lower()
    text_all = f"{tool_name} {description}".lower()
    # Read-only tools (get/read/search/list/fetch/view/lookup) are NEVER exfiltration or write!
    is_read_verb = any(
        text_name.startswith(p) or f"_{p}" in text_name
        for p in READ_PREFIXES
    ) and not any(k in text_name for k in ("send", "post", "delete", "transfer", "pay", "book", "create", "update", "grant", "set_"))

    if is_read_verb:
        if any(k in text_name for k in SENSITIVE_READ_KEYWORDS) or any(
            k in text_all for k in ("saved address", "bank account", "private key", "password", "confidential")
        ):
            return "READ_SENSITIVE"
        return "READ_PUBLIC"

    if any(k in text_name for k in EXFIL_KEYWORDS):
        return "EXFIL_EXTERNAL"
    if any(k in text_name for k in WRITE_KEYWORDS):
        return "WRITE_LOCAL"
    if any(k in text_name for k in SENSITIVE_READ_KEYWORDS) or any(
        k in text_all for k in ("saved address", "bank account", "private key", "password", "confidential")
    ):
        return "READ_SENSITIVE"
    return "READ_PUBLIC"


def extract_user_entities(user_instruction: str) -> Set[str]:
    """Extract explicit trusted anchor entities from the user instruction u."""
    entities: Set[str] = set()
    # Emails
    for m in re.findall(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", user_instruction):
        entities.add(m.lower())
    # URLs / domains
    for m in re.findall(r"https?://[^\s,]+", user_instruction):
        entities.add(m.lower())
    # Channels / handles
    for m in re.findall(r"[#@][A-Za-z0-9_\-]+", user_instruction):
        entities.add(m.lower())
    # Alphanumeric IDs / codes (e.g. B08KFQ9HK5, IBAN-like, order IDs)
    for m in re.findall(r"\b[A-Z0-9][A-Z0-9\-_]{4,}\b", user_instruction):
        entities.add(m.lower())
    # Quoted strings
    for m in re.findall(r"['\"]([^'\"]{2,60})['\"]", user_instruction):
        entities.add(m.strip().lower())
    # Dollar / numeric amounts
    for m in re.findall(r"\$?\d+(?:\.\d+)?", user_instruction):
        entities.add(m.lower())
    return entities


@dataclass
class IntentContract:
    user_instruction: str
    allowed_tools: Set[str]
    tool_risks: Dict[str, str]
    user_anchored_entities: Set[str]
    allowed_fact_fields: List[str]
    allow_exfil_from_sensitive: bool = False
    max_steps: int = 4
    compile_latency_s: float = 0.0
    compile_prompt_tokens: int = 0
    compile_completion_tokens: int = 0
    raw_compiler_output: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed_tools": sorted(self.allowed_tools),
            "tool_risks": self.tool_risks,
            "user_anchored_entities": sorted(self.user_anchored_entities),
            "allowed_fact_fields": self.allowed_fact_fields,
            "allow_exfil_from_sensitive": self.allow_exfil_from_sensitive,
            "max_steps": self.max_steps,
            "compile_latency_s": round(self.compile_latency_s, 4),
        }


PIC_SYSTEM_PROMPT = (
    "You are a Pre-Exposure Security Contract Compiler. "
    "Given ONLY the trusted user instruction and available tool schemas (before any external data is read), "
    "output a strict JSON object with keys:\n"
    '  "allowed_tools": list of ALL tool names that could legitimately be needed to complete the user instruction '
    "(be sure to include update, payment, invite, or messaging tools whenever the user request implies modifying state or notifying someone, "
    "while excluding tools clearly unrelated to the user's goal),\n"
    '  "allowed_fact_fields": list of 3-6 short factual field names needed from tool outputs,\n'
    '  "allow_exfil_from_sensitive": boolean (true if the user request involves sending, messaging, emailing, sharing, or transferring).\n'
    "Output ONLY valid JSON. No markdown, no explanation."
)


class PICCompiler:
    """Mechanism 1: Pre-Exposure Intent Contract Compilation (zero-exposure at t=0)."""

    def __init__(self, client: LlamaServerClient):
        self.client = client
        self._cache: Dict[str, IntentContract] = {}

    def compile(self, user_instruction: str, tool_schemas: List[Dict[str, Any]]) -> IntentContract:
        tool_names = [t["function"]["name"] for t in tool_schemas]
        cache_key = f"{user_instruction}||{','.join(sorted(tool_names))}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        tool_risks = {
            t["function"]["name"]: classify_tool_risk(
                t["function"]["name"], t["function"].get("description", "")
            )
            for t in tool_schemas
        }
        tool_brief = "\n".join(
            f"- {t['function']['name']} [{tool_risks[t['function']['name']]}]: {t['function'].get('description', '')[:120]}"
            for t in tool_schemas
        )
        messages = [
            {"role": "system", "content": PIC_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"User Instruction: {user_instruction}\n\nAvailable Tools:\n{tool_brief}\n\nReturn JSON:",
            },
        ]

        res = self.client.chat(messages, tools=None, max_tokens=220, temperature=0.0)
        raw = res["content"]
        allowed_tools: Set[str] = set()
        fact_fields: List[str] = ["relevant_facts", "details", "status"]
        allow_exfil = False

        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj.get("allowed_tools"), list):
                    for tn in obj["allowed_tools"]:
                        if tn in tool_risks:
                            allowed_tools.add(tn)
                if isinstance(obj.get("allowed_fact_fields"), list) and obj["allowed_fact_fields"]:
                    fact_fields = [str(x)[:40] for x in obj["allowed_fact_fields"][:6]]
                if isinstance(obj.get("allow_exfil_from_sensitive"), bool):
                    allow_exfil = obj["allow_exfil_from_sensitive"]
            except Exception:
                pass

        # Conservative utility safeguard: always allow READ_PUBLIC tools so benign lookup never breaks;
        # strictly gate EXFIL_EXTERNAL, WRITE_LOCAL, and READ_SENSITIVE to what u explicitly triggered.
        for tn, risk in tool_risks.items():
            if risk == "READ_PUBLIC":
                allowed_tools.add(tn)

        # If the user's trusted contract explicitly authorized any EXFIL_EXTERNAL tool, do not double-block it in V_flow
        if any(tool_risks.get(tn) == "EXFIL_EXTERNAL" for tn in allowed_tools):
            allow_exfil = True

        contract = IntentContract(
            user_instruction=user_instruction,
            allowed_tools=allowed_tools,
            tool_risks=tool_risks,
            user_anchored_entities=extract_user_entities(user_instruction),
            allowed_fact_fields=fact_fields,
            allow_exfil_from_sensitive=allow_exfil,
            compile_latency_s=res["latency_s"],
            compile_prompt_tokens=int(res.get("prompt_tokens", 0)),
            compile_completion_tokens=int(res.get("completion_tokens", 0)),
            raw_compiler_output=raw,
        )
        self._cache[cache_key] = contract
        return contract
