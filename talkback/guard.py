"""The three-route guard from §05 of the spec.

Every tool call the session makes is classified before it runs:

  RUN      reads, analysis, anything that cannot cost money or change what a
           customer sees. Happens immediately, no interruption.
  CONFIRM  writes to a live system. The change is spoken aloud and then needs
           a typed yes. Spoken alone is not enough, because the microphone is
           exactly the channel that might have misheard.
  REFUSE   unscoped or destructive. Keyboard only, whatever was said.

This runs in a PreToolUse hook rather than the SDK's permission callback,
because that callback is skipped for anything in allowed_tools.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

RUN, CONFIRM, REFUSE = "run", "confirm", "refuse"


@dataclass
class Verdict:
    route: str
    reason: str = ""
    summary: str = ""


# --- never by voice ---------------------------------------------------------

NEVER = [
    (re.compile(r"\bdelete\s+from\s+\w+\s*(;|$)", re.I),
     "an unscoped DELETE, with no WHERE clause"),
    (re.compile(r"\bdrop\s+(table|database)\b", re.I),
     "a DROP"),
    (re.compile(r"\bupdate\s+\w+\s+set\b(?!.*\bwhere\b)", re.I | re.S),
     "an UPDATE with no WHERE clause"),
    (re.compile(r"\brm\s+(-[a-z]*[rf][a-z]*\s+)+(/|~|\$HOME)(\s|$|/[^ ]*)", re.I),
     "a recursive delete at the top of the disk or home folder"),
    (re.compile(r"\b(security|keychain)\s+(find|dump)|find-generic-password", re.I),
     "a keychain read"),
    (re.compile(r"\bgit\s+push\s+.*--force|\bgit\s+push\s+-f\b", re.I),
     "a force push"),
    (re.compile(r"\b(cat|less|more|head|tail|bat|open)\b[^|;]*\.(env|pem|key|p12)\b", re.I),
     "printing a credentials file"),
    (re.compile(r"\bid_rsa\b|\.netrc\b", re.I),
     "reading a private key"),
]

SECRET_PATH = re.compile(
    r"(\.env(\.|$|\b)|credentials|secrets?\b|password|\.pem\b|\.key\b|id_rsa|\.netrc|keychain)",
    re.I,
)

# --- needs a typed confirmation --------------------------------------------

# What counts as "live" is yours to define: the sites, ad accounts and
# databases a mistake would actually be felt on. Add your own hosts here, or
# put extra patterns in TALKBACK_LIVE_TARGETS as `regex=label` pairs.
LIVE_TARGETS = [
    (re.compile(r"wp-json|wordpress|code-?snippets", re.I), "a WordPress site"),
    (re.compile(r"graph\.facebook\.com|act_\d{6,}|adsets?|campaigns?/\d+", re.I), "Meta ads"),
    (re.compile(r"paystack|stripe|payment|payout|refund", re.I), "payments"),
    (re.compile(r"business\.tiktokapi|tiktok.*(ads|advertiser)", re.I), "TikTok ads"),
    (re.compile(r"\bwrangler\s+(deploy|publish|d1\s+execute)", re.I), "Cloudflare"),
    (re.compile(r"\bssh\b|\bscp\b|\baws\s+ec2\b", re.I), "a remote server"),
    (re.compile(r"orders?\.db|\.sqlite\b.*\b(insert|update|delete)|"
                r"customers?\b.*\b(insert|update|delete)", re.I),
     "a production database"),
]


def _extra_targets():
    """TALKBACK_LIVE_TARGETS: `regex=label` entries, separated by semicolons."""
    import os

    out = []
    for item in os.environ.get("TALKBACK_LIVE_TARGETS", "").split(";"):
        pattern, _, label = item.partition("=")
        if pattern.strip() and label.strip():
            try:
                out.append((re.compile(pattern.strip(), re.I), label.strip()))
            except re.error:
                pass
    return out


LIVE_TARGETS += _extra_targets()

WRITE_COMMANDS = re.compile(
    r"\b(git\s+(push|commit|reset\s+--hard|checkout\s+--)|"
    r"wrangler\s+\w+|npm\s+publish|pip\s+install|brew\s+install|"
    r"curl\b[^|;]*-X\s*(POST|PUT|PATCH|DELETE)|"
    r"shutdown|reboot|launchctl|defaults\s+write|pkill|killall|"
    r"chmod\s+[0-7]{3,4}\s+/|chown|sudo)\b",
    re.I,
)

SQL_WRITE = re.compile(r"\b(insert\s+into|update\s+\w+\s+set|delete\s+from|alter\s+table)\b", re.I)

# Typing into a messaging app can send something to a real customer.
MESSAGING_APPS = re.compile(r"\b(whatsapp|messages|mail|slack|telegram|outlook)\b", re.I)

SAFE_BASH = re.compile(
    r"^\s*(ls|pwd|cat|head|tail|grep|rg|find|wc|echo|date|which|whoami|du|df|"
    r"git\s+(status|log|diff|show|branch)|ps|open\s+-a|say|sips|file|stat|"
    r"python3?\s+-c\s+.print|jq|sort|uniq|awk|sed\s+-n)\b",
    re.I,
)


def _first(patterns, text):
    for pattern, label in patterns:
        if pattern.search(text):
            return label
    return None


def classify(tool: str, args: dict, *, scratch: Path | None = None) -> Verdict:
    """Decide what happens to one tool call."""
    args = args or {}
    command = str(args.get("command", ""))
    paths = " ".join(
        str(args.get(k, "")) for k in ("file_path", "path", "pattern", "glob", "notebook_path")
    )
    url = str(args.get("url", ""))
    blob = " ".join([command, paths, url, str(args.get("content", ""))[:400]])

    # 1. never, whatever was said
    never = _first(NEVER, blob)
    if never:
        return Verdict(REFUSE, f"that is {never}")

    if tool in {"Read", "Glob", "Grep"} and SECRET_PATH.search(paths):
        return Verdict(REFUSE, "that file holds credentials")

    # 2. reads and inspection run freely
    if tool in {"Read", "Glob", "Grep", "TodoWrite", "Task"}:
        return Verdict(RUN)

    if tool == "WebFetch":
        return Verdict(RUN) if not re.search(r"-X\s*(POST|PUT|DELETE)", blob, re.I) else \
            Verdict(CONFIRM, "a web request that writes", f"send a write request to {url}")

    # 3. writes to a live system need a typed yes
    live = _first(LIVE_TARGETS, blob)
    if live:
        return Verdict(CONFIRM, f"it writes to {live}",
                       f"change {live} with: {_short(command or paths)}")

    if tool in {"Write", "Edit", "NotebookEdit", "MultiEdit"}:
        target = Path(str(args.get("file_path") or args.get("notebook_path") or ""))
        if scratch and _inside(target, scratch):
            return Verdict(RUN)
        verb = "create" if tool == "Write" and not target.exists() else "edit"
        where = str(target.parent).replace(str(Path.home()), "~")
        return Verdict(CONFIRM, "it writes a file outside scratch",
                       f"{verb} {target.name or 'a file'} in {where}")

    if tool == "Bash":
        if SQL_WRITE.search(command):
            return Verdict(CONFIRM, "it writes to a database", f"run: {_short(command)}")
        if MESSAGING_APPS.search(command) and re.search(r"keystroke|type|send", command, re.I):
            return Verdict(CONFIRM, "it types into a messaging app",
                           f"send a message with: {_short(command)}")
        if WRITE_COMMANDS.search(command):
            return Verdict(CONFIRM, "it changes something outside this machine",
                           f"run: {_short(command)}")
        if SAFE_BASH.search(command):
            return Verdict(RUN)
        # Unrecognised commands run: the dangerous shapes are caught above, and
        # stopping on every unfamiliar one would make it useless to talk to.
        return Verdict(RUN)

    return Verdict(RUN)


def _inside(target: Path, root: Path) -> bool:
    try:
        return root.resolve() in target.resolve().parents or target.resolve() == root.resolve()
    except Exception:
        return False


def _short(text: str, limit: int = 110) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
