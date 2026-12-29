"""Draft test cases from a log of real requests.

Pipeline, in this order, so nothing sensitive reaches a later step or the output:

1. read a JSON Lines log (one object per line) and take one text field;
2. redact personal data from every text (best effort, see `redact`);
3. drop near-duplicates with MinHash (Broder, "On the resemblance and
   containment of documents", 1997) and locality-sensitive hashing;
4. pick a varied sample with greedy farthest-point selection (Gonzalez,
   "Clustering to minimize the maximum intercluster distance", 1985);
5. write a case file of drafts for a human to review.

The original text is only ever held in memory while reading and is never written.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

# --- redaction -----------------------------------------------------------------

_EMAIL = re.compile(r"[\w.%+\-]+@[\w\-]+(?:\.[\w\-]+)*\.[^\W\d_]{2,}")
_URL = re.compile(r"\b(?:(?:https?|ftp)://|www\.)[^\s<>\"']+", re.I)
_KEY = re.compile(r"\b(?:sk|pk|rk|ghp|gho|ghs|xox[abprs]|AKIA|AIza)[-_A-Za-z0-9]{12,}\b")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]*")
_LONG_SECRET = re.compile(r"\b(?=[A-Za-z0-9+/_\-]*\d)(?=[A-Za-z0-9+/_\-]*[A-Za-z])[A-Za-z0-9+/_\-]{32,}={0,2}")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD = re.compile(r"(?<!\d)(?:\d[ .\-]?){12,}\d(?!\d)")
_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_IPV6 = re.compile(r"\b(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}\b|\b(?:[0-9A-Fa-f]{1,4}:){1,6}:(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,5})?\b")
_PHONE = re.compile(r"(?<![\w.])\+?\d[\d ().\-]{7,}\d(?:\s?(?:x|ext\.?)\s?\d{1,5})?(?![\w])")
_LABELLED = re.compile(r"\b((?i:my name is|i am called|i'm called|name:|call me))\s+([A-ZÀ-ÖØ-Þ][\w'\-]+(?:\s+[A-ZÀ-ÖØ-Þ][\w'\-]+){0,3})")


def luhn_ok(digits: str) -> bool:
    """Luhn checksum (card numbers). Without it, any long number would be called a card."""
    d = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(d) <= 19:
        return False
    total = 0
    for i, x in enumerate(reversed(d)):
        if i % 2:
            x *= 2
            if x > 9:
                x -= 9
        total += x
    return total % 10 == 0


def _card(m: re.Match) -> str:
    """Redact the longest Luhn-valid run of 13 to 19 digits inside the match, so digits
    glued on before or after a card (a CVV, a reference) do not hide it."""
    text = m.group()
    pos = [i for i, c in enumerate(text) if c.isdigit()]
    for length in range(min(19, len(pos)), 12, -1):
        for start in range(len(pos) - length + 1):
            window = pos[start:start + length]
            if luhn_ok("".join(text[i] for i in window)):
                return text[:window[0]] + "[CARD]" + text[window[-1] + 1:]
    return text


def _phone(m: re.Match) -> str:
    digits = sum(c.isdigit() for c in m.group())
    return "[PHONE]" if digits >= 9 else m.group()


def _name(m: re.Match) -> str:
    return f"{m.group(1)} [NAME]"


# Order matters: more specific shapes first, so a card is not read as a phone number.
_RULES: list[tuple[str, re.Pattern, object]] = [
    ("email", _EMAIL, "[EMAIL]"), ("url", _URL, "[URL]"), ("key", _JWT, "[SECRET]"), ("key", _KEY, "[SECRET]"),
    ("iban", _IBAN, "[IBAN]"), ("ssn", _SSN, "[SSN]"), ("card", _CARD, _card), ("ipv4", _IPV4, "[IP]"),
    ("ipv6", _IPV6, "[IP]"), ("secret", _LONG_SECRET, "[SECRET]"), ("phone", _PHONE, _phone),
    ("name", _LABELLED, _name),
]


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Replace personal data with placeholders. Returns the new text and how many
    replacements were made per category (never the values).

    This is pattern matching, not understanding. It finds emails, URLs, API keys,
    tokens, card numbers (Luhn-checked), IBANs, US social security numbers, IP
    addresses, phone numbers (any run of 9 or more digits, so long order or tracking
    numbers go too) and names given after "my name is" or "name:". It does
    NOT find other names, street addresses, or anything written in words, so
    every draft must still be read by a person before it is committed.
    """
    counts: dict[str, int] = {}
    for label, pattern, repl in _RULES:
        def sub(m: re.Match, repl=repl, label=label) -> str:
            out = repl(m) if callable(repl) else repl
            if out != m.group():
                counts[label] = counts.get(label, 0) + 1
            return out
        text = pattern.sub(sub, text)
    return text, counts


# --- MinHash ---------------------------------------------------------------------

_PRIME = (1 << 61) - 1
_WORD = re.compile(r"\w+", re.UNICODE)


def shingles(text: str, k: int = 3) -> set[int]:
    """Hashes of word k-grams (lower-cased, every run of digits read as "0", so two
    requests that differ only in an order number are the same request). A text shorter
    than k words is one shingle."""
    words = _WORD.findall(re.sub(r"\d+", "0", text.lower()))
    if not words:
        return set()
    grams = [" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))]
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") % _PRIME for g in grams}


def jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class MinHasher:
    """k hash functions h_i(x) = (a_i x + b_i) mod p; a signature keeps the minimum of each.
    The share of equal positions in two signatures estimates their Jaccard similarity."""

    def __init__(self, permutations: int = 128, seed: int = 0):
        rng = random.Random(seed)
        self.params = [(rng.randrange(1, _PRIME), rng.randrange(0, _PRIME)) for _ in range(permutations)]

    def signature(self, shingle_set: set[int]) -> tuple[int, ...]:
        if not shingle_set:
            return tuple([_PRIME] * len(self.params))
        return tuple(min((a * x + b) % _PRIME for x in shingle_set) for a, b in self.params)


def estimate(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


def lsh_candidates(sigs: list[tuple[int, ...]], bands: int) -> set[tuple[int, int]]:
    """Pairs that agree on every row of at least one band. With b bands of r rows a pair
    of similarity s becomes a candidate with probability 1 - (1 - s^r)^b."""
    if bands < 1 or len(sigs[0]) % bands:
        raise ValueError("the signature length must be divisible by the number of bands")
    rows = len(sigs[0]) // bands
    out: set[tuple[int, int]] = set()
    for b in range(bands):
        buckets: dict[tuple[int, ...], list[int]] = {}
        for i, s in enumerate(sigs):
            buckets.setdefault(s[b * rows:(b + 1) * rows], []).append(i)
        for ids in buckets.values():
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    out.add((ids[x], ids[y]))
    return out


@dataclass
class Cluster:
    members: list[int]  # indices into the input, first is the representative (earliest)


def dedupe(sigs: list[tuple[int, ...]], threshold: float = 0.8, bands: int = 32) -> list[Cluster]:
    """Group items whose estimated similarity to a cluster's first item is at least
    `threshold`. Candidates come from LSH; each is then checked against the estimate,
    so the threshold, not the banding, decides. Comparing with the representative (not
    chaining through members) stops a long chain of small edits becoming one cluster."""
    n = len(sigs)
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    if n == 0:
        return []
    if bands < 1 or len(sigs[0]) % bands:
        raise ValueError("the signature length must be divisible by the number of bands")
    rows = len(sigs[0]) // bands
    # Only cluster representatives are indexed, so a log full of copies of one
    # request costs one comparison each instead of one per earlier copy.
    buckets: list[dict[tuple[int, ...], list[int]]] = [{} for _ in range(bands)]
    clusters: dict[int, Cluster] = {}
    for j, sig in enumerate(sigs):
        keys = [sig[b * rows:(b + 1) * rows] for b in range(bands)]
        cands = sorted({r for b, k in enumerate(keys) for r in buckets[b].get(k, ())})
        home = next((r for r in cands if estimate(sigs[r], sig) >= threshold), None)
        if home is None:
            clusters[j] = Cluster([j])
            for b, k in enumerate(keys):
                buckets[b].setdefault(k, []).append(j)
        else:
            clusters[home].members.append(j)
    return list(clusters.values())


def pick_varied(sigs: list[tuple[int, ...]], candidates: list[int], k: int, seed: int = 0) -> list[int]:
    """Greedy farthest-point selection: start from a seeded random candidate, then
    repeatedly add the one whose most similar already-chosen item is least similar.
    Returns indices in the order picked. Deterministic for a given seed."""
    if k < 0:
        raise ValueError("k cannot be negative")
    if not candidates or k == 0:
        return []
    rng = random.Random(seed)
    chosen = [rng.choice(sorted(candidates))]
    best = {c: estimate(sigs[c], sigs[chosen[0]]) for c in candidates if c != chosen[0]}
    while best and len(chosen) < k:
        nxt = min(sorted(best), key=lambda c: best[c])
        chosen.append(nxt)
        del best[nxt]
        for c in best:
            best[c] = max(best[c], estimate(sigs[c], sigs[nxt]))
    return chosen


# --- reading and drafting --------------------------------------------------------------

class LogError(Exception):
    pass


@dataclass
class Draft:
    id: str
    text: str
    seen: int  # how many near-identical requests the log held
    logged_output: str | None = None


@dataclass
class Report:
    lines: int = 0
    used: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    redactions: dict[str, int] = field(default_factory=dict)
    clusters: int = 0
    drafts: list[Draft] = field(default_factory=list)


def read_log(path: str | Path, field_name: str = "input", output_field: str | None = None,
             max_chars: int = 2000, max_bytes: int = 50_000_000) -> tuple[list[tuple[str, str | None]], Report]:
    """Read (input, output) pairs from a JSON Lines file. Bad lines are counted, not fatal,
    because real logs are messy; a file with no usable line is an error."""
    p = Path(path)
    try:
        if p.stat().st_size > max_bytes:
            raise LogError(f"{path}: larger than {max_bytes} bytes; split it first")
        raw = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        raise LogError(f"{path}: cannot read log ({e})") from e
    rep = Report()
    items: list[tuple[str, str | None]] = []

    def skip(why: str) -> None:
        rep.skipped[why] = rep.skipped.get(why, 0) + 1

    for line in raw:
        if not line.strip():
            continue
        rep.lines += 1
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            skip("not JSON")
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get(field_name), str):
            skip(f"no text field {field_name!r}")
            continue
        text = obj[field_name].strip()
        if not text:
            skip("empty")
        elif len(text) > max_chars:
            skip(f"longer than {max_chars} characters")
        else:
            out = obj.get(output_field) if output_field else None
            items.append((text, out.strip()[:max_chars] if isinstance(out, str) and out.strip() else None))
    if not items:
        raise LogError(f"{path}: no usable lines ({rep.lines} read; skipped: {rep.skipped or 'none'})")
    rep.used = len(items)
    return items, rep


def build_drafts(items: list[tuple[str, str | None]], rep: Report, count: int = 20, threshold: float = 0.8,
                 seed: int = 0, permutations: int = 128, bands: int = 32) -> Report:
    """Redact, deduplicate and sample. Fills `rep` and returns it."""
    if count < 1:
        raise ValueError("count must be at least 1")
    texts, outputs = [], []
    for text, out in items:
        t, c = redact(text)
        for k, v in c.items():
            rep.redactions[k] = rep.redactions.get(k, 0) + v
        texts.append(t)
        if out is None:
            outputs.append(None)
        else:
            o, c = redact(out)
            for k, v in c.items():
                rep.redactions[k] = rep.redactions.get(k, 0) + v
            outputs.append(o)
    mh = MinHasher(permutations, seed)
    sigs = [mh.signature(shingles(t)) for t in texts]
    clusters = dedupe(sigs, threshold, bands)
    rep.clusters = len(clusters)
    reps = [c.members[0] for c in clusters]
    size = {c.members[0]: len(c.members) for c in clusters}
    for n, i in enumerate(pick_varied(sigs, reps, count, seed), 1):
        rep.drafts.append(Draft(f"log-{n:04d}", texts[i], size[i], outputs[i]))
    return rep


def _safe(text: str) -> str:
    """Printable characters only: YAML refuses control characters even inside comments."""
    return "".join(c if c.isprintable() or c == "\n" else "?" for c in text)


def render_cases(rep: Report, prompt: str, model: str, source: str) -> str:
    """The case file text. Each case is dumped on its own and the notes are added
    from the structured data, so nothing in a request can pose as a note."""
    import yaml
    head = (
        f"# DRAFT cases from {_safe(source).replace(chr(10), ' ')}. Inputs were redacted by pattern matching only: read every one\n"
        "# before committing, and remove anything personal that was missed (names, addresses, ...).\n"
        "# Each case has a placeholder check (any non-empty reply); replace it with a real one.\n")
    top = yaml.safe_dump({"name": "from-logs", "model": model, "prompt": prompt}, sort_keys=False, allow_unicode=True, width=100)
    parts = [head + top + "cases:\n"]
    for d in rep.drafts:
        case = {"id": d.id, "vars": {"input": d.text}, "expect": [{"type": "regex", "pattern": "\\S"}]}
        first, _, rest = yaml.safe_dump([case], sort_keys=False, allow_unicode=True, width=100).partition("\n")
        notes = [f"  # seen {d.seen} time{'s' if d.seen != 1 else ''} in the log (near-identical requests counted)"]
        if d.logged_output is not None:
            notes += ["  # " + l for l in _safe("logged output (redacted): " + d.logged_output).replace("\r", "\n").splitlines()]
        parts.append("\n".join([first, *notes]) + "\n" + rest)
    return "".join(parts)
