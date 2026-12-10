"""Abbreviation index: find every "full term (ABBR)" definition in a document.

Two complementary passes are combined:

1. LLM pass: the open-source model reads the whole article chunk by chunk and
   lists every abbreviation defined in each chunk. It catches definitions written
   in unusual ways, e.g. "ABBR (full term)" or "ABBR, which stands for ...".
2. Rule-based pass: the Schwartz & Hearst (2003) algorithm, a standard
   method for finding abbreviation definitions in scientific text, matches
   "long form (SHORT FORM)" patterns letter by letter.

Every LLM answer is checked against the source text. A pair is kept only if
both the abbreviation and the full term actually occur in the article, which
prevents made-up expansions.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Callable

# ---------------------------------------------------------------------------
# Text normalisation helpers
# ---------------------------------------------------------------------------
_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}


def prepare_text(text: str) -> str:
    """Undo common PDF artefacts: ligatures, hyphenated line breaks, hard wraps."""
    for k, v in _LIGATURES.items():
        text = text.replace(k, v)
    text = text.replace("­", "")                      # soft hyphen
    text = re.sub(r"(\w)-\s*\n\s*([a-z])", r"\1\2", text)  # "organ-\nization"
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)            # join wrapped lines
    return re.sub(r"\s+", " ", text).strip()


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


# ---------------------------------------------------------------------------
# Rule-based pass: Schwartz & Hearst (2003)
# ---------------------------------------------------------------------------
_PAREN = re.compile(r"\(([^()]{1,20})\)")
_NOT_ABBR = {"i.e", "e.g", "ie", "eg", "cf", "etc", "et al", "see", "ibid", "vs", "n", "p"}


def _valid_short(sf: str) -> bool:
    if not (2 <= len(sf) <= 12) or len(sf.split()) > 2:
        return False
    if not sf[0].isalnum() or not any(c.isalpha() for c in sf):
        return False
    if not any(c.isupper() for c in sf):           # abbreviations carry a capital
        return False
    if sf.lower().rstrip(".") in _NOT_ABBR or re.fullmatch(r"[A-Z][a-z]+", sf):
        return False                               # skip ordinary words like "(Table)"
    if re.search(r"\d{4}", sf):                    # years in citations
        return False
    if any(re.fullmatch(r"[A-Z][a-z]{2,}", w) for w in sf.split()):
        return False                               # names like "(P. Sadorsky)"
    return True


def _best_long_form(sf: str, lf: str) -> str | None:
    """Schwartz-Hearst matching: walk the short form backwards through the long form."""
    s, l = len(sf) - 1, len(lf) - 1
    while s >= 0:
        c = sf[s].lower()
        if not c.isalnum():
            s -= 1
            continue
        while l >= 0 and (lf[l].lower() != c or (s == 0 and l > 0 and lf[l - 1].isalnum())):
            l -= 1
        if l < 0:
            return None
        l -= 1
        s -= 1
    start = lf.rfind(" ", 0, l + 1) + 1
    result = lf[start:].strip()
    if len(result) <= len(sf) or len(result.split()) > len(sf) * 2 + 2:
        return None
    return result


def rule_based(text: str) -> list[tuple[str, str]]:
    pairs = []
    for m in _PAREN.finditer(text):
        sf = m.group(1).strip()
        sf = re.split(r"[;,]\s", sf)[0].strip()   # "(WDC; see below)" -> "WDC"
        sf = re.sub(r"[’']s?$", "", sf)            # "(SEC’s)" -> "SEC"
        trailing = None
        parts = sf.split()
        if len(parts) == 2 and parts[1].islower():  # "(IPC codes)" -> "IPC"
            sf, trailing = parts[0], parts[1]
        if not _valid_short(sf):
            continue
        before = text[max(0, m.start() - 200) : m.start()]
        before = re.split(r"[.;:!?\(\)\[\]]\s", before)[-1]   # stay in this clause
        words = before.split()
        n = min(len(sf) + 5, len(sf) * 2)
        lf = _best_long_form(sf, " ".join(words[-n:]))
        if lf and "@" not in lf:
            lf = re.sub(r"[’']s$", "", lf)       # "Commission’s" -> "Commission"
            if trailing and lf.lower().endswith(" " + trailing):
                lf = lf[: -len(trailing) - 1]    # "... Classification codes" -> "... Classification"
            pairs.append((sf, lf))
    return pairs


# ---------------------------------------------------------------------------
# LLM pass
# ---------------------------------------------------------------------------
LLM_SYSTEM = (
    "You extract abbreviation definitions from scientific articles. "
    "An abbreviation is defined when the text gives a full term together with its "
    "short form, usually written as 'full term (ABBR)'. "
    "Return ONLY JSON of the form "
    '{"abbreviations": [{"abbr": "WDC", "term": "weighted degree centrality"}]}. '
    "Copy the full term exactly as written in the text. Include only abbreviations "
    "that are defined in the given text. Do not include citations, equation numbers, "
    "chemical formulas or variable symbols that have no written-out term. "
    'If there are none, return {"abbreviations": []}.'
)


def _parse_llm_json(raw: str) -> list[tuple[str, str]]:
    m = re.search(r"\{.*\}|\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    items = data.get("abbreviations", []) if isinstance(data, dict) else data
    out = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict):
            a, t = str(it.get("abbr", "")).strip(), str(it.get("term", "")).strip()
            if a and t:
                out.append((a, t))
    return out


def llm_pass(
    chunks: list[str],
    ask: Callable[[list[dict]], str],
    progress: Callable[[int, int], None] | None = None,
) -> list[tuple[str, str]]:
    pairs = []
    for i, chunk in enumerate(chunks, 1):
        msgs = [
            {"role": "system", "content": LLM_SYSTEM},
            {"role": "user", "content": f"Text:\n{chunk}"},
        ]
        try:
            pairs += _parse_llm_json(ask(msgs))
        except Exception:
            pass  # one failed chunk shouldn't sink the whole index
        if progress:
            progress(i, len(chunks))
    return pairs


def _plausible(abbr: str, term: str) -> bool:
    """Reject variable symbols, table labels and expansions that don't fit the letters."""
    letters = [c.lower() for c in abbr if c.isalnum()]
    if sum(c.isalpha() for c in abbr) < 2 or not any(c.isupper() for c in abbr):
        return False                               # "E", "p*": math symbols, not abbreviations
    words = term.split()
    if len(words) > max(6, 2 * len(letters) + 2):
        return False                               # a description, not an expansion
    initials = Counter(w[0].lower() for w in re.split(r"[\s\-–—/]+", term) if w)
    hits = sum(min(n, initials[c]) for c, n in Counter(letters).items())
    return hits * 2 >= len(letters)               # "technology sector" can't be TMT


def _grounded(abbr: str, term: str, norm_text: str, raw_text: str) -> bool:
    """Keep an LLM pair only if both parts appear in the article."""
    spaced = r"\s?".join(re.escape(c) for c in abbr)   # PDFs sometimes split "VAR" as "V AR"
    if not re.search(r"(?<![A-Za-z0-9])" + spaced + r"(?![A-Za-z0-9])", raw_text):
        return False
    return bool(_norm(term)) and _norm(term) in norm_text and _norm(term) != _norm(abbr)


# ---------------------------------------------------------------------------
# Merge, clean, format
# ---------------------------------------------------------------------------
def _singular(abbr: str, term: str) -> tuple[str, str]:
    """PRIs -> PRI, 'public research institutes' -> 'public research institute'."""
    if len(abbr) >= 3 and abbr.endswith("s") and abbr[:-1].isupper():
        abbr = abbr[:-1]
        words = term.split()
        last = words[-1]
        if last.endswith("ies") and len(last) > 4:
            words[-1] = last[:-3] + "y"
        elif last.endswith("s") and not last.endswith("ss"):
            words[-1] = last[:-1]
        term = " ".join(words)
    return abbr, term


def _tidy_term(term: str, text: str = "") -> str:
    term = re.sub(r"\s+", " ", term).strip(" ,;:-\"'“”")
    term = re.sub(r"^(the|a|an|and|of|our|its|their|this|these)\s+", "", term, flags=re.I)
    term = re.sub(r"^\S+[’']s\s+(?=\S+\s+\S+)", "", term)   # "China’s State ..." -> "State ..."
    words = term.split()
    # Lower-case a sentence-initial capital ("Age of organization" -> "age of
    # organization") only when the article also writes the term in lower case;
    # otherwise it's a proper name ("London Interbank ...", "Lagrange multiplier").
    proper_name = any(w[0].isupper() for w in words[1:])   # "Securities and Exchange Commission"
    if words and not proper_name and re.fullmatch(r"[A-Z][a-z]+", words[0]):
        if not text or re.search(r"\b" + re.escape(words[0].lower()) + r"\b", text):
            words[0] = words[0].lower()
    return " ".join(words)


def build_index(
    text: str,
    chunks: list[str] | None = None,
    ask: Callable[[list[dict]], str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[tuple[str, str, str]]:
    """Return sorted (abbr, term, source) rows; source is 'LLM', 'rule' or 'both'."""
    flat = prepare_text(text)
    norm_text = " " + _norm(flat) + " "

    llm_pairs = []
    if ask is not None:
        llm_pairs = [
            p for p in llm_pass(chunks or [flat], ask, progress)
            if _plausible(p[0], p[1]) and _grounded(p[0], p[1], norm_text, flat)
        ]
    rule_pairs = rule_based(flat)

    found: dict[str, dict] = defaultdict(lambda: {"terms": Counter(), "src": set()})
    for src, pairs in (("LLM", llm_pairs), ("rule", rule_pairs)):
        for a, t in pairs:
            a, t = _singular(a.strip(), _tidy_term(t, flat))
            if not t:
                continue
            found[a]["terms"][t] += 1
            found[a]["src"].add(src)

    # Merge PDF spacing artefacts ("V AR") into the unspaced form the LLM gave ("VAR").
    for a in [k for k in found if " " in k]:
        joined = a.replace(" ", "")
        head, _, tail = a.partition(" ")
        if tail.islower() and head in found:      # "IPC codes" duplicates "IPC"
            del found[a]
            continue
        if joined in found:
            found[joined]["terms"].update(found[a]["terms"])
            found[joined]["src"] |= found[a]["src"]
            del found[a]

    rows = []
    for a, info in found.items():
        # Most common wording wins; on ties prefer the tightest one
        # ("London Interbank offer rate" over "six-month London Interbank offer rate").
        best = max(info["terms"].values())
        tied = sorted((t for t, n in info["terms"].items() if n == best), key=len)
        term = tied[0]
        for longer in tied[1:]:                    # keep a capitalised name prefix:
            prefix = longer[: -len(term)].strip()  # "National" + "Natural Science ..."
            if longer.endswith(" " + term) and prefix[:1].isupper():
                term = longer
        src = "both" if len(info["src"]) == 2 else next(iter(info["src"]))
        rows.append((a, term, src))
    return sorted(rows, key=lambda r: r[0].lower())


def format_index(rows, title: str | None = None) -> str:
    lines = [f"Abbreviation index: {title}", ""] if title else []
    lines += [f"• {a}: {t}" for a, t, _ in rows]
    return "\n".join(lines)
