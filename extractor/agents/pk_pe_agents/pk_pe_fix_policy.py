"""Deterministic acceptance policy for the fixes the verification model proposes.

Why this exists (2026-12-09, logs of the 2026-11-25 gpt-5.4 multi-agent run and the
27180885 rerun): the verify -> correct loop oscillated on 3 of 13 pk-summary papers and
rewrote correct cells on a fourth. Every flip was a judgement call, not a transcription
error: Pregnancy stage "Postpartum" -> "Trimester 3" -> "Late Pregnancy" (20118196),
Specimen Plasma <-> Urine on rows whose idx shifted after a "Missing row" insertion
(20118196), Analyte Fluoxetine <-> Norfluoxetine (12709723), Subject N 20 -> 22 and the
median 424.7 -> 497.2 (a subject's value) on 27180885. The loop only caught an exact
reversal at the same idx within the last two rounds, and the correction step applied
whatever was left.

Three rules, all checkable without a model:

1. **One change per cell.** The correction step records every cell it actually changed
   (a diff of the table before and after, keyed by row idx and column). A later fix to a
   recorded cell is *contested*: it is not applied, and the table ends `Unverified` with
   the contested cells listed, instead of flipping. Row insertions and removals are taken
   out of the loop (rule 3) so idx stays a stable key while it runs.
2. **A fix must be grounded in the source.** The expected value has to appear in the
   source table (a number as a whole token, text as a normalised substring). A value that
   is not printed anywhere ("Late Pregnancy") is a vocabulary preference and is rejected.
   In numeric columns the *current* value must also be absent from the source: when both
   the current and the expected number are printed, which one belongs to this row is the
   judgement the verifier gets wrong (424.7 vs 497.2), so the pipeline's choice stands.
   In convention columns (Drug name, Population, Pregnancy stage, Pediatric/Gestational age,
   Subject N, Parameter type) only filling a blank is allowed.
3. **Row insertions and removals are applied once, after the loop.** "Missing row" and
   "Extra idx" lines are collected and applied in a single correction pass when the loop
   has ended, so they cannot shift the indices of fixes in later rounds.

Everything the policy declines is reported in the step output and in the table's final
`explanation`, so a human can adjudicate the handful of contested cells.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from TabFuncFlow.utils.table_utils import markdown_to_dataframe

NULL_TOKENS = frozenset({"", "n/a", "na", "nan", "none", "n.a.", "null"})

# the value of these columns is a number copied from the source
NUMERIC_COLUMNS = frozenset(
    {
        "Parameter value",
        "Main value",
        "Variation value",
        "Lower bound",
        "Upper bound",
        "Lower limit",
        "High limit",
        "P value",
        "Time value",
    }
)
# the value of these columns is a curation decision (vocabulary, definition), not a copy.
# Drug name: parent drug vs metabolite (Bupropion vs TB on 27180885, Fluoxetine vs
# Norfluoxetine on 12709723) - both names are always printed, so the source check cannot
# separate them and the verifier flipped between them.
CONVENTION_COLUMNS = frozenset(
    {"Drug name", "Population", "Pregnancy stage", "Pediatric/Gestational age", "Subject N", "Parameter type"}
)

_CHANGE = re.compile(r'change\s+"([^"]*)"\s+to\s+"([^"]*)"')
_IDX_COL = re.compile(r'idx\s+(\d+)\s*,\s*Col\s+"([^"]*)"')
_MISSING = re.compile(r"^\s*Missing row\b", re.IGNORECASE)
_EXTRA = re.compile(r"^\s*Extra idx\s+(\d+)", re.IGNORECASE)
_NUMBER = re.compile(r"^\s*[<>≤≥]?\s*[+-]?\d+(?:\.\d+)?\s*$")
_SOURCE_NUMBER = re.compile(r"(?<![\d.])[+-]?\d+(?:\.\d+)?(?![\d.])")
_FOOTNOTE = re.compile(r"[*†‡§¶]")


@dataclass
class ParsedFix:
    line: str
    kind: str  # "cell" | "missing_row" | "extra_row" | "other"
    idx: int | None = None
    col: str | None = None
    from_value: str | None = None
    to_value: str | None = None

    @property
    def cell_key(self) -> str | None:
        return None if self.idx is None else cell_key(self.idx, self.col)


@dataclass
class FixDecision:
    accepted: list[str] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)  # (line, reason)
    contested: list[str] = field(default_factory=list)
    deferred_rows: list[str] = field(default_factory=list)

    @property
    def accepted_text(self) -> str:
        return "\n".join(self.accepted)


def cell_key(idx: int, col: str) -> str:
    return f"{idx}|{col}"


def parse_fix_lines(text: str | None) -> list[ParsedFix]:
    fixes = []
    for raw in (text or "").split("\n"):
        line = raw.strip()
        if not line:
            continue
        if _MISSING.match(line):
            fixes.append(ParsedFix(line, "missing_row"))
            continue
        m = _EXTRA.match(line)
        if m:
            fixes.append(ParsedFix(line, "extra_row", idx=int(m.group(1))))
            continue
        ic = _IDX_COL.search(line)
        ch = _CHANGE.search(line)
        if ic and ch:
            fixes.append(
                ParsedFix(line, "cell", idx=int(ic.group(1)), col=ic.group(2), from_value=ch.group(1), to_value=ch.group(2))
            )
            continue
        fixes.append(ParsedFix(line, "other"))
    return fixes


def _norm_text(s: str) -> str:
    s = _FOOTNOTE.sub("", str(s))
    s = s.replace("–", "-").replace("−", "-").replace("—", "-")
    s = re.sub(r"\s*([<>≤≥=:/])\s*", r"\1", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def is_null(value: str | None) -> bool:
    return value is None or _norm_text(value) in NULL_TOKENS


def is_number(value: str) -> bool:
    return bool(_NUMBER.match(_FOOTNOTE.sub("", value)))


class SourceIndex:
    """What is printed in the source table(s): its number tokens and its normalised text."""

    def __init__(self, source_text: str | None):
        text = source_text or ""
        self.text = _norm_text(text)
        self.numbers = {float(t) for t in _SOURCE_NUMBER.findall(_FOOTNOTE.sub("", text))}

    def contains(self, value: str | None) -> bool:
        if value is None:
            return False
        v = _FOOTNOTE.sub("", value).strip()
        if is_number(v):
            num = re.sub(r"^[<>≤≥]\s*", "", v)
            try:
                return float(num) in self.numbers
            except ValueError:
                return False
        n = _norm_text(v)
        return bool(n) and n in self.text


def decide_fixes(
    text: str | None,
    source_text: str | None,
    ledger: dict[str, list[list[str]]] | None,
) -> FixDecision:
    """Sort the verifier's fix lines into accepted / rejected / contested / deferred."""
    src = SourceIndex(source_text)
    ledger = ledger or {}
    d = FixDecision()
    for fix in parse_fix_lines(text):
        if fix.kind in ("missing_row", "extra_row"):
            if fix.line not in d.deferred_rows:
                d.deferred_rows.append(fix.line)
            continue
        if fix.kind != "cell":
            d.rejected.append((fix.line, "not in the 'idx N, Col \"name\": change \"a\" to \"b\"' format"))
            continue
        if fix.cell_key in ledger:
            d.contested.append(fix.line)
            continue
        frm, to = fix.from_value, fix.to_value
        to_null, frm_null = is_null(to), is_null(frm)
        to_in_src, frm_in_src = src.contains(to), src.contains(frm)

        if fix.col in CONVENTION_COLUMNS:
            if frm_null and not to_null and to_in_src:
                d.accepted.append(fix.line)
            elif to_null and not frm_null and not frm_in_src:
                d.accepted.append(fix.line)
            else:
                d.rejected.append(
                    (fix.line, f'"{fix.col}" is a curation decision, not a copied value; only a blank can be filled from the source')
                )
            continue

        if to_null:
            if frm_in_src:
                d.rejected.append((fix.line, f'current value "{frm}" is printed in the source'))
            else:
                d.accepted.append(fix.line)
            continue

        if not to_in_src:
            d.rejected.append((fix.line, f'expected value "{to}" is not printed in the source'))
            continue

        if fix.col in NUMERIC_COLUMNS and frm_in_src and is_number(frm or ""):
            d.rejected.append(
                (fix.line, f'both "{frm}" and "{to}" are printed in the source; which belongs to this row is a judgement, the pipeline value stands')
            )
            continue

        d.accepted.append(fix.line)
    return d


def cell_diff(before_md: str, after_md: str) -> list[tuple[int, str, str, str]] | None:
    """(idx, col, before, after) for every changed cell; None when the shapes differ."""
    try:
        a = markdown_to_dataframe(before_md)
        b = markdown_to_dataframe(after_md)
    except Exception:
        return None
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return None
    changes = []
    for col in a.columns:
        av, bv = a[col].astype(str).tolist(), b[col].astype(str).tolist()
        for i, (x, y) in enumerate(zip(av, bv)):
            if x.strip() != y.strip():
                changes.append((i, col, x.strip(), y.strip()))
    return changes


def update_ledger(ledger: dict[str, list[list[str]]] | None, changes: list[tuple[int, str, str, str]]) -> dict:
    ledger = dict(ledger or {})
    for idx, col, frm, to in changes:
        ledger.setdefault(cell_key(idx, col), []).append([frm, to])
    return ledger


def describe_ledger(ledger: dict[str, list[list[str]]] | None) -> str:
    if not ledger:
        return "None"
    lines = []
    for key, changes in ledger.items():
        idx, col = key.split("|", 1)
        hist = " -> ".join([f'"{changes[0][0]}"'] + [f'"{c[1]}"' for c in changes])
        lines.append(f'idx {idx}, Col "{col}": {hist} (final)')
    return "\n".join(lines)


def describe_rejected(rejected: list[tuple[str, str]] | None) -> str:
    if not rejected:
        return "None"
    return "\n".join(f"{line}  [declined: {reason}]" for line, reason in rejected)
