"""Straight-through or review? Per-field confidence + business rules decide.

A document goes straight through (no human touch) only if every extracted field's confidence
is at least the cut-off AND every rule passes. Otherwise it waits for a person, with the
low-confidence fields and the rule-breaking fields highlighted.

The cut-off is chosen on dev: the lowest value at which the fields above it are >= 98% right.
"""

from collections import Counter
from dataclasses import dataclass, field

from docx_extract.rules import Violation, check_invoice, check_receipt, three_way_match


def leaves(d, path: str = "") -> list[tuple[str, str]]:
    """("menu.0.nm", "TEA") for every leaf value."""
    if isinstance(d, dict):
        return [x for k, v in d.items() for x in leaves(v, f"{path}.{k}" if path else k)]
    if isinstance(d, list):
        return [x for i, v in enumerate(d) for x in leaves(v, f"{path}.{i}")]
    return [(path, d)]


def key_of(path: str) -> str:
    """Drop list indices: "menu.0.nm" -> "menu.nm" (how Donut's F1 matches fields)."""
    return ".".join(p for p in path.split(".") if not p.isdigit())


def field_correctness(pred: dict, gold: dict) -> list[tuple[str, bool]]:
    """Each predicted field, right or wrong: right if the same (key, value) pair exists in the
    gold label and has not been used by an earlier predicted field (Donut-style matching)."""
    pool = Counter((key_of(p), str(v)) for p, v in leaves(gold))
    out = []
    for p, v in leaves(pred):
        k = (key_of(p), str(v))
        ok = pool[k] > 0
        if ok:
            pool[k] -= 1
        out.append((p, ok))
    return out


def choose_cutoff(fields: list[tuple[float, bool]], target: float = 0.98) -> float:
    """Lowest confidence cut-off at which the accepted fields are at least `target` right."""
    best = 1.01
    for t in sorted({c for c, _ in fields}, reverse=True):
        kept = [ok for c, ok in fields if c >= t]
        if kept and sum(kept) / len(kept) >= target:
            best = t
    return best


@dataclass
class Decision:
    straight_through: bool
    low_confidence: list[str] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)

    def flagged_fields(self) -> list[str]:
        return sorted(set(self.low_confidence) | {f for v in self.violations for f in v.fields})


def decide(
    doc_type: str,
    pred: dict,
    confidence: dict[str, float],
    cutoff: float,
    po: dict | None = None,
    grn: dict | None = None,
    use_rules: bool = True,
) -> Decision:
    low = [p for p, _ in leaves(pred) if confidence.get(p, 0.0) < cutoff]
    violations: list[Violation] = []
    if use_rules:
        if doc_type == "receipt":
            violations = check_receipt(pred)
        else:
            violations = check_invoice(pred)
            if po and grn:
                violations += three_way_match(pred, po, grn)
    if not pred:  # nothing extracted (e.g. the reply was cut off) is never straight-through
        return Decision(False, ["(empty)"], violations)
    return Decision(not low and not violations, low, violations)
