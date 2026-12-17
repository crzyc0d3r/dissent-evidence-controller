"""Separate bare references from facts and compare facts with prior turns."""

from collections import Counter
from collections.abc import Callable, Mapping
from math import isfinite, sqrt
import re

Vector = Mapping[str, float]
Encoder = Callable[[str], Vector]

_REFERENCE = re.compile(
    r"(?:(?:see|as per|according to|i agree with|refer to|following)\s+)?"
    r"(?:(?:agent|speaker|participant)\s+[\w-]+(?:['’]s)?"
    r"(?:\s+(?:reasoning|answer|argument|evidence|claim|response))?"
    r"|(?:citation|evidence|ref|source)\s*[:#]?\s*[\w-]+"
    r"|\[[\w-]+\]|https?://\S+)[\s.!]*", re.I
)


def bag_of_words(text: str) -> Vector:
    return Counter(re.findall(r"\w+", text.casefold()))


def cosine(left: Vector, right: Vector) -> float:
    if bool in map(type, left.values()) or bool in map(type, right.values()):
        raise ValueError("vector weights must be finite real numbers")
    dot = sum(x * right.get(key, 0.0) for key, x in left.items())
    norm = sqrt(sum(x * x for x in left.values()) * sum(x * x for x in right.values()))
    if norm == 0.0 or not isfinite(norm):
        raise ValueError("vectors must have finite nonzero norms")
    return max(-1.0, min(1.0, dot / norm))


class EvidencePool:
    def __init__(self, tau: float, encoder: Encoder = bag_of_words):
        if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not -1 <= tau <= 1:
            raise ValueError("tau must be between -1 and 1")
        if not callable(encoder):
            raise ValueError("encoder must be callable")
        self.tau = tau
        self.encode = encoder
        self.sources: dict[str, str] = {}
        self.vectors: dict[str, Vector] = {}

    def observe(self, items: object) -> list[dict]:
        """Commit only after validating IDs and scoring against a fixed prior pool."""
        sources, additions, trace = {}, {}, []
        for item in items if isinstance(items, list) else [None]:
            key = item.get("id") if isinstance(item, dict) else None
            text = item.get("text") if isinstance(item, dict) else None
            if not isinstance(key, str) or not key.strip() or not isinstance(text, str):
                trace.append({"status": "malformed"})
                continue
            key, text = key.strip(), " ".join(text.split())
            if key in self.sources or key in sources:
                raise ValueError(f"duplicate evidence id {key!r}")
            record = {"id": key, "similarity": None}
            trace.append(record)
            if not re.search(r"\w", text):
                record["status"] = "malformed"
                continue
            if _REFERENCE.fullmatch(text) or text in self.sources:
                record["status"] = "reference"
                continue
            sources[key] = text
            if text in self.vectors or text in additions:
                record.update(status="repeat", similarity=1.0)
                continue
            encoded = self.encode(text)
            if not isinstance(encoded, Mapping):
                raise ValueError(f"invalid encoding for {key!r}")
            vector = dict(encoded)
            if (
                not vector
                or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v)
                    for v in vector.values()
                )
                or not any(vector.values())
            ):
                raise ValueError(f"invalid encoding for {key!r}")
            score = max((cosine(vector, old) for old in self.vectors.values()), default=None)
            record["similarity"] = score
            if score is None or score < self.tau:
                additions[text] = vector
                record["status"] = "novel"
            else:
                record["status"] = "repeat"
        self.sources.update(sources)
        self.vectors.update(additions)
        return trace
