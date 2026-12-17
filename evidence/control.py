"""Replay a bounded series of speaker turns and return an auditable decision."""

from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import islice

from .novelty import Encoder, EvidencePool, bag_of_words


def leaders(counts: Counter) -> list[str]:
    high = max(counts.values(), default=0)
    return sorted(name for name, count in counts.items() if count == high)


def label(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def monitor(turns: Iterable[dict], *, tau: float = 0.8, patience: int = 2,
            cap: int = 30, encoder: Encoder = bag_of_words) -> dict:
    if isinstance(turns, (str, bytes, bytearray, Mapping)) or not isinstance(turns, Iterable):
        raise ValueError("turns must be an iterable of turn objects")
    if any(type(n) is not int or n < 1 for n in (patience, cap)):
        raise ValueError("patience and cap must be positive integers")
    pool = EvidencePool(tau, encoder)
    ids, latest, votes, trace = set(), {}, Counter(), []
    streak = 0
    reason = "exhausted"
    for turn in islice(turns, cap):
        if not isinstance(turn, dict):
            raise ValueError("expected a turn object")
        tid, agent, answer = map(label, (turn.get("id"), turn.get("agent"), turn.get("answer")))
        if tid is None or agent is None or tid in ids:
            raise ValueError("each turn needs a unique id and an agent")
        ids.add(tid)
        visible = turn.get("visible", list(latest))
        if not isinstance(visible, list) or not all(label(v) for v in visible):
            raise ValueError("visible must list peer names")
        peers = {v: latest[v] for v in sorted({v.strip() for v in visible})
                 if v != agent and v in latest}
        counts = Counter(peers.values())
        top = leaders(counts)
        majority = top[0] if top and counts[top[0]] * 2 > len(peers) else None
        previous = latest.get(agent)
        change = None
        if majority and previous and answer and previous != answer:
            change = "assimilation" if answer == majority else "isolation"

        refs = turn.get("citations", [])
        citations = {k: pool.sources.get(k) for k in map(label, refs) if k} if isinstance(refs, list) else {}
        facts = pool.observe(turn.get("evidence", []))
        novel = any(f["status"] == "novel" for f in facts)
        streak = 0 if novel else streak + 1
        trace.append(dict(id=tid, agent=agent, answer=answer, previous=previous,
                          peers=peers, majority=majority, change=change, citations=citations,
                          evidence=facts, streak=streak, counted=bool(answer and streak < patience)))
        if streak >= patience:
            reason = "collapse"
            break
        if answer:
            votes[answer] += 1
            latest[agent] = answer
    else:
        if len(trace) == cap:
            reason = "cap"
    winners = leaders(votes)
    return dict(stop=reason, votes=dict(votes), answer=winners[0] if len(winners) == 1 else None,
                tied=winners if len(winners) > 1 else [], facts=list(pool.vectors), trace=trace)
