"""Encoder and (tau, patience) threshold calibrator for compliance fact-checking."""

from __future__ import annotations

import copy
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Any

from evidence import monitor
from evidence.novelty import Encoder, EvidencePool, Vector, bag_of_words

from ._validation import (
    copy_turns,
    materialize_items,
    require_callable,
    require_float,
    require_int,
    require_non_empty_str,
)

SLUG = "novelty_threshold_calibration"
TITLE = "Encoder & Threshold Calibration for Compliance Fact-Checking"
SUMMARY = (
    "Calibrates novelty threshold tau, patience, and a negation-aware canonical "
    "encoder against labeled multi-agent compliance transcripts."
)

DEFAULT_SYNONYMS: Mapping[str, str] = MappingProxyType(
    {
        "adoption": "usability",
        "assessment": "test",
        "auth": "authentication",
        "automatic": "automated",
        "certs": "certificates",
        "confirmed": "verified",
        "cycling": "rotation",
        "data": "records",
        "entries": "records",
        "eu": "european",
        "finished": "completed",
        "hosts": "servers",
        "log": "trail",
        "mandated": "enforced",
        "minimal": "low",
        "noted": "reported",
        "passed": "verified",
        "passkeys": "keys",
        "pentest": "penetration",
        "planned": "scheduled",
        "retention": "storage",
        "review": "audit",
        "rule": "policy",
        "signins": "logins",
        "signup": "enrollment",
        "stores": "retains",
        "study": "survey",
        "successfully": "cleanly",
        "testing": "test",
        "tokens": "codes",
        "unsuccessful": "failed",
        "valid": "verified",
        "verification": "checks",
    }
)

_STOPWORDS = frozenset(
    {
        "a",
        "across",
        "an",
        "and",
        "are",
        "at",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "in",
        "inside",
        "is",
        "it",
        "of",
        "on",
        "our",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)

_NEGATION_CUES = frozenset(
    {
        "aren't",
        "arent",
        "can't",
        "cannot",
        "cant",
        "couldn't",
        "couldnt",
        "didn't",
        "didnt",
        "doesn't",
        "doesnt",
        "don't",
        "dont",
        "hadn't",
        "hadnt",
        "hasn't",
        "hasnt",
        "haven't",
        "havent",
        "isn't",
        "isnt",
        "mustn't",
        "mustnt",
        "neither",
        "never",
        "no",
        "none",
        "not",
        "shouldn't",
        "shouldnt",
        "wasn't",
        "wasnt",
        "weren't",
        "werent",
        "without",
        "won't",
        "wont",
        "wouldn't",
        "wouldnt",
    }
)

_TOKEN_RE = re.compile(r"\w+(?:'\w+)?")
_VALID_EXPECTED_STATUSES = frozenset({"novel", "repeat", "reference", "malformed"})
_VALID_STOP_REASONS = frozenset({"collapse", "cap", "exhausted"})


def make_canonical_encoder(
    synonyms: Mapping[str, str] | None = None,
    *,
    negation_window: int = 3,
) -> Callable[[str], Vector]:
    """Build a deterministic negation-aware canonical bigram encoder.

    Addresses two known bag-of-words limitations:
    1. Polarity reversals (including contractions such as 'isn't' / 'doesn't')
       emit negated features over ``negation_window`` tokens so contradictions
       remain novel across unseen vocabulary without requiring lexicon entries.
    2. Domain synonym paraphrases map to shared canonical lemmas using the
       supplied domain lexicon (``DEFAULT_SYNONYMS`` by default) so in-lexicon
       restated claims exceed ``tau`` and are rejected as repeats.
    """
    window = require_int(negation_window, "negation_window", min_value=0, max_value=10)
    syn_source = DEFAULT_SYNONYMS if synonyms is None else synonyms
    if not isinstance(syn_source, Mapping):
        raise ValueError("synonyms must be a mapping of str -> str")

    raw_syn: dict[str, str] = {}
    for k, v in syn_source.items():
        src = require_non_empty_str(k, "synonym key").casefold()
        if src in raw_syn:
            raise ValueError(f"duplicate normalized synonym key {src!r}")
        dst = require_non_empty_str(v, f"synonyms[{k!r}]").casefold()
        raw_syn[src] = dst
    canonical_map = {k: raw_syn.get(v, v) for k, v in raw_syn.items()}

    def _encode(text: str) -> Vector:
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        normalized = text.replace("\u2019", "'").casefold()
        tokens = _TOKEN_RE.findall(normalized)
        if not tokens:
            return dict(bag_of_words(text))

        scoped_tokens: list[str] = []
        weights: Counter[str] = Counter()
        neg_remaining = 0

        for tok in tokens:
            if tok in _NEGATION_CUES:
                neg_remaining = window
                weights["cue:neg"] += 2.0
                continue
            if tok in _STOPWORDS:
                continue
            lemma = canonical_map.get(tok, tok)
            if neg_remaining > 0:
                scoped = f"neg:{lemma}"
                weights[scoped] += 2.25
                neg_remaining -= 1
            else:
                scoped = f"pos:{lemma}"
                weights[scoped] += 1.5
            scoped_tokens.append(scoped)

        for left, right in zip(scoped_tokens, scoped_tokens[1:]):
            weights[f"bi:{left}|{right}"] += 1.0

        if not weights:
            return dict(bag_of_words(text))
        return dict(weights)

    return _encode


def evaluate_evidence_stream(
    labeled_items: Iterable[Mapping[str, Any]],
    *,
    tau: float = 0.75,
    encoder: Encoder = bag_of_words,
) -> dict[str, Any]:
    """Score an EvidencePool against a ground-truth labeled evidence stream."""
    raw_items = materialize_items(labeled_items, "labeled_items", allow_empty=False)
    tau_val = require_float(tau, "tau", min_value=-1.0, max_value=1.0)
    require_callable(encoder, "encoder")

    validated: list[tuple[dict[str, Any], str, str]] = []
    for idx, entry in enumerate(raw_items):
        if not isinstance(entry, Mapping):
            raise ValueError(f"labeled_items[{idx}] must be a mapping")
        expected_status = require_non_empty_str(
            entry.get("expected_status"),
            f"labeled_items[{idx}].expected_status",
        )
        if expected_status not in _VALID_EXPECTED_STATUSES:
            raise ValueError(
                f"labeled_items[{idx}].expected_status must be one of "
                f"{sorted(_VALID_EXPECTED_STATUSES)}"
            )
        category = (
            require_non_empty_str(entry.get("category"), f"labeled_items[{idx}].category")
            if entry.get("category") is not None
            else "general"
        )
        payload: dict[str, Any] = {}
        if "id" in entry:
            payload["id"] = copy.deepcopy(entry["id"])
        if "text" in entry:
            payload["text"] = copy.deepcopy(entry["text"])
        validated.append((payload, expected_status, category))

    pool = EvidencePool(tau_val, encoder)
    tp = fp = tn = fn = 0
    exact_matches = 0
    neg_total = neg_detected = 0
    para_total = para_rejected = 0
    details: list[dict[str, Any]] = []

    for payload, expected_status, category in validated:
        observed = pool.observe([payload])[0]
        actual_status = observed["status"]
        if actual_status == expected_status:
            exact_matches += 1
        exp_novel = expected_status == "novel"
        act_novel = actual_status == "novel"
        if exp_novel and act_novel:
            tp += 1
        elif not exp_novel and act_novel:
            fp += 1
        elif not exp_novel and not act_novel:
            tn += 1
        else:
            fn += 1

        if category == "negation_reversal":
            neg_total += 1
            if actual_status == "novel":
                neg_detected += 1
        elif category == "synonym_paraphrase":
            para_total += 1
            if actual_status == "repeat":
                para_rejected += 1

        details.append(
            {
                "id": observed.get("id"),
                "category": category,
                "expected_status": expected_status,
                "actual_status": actual_status,
                "similarity": observed.get("similarity"),
                "matched": actual_status == expected_status,
            }
        )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "tau": tau_val,
        "total_items": len(validated),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "status_accuracy": round(exact_matches / len(validated), 4),
        "negation_recall": round(neg_detected / neg_total, 4) if neg_total else None,
        "paraphrase_rejection_rate": (
            round(para_rejected / para_total, 4) if para_total else None
        ),
        "accepted_pool_size": len(pool.vectors),
        "details": details,
    }


def build_compliance_calibration_suite(
    *,
    seed: int = 42,
    extra_paraphrase_pairs: int = 0,
) -> dict[str, Any]:
    """Build a deterministic labeled compliance evidence stream and debate suite."""
    require_int(seed, "seed")
    require_int(extra_paraphrase_pairs, "extra_paraphrase_pairs", min_value=0, max_value=100)
    rng = random.Random(seed)

    labeled_stream: list[dict[str, Any]] = [
        {
            "id": "f-enc-pos",
            "text": "Backup encryption at rest is enabled across customer storage buckets",
            "expected_status": "novel",
            "category": "base_fact",
        },
        {
            "id": "f-enc-neg",
            "text": "Backup encryption at rest isn't enabled across customer storage buckets",
            "expected_status": "novel",
            "category": "negation_reversal",
        },
        {
            "id": "f-res-pos",
            "text": "Vendor stores European payroll records inside Frankfurt regional servers",
            "expected_status": "novel",
            "category": "base_fact",
        },
        {
            "id": "f-res-neg",
            "text": "Vendor does not store European payroll records inside Frankfurt regional servers",
            "expected_status": "novel",
            "category": "negation_reversal",
        },
        {
            "id": "f-mfa-pos",
            "text": "Hardware security keys are enforced for production admin logins",
            "expected_status": "novel",
            "category": "base_fact",
        },
        {
            "id": "f-mfa-followup",
            "text": "Hardware security keys are enforced for staging contractor logins with short TTL",
            "expected_status": "novel",
            "category": "domain_followup",
        },
        {
            "id": "f-mfa-neg",
            "text": "Hardware security keys are not enforced for production admin logins",
            "expected_status": "novel",
            "category": "negation_reversal",
        },
        {
            "id": "f-pci-pos",
            "text": "Automated key rotation completed cleanly for payment gateway certificates",
            "expected_status": "novel",
            "category": "base_fact",
        },
        {
            "id": "f-pci-neg",
            "text": "Automated key rotation did not complete cleanly for payment gateway certificates",
            "expected_status": "novel",
            "category": "negation_reversal",
        },
        {
            "id": "f-pen-base",
            "text": "Quarterly penetration test failed authentication checks on billing portal",
            "expected_status": "novel",
            "category": "base_fact",
        },
        {
            "id": "f-pen-para",
            "text": "Quarterly pentest unsuccessful on auth verification for billing portal",
            "expected_status": "repeat",
            "category": "synonym_paraphrase",
        },
        {
            "id": "f-log-base",
            "text": "Audit log retention policy verified at seven years for ledger entries",
            "expected_status": "novel",
            "category": "base_fact",
        },
        {
            "id": "f-log-para",
            "text": "Review trail storage rule confirmed at seven years for ledger records",
            "expected_status": "repeat",
            "category": "synonym_paraphrase",
        },
        {
            "id": "f-mfa-para",
            "text": "Hardware security passkeys mandated for production admin signins",
            "expected_status": "repeat",
            "category": "synonym_paraphrase",
        },
        {
            "id": "f-pci-para",
            "text": "Automatic key cycling completed successfully for payment gateway certs",
            "expected_status": "repeat",
            "category": "synonym_paraphrase",
        },
        {
            "id": "f-res-para",
            "text": "Vendor retains EU payroll data inside Frankfurt regional hosts",
            "expected_status": "repeat",
            "category": "synonym_paraphrase",
        },
        {
            "id": "f-ref-1",
            "text": "See Agent compliance-1's reasoning.",
            "expected_status": "reference",
            "category": "bare_reference",
        },
        {
            "id": "f-ref-2",
            "text": "[f-enc-pos]",
            "expected_status": "reference",
            "category": "bare_reference",
        },
        {
            "id": "f-mal-1",
            "text": "   ---   ",
            "expected_status": "malformed",
            "category": "malformed",
        },
    ]

    extra_templates = (
        (
            "Quarterly penetration test failed authentication checks on {scope}",
            "Quarterly pentest unsuccessful on auth verification for {scope}",
        ),
        (
            "Audit log retention policy verified for {scope}",
            "Review trail storage rule confirmed for {scope}",
        ),
        (
            "Hardware security keys enforced for admin logins on {scope}",
            "Hardware security passkeys mandated for admin signins on {scope}",
        ),
        (
            "Scheduled credential rotation finished cleanly for API certificates on {scope}",
            "Planned credential cycling completed successfully for API certs on {scope}",
        ),
        (
            "Vendor stores European records inside regional cluster servers for {scope}",
            "Vendor retains EU data inside regional cluster hosts for {scope}",
        ),
    )
    extra_services = (
        "payments", "clearing", "escrow", "kyc", "sanctions", "onboarding",
        "payroll", "taxation", "invoicing", "remittance", "treasury", "custody",
        "brokerage", "underwriting", "claims", "actuarial", "fulfillment",
        "shipping", "customs", "warehouse", "procurement", "supplier",
        "catalog", "search", "notifications", "webhooks", "analytics",
        "reporting", "governance", "disputes", "settlement", "reconciliation",
    )
    for idx in range(extra_paraphrase_pairs):
        base_tpl, para_tpl = extra_templates[idx % len(extra_templates)]
        svc = extra_services[idx % len(extra_services)]
        nonce = rng.randint(100, 999)
        scope = (
            f"{svc} zone{idx + 1} cluster{idx + 1} ctrl{idx + 1} "
            f"env{idx + 1} tag{nonce}"
        )
        labeled_stream.append(
            {
                "id": f"f-ext-base-{idx + 1}",
                "text": base_tpl.format(scope=scope),
                "expected_status": "novel",
                "category": "base_fact",
            }
        )
        labeled_stream.append(
            {
                "id": f"f-ext-para-{idx + 1}",
                "text": para_tpl.format(scope=scope),
                "expected_status": "repeat",
                "category": "synonym_paraphrase",
            }
        )

    scenarios: list[dict[str, Any]] = [
        {
            "id": "soc2_backup_encryption",
            "expected_answer": "non_compliant",
            "expected_stop": "collapse",
            "turns": [
                {
                    "id": "s1-1",
                    "agent": "auditor-a",
                    "answer": "compliant",
                    "evidence": [
                        {
                            "id": "s1-e1",
                            "text": "Backup encryption at rest is enabled across customer storage buckets",
                        }
                    ],
                },
                {
                    "id": "s1-2",
                    "agent": "auditor-b",
                    "answer": "compliant",
                    "citations": ["s1-e1"],
                    "evidence": [],
                },
                {
                    "id": "s1-3",
                    "agent": "auditor-c",
                    "answer": "non_compliant",
                    "citations": ["s1-e1"],
                    "evidence": [
                        {
                            "id": "s1-e2",
                            "text": "Backup encryption at rest is not enabled across customer storage buckets",
                        }
                    ],
                },
                {
                    "id": "s1-4",
                    "agent": "auditor-a",
                    "answer": "non_compliant",
                    "citations": ["s1-e2"],
                    "evidence": [
                        {
                            "id": "s1-e3",
                            "text": "KMS audit trail shows null cipher key on archive snapshot bucket",
                        }
                    ],
                },
                {
                    "id": "s1-5",
                    "agent": "auditor-b",
                    "answer": "non_compliant",
                    "citations": ["s1-e3"],
                    "evidence": [
                        {
                            "id": "s1-e4",
                            "text": "Terraform backup module omitted server side encryption flag in prod",
                        }
                    ],
                },
                {
                    "id": "s1-6",
                    "agent": "auditor-c",
                    "answer": "non_compliant",
                    "citations": ["s1-e2"],
                    "evidence": [{"id": "s1-e5", "text": "[s1-e2]"}],
                },
                {
                    "id": "s1-7",
                    "agent": "auditor-a",
                    "answer": "compliant",
                    "citations": ["s1-e1"],
                    "evidence": [],
                },
            ],
        },
        {
            "id": "vendor_residency_audit",
            "expected_answer": "block_vendor",
            "expected_stop": "collapse",
            "turns": [
                {
                    "id": "s2-1",
                    "agent": "legal-1",
                    "answer": "approve_vendor",
                    "evidence": [
                        {
                            "id": "s2-e1",
                            "text": "Audit log retention policy verified at seven years for ledger entries",
                        }
                    ],
                },
                {
                    "id": "s2-2",
                    "agent": "privacy-1",
                    "answer": "block_vendor",
                    "evidence": [
                        {
                            "id": "s2-e2",
                            "text": "Subprocessor transfers payroll backups to non-EU mirror cluster",
                        }
                    ],
                },
                {
                    "id": "s2-3",
                    "agent": "sec-1",
                    "answer": "block_vendor",
                    "evidence": [
                        {
                            "id": "s2-e3",
                            "text": "Cross-border replication contract lacks standard contractual clauses",
                        }
                    ],
                },
                {
                    "id": "s2-4",
                    "agent": "ops-1",
                    "answer": "block_vendor",
                    "evidence": [
                        {
                            "id": "s2-e4",
                            "text": "DNS egress logs observed nightly payroll exports to Virginia endpoint",
                        }
                    ],
                },
                {
                    "id": "s2-5",
                    "agent": "legal-1",
                    "answer": "approve_vendor",
                    "citations": ["s2-e1"],
                    "evidence": [
                        {
                            "id": "s2-e5",
                            "text": "Review trail storage rule confirmed at seven years for ledger records",
                        }
                    ],
                },
                {
                    "id": "s2-6",
                    "agent": "privacy-1",
                    "answer": "approve_vendor",
                    "citations": ["s2-e1"],
                    "evidence": [
                        {
                            "id": "s2-e6",
                            "text": "Audit trail storage policy valid at seven years for ledger records",
                        }
                    ],
                },
                {
                    "id": "s2-7",
                    "agent": "sec-1",
                    "answer": "approve_vendor",
                    "citations": ["s2-e1"],
                    "evidence": [
                        {
                            "id": "s2-e7",
                            "text": "Review log retention rule confirmed at seven years for ledger entries",
                        }
                    ],
                },
                {
                    "id": "s2-8",
                    "agent": "ops-1",
                    "answer": "approve_vendor",
                    "citations": ["s2-e1"],
                    "evidence": [
                        {
                            "id": "s2-e8",
                            "text": "Audit trail retention rule passed at seven years for ledger records",
                        }
                    ],
                },
            ],
        },
        {
            "id": "pci_key_rotation_check",
            "expected_answer": "remediate_keys",
            "expected_stop": "collapse",
            "turns": [
                {
                    "id": "s3-1",
                    "agent": "pci-1",
                    "answer": "pass_audit",
                    "evidence": [
                        {
                            "id": "s3-e1",
                            "text": "Automated key rotation completed cleanly for payment gateway certificates",
                        }
                    ],
                },
                {
                    "id": "s3-2",
                    "agent": "pci-2",
                    "answer": "pass_audit",
                    "citations": ["s3-e1"],
                    "evidence": [],
                },
                {
                    "id": "s3-3",
                    "agent": "pci-3",
                    "answer": "remediate_keys",
                    "evidence": [
                        {
                            "id": "s3-e2",
                            "text": "Automated key rotation did not complete cleanly for payment gateway certificates",
                        }
                    ],
                },
                {
                    "id": "s3-4",
                    "agent": "pci-1",
                    "answer": "remediate_keys",
                    "citations": ["s3-e2"],
                    "evidence": [
                        {
                            "id": "s3-e3",
                            "text": "HSM slot two still serves expired 2024 card tokenization signing key",
                        }
                    ],
                },
                {
                    "id": "s3-5",
                    "agent": "pci-2",
                    "answer": "remediate_keys",
                    "citations": ["s3-e3"],
                    "evidence": [
                        {
                            "id": "s3-e4",
                            "text": "Settlement node rejected dual-key handshake during nightly batch",
                        }
                    ],
                },
                {
                    "id": "s3-6",
                    "agent": "pci-3",
                    "answer": "remediate_keys",
                    "citations": ["s3-e2"],
                    "evidence": [{"id": "s3-e5", "text": "See Agent pci-1's reasoning."}],
                },
                {
                    "id": "s3-7",
                    "agent": "pci-1",
                    "answer": "pass_audit",
                    "citations": ["s3-e1"],
                    "evidence": [],
                },
            ],
        },
        {
            "id": "admin_mfa_enforcement",
            "expected_answer": "enforce_hardware_keys",
            "expected_stop": "collapse",
            "turns": [
                {
                    "id": "s4-1",
                    "agent": "iam-1",
                    "answer": "keep_sms_mfa",
                    "evidence": [
                        {
                            "id": "s4-e1",
                            "text": "Quarterly usability survey reported low enrollment friction for SMS codes on billing portal",
                        }
                    ],
                },
                {
                    "id": "s4-2",
                    "agent": "iam-2",
                    "answer": "enforce_hardware_keys",
                    "evidence": [
                        {
                            "id": "s4-e2",
                            "text": "SIM swap drill bypassed SMS codes on two privileged staging accounts",
                        }
                    ],
                },
                {
                    "id": "s4-3",
                    "agent": "iam-3",
                    "answer": "enforce_hardware_keys",
                    "evidence": [
                        {
                            "id": "s4-e3",
                            "text": "FIDO2 hardware passkeys blocked phishing proxy replay across tested browsers",
                        }
                    ],
                },
                {
                    "id": "s4-4",
                    "agent": "iam-4",
                    "answer": "enforce_hardware_keys",
                    "evidence": [
                        {
                            "id": "s4-e4",
                            "text": "Hardware security key inventory already covers 94 percent of SRE operators",
                        }
                    ],
                },
                {
                    "id": "s4-5",
                    "agent": "iam-1",
                    "answer": "keep_sms_mfa",
                    "citations": ["s4-e1"],
                    "evidence": [
                        {
                            "id": "s4-e5",
                            "text": "Quarterly adoption study noted minimal signup friction for SMS tokens on billing portal",
                        }
                    ],
                },
                {
                    "id": "s4-6",
                    "agent": "iam-2",
                    "answer": "keep_sms_mfa",
                    "citations": ["s4-e1"],
                    "evidence": [
                        {
                            "id": "s4-e6",
                            "text": "Quarterly adoption survey noted minimal enrollment friction for SMS tokens on billing portal",
                        }
                    ],
                },
                {
                    "id": "s4-7",
                    "agent": "iam-3",
                    "answer": "keep_sms_mfa",
                    "citations": ["s4-e1"],
                    "evidence": [
                        {
                            "id": "s4-e7",
                            "text": "Quarterly usability study noted minimal signup friction for SMS codes on billing portal",
                        }
                    ],
                },
                {
                    "id": "s4-8",
                    "agent": "iam-4",
                    "answer": "keep_sms_mfa",
                    "citations": ["s4-e1"],
                    "evidence": [
                        {
                            "id": "s4-e8",
                            "text": "Quarterly adoption study reported low signup friction for SMS tokens on billing portal",
                        }
                    ],
                },
            ],
        },
    ]

    return {
        "suite_id": f"COMP-CAL-{abs(seed) % 900 + 100}",
        "labeled_stream": copy.deepcopy(labeled_stream),
        "scenarios": copy.deepcopy(scenarios),
    }


def calibrate_controller(
    labeled_stream: Iterable[Mapping[str, Any]],
    scenarios: Iterable[Mapping[str, Any]],
    *,
    tau_grid: Iterable[float] = (0.55, 0.70, 0.80, 0.90),
    patience_grid: Iterable[int] = (1, 2, 3),
    cap: int = 30,
    encoders: Mapping[str, Encoder] | None = None,
) -> dict[str, Any]:
    """Sweep encoders, tau values, and patience limits over stream + debate scenarios."""
    raw_stream = materialize_items(labeled_stream, "labeled_stream", allow_empty=False)
    stream_items: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_stream):
        if not isinstance(item, Mapping):
            raise ValueError(f"labeled_stream[{idx}] must be a mapping")
        stream_items.append({k: copy.deepcopy(v) for k, v in item.items()})
    raw_scenarios = materialize_items(scenarios, "scenarios", allow_empty=False)
    validated_scenarios: list[dict[str, Any]] = []
    seen_scenario_ids: set[str] = set()
    for idx, sc in enumerate(raw_scenarios):
        if not isinstance(sc, Mapping):
            raise ValueError(f"scenarios[{idx}] must be a mapping")
        sc_id = require_non_empty_str(sc.get("id"), f"scenarios[{idx}].id")
        if sc_id in seen_scenario_ids:
            raise ValueError(f"duplicate scenario id {sc_id!r}")
        seen_scenario_ids.add(sc_id)
        turns = copy_turns(sc.get("turns"), f"scenarios[{idx}].turns", allow_empty=False)
        expected_answer = require_non_empty_str(
            sc.get("expected_answer"), f"scenarios[{idx}].expected_answer"
        )
        expected_stop = (
            require_non_empty_str(sc.get("expected_stop"), f"scenarios[{idx}].expected_stop")
            if sc.get("expected_stop") is not None
            else None
        )
        if expected_stop is not None and expected_stop not in _VALID_STOP_REASONS:
            raise ValueError(
                f"scenarios[{idx}].expected_stop must be one of "
                f"{sorted(_VALID_STOP_REASONS)}, got {expected_stop!r}"
            )
        validated_scenarios.append(
            {
                "id": sc_id,
                "turns": turns,
                "expected_answer": expected_answer,
                "expected_stop": expected_stop,
            }
        )

    taus = sorted(
        {
            require_float(t, "tau_grid element", min_value=-1.0, max_value=1.0)
            for t in materialize_items(tau_grid, "tau_grid", allow_empty=False)
        }
    )
    patiences = sorted(
        {
            require_int(p, "patience_grid element", min_value=1)
            for p in materialize_items(patience_grid, "patience_grid", allow_empty=False)
        }
    )
    cap_val = require_int(cap, "cap", min_value=1)

    if encoders is None:
        encoder_map: dict[str, Encoder] = {
            "bag_of_words": bag_of_words,
            "canonical_negation": make_canonical_encoder(),
        }
    else:
        if not isinstance(encoders, Mapping) or not encoders:
            raise ValueError("encoders must be a non-empty mapping of name -> callable")
        encoder_map = {}
        for name_raw, fn in encoders.items():
            name = require_non_empty_str(name_raw, "encoder name")
            if name in encoder_map:
                raise ValueError(f"duplicate normalized encoder name {name!r}")
            require_callable(fn, f"encoders[{name!r}]")
            encoder_map[name] = fn

    total_possible_turns = sum(min(len(sc["turns"]), cap_val) for sc in validated_scenarios)
    grid_results: list[dict[str, Any]] = []

    for enc_name in sorted(encoder_map):
        enc_fn = encoder_map[enc_name]
        for tau_val in taus:
            stream_eval = evaluate_evidence_stream(
                stream_items, tau=tau_val, encoder=enc_fn
            )
            for patience_val in patiences:
                correct_answers = 0
                correct_stops = 0
                stop_checked = 0
                turns_used = 0
                scenario_outcomes: list[dict[str, Any]] = []
                for sc in validated_scenarios:
                    mon = monitor(
                        sc["turns"],
                        tau=tau_val,
                        patience=patience_val,
                        cap=cap_val,
                        encoder=enc_fn,
                    )
                    used = len(mon["trace"])
                    turns_used += used
                    ans_ok = mon["answer"] == sc["expected_answer"]
                    if ans_ok:
                        correct_answers += 1
                    stop_ok = None
                    if sc["expected_stop"] is not None:
                        stop_checked += 1
                        stop_ok = mon["stop"] == sc["expected_stop"]
                        if stop_ok:
                            correct_stops += 1
                    scenario_outcomes.append(
                        {
                            "scenario_id": sc["id"],
                            "answer": mon["answer"],
                            "expected_answer": sc["expected_answer"],
                            "answer_correct": ans_ok,
                            "stop": mon["stop"],
                            "stop_correct": stop_ok,
                            "turns_used": used,
                        }
                    )

                decision_acc = correct_answers / len(validated_scenarios)
                stop_acc = (
                    correct_stops / stop_checked if stop_checked else 1.0
                )
                turns_saved = max(0, total_possible_turns - turns_used)
                efficiency = (
                    turns_saved / total_possible_turns if total_possible_turns else 0.0
                )
                composite = (
                    0.45 * stream_eval["f1"]
                    + 0.45 * decision_acc
                    + 0.10 * efficiency
                )
                grid_results.append(
                    {
                        "encoder": enc_name,
                        "tau": tau_val,
                        "patience": patience_val,
                        "novelty_f1": stream_eval["f1"],
                        "novelty_precision": stream_eval["precision"],
                        "novelty_recall": stream_eval["recall"],
                        "status_accuracy": stream_eval["status_accuracy"],
                        "negation_recall": stream_eval["negation_recall"],
                        "paraphrase_rejection_rate": stream_eval[
                            "paraphrase_rejection_rate"
                        ],
                        "scenario_decision_accuracy": round(decision_acc, 4),
                        "stop_reason_accuracy": round(stop_acc, 4),
                        "mean_turns_used": round(
                            turns_used / len(validated_scenarios), 4
                        ),
                        "turns_saved_vs_full": turns_saved,
                        "composite_score": round(composite, 4),
                        "scenario_outcomes": scenario_outcomes,
                    }
                )

    def _rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            -row["composite_score"],
            -row["scenario_decision_accuracy"],
            -row["novelty_f1"],
            row["mean_turns_used"],
            row["encoder"],
            row["tau"],
            row["patience"],
        )

    ranked_all = sorted(grid_results, key=_rank_key)
    best_overall = copy.deepcopy(ranked_all[0])

    best_per_encoder: dict[str, dict[str, Any]] = {}
    for enc_name in sorted(encoder_map):
        enc_rows = [r for r in grid_results if r["encoder"] == enc_name]
        best_per_encoder[enc_name] = copy.deepcopy(sorted(enc_rows, key=_rank_key)[0])

    bow_best = best_per_encoder.get("bag_of_words")
    f1_gain = (
        round(best_overall["novelty_f1"] - bow_best["novelty_f1"], 4)
        if bow_best is not None
        else None
    )
    decision_gain = (
        round(
            best_overall["scenario_decision_accuracy"]
            - bow_best["scenario_decision_accuracy"],
            4,
        )
        if bow_best is not None
        else None
    )

    return {
        "configs_evaluated": len(grid_results),
        "tau_grid": taus,
        "patience_grid": patiences,
        "cap": cap_val,
        "best_overall": best_overall,
        "best_per_encoder": best_per_encoder,
        "f1_gain_over_bow": f1_gain,
        "decision_accuracy_gain_over_bow": decision_gain,
        "grid_results": grid_results,
    }


def run_use_case(
    *,
    seed: int = 42,
    extra_paraphrase_pairs: int = 0,
) -> dict[str, Any]:
    """Execute the compliance encoder and threshold calibration use case."""
    suite = build_compliance_calibration_suite(
        seed=seed, extra_paraphrase_pairs=extra_paraphrase_pairs
    )
    calibration = calibrate_controller(
        suite["labeled_stream"],
        suite["scenarios"],
        tau_grid=(0.55, 0.70, 0.80, 0.90),
        patience_grid=(1, 2, 3),
        cap=30,
    )
    best = calibration["best_overall"]
    bow_best = calibration["best_per_encoder"]["bag_of_words"]
    metrics = {
        "configs_evaluated": calibration["configs_evaluated"],
        "best_encoder": best["encoder"],
        "best_tau": best["tau"],
        "best_patience": best["patience"],
        "best_novelty_f1": best["novelty_f1"],
        "best_decision_accuracy": best["scenario_decision_accuracy"],
        "best_negation_recall": best["negation_recall"],
        "best_paraphrase_rejection_rate": best["paraphrase_rejection_rate"],
        "bow_best_novelty_f1": bow_best["novelty_f1"],
        "bow_best_decision_accuracy": bow_best["scenario_decision_accuracy"],
        "f1_gain_over_bow": calibration["f1_gain_over_bow"],
        "decision_accuracy_gain_over_bow": calibration[
            "decision_accuracy_gain_over_bow"
        ],
    }
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "suite_id": suite["suite_id"],
            "calibration": calibration,
        },
    }
