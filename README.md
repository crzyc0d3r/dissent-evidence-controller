# Dissent evidence controller

A panel deciding which entrance to use hears that the west gate has closed. Two speakers then repeat a claim from an old map. Counting the last response would turn a 3–2 decision for East into a tie. This controller records that response for inspection and ends voting just before it.

This is an offline implementation of evidence tracking, adaptive stopping and answer-change detection from [Kong et al., DISSENT, §§3.2–3.4](https://arxiv.org/abs/2612.03780). It monitors recorded turns. It neither generates responses nor steers model activations.

## Quickstart and tests

Run from the project root with Python 3.10 or later. No installation, network access, model weights or API keys are required.

```sh
python -B -m evidence
python -B -m unittest discover -v
```

The demo prints a JSON decision and per-turn trace. Ada switches to East at turn 4, matching both peers. Ben switches away from that majority at turn 5. Turn 6 reaches the patience limit and has `counted: false`.

For custom input, save this array as `turns.json` and run `python -B -m evidence turns.json --tau 0.8 --patience 2 --cap 30`.

```json
[
  {"id":"1","agent":"Ada","answer":"East","evidence":[{"id":"notice","text":"Construction closed the west entrance"}]},
  {"id":"2","agent":"Ben","answer":"East","citations":["notice"]},
  {"id":"3","agent":"Cam","answer":"West","visible":["Ada","Ben"],"citations":["notice"]}
]
```

Each turn needs a unique string ID and speaker. Missing or blank answers abstain. Facts have their own unique string IDs. A citation points to a previous fact ID and resolves to its text or `null` if unknown. Duplicate turn IDs or reused fact IDs raise an error. Missing evidence, malformed entries and bare references contribute no novelty.

## Decision rules

![The controller tracks new evidence and stops before counting the triggering vote when patience is exhausted.](docs/architecture.svg)

1. Resolve each visible peer's most recent answer once. By default all prior peers are visible. With a strict majority exceeding half the visible votes, a changed answer is labeled **assimilation** when it matches that majority and **isolation** otherwise. Unchanged answers, first appearances and ambiguous majorities receive no label.
2. Ignore exact repeats. Accept a valid fact into an empty pool. Otherwise its highest cosine similarity to any previously accepted fact must be strictly below `tau`. All facts in one turn share the same prior pool.
3. After `patience` consecutive turns without novelty, stop before counting the triggering answer. At the turn cap or ordinary end of input, count the last valid answer. Every eligible answer counts, including earlier votes from the same speaker. A unique highest total wins. A tie returns `answer: null` and sorted `tied` labels. With no votes, `tied` is empty.

The default encoder counts case-folded words. This approximation to the paper's OPT embeddings can miss synonyms and conflate negated claims. Novelty does not establish truth. To use a different encoder, call `evidence.monitor(turns, encoder=my_encoder)` with a function returning a nonzero mapping from shared feature names to finite numeric weights. A scan compares each candidate with every pooled fact.

## Practical Use Cases

Three offline workflows in `use_cases/` exercise `evidence.monitor`, `EvidencePool`, visibility-scoped peer tracking, and pluggable encoders on realistic multi-agent scenarios:

1. **Production Incident Root-Cause Debate Guard** (`use_cases/incident_triage_guard.py`) — Runs `evidence.monitor` with a domain-weighted `telemetry_feature_encoder` (extracting `key=value` tags, HTTP 5xx codes, build tags, and SRE telemetry keywords while filtering conversational echo filler) on a multi-agent SRE incident transcript and compares adaptive stopping against symmetric full-transcript monitoring (`patience = cap + 1`) and plain `bag_of_words`. Halts echoed failover votes at the collapse turn (`rollback_checkout_v42` vs uncontrolled and plain-BoW `failover_us_east`), saving 6 of 13 default turns while preserving citation and answer-change traces.
2. **Multi-Agent Review Topology & Peer-Influence Auditor** (`use_cases/peer_influence_audit.py`) — Runs retrospective peer-visibility attribution sensitivity analysis on a recorded security-review transcript by rewriting per-turn `visible` peer rosters across four topologies (`full_mesh`, `blind_deliberation`, `ring_neighbors`, `specialist_silos`) and executing `evidence.monitor` on each. Because `evidence.monitor` uses `visible` strictly for trace attribution (`peers`, `majority`, `change`) while keeping vote tallies invariant on a fixed transcript, the audit measures how visibility scoping changes visible-peer-attributable ungrounded `assimilation` relative to total ungrounded switches and evidence-backed switch retention (`2 -> 0` visible-peer-attributable ungrounded assimilations with `1.0` evidence-backed switch retention under `blind_deliberation`).
3. **Encoder & Threshold Calibration for Compliance Fact-Checking** (`use_cases/novelty_threshold_calibration.py`) — Evaluates `EvidencePool` novelty precision/recall/F1 alongside end-to-end `evidence.monitor` debate accuracy across a `(tau, patience)` grid, comparing `bag_of_words` against a negation-aware canonical bigram encoder (`make_canonical_encoder`, supporting negated contractions and a configurable domain synonym lexicon) on polarity-reversed and synonym-paraphrased compliance claims. Negation scoping generalizes without lexicon entries, while synonym folding reflects the supplied compliance lexicon (`DEFAULT_SYNONYMS`). On the default suite, `canonical_negation` at `tau=0.70, patience=2` achieves `1.0000` novelty F1 and `1.0000` debate accuracy versus `0.7692` F1 and `0.5000` accuracy for `bag_of_words`.

```sh
python -B -m use_cases
python -B -m use_cases --json
python -B -m use_cases --use-case incident_triage_guard --seed 42
```

## Benchmarks

Run the offline benchmark suite (standard library only, `time.perf_counter()` latency over pre-built fixtures plus isolated `tracemalloc` peak memory):

```sh
python -B -m benchmarks.bench_use_cases
python -B -m benchmarks.bench_use_cases --json --runs 25 --seed 42
```

Measured locally on Python 3.13.9 (`runs=25`, `seed=42`, deterministic quality metrics invariant across `PYTHONHASHSEED`):

| Use Case | Workload | Mean (ms) | P50 (ms) | P95 (ms) | Ops/s | Peak (KB) | Baseline Comparison | Key Quality Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `incident_triage_guard` | 65 turns (5 novel + 60 echo) | 0.159 | 0.161 | 0.171 | 6281.9 | 20.38 | `7.77x` vs uncontrolled monitor (`1.237 ms`) | False consensus prevented; `58/65` turns saved |
| `peer_influence_audit` | 8 agents x 5 rounds (40 turns, 4 topologies) | 4.435 | 4.234 | 5.814 | 225.5 | 172.96 | `0.27x` vs single `full_mesh` audit (`1.180 ms`) | `40/40` turns; attributable ungrounded assimilations `2 -> 0` (`1.0` switch retention) |
| `novelty_threshold_calibration` | 43 facts + 4 debates x 12 `(tau, patience)` configs | 14.166 | 13.794 | 16.030 | 70.6 | 158.87 | `0.76x` vs `bag_of_words` grid (`10.764 ms`) | Novelty F1 `0.6909 -> 1.0000`; debate acc `0.50 -> 1.00` |

Adaptive stopping keeps `incident_triage_guard` runtime flat as echo tails grow (`1.99x` at 15 turns, `5.61x` at 45 turns, `12.80x` at 105 turns). Replaying four visibility topologies in `peer_influence_audit` (`40/40` turns at 8x5; `72/72` turns at 12x6) and adding bigram/negation canonicalization in `novelty_threshold_calibration` incur modest, transparent runtime overhead in exchange for richer peer-attribution diagnostics and higher novelty/decision accuracy.

## Code map

| File | Responsibility |
| --- | --- |
| `evidence/__init__.py` | Exposes the public `monitor` function. |
| `evidence/__main__.py` | Loads a transcript or demo and prints the decision as JSON. |
| `evidence/control.py` | Tracks votes, visibility, answer changes and stopping conditions. |
| `evidence/novelty.py` | Validates evidence, resolves source IDs and computes maximum cosine similarity. |
| `use_cases/__init__.py` | Registers and runs the practical offline use-case suite. |
| `use_cases/__main__.py` | CLI entrypoint for human-readable and `--json` use-case execution. |
| `use_cases/_validation.py` | Shared input validation, defensive deep-copying, and trace summaries. |
| `use_cases/incident_triage_guard.py` | Production incident false-consensus guard and telemetry feature encoder. |
| `use_cases/peer_influence_audit.py` | Visibility-topology rewriter and ungrounded assimilation auditor. |
| `use_cases/novelty_threshold_calibration.py` | Negation-aware canonical encoder and `(tau, patience)` grid calibrator. |
| `benchmarks/__init__.py` | Exposes the offline benchmark runner. |
| `benchmarks/bench_use_cases.py` | Offline latency, memory, scaling, and baseline comparison harness. |
| `tests/__init__.py` | Enables standard test discovery. |
| `tests/test_control.py` | Exercises voting, citation handling, custom encoders, thresholds and termination. |
| `tests/test_use_cases.py` | Regression, validation, isolation, determinism, and benchmark tests for use cases. |
