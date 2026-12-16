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

```mermaid
flowchart TD
    A["Speaker turn"] --> B["Resolve citations and visible peer votes"]
    B --> C["Compare facts with the prior evidence pool"]
    C --> D{"Any novel fact?"}
    D -->|Yes| E["Extend pool and reset streak"]
    D -->|No| F["Increment streak"]
    F --> G{"Patience reached?"}
    G -->|Yes| H["Report prior votes and trace"]
    G -->|No| I["Count answer if present"]
    E --> I
    I --> J{"Another turn within cap?"}
    J -->|Yes| A
    J -->|No| H
```

1. Resolve each visible peer's most recent answer once. By default all prior peers are visible. With a strict majority exceeding half the visible votes, a changed answer is labeled **assimilation** when it matches that majority and **isolation** otherwise. Unchanged answers, first appearances and ambiguous majorities receive no label.
2. Ignore exact repeats. Accept a valid fact into an empty pool. Otherwise its highest cosine similarity to any previously accepted fact must be strictly below `tau`. All facts in one turn share the same prior pool.
3. After `patience` consecutive turns without novelty, stop before counting the triggering answer. At the turn cap or ordinary end of input, count the last valid answer. Every eligible answer counts, including earlier votes from the same speaker. A unique highest total wins. A tie returns `answer: null` and sorted `tied` labels. With no votes, `tied` is empty.

The default encoder counts case-folded words. This approximation to the paper's OPT embeddings can miss synonyms and conflate negated claims. Novelty does not establish truth. To use a different encoder, call `evidence.monitor(turns, encoder=my_encoder)` with a function returning a nonzero mapping from shared feature names to finite numeric weights. A scan compares each candidate with every pooled fact.

## Code map

| File | Responsibility |
| --- | --- |
| `evidence/__init__.py` | Exposes the public `monitor` function. |
| `evidence/__main__.py` | Loads a transcript or demo and prints the decision as JSON. |
| `evidence/control.py` | Tracks votes, visibility, answer changes and stopping conditions. |
| `evidence/novelty.py` | Validates evidence, resolves source IDs and computes maximum cosine similarity. |
| `tests/__init__.py` | Enables standard test discovery. |
| `tests/test_control.py` | Exercises voting, citation handling, custom encoders, thresholds and termination. |
