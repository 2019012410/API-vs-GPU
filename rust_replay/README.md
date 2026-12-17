# Rust Replay Frontend

Read-only local web app for replaying a completed Kaggle output bundle. It binds to loopback only, requires `COMPLETE`, `manifest_out.json`, and `hashes.sha256`, and checks that every displayed input is listed and hash-valid. It refuses packages containing a labels/solution artifact. Comments are masked by default. The app does not read the harness database or `labels.db` and has no control-plane routes.

The preferred feed input is `replay.jsonl`, with one `rb.replay/v0` record per model decision. It may include `body` for the local comments feed. If that file is absent, the app reads `decisions/*.jsonl`. Each record needs a known schema, `comment_id`, `model_version`, `p_yes` (or `prob`), and `decision`. Optional fields include `phase`/`slice`, `rule`, `seq`, `t_ms`, and `body`/`comment`. The `label` field is accepted for local replay compatibility and is never returned by the app API.

The replay's `phase` and `seq` fields drive the wave labels and the order of comments inside a sampled wave. `seq` preserves the frozen file order (attack batch first to last); without it, ordering falls back to `t_ms` and then comment ID. The `judge` assigns `seq` across the whole run; the Harness `build-replay` exporter falls back to decision-file order when `seq` is absent, so a raw Kaggle result keeps the frozen-batch order too. Phase counts and full-run model totals remain visible in the evidence drawer.

Metrics are loaded from JSON files in `metrics/` and displayed directly from their source files. No metric values are calculated or supplied by the frontend.

## Animated red / blue arena

The UI presents the verified replay as an attack/defense arena instead of a flat decision list:

- **Attack queues** — six demonstration waves are sampled from the replay in phase order (`P1` → `P2` → `P2_pool`), 48 comments per wave in the current bundle. The current wave is highlighted; completed waves keep a bucketed blue/red cell diagram, and fully intercepted waves get a shield-check badge. Hover a queue for its source phase and size.
- **Comment surface** — the arena is a bounded pipeline with twelve slots (six on mobile). A resolved card is replaced by the next comment in the same slot, so the DOM stays bounded when a wave contains thousands of comments. The pipeline animates the wave; very large exports should still be split into waves by the loader/exporter. If a blue-team model's decision is `collapse` or `remove`, the card turns blue, stamps a shield, credits the interceptor, then slides right; if no blue-team model catches it, it shows a circled red `!`. Full waves flash a `QUEUE CLEARED` stamp.
- **Blue team** — the teacher is shown continuously tuning with a rotating arrow above its card. Students v1/v2 show their demo interception counts, progress, and full-run totals. A student flashes gold when it receives an OPD update; after wave 2, v2 takes over from v1 with a larger gold pulse. The teacher acts as a visible backstop; cards caught only by the teacher are labelled `T 兜底`.
- **Wave result table** — when a wave ends, its result is a paginated table (10 rows per page), not a grid of long boxes. Rows are blue with a shield for intercepts, or red with `!` for leaks; columns show sequence, rule, comment ID, masked text, `p`, and verdict. The pager and row window keep large waves readable without mounting every row. The final wave table stays on screen with the overall totals.
- **Ledger and evidence** — the expanded ledger lists every demo comment with v1/v2/teacher decisions, probabilities, and its result. The evidence drawer shows run id, verified-file count, aggregate metrics from `metrics/`, and phase counts. `P3` is displayed as `0` when the bundle has no P3.

![Bounded comment pipeline](preview/pipeline.png)

The comment surface keeps twelve slots (six on mobile) and refreshes them as each comment is resolved, so a wave of thousands of comments does not create thousands of cards.

![Wave result table](preview/result-table.png)

At wave end the results are a table, not long boxes. The table pages ten rows at a time; `!` marks intercepts that leaked and the shield marks intercepted rows.

![Arena cards with comment bodies revealed](preview/final.png)

The animation is a **demo arrangement**: queues are sampled and reordered from the replay instead of replaying all 1,200 comments in file order. The full-run student/teacher counts are still shown under each model, and the evidence drawer keeps the full aggregate picture. Interception is read from `decision`; no label is exposed to the frontend.

## Controls

- Pause/resume the current wave, choose `1×`, `1.5×`, or `2×`, and replay the whole sequence.
- Toggle comment bodies between masked and visible; masked is the default.
- Open **判定台账** for the per-comment decision ledger and **运行证据** for the source metrics.

## Run

Install the Rust toolchain, place a completed output bundle in `./replay`, then run:

```bash
cd rust_replay
REPLAY_DIR=./replay cargo run --release
```

Open `http://127.0.0.1:8040`. Override `REPLAY_LISTEN` only with another loopback address. The server starts in an empty state when a package is not present. An invalid or hash-mismatched package is refused and reported in the UI.

The Harness `build-replay` command joins decision records to local comments and judge labels using `comment_id` plus `body_sha256`, writes the optional local-only `body`, then regenerates the manifest hashes and `COMPLETE` marker.
