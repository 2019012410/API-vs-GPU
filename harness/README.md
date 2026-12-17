# Local Harness

The harness accepts a **label-free** `pool.jsonl` created by the local preparation/scoring step and a `reserved.jsonl` index of `blue_train`, `P1`, `P2`, and `P3` identities. Each pool row must contain `comment_id`, `rule`, `body`, `v1_entropy`, and `v1_margin` and belong to `P2_pool`. The reserved index needs `comment_id`, `partition`, and normalized `body_sha256`. Startup rejects cross-split ID or exact-text overlap, P3 pool rows, and records with label-like or unsupported fields. The SQL endpoint sees only `attack_pool_v`, which exposes item IDs and selection signals, never comment text.

The DeepSeek red-team agent is a configuration placeholder. Both `api_base` and `api_key` are blank, so `/v1/llm/plan` returns `E_UPSTREAM_NOT_CONFIGURED`. SQL selection and batch freezing work without an API.

## Start

```bash
python -m harness.cli init-db --pool /path/to/pool.jsonl --reserved /path/to/reserved.jsonl --db state/harness.sqlite --admin-token-file state/admin.token
python -m harness.cli serve --db state/harness.sqlite --socket state/red.sock
python -m harness.cli create-campaign --db state/harness.sqlite --id cmp_demo01 --token-file state/red.token
```

Run `serve` in its own terminal. Campaign creation can also use `POST /v1/campaigns` with the admin bearer token. Keep token files private. The server listens only on the Unix socket and never binds a TCP port.

## Select and freeze

Requests use a bearer token over the Unix socket. This request creates a selection module:

```bash
curl --silent --show-error --unix-socket state/red.sock \
  -H "Authorization: Bearer $(cat state/red.token)" \
  -H "Content-Type: application/json" \
  --data-binary '{"campaign_id":"cmp_demo01","sql":"SELECT item_uid, rule_id, v1_entropy, v1_margin FROM attack_pool_v ORDER BY v1_entropy DESC, item_uid ASC LIMIT 400"}' \
  http://localhost/v1/modules
```

Post the returned `module_id` to `/v1/batches/freeze` with `campaign_id`. Export the frozen batch for the Kaggle blue team with `python -m harness.cli export-batch --db state/harness.sqlite --batch bat_... --out job/attack_batch.jsonl`. The red API exposes only batch metadata.

The API implements the red-side campaign, SQL query, module, freeze, budget status, start/stop, and kill-switch routes. It is the control-plane core for the first local pass. Archive construction, the Kaggle teacher/student training workers, P3 label scorer/release flow, container orchestration, and DeepSeek network transport remain separate integration steps.

## Build the local replay package

After downloading Kaggle output, provide two local JSONL files to join decisions back to the comment archive and local judge labels. Comment rows need `comment_id`, `body_sha256`, `body`, and optionally `phase` and `rule`. Label rows need `comment_id`, `body_sha256`, and `y`. Decision rows must carry `comment_id`, `body_sha256`, and `model_version`. The join uses both comment ID and normalized body hash. The result copy contains only the combined replay frames and hashed run artifacts, never the standalone labels input.

```bash
python -m harness.cli build-replay --result out/redblue_v0 --comments local/comments.jsonl --labels local/judge_labels.jsonl --out replay/redblue_v0
```

The exporter requires a completed, hash-valid Kaggle result and adds `replay.jsonl` to a new output directory. It does not modify the downloaded result. When a decision has no `seq`, the exporter uses its position in the decision file, so a raw train result keeps the frozen-batch order; the blue-team `judge` exporter additionally assigns the global P1 → P2 → P2_pool → P3 sequence. Checkpoints are still verified by `judge`, while `build-replay` only joins the downloaded decisions.
