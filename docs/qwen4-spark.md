# Qwen4 with MTP on DGX Spark

Use the Hyperflare Nix flake on a single DGX Spark with a working NVIDIA
driver. On non-NixOS, put `nixglhost` on your PATH so the flake apps can locate
the host driver. Run the Nix commands from the Hyperflare checkout.

## Prepare the model core

The `qwen4-35b-a3b-hybrid` recipe selects
`eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid`. Ignition downloads the checkpoint
and exports a signed GB10 core for up to four active sequences, seven MTP draft
tokens per round, and a 1,048,576-token maximum sequence.

```sh
nix run .#ignition -- export qwen4-35b-a3b-hybrid \
  --gpus 0 --max-concurrency 4 --prefill-chunk-size 2048 \
  --speculative-method mtp --mtp-draft-tokens 7 \
  --mtp-expert-quantization nvfp4 --force-moe-decode-a16 \
  --autotune-effort off
```

Use the directory reported as `Exported cache entry` in the next command.
The export can be reused across server restarts.

## Serve and verify

```sh
core=/path/from/exported-cache-entry/model.safetensors
nix run .#flare -- run "$core" \
  --gpus 0 --host 127.0.0.1 --port 18187 \
  --max-concurrency 4 --mtp-draft-tokens 2 \
  --memory-limit 80g --kv-cache-limit concurrency \
  --scheduler-policy balanced \
  --served-model-name qwen4-hybrid
```

Review the signing-key disclosure and type `local-development` to approve
your local export on first use. If you exported with a custom Ignition
configuration path, supply its adjacent `development-publisher.json` with
`--publisher-keys`. See [local development signing](cli-design.md#signing-and-local-development).

The runtime limits for concurrency and MTP draft depth must fit the graph
catalog captured during export. Four concurrent requests share the physical KV
budget. The runtime sizes this shared pool from the memory available under
`--memory-limit` when `--kv-cache-limit concurrency` is selected. The 80 GiB
limit yielded roughly 4.19 million KV tokens in the four-slot configuration
on a 128 GB Spark. Inspect the KV allocation in the startup log when serving
alongside other workloads. For four 512K clients, leave headroom for cached
prefixes in addition to the four active sequences. A request with a new long
prefix can take minutes before the first token. Follow-ups can reuse a cached
prefix while it remains resident. Check `usage.prompt_tokens_details.cached_tokens`
in a Chat Completions response to verify the hit.

The serve command uses two MTP draft tokens per round. In a single-Spark CUDA 13.5
comparison at 512 output tokens per request, the median GPU decode rates
with two drafts were 74.18 tokens/s for one stream and 184.06 tokens/s
across four streams. With seven drafts, the same rates were 71.18 and
176.32 tokens/s. Each depth and concurrency used three repetitions on
the same four-slot, 2,048-token-chunk core. GPU decode excludes prefill and
request queueing.

From another terminal on the Spark, check the model and send a generation
request. A nonzero accepted-draft counter confirms MTP accepted proposals.
`flare_active_requests` shows how many requests are active when you sample it.
Run requests from separate clients at the same time to use multiple slots.

```sh
curl --fail http://127.0.0.1:18187/v1/models
curl --fail http://127.0.0.1:18187/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-hybrid","messages":[{"role":"user","content":"Explain how a SQLite transaction works."}],"max_tokens":256}'
curl --fail --silent http://127.0.0.1:18187/metrics |
  grep -E '^flare_(accepted_draft_tokens_total|draft_request_rounds_total|active_requests) '
```

## Connect from another machine

On the client machine, forward the Spark's loopback API through SSH. Replace
`spark` with its SSH hostname or Tailscale name.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 18187:127.0.0.1:18187 spark
```

Keep the tunnel running while using either client.

## FreeHand

Install [FreeHand](https://github.com/microsoft/FreeHand) on the
client. In a separate terminal, create `$HOME/.config/freehand-qwen4` and save
the following as `config.json` in that directory.

```json
{
  "provider": "openai-chat",
  "api_base": "http://127.0.0.1:18187/v1",
  "model": "qwen4-hybrid",
  "auth": "none",
  "context_window": 524288,
  "max_output_tokens": 8192,
  "reasoning_effort": "xhigh",
  "request_extra": {
    "reasoning_effort": "xhigh"
  },
  "stream_idle_timeout_ms": 1200000,
  "compaction": {
    "enabled": true,
    "threshold_tokens": 471859,
    "keep_recent_tokens": 8192
  }
}
```

From the project you want FreeHand to work on, point the installed client
at that configuration directory.

```sh
FREEHAND_HOME="$HOME/.config/freehand-qwen4" freehand -p "Summarize this repository."
```

## Codex

Copy the model catalog from the Hyperflare checkout and set the model name,
context window, and reasoning levels. Run these commands on the client with
the tunnel open and `jq` installed.

```sh
codex_home="$HOME/.config/codex-qwen4"
mkdir -p "$codex_home"
jq '.models[0] |= (.slug = "qwen4-hybrid"
      | .context_window = 524288
      | .default_reasoning_level = "high"
      | .supported_reasoning_levels = [
          {"effort": "low", "description": "Low reasoning"},
          {"effort": "high", "description": "High reasoning"},
          {"effort": "xhigh", "description": "Extra-high reasoning"}]
      | .supports_reasoning_summaries = true
      | .supports_reasoning_effort_updates = true)' \
  docs/clients/codex-models.json > "$codex_home/models.json"

cat > "$codex_home/config.toml" <<EOF
model = "qwen4-hybrid"
model_provider = "hyperflare"
model_catalog_json = "$codex_home/models.json"
model_context_window = 524288
model_auto_compact_token_limit = 471859
web_search = "disabled"
model_reasoning_effort = "xhigh"

[model_providers.hyperflare]
name = "Hyperflare"
base_url = "http://127.0.0.1:18187/v1"
wire_api = "responses"
supports_websockets = false
requires_openai_auth = false
EOF
```

From the project you want to work on, start Codex interactively or send a
single prompt. This uses a dedicated Codex home and the local Responses
endpoint through the SSH tunnel.

```sh
CODEX_HOME="$HOME/.config/codex-qwen4" codex
CODEX_HOME="$HOME/.config/codex-qwen4" codex exec "Summarize this repository."
```

The catalog enables the Flare grammar for the native `apply_patch` tool. Flare
validates completed custom-tool input against that grammar and fails the whole
response when generated patch text does not match, while generation is not
constrained to the grammar; a malformed generated patch can therefore end the
stream (docs/TODO.txt). Codex parses the patch itself and returns a recoverable
error to the model when the tool is advertised as text instead, so a local
forwarding proxy that rewrites the tool's `format` from `grammar` to `text` in
`/v1/responses` requests selects that route. Codex can also execute shell tools
on the client. See [Flare client configuration](api.md) and the
[Codex configuration reference](https://developers.openai.com/codex/config-reference/).
