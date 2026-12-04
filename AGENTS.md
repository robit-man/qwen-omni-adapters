# AGENTS.md — Qwen Omni runtime instructions

This repository is a standalone runtime baseline. An agent receiving only this
checkout must be able to install, validate, deploy, diagnose, and safely stop
the logical Omni model without relying on `fine_tuning_suite`.

## First actions

1. Read `README.md`, `docs/architecture.md`, `docs/runtime.md`, and this file.
2. Inspect `git status` and preserve user changes.
3. Run `./scripts/validate.sh` before and after code changes.
4. For host deployment, run `.venv/bin/qwen-omni doctor --deployment` after
   bootstrap and before starting the supervisor.

Do not restart or stop an existing deployment unless the user asked for it.
`portal/start.sh --status` is read-only. A new checkout uses its own
`runtime-data` directory and ports may conflict with an already running copy.

## Publishing completed features

After implementing a feature and passing the required validation, commit the
changes and push them to `origin/main` as part of completing the task. This is
standing authorization for the push. Verify the remote commit and report its
hash. Managed installations may redeploy automatically when main moves.

## Iteration discipline

Prevent over-iteration. Before editing, state one concrete failing acceptance
criterion, the evidence for it, and one bounded hypothesis. Apply the smallest
patch that tests that hypothesis, run the relevant local gate, deploy at most
once, and observe one bounded live evidence window. When that criterion passes,
stop changing code and report the verified milestone. A newly exposed follow-on
defect is a separate hypothesis and must not silently extend the current cycle.

Do not stack speculative fixes, restart a healthy service repeatedly, or keep
patching merely because more improvement is imaginable. Continue immediately
only when the same acceptance criterion still fails and fresh evidence identifies
a specific cause. Otherwise preserve the checkpoint, distinguish completed work
from remaining work, and wait for an explicit next objective. For long-running
agent tasks, prefer observation and recovery through the deployed controller over
editing the controller during every difficult trajectory.

## Benchmark and deployment claims

- Qualify a live voice latency target through the actual deployed microphone,
  turn handling, model, selected voice, and speaker. Record the clock's start
  and end events, hardware, and runtime configuration.
- Label component, synthetic-input, and standalone timings by their measured
  path on first mention. Report them as diagnostic evidence and qualify live
  latency on the deployed path.
- Report estimates as estimates and keep misses, timeouts, and excluded trials
  visible. Verify the requested end-to-end result before telling the user that
  a latency target was reached.

## Architectural invariants

- Preserve the installed Inkling Omni package as the live voice pipeline. Use
  its trained audio bridge, language weights, and bundled Qwen3-TTS with the
  selected clone reference. Treat voice identity as a requirement when tuning
  latency. Get explicit user direction before introducing a substitute model
  or voice into a live deployment. Measure latency through the ordinary
  microphone and speaker path with the selected clone active.
- `robit/qwen3.8-27b-e03-obliterated-omni:q4km` is one logical Ollama tag.
- Stock Ollama executes the standard Qwen3.8 model/projector layers. It does
  not execute the custom audio/video/TTS sidecar layer.
- The sidecar is one valid namespaced GGUF container, but it is not a valid
  `FROM` target for stock Ollama. The runtime materializes executable views.
- Qwen3.8, Qwen3-Omni, and Qwen3-TTS meet at a semantic-text boundary. Do not
  splice incompatible hidden states or claim a native monolithic graph.
- Adapter v1 is `robit.ollama.omni-adapter.v1`; its portable route requires
  `stream:false`. The portal NDJSON route is an authenticated extension.
- `think` is a native Ollama boolean. Default false, pass it unchanged, keep
  `message.thinking` separate, and never use a system prompt or `/no_think` as
  the control mechanism.
- Keep `cache_prompt:false` on every multimodal comprehension request. Removing
  it reintroduces stale audio/video embeddings across otherwise fresh turns.
- Speech transcript, non-speech audio observation, and visual observation are
  separate tagged evidence. Only the transcript can be attributed to the user.
- Preserve adapter `evidence_provenance`: only current image/video input may set
  `current_visual_input=true`. Audio, tool results, and prior dialogue must
  never be recast as something currently seen.
- Only the newest attached media is current perceptual evidence. Bounded prior
  text dialogue and sanitized visual observations may remain available for
  follow-up questions about an earlier attachment, but must be labeled as
  historical evidence. Cached media previews and raw media bytes must never be
  replayed as new attachments or recast as a current view.
- Browser session state is isolated in cookie-scoped IndexedDB and survives
  reloads and returning visits until the user explicitly presses Trash.
  Restored media is display-only. Ordinary submitted turns use a detached,
  sequence-numbered, hashed-cookie continuation journal; reload reconciliation
  starts from a full authoritative snapshot and then merges newer updates while
  live-call streams remain cancelable for verbal interruption.
- Local-harness barge-in is an eased duck followed by a sustained-speech pause.
  After the speaker stops, keep the unfinished reply paused through a bounded
  perception-only transcript check: intelligible non-echo speech yields and is
  queued as the next turn; empty or playback-echo capture resumes the reply.
  Pulse stream fades use raw linear volume units: fractional percentage strings
  are parsed as positive decibels on the deployed PulseAudio build.
- Portal web/document/memory tools are a server-pinned, explicit-opt-in
  allowlist. Preserve the no-key DuckDuckGo HTML discovery path derived from
  Omnius, public-only fetch validation and receipts, untrusted-result labels,
  50-round/call bounds, per-session memory/web indexes, live bounded
  traces, and Trash/TTL cleanup. Direct adapter tools remain client-owned and
  must not be auto-executed by the adapter.
- Never patch tool-routing failures with prompt-specific keyword lists,
  prefix/suffix matching, hand-written stemming, or other brittle lexical
  filters. Production routing must use typed capability-family contracts plus
  an evaluated classifier/reranker; low-confidence decisions fall back to
  bounded discovery. Validate routing changes against broad paraphrase,
  ambiguity, distractor, and negative-control suites rather than only the
  prompts that exposed the bug.
- Runtime environment awareness is an explicit `get_system_snapshot` tool, not
  an eager per-turn system blob. Keep ordinary system policy compact and the
  tool privacy-bounded: never add hostnames, addresses, routes, sockets,
  processes, credentials, or session content.
- User location is an explicit `get_user_location` tool populated only by a
  browser-side HTTPS lookup. Preserve field allowlisting, two-decimal
  coordinates, per-session TTL/Trash cleanup, and the invariant that raw IP and
  network-provider metadata never reach the portal, logs, or model.
- Live-call cognition is single-flight per browser call. Preserve strict VAD,
  cancellation of stale unanswered inference, bounded multi-segment audio
  consolidation, and the 45-second newest-audio cap.
- A live-call request sets `omni.require_speech=true`. If comprehension returns
  no transcript, the adapter must finalize before language/TTS; the portal keeps
  at most six dim Audio-context observations and consumes them with the next
  spoken turn.
- The Qwen3-TTS resident protocol must reset generation memory and samplers and
  create a fresh audio-generation helper between prompts. Matching profiles may
  reuse one PID and loaded weights; decoded request state may not.
- The Qwen3-TTS code2wav graph must retain state at the last real codec frame,
  never after rear padding. Run `runtime/verify_pcm_stream.py` against raw PCM
  after rebuilding; browser smoothing cannot satisfy this source-level gate.
- Never synthesize reasoning or an unresolved tool call.
- Never infer shell/task progress from command words, prefixes, suffixes, or an
  exit code alone. Shell steps carry a typed intent; filesystem progress needs
  an executor-observed before/after receipt for declared paths, and runtime
  changes remain unverified until a separate verification step succeeds.

## Durable voice memory

Voice source events must commit locally before embedding or admission-dependent
work. Preserve event timestamps and speaker attribution; semantic cache merges,
decay and rebuildable consolidation must never delete source events. The
`conversation_search` archive is authorized only for its device-owner voice
session. Browser memory and Trash/TTL remain isolated. Apply typed time windows
before semantic ranking, using IANA zones across DST. Validate capture, retrieval
and actual model answering separately, and disclose legacy timestamp uncertainty.
Honor the model's typed `after_retrieval` plan: successful complete `answer`
lookups enter an answer pass; `continue`, errors and incomplete scans retain
tool chaining. Never infer that transition from question keywords.
Preserve this phase through active virtual-context repacking.
Enforce a closed `tool_choice=none` phase before any tool dispatch. Format
recovery may retry its answer once with retained evidence, never another action.
Retain unattributed heard speech, but include it in conversation recaps only
when the recorded route addressed the agent. Never label ambient dialogue as
the device owner's words; `kind=all` keeps the full raw archive searchable.
Explicitly `AMBIGUOUS`/`OTHER` exchanges also stay out of default recaps:
generating a reply did not establish the speaker's identity or addressee.
See `docs/durable-voice-memory.md`.

## Generic device and terminal access

Hardware tools enumerate observed OS devices/interfaces and provide bounded raw
transports. Never hard-code attached products, VID/PID-to-firmware guesses,
application names, expected device lists, or probe packets into discovery or
routing. Descriptors and advertisements are untrusted labels; protocol identity
requires actual evidence chosen and validated by the reasoner. Preserve explicit
missing-driver, blocked-radio, permission, ownership and partial-inventory states.
Keep `get_system_snapshot` privacy bounds unchanged; detailed hardware/network
facts belong to the explicit peripheral tools. Serial handles and dedicated
terminal namespaces are session-owned and must release on Trash. Terminal
creation, input delivery, PTY closure and SSH startup are not completion or
authentication proof. Verify actual output/effects and process wait status.
See `docs/peripherals-and-terminals.md`.

## Host audio repair

Treat microphone capture and speaker playback as one acceptance criterion.
Play a known speech clip through the physical speakers, record it through the
physical microphone, and verify the captured words before accepting a change.
Also verify the ordinary desktop/default-device path. A monitor source, an
enumerated device, volume meters, command success, or one matching tone is not
proof that both physical directions work.

Preserve and inspect existing amplifier initialization, controller reset,
driver selection, runtime-power policy, and desktop defaults together. Do not
switch to a microphone-capable driver while dropping its speaker repair or
resetting through the wrong driver. Back up the working state, guard a live
handoff with rollback, and disarm the guard once joint verification passes so
it cannot silently revert a successful repair during follow-up checks.

The local Razer workstation's verified repair and recovery notes are in
`docs/local-audio-duplex.md`. These are observed host-specific instructions,
not portable discovery rules or settings to apply to other machines.

## CUDA deployment policy

This host uses the ollama-unify GPU lease broker. Before creating, starting,
or resizing any Docker/container/service deployment that uses CUDA:

1. Run `docker gpu discover` and inspect broker policy.
2. Use `docker gpu run --owner NAME --vram-mib MIB --gpu GPU_UUID` for a
   foreground workload, or scoped acquire → residency → ready → prepare/resize
   → release for independently supervised services.
3. Set the external process's `CUDA_VISIBLE_DEVICES` to exactly the reserved
   UUIDs. Do not add unreserved GPUs.
4. Read `/usr/local/share/ollama-unify/AGENTS.md` before changing the service
   lifecycle on this host.
5. Do not use a static free-VRAM scan or anonymous CUDA allocation. Keep
   Ollama `num_gpu` automatic (`-1`); it is a layer count, not a GPU selector.

`portal/start.sh` implements the scoped protocol and verifies actual CUDA
residency. Do not weaken that check or introduce a CPU fallback.

The portable `qwen-omni-daemon` refuses direct Linux mode when it detects the
broker. macOS and Windows use the direct supervisor with platform-native GPU
builds and service managers; see `docs/services.md`.

NVIDIA Tegra modules (Jetson) have an integrated GPU, no broker, and no
`nvidia-smi` compute-app accounting. Residency there is proven from each
worker's own `nvgpu`/`nvmap` device handles through
`qwen_omni_adapters.accelerator`; see `docs/arm-jetson.md`. Route every
residency question through that module rather than calling `nvidia-smi`
directly, and do not relax it into a CPU fallback on any host.

## Safe workflow

```bash
./scripts/bootstrap.sh                 # install/build/pull/resolve
.venv/bin/qwen-omni doctor --deployment
./scripts/validate.sh
./portal/start.sh --daemon
./portal/start.sh --status
./portal/start.sh --stop
```

The supervisor must publish the tunnel only after local health, exact-text,
and GPU TTS smoke gates pass. Component services bind to loopback. Never log or
commit the generated access token or full capability URL.

## Change map and synchronized artifacts

When changing the public request/response contract, update all of:

- `src/qwen_omni_adapters/contract.py`
- `docs/protocol.md`
- `docs/schema/request-v1.schema.json`
- `docs/schema/response-v1.schema.json`
- `runtime/adapter_server.py`
- both clients and contract tests

When changing voice fields, also update `portal/voice-profile.json`, the voice
schema, portal validation/UI, TTS wrapper, and tests. When changing streaming
events, update portal backend, browser parser, smoke test, and protocol docs.

## Required regression gates

- `./scripts/validate.sh` passes.
- `think:false` produces no thinking channel; `think:true` produces a separate
  thinking channel against the real Ollama tag.
- red → blue → red media produces red → blue → red observations.
- quiet/click/steady-noise VAD fixtures submit zero calls; sustained speech and
  sustained alarm submit one each.
- rapid call segments consolidate into one bounded pending turn and do not
  create parallel requests from the same browser call.
- camera-enabled nonvisual turns attach no ambient frame and make no visual
  claim; a structured camera request adds only the newly captured evidence.
- sound-only `require_speech` fixtures call comprehension only, never language
  or TTS, and bounded Audio-context fixtures retain at most six entries;
- location fixtures prove session isolation, Trash cleanup, and removal of raw
  IP/provider fields before any upstream model request;
- audio-only adapter fixtures mark `current_visual_input=false`; location and
  web fixtures preserve producing-tool authority, source URL, and claim limits;
- two simultaneous sessions receive only their own marker and expose at most
  aggregate active/queued counts.
- background work performs a task-alignment self-check after each concrete
  result, and terminal checkpoints assess criteria and cite the freshest
  evidence rather than an older successful action.
- background audit state separates knowledge from environment mutation, repeated
  evidence slots trigger replanning/context renewal, and post-mutation
  completion cites verification from the current environment version.
- successful informational probes do not count as milestone progress; progress
  and completion cite a typed source acquisition, mutation, external
  interaction, or verification receipt.
- TTS returns valid 24 kHz mono PCM16 WAV; streaming returns ordered PCM chunks,
  repeated matching-profile prompts reuse one resident worker PID, and an
  A → B → A synthesize/transcribe gate returns A → B → A without one-turn lag.
- Browser cache restore/expiry/clear and runtime-environment privacy tests pass.
- Structured streaming completes memory-write→memory-search→final; DuckDuckGo
  HTML result redirects and snippets decode, session-index recall avoids
  another network search, web fetch blocks private/local destinations, and
  another session retrieves no web, memory, or document excerpts.
- CUDA PIDs are resident only on the leased UUID; on Tegra, every CUDA worker
  holds an integrated-GPU device handle and the `nvmap` allocator.

## Storage and cleanup

Weights and materialized views are never committed. `runtime-data/components`
is derived from the installed Ollama sidecar and normally removed on clean
shutdown. Run `./scripts/cleanup_runtime.sh` for a dry run, then
`./scripts/cleanup_runtime.sh --apply` only after confirming the supervisor is
stopped.

For build/release work, delete run-local safetensors, full-precision GGUFs,
partials, and redundant quantizations only after Ollama/Hugging Face uploads
and remote verification have succeeded. List exact candidates and measure the
directory first. Never recursively clean a repository root, cache root,
`$HOME`, or `/srv/ollama/models`; never manually delete Ollama blobs. Remove an
obsolete tag with `ollama rm <exact-tag>` after verifying it is no longer used.

Keep source revisions, manifests, digests, Modelfiles, licenses, test reports,
and compact release evidence.

Required structured tool decisions default to deterministic sampling; preserve
explicit client sampling controls and ordinary answer sampling defaults.
