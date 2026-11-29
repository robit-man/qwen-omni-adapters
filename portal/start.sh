#!/usr/bin/env bash
set -Eeuo pipefail

umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
SCRIPT_PATH="$SCRIPT_DIR/start.sh"
PYTHON_BIN=${OMNI_PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}
MODEL=${OMNI_MODEL:-robit/qwen3.8-27b-e03-obliterated-omni:q4km}
LANGUAGE_MODEL=${OMNI_LANGUAGE_MODEL:-robit/qwen3.8-27b-obliterated-e03:27b}
RUNTIME_ROOT=${OMNI_PORTAL_RUNTIME_ROOT:-$REPO_ROOT/runtime-data}
CACHE_DIR=${OMNI_COMPONENT_CACHE:-$RUNTIME_ROOT/components}
STATE_DIR=${OMNI_PORTAL_STATE_DIR:-$RUNTIME_ROOT/state}
LOG_DIR=${OMNI_PORTAL_LOG_DIR:-$RUNTIME_ROOT/logs}
SESSION_LOG_DIR=${OMNI_PORTAL_SESSION_LOG_DIR:-$RUNTIME_ROOT/session-logs}

COMP_PORT=${OMNI_COMPREHENSION_PORT:-8901}
TTS_PORT=${OMNI_TTS_PORT:-8892}
ADAPTER_PORT=${OMNI_ADAPTER_PORT:-8910}
PORTAL_PORT=${OMNI_PORTAL_PORT:-8920}
LAYA_PORT=${OMNI_LAYA_PORT:-8930}
LAYA_PYTHON=${OMNI_LAYA_PYTHON:-$REPO_ROOT/.laya-venv/bin/python}
POINTING_PORT=${OMNI_POINTING_PORT:-8940}
POINTING_PYTHON=${OMNI_POINTING_PYTHON:-${OMNI_POINTING_VENV:-$REPO_ROOT/.pointing-venv}/bin/python}
POINTING_ENABLED=${OMNI_ENABLE_POINTING:-0}
DECISION_ENABLED=${OMNI_DECISION_PLANE_ENABLED:-1}
METRICS_PORT=${OMNI_CLOUDFLARED_METRICS_PORT:-49312}
COMP_VRAM_MIB=${OMNI_COMPREHENSION_VRAM_MIB:-45000}
COMP_CONTEXT_TOKENS=${OMNI_COMPREHENSION_CONTEXT_TOKENS:-65536}
COMP_PARALLEL_SLOTS=${OMNI_COMPREHENSION_PARALLEL:-1}
TTS_CONTEXT_TOKENS=${OMNI_TTS_CONTEXT_TOKENS:-0}
LLAMA_BIN_DIR="$REPO_ROOT/vendor/llama.cpp/build/bin"
INKLING_NATIVE=0
COMP_SERVER_ARGS=()
if [[ "$MODEL" == robit/inkling-2-mini-omni:* ]]; then
  INKLING_NATIVE=1
  LLAMA_BIN_DIR="$REPO_ROOT/vendor/llama.cpp-inkling/build/bin"
  COMP_CONTEXT_TOKENS=${OMNI_COMPREHENSION_CONTEXT_TOKENS:-8192}
  TTS_CONTEXT_TOKENS=${OMNI_TTS_CONTEXT_TOKENS:-2048}
  COMP_SERVER_ARGS=(
    --cache-type-k "${OMNI_COMPREHENSION_CACHE_TYPE_K:-q8_0}"
    --cache-type-v "${OMNI_COMPREHENSION_CACHE_TYPE_V:-q8_0}"
    --flash-attn on --batch-size 128 --ubatch-size 128 --cache-ram 0 --no-cache-idle-slots
  )
fi

SUPERVISOR_PID_FILE="$STATE_DIR/supervisor.pid"
ACCESS_URL_FILE="$STATE_DIR/access-url.txt"
TOKEN_FILE="$STATE_DIR/access-token.txt"
GPU_FILE="$STATE_DIR/comprehension-gpu.txt"
GPU_LEASE_FILE="$STATE_DIR/gpu-lease-token.txt"
TTS_ACTIVE_PID_FILE="$STATE_DIR/tts-active.pid"
SUPERVISOR_LOG="$LOG_DIR/supervisor.log"
CACHE_MARKER="$CACHE_DIR/.robit-omni-portal-cache"

SIDECAR_PROFILE=legacy-cascade
SPLIT_PROJECTOR=0
CACHE_IDENTITY=""
COMP_MODEL_GGUF="$CACHE_DIR/comprehension-model.gguf"
COMP_PROJECTOR_GGUF="$CACHE_DIR/comprehension-projector.gguf"
ADAPTER_COMPREHENSION_MODEL=local-qwen3-omni
ADAPTER_LANGUAGE_API=${OMNI_LANGUAGE_API:-ollama}
ADAPTER_LANGUAGE_URL=${OMNI_LANGUAGE_URL:-http://127.0.0.1:11434}
ADAPTER_LANGUAGE_MODEL=$LANGUAGE_MODEL
SPECULATIVE_TYPE=${OMNI_SPECULATIVE_TYPE:-}
COMP_SPEC_ARGS=()

COMP_PID=""
TTS_PID=""
ADAPTER_PID=""
PORTAL_PID=""
LAYA_PID=""
POINTING_PID=""
TUNNEL_PID=""
HEARTBEAT_PID=""
SMOKE_PID=""
LEASE_TOKEN=""
CLEANING_UP=0

log() {
  printf '[omni-portal] %s\n' "$*"
}

die() {
  log "ERROR: $*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || die "required command is missing: $1"
}

verify_language_model() {
  local logical_sources
  local language_sources
  logical_sources=$(ollama show "$MODEL" --modelfile | awk '$1 == "FROM" {print $2}')
  language_sources=$(ollama show "$LANGUAGE_MODEL" --modelfile | awk '$1 == "FROM" {print $2}')
  [[ -n "$logical_sources" && "$logical_sources" == "$language_sources" ]] \
    || die "OMNI_LANGUAGE_MODEL does not reference the combined tag's base/projector blobs"
  log "verified language backend shares the combined tag's standard blobs"
}

resolve_runtime_profile() {
  local resolved
  local default_comp_disable_thinking=0
  local default_comp_repeat_penalty=1.0
  local default_language_context_probe=0
  resolved=$("$PYTHON_BIN" -m qwen_omni_adapters resolve "$MODEL")
  SIDECAR_PROFILE=$(jq -r '.profile // "legacy-cascade"' <<<"$resolved")
  CACHE_IDENTITY=$(jq -er '.layer.digest' <<<"$resolved")
  if [[ "$SIDECAR_PROFILE" == trained-audio-bridge ]]; then
    COMP_MODEL_GGUF=$(jq -er '.standard_layers.language_model.path' <<<"$resolved")
    local vision_projector
    vision_projector=$(jq -er '.standard_layers.projector.path' <<<"$resolved")
    [[ -f "$COMP_MODEL_GGUF" ]] || die "audio-bridge language model blob is missing"
    [[ -f "$vision_projector" ]] || die "audio-bridge projector blob is missing"
    ADAPTER_COMPREHENSION_MODEL=local-audio-bridge
    ADAPTER_LANGUAGE_API=openai
    ADAPTER_LANGUAGE_URL="http://127.0.0.1:$COMP_PORT/v1/chat/completions"
    ADAPTER_LANGUAGE_MODEL=local-audio-bridge
    default_language_context_probe=1
    default_comp_disable_thinking=1
    if jq -e '.split_projector == true' >/dev/null <<<"$resolved"; then
      SPLIT_PROJECTOR=1
    else
      COMP_PROJECTOR_GGUF=$vision_projector
      default_comp_repeat_penalty=1.1
      if [[ -z "$SPECULATIVE_TYPE" ]]; then
        SPECULATIVE_TYPE=ngram-simple
      fi
    fi
    log "resolved trained audio bridge; one local trunk will serve media and language"
  fi
  ADAPTER_COMPREHENSION_DISABLE_THINKING=${OMNI_COMPREHENSION_DISABLE_THINKING-$default_comp_disable_thinking}
  ADAPTER_COMPREHENSION_REPEAT_PENALTY=${OMNI_COMPREHENSION_REPEAT_PENALTY-$default_comp_repeat_penalty}
  ADAPTER_LANGUAGE_CONTEXT_PROBE=${OMNI_LANGUAGE_LLAMA_CONTEXT_PROBE-$default_language_context_probe}
  if [[ ${OMNI_LANGUAGE_DISABLE_THINKING+x} ]]; then
    ADAPTER_LANGUAGE_DISABLE_THINKING=$OMNI_LANGUAGE_DISABLE_THINKING
  else
    # Template policy belongs to the logical tag, not local-audio-bridge.
    ADAPTER_LANGUAGE_DISABLE_THINKING=$("$PYTHON_BIN" - "$MODEL" <<'PY'
import sys
from qwen_omni_adapters.model_catalog import MODEL_BY_TAG

profile = MODEL_BY_TAG.get(sys.argv[1])
print("1" if profile and profile.language_disable_thinking else "0")
PY
)
  fi
  if [[ -n "$SPECULATIVE_TYPE" ]]; then
    COMP_SPEC_ARGS=(--spec-type "$SPECULATIVE_TYPE")
  fi
}

wait_http() {
  local url=$1
  local label=$2
  local timeout=${3:-900}
  local child_pid=${4:-}
  local started=$SECONDS
  while (( SECONDS - started < timeout )); do
    if curl -fsS --max-time 5 "$url" >/dev/null 2>&1; then
      log "$label is ready"
      return 0
    fi
    if [[ -n "$child_pid" ]] && ! kill -0 "$child_pid" 2>/dev/null; then
      die "$label process exited before readiness"
    fi
    sleep 1
  done
  die "$label did not become ready within ${timeout}s"
}

wait_http_child() {
  local url=$1
  local timeout=$2
  local child_pid=$3
  local started=$SECONDS
  while (( SECONDS - started < timeout )); do
    if curl -fsS --max-time 5 "$url" >/dev/null 2>&1; then
      return 0
    fi
    if ! kill -0 "$child_pid" 2>/dev/null; then
      return 1
    fi
    sleep 1
  done
  return 1
}

terminate_child() {
  local pid=$1
  local label=$2
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    log "stopping $label (pid $pid)"
    kill -TERM "$pid" 2>/dev/null || true
    local started=$SECONDS
    while kill -0 "$pid" 2>/dev/null && (( SECONDS - started < 45 )); do
      sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
      if [[ ${OLLAMA_UNIFY_GPU_LEASE_SUPERVISED:-0} == 1 ]]; then
        log "$label is still stopping; retaining the parent reservation without forced termination"
        while kill -0 "$pid" 2>/dev/null; do sleep 1; done
      else
        log "$label did not stop gracefully; killing exact pid $pid"
        kill -KILL "$pid" 2>/dev/null || true
      fi
    fi
    wait "$pid" 2>/dev/null || true
  fi
}

terminate_process_group() {
  local pid=$1
  local label=$2
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    log "stopping $label process group (leader $pid)"
    kill -TERM -- "-$pid" 2>/dev/null || true
    local started=$SECONDS
    while kill -0 "$pid" 2>/dev/null && (( SECONDS - started < 15 )); do
      sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
      log "$label did not stop gracefully; killing process group $pid"
      kill -KILL -- "-$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
  fi
}

terminate_pid_file() {
  local file=$1
  local label=$2
  if [[ ! -s "$file" ]]; then
    return
  fi
  local pid
  pid=$(sed -n '1p' "$file")
  if [[ "$pid" =~ ^[0-9]+$ ]]; then
    terminate_child "$pid" "$label"
  fi
  if [[ -f "$file" ]]; then unlink "$file"; fi
}

cleanup_cache() {
  if [[ ${OMNI_KEEP_CACHE:-0} == 1 ]] || [[ ! -f "$CACHE_MARKER" ]]; then
    return
  fi
  log "removing portal-owned disposable component cache"
  local file
  for file in \
    "$CACHE_DIR/comprehension-model.gguf" \
    "$CACHE_DIR/comprehension-projector.gguf" \
    "$CACHE_DIR/tts-model.gguf" \
    "$CACHE_DIR/tts-projector.gguf" \
    "$CACHE_MARKER"; do
    if [[ -f "$file" ]]; then
      unlink "$file"
    fi
  done
  rmdir "$CACHE_DIR" 2>/dev/null || true
}

cleanup_session_logs() {
  [[ -d "$SESSION_LOG_DIR" ]] || return
  local file
  shopt -s nullglob
  for file in "$SESSION_LOG_DIR"/*.json "$SESSION_LOG_DIR"/*.tmp; do
    if [[ -f "$file" ]]; then
      unlink "$file"
    fi
  done
  shopt -u nullglob
  rmdir "$SESSION_LOG_DIR" 2>/dev/null || true
}

cleanup() {
  if (( CLEANING_UP )); then
    return
  fi
  CLEANING_UP=1
  # systemd may signal the whole cgroup while EXIT/TERM traps are pending.
  # Finish worker teardown and lease release even when a child exits by signal.
  trap - EXIT
  trap '' INT TERM
  set +e
  terminate_child "$TUNNEL_PID" "Cloudflare tunnel"
  terminate_child "$SMOKE_PID" "pre-tunnel smoke gate"
  terminate_child "$PORTAL_PID" "portal"
  terminate_child "$ADAPTER_PID" "adapter"
  terminate_child "$POINTING_PID" "CUDA pointing worker"
  terminate_child "$TTS_PID" "TTS wrapper"
  terminate_child "$LAYA_PID" "Laya decision plane"
  terminate_pid_file "$TTS_ACTIVE_PID_FILE" "TTS CUDA worker"
  terminate_child "$COMP_PID" "broker-scoped comprehension worker"
  terminate_process_group "$HEARTBEAT_PID" "GPU lease heartbeat"
  if [[ -n "$LEASE_TOKEN" && ${OLLAMA_UNIFY_GPU_LEASE_SUPERVISED:-0} != 1 ]]; then
    log "releasing scoped GPU lease"
    docker gpu release "$LEASE_TOKEN" >/dev/null 2>&1 || true
    LEASE_TOKEN=""
  fi
  cleanup_session_logs
  cleanup_cache
  if [[ -f "$SUPERVISOR_PID_FILE" ]]; then unlink "$SUPERVISOR_PID_FILE"; fi
  if [[ -f "$ACCESS_URL_FILE" ]]; then unlink "$ACCESS_URL_FILE"; fi
  if [[ -f "$TOKEN_FILE" ]]; then unlink "$TOKEN_FILE"; fi
  if [[ -f "$GPU_FILE" ]]; then unlink "$GPU_FILE"; fi
  if [[ -f "$GPU_LEASE_FILE" ]]; then unlink "$GPU_LEASE_FILE"; fi
  if [[ -f "$TTS_ACTIVE_PID_FILE" ]]; then unlink "$TTS_ACTIVE_PID_FILE"; fi
  log "shutdown complete"
}

service_is_running() {
  [[ -f "$SUPERVISOR_PID_FILE" ]] || return 1
  local pid
  pid=$(sed -n '1p' "$SUPERVISOR_PID_FILE")
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

show_status() {
  if service_is_running; then
    local pid
    pid=$(sed -n '1p' "$SUPERVISOR_PID_FILE")
    log "running (pid $pid)"
    if [[ -s "$ACCESS_URL_FILE" ]]; then sed -n '1p' "$ACCESS_URL_FILE"; fi
    return 0
  fi
  log "not running"
  return 1
}

stop_daemon() {
  if ! service_is_running; then
    log "portal is not running"
    return 0
  fi
  local pid
  pid=$(sed -n '1p' "$SUPERVISOR_PID_FILE")
  log "requesting supervisor shutdown (pid $pid)"
  kill -TERM "$pid"
  local started=$SECONDS
  while kill -0 "$pid" 2>/dev/null && (( SECONDS - started < 60 )); do
    sleep 1
  done
  if kill -0 "$pid" 2>/dev/null; then
    die "supervisor did not stop within 60s; inspect $SUPERVISOR_LOG"
  fi
  log "portal stopped"
}

start_daemon() {
  mkdir -p "$STATE_DIR" "$LOG_DIR"
  chmod 700 "$RUNTIME_ROOT" "$STATE_DIR" "$LOG_DIR" 2>/dev/null || true
  if service_is_running; then
    show_status
    return
  fi
  if [[ -f "$ACCESS_URL_FILE" ]]; then unlink "$ACCESS_URL_FILE"; fi
  log "starting detached supervisor; progress log: $SUPERVISOR_LOG"
  nohup setsid "$SCRIPT_PATH" --foreground >"$SUPERVISOR_LOG" 2>&1 </dev/null &
  local pid=$!
  printf '%s\n' "$pid" >"$SUPERVISOR_PID_FILE"
  local started=$SECONDS
  while (( SECONDS - started < 1800 )); do
    if [[ -s "$ACCESS_URL_FILE" ]]; then
      log "deployment ready"
      sed -n '1p' "$ACCESS_URL_FILE"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      log "supervisor exited; recent log follows" >&2
      tail -80 "$SUPERVISOR_LOG" >&2 || true
      return 1
    fi
    sleep 1
  done
  die "deployment did not publish a URL within 30 minutes; inspect $SUPERVISOR_LOG"
}

check_port_available() {
  local port=$1
  local label=$2
  if ss -ltn | awk '{print $4}' | grep -Eq "(^|:)$port$"; then
    die "$label port $port is already in use"
  fi
}

prepare_cache() {
  local required=(
    "$CACHE_DIR/tts-model.gguf"
    "$CACHE_DIR/tts-projector.gguf"
  )
  if [[ "$SIDECAR_PROFILE" != trained-audio-bridge ]]; then
    required+=(
      "$CACHE_DIR/comprehension-model.gguf"
      "$CACHE_DIR/comprehension-projector.gguf"
    )
  elif ((SPLIT_PROJECTOR)); then
    required+=("$COMP_PROJECTOR_GGUF")
  fi
  local missing=0
  local file
  for file in "${required[@]}"; do
    [[ -f "$file" ]] || missing=1
  done
  if [[ ! -f "$CACHE_MARKER" || $(<"$CACHE_MARKER") != "$CACHE_IDENTITY" ]]; then
    missing=1
  fi
  if (( ! missing )); then
    log "reusing complete component cache: $CACHE_DIR"
    return
  fi
  local free_kib
  free_kib=$(df -Pk "$RUNTIME_ROOT" | awk 'NR==2 {print $4}')
  local required_free_gib=30
  if ((SPLIT_PROJECTOR)); then
    log "materializing combined audio and vision projector and two verified TTS views"
  elif [[ "$SIDECAR_PROFILE" == trained-audio-bridge ]]; then
    required_free_gib=4
  fi
  (( free_kib >= required_free_gib * 1024 * 1024 )) \
    || die "at least $required_free_gib GiB free is required to prepare the component cache"
  mkdir -p "$CACHE_DIR"
  if [[ "$SIDECAR_PROFILE" == trained-audio-bridge ]]; then
    log "materializing two verified TTS views from the lightweight sidecar"
  else
    log "materializing four verified runtime views from the installed Ollama sidecar"
  fi
  "$PYTHON_BIN" -m qwen_omni_adapters prepare "$MODEL" --out "$CACHE_DIR" --overwrite
  printf '%s\n' "$CACHE_IDENTITY" >"$CACHE_MARKER"
}

choose_gpu() {
  log "discovering broker-approved CUDA placement" >&2
  local discovery
  discovery=$(docker gpu discover)
  local broker_status
  broker_status=$(docker gpu status)
  local selected=${OMNI_COMPREHENSION_GPU_UUID:-}
  if [[ -n "$selected" ]]; then
    jq -e --arg uuid "$selected" '.gpus[] | select(.uuid == $uuid and .selected_for_ollama == true)' <<<"$discovery" >/dev/null \
      || die "requested comprehension GPU is not broker-selected: $selected"
  else
    selected=$(jq -nr \
      --argjson discovery "$discovery" \
      --argjson status "$broker_status" \
      --argjson required "$COMP_VRAM_MIB" '
        [$status.leases[]?
          | select(.state == "pending" or .state == "active" or .state == "revoking")
          | .gpu_uuids[]] as $claimed
        | [$discovery.gpus[]
            | select(.selected_for_ollama == true and .total_mib >= $required)
            | .uuid as $uuid
            | select(($claimed | index($uuid)) == null)]
        | sort_by(.free_mib) | reverse | .[0].uuid // empty
      ')
  fi
  [[ -n "$selected" ]] || die "no broker-selected GPU can host the comprehension reservation"
  printf '%s\n' "$selected" >"$GPU_FILE"
  printf '%s' "$selected"
}

initialize_portal_token() {
  local portal_token=${OMNI_PORTAL_TOKEN:-}
  local persistent=${OMNI_PORTAL_PERSISTENT_TOKEN_FILE:-}
  if [[ -z "$portal_token" && -n "$persistent" && -f "$persistent" ]]; then
    portal_token=$(<"$persistent")
  fi
  if [[ -z "$portal_token" ]]; then
    portal_token=$(openssl rand -base64 36 | tr -d '=+/\n' | cut -c1-40)
  fi
  [[ ${#portal_token} -ge 24 ]] || die "portal token must contain at least 24 characters"
  printf '%s\n' "$portal_token" >"$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
  if [[ -n "$persistent" ]]; then
    printf '%s\n' "$portal_token" >"$persistent"
    chmod 600 "$persistent"
  fi
  printf '%s' "$portal_token"
}

start_public_tunnel() {
  if [[ ${OMNI_PORTAL_EXTERNAL_TUNNEL:-0} == 1 ]]; then
    local ready=${OMNI_PORTAL_EXTERNAL_TUNNEL_READY_FILE:?external ingress needs a readiness path}
    if [[ ! -f "$ready" ]]; then
      # A volatile outer-service marker gates first publication. Internal GPU
      # restarts retain it and the independently supervised ingress process.
      : >"$LOG_DIR/cloudflared.log"
      touch "$ready"
    fi
    log "using independently supervised public ingress"
    TUNNEL_PID=""
  else
    log "starting Cloudflare quick tunnel"
    cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORTAL_PORT" \
      --metrics "127.0.0.1:$METRICS_PORT" --loglevel info \
      >"$LOG_DIR/cloudflared.log" 2>&1 &
    TUNNEL_PID=$!
  fi
}

run_foreground() {
  cd "$REPO_ROOT"
  mkdir -p "$RUNTIME_ROOT" "$STATE_DIR" "$LOG_DIR"
  chmod 700 "$RUNTIME_ROOT" "$STATE_DIR" "$LOG_DIR" 2>/dev/null || true
  printf '%s\n' "$$" >"$SUPERVISOR_PID_FILE"
  trap cleanup EXIT
  trap 'cleanup; exit 0' INT TERM

  require_command curl
  require_command cloudflared
  require_command docker
  require_command ffmpeg
  require_command jq
  require_command nvidia-smi
  require_command openssl
  require_command setsid
  require_command ss
  [[ -x "$PYTHON_BIN" ]] || die "repository Python is missing: $PYTHON_BIN (run ./scripts/bootstrap.sh)"
  [[ -x "$LLAMA_BIN_DIR/llama-server" ]] || die "llama-server is missing for $MODEL (run OMNI_MODEL=$MODEL ./scripts/build_llama_cpp.sh)"
  [[ -x "$LLAMA_BIN_DIR/llama-tts" ]] || die "llama-tts is missing for $MODEL (run OMNI_MODEL=$MODEL ./scripts/build_llama_cpp.sh)"
  if [[ "$POINTING_ENABLED" == 1 ]]; then
    [[ -x "$POINTING_PYTHON" ]] \
      || die "pointing runtime is missing: run ./scripts/bootstrap_pointing.sh"
    check_port_available "$POINTING_PORT" "pointing"
  fi

  check_port_available "$COMP_PORT" "comprehension"
  check_port_available "$TTS_PORT" "TTS"
  check_port_available "$ADAPTER_PORT" "adapter"
  check_port_available "$PORTAL_PORT" "portal"
  if [[ "$DECISION_ENABLED" != 0 && -x "$LAYA_PYTHON" ]]; then
    check_port_available "$LAYA_PORT" "Laya decision plane"
  fi
  check_port_available "$METRICS_PORT" "cloudflared metrics"

  if ! ollama show "$MODEL" >/dev/null 2>&1; then
    log "model is not installed; pulling $MODEL"
    ollama pull "$MODEL"
  fi
  resolve_runtime_profile
  if [[ "$SIDECAR_PROFILE" != trained-audio-bridge ]]; then
    if ! ollama show "$LANGUAGE_MODEL" >/dev/null 2>&1; then
      log "language backend is not installed; pulling $LANGUAGE_MODEL"
      ollama pull "$LANGUAGE_MODEL"
    fi
    verify_language_model
  fi
  prepare_cache

  local decision_ready=0
  if [[ "$DECISION_ENABLED" != 0 && -x "$LAYA_PYTHON" ]]; then
    log "starting resident Laya decision plane"
    OMNI_LAYA_PORT="$LAYA_PORT" \
    OMNI_DECISION_TRACE_FILE="$RUNTIME_ROOT/decision-traces.jsonl" \
    "$LAYA_PYTHON" "$REPO_ROOT/runtime/laya_server.py" \
      >"$LOG_DIR/laya.log" 2>&1 &
    LAYA_PID=$!
    if wait_http_child "http://127.0.0.1:$LAYA_PORT/health" 1800 "$LAYA_PID"; then
      decision_ready=1
      log "resident Laya decision plane is warm and ready"
    else
      log "Laya unavailable; continuing with the deliberative fallback"
      terminate_child "$LAYA_PID" "Laya decision plane"
      LAYA_PID=""
    fi
  else
    log "Laya runtime unavailable or disabled; continuing with the deliberative fallback"
  fi

  local gpu_uuid
  if [[ ${OLLAMA_UNIFY_GPU_LEASE_SUPERVISED:-0} == 1 ]]; then
    gpu_uuid=${CUDA_VISIBLE_DEVICES:-}
    LEASE_TOKEN=${OLLAMA_UNIFY_GPU_LEASE:-}
    [[ "$gpu_uuid" =~ ^GPU-[A-Za-z0-9-]+$ && -n "$LEASE_TOKEN" ]] \
      || die "supervised startup requires one exact GPU UUID and its existing lease"
    docker gpu status | jq -e --arg token "$LEASE_TOKEN" --arg uuid "$gpu_uuid" '
      .leases[]? | select(.token == $token and .owner == "robit-omni-phone-portal"
        and .state == "pending" and .gpu_uuids == [$uuid])
    ' >/dev/null || die "inherited lease does not reserve the supervisor-selected GPU"
    printf '%s\n' "$gpu_uuid" >"$GPU_FILE"
    log "using parent-supervised CUDA reservation on $gpu_uuid"
  else
    gpu_uuid=$(choose_gpu)
    log "acquiring ${COMP_VRAM_MIB} MiB scoped CUDA lease on $gpu_uuid"
    LEASE_TOKEN=$(docker gpu acquire \
      --owner robit-omni-phone-portal \
      --justification "Qwen Omni comprehension and speech service ($MODEL)" \
      --expected-duration "${OMNI_GPU_LEASE_EXPECTED_DURATION:-86400}" \
      --vram-mib "$COMP_VRAM_MIB" \
      --gpu "$gpu_uuid" \
      --token-only)
  fi
  [[ -n "$LEASE_TOKEN" ]] || die "GPU broker returned an empty lease token"
  printf '%s\n' "$LEASE_TOKEN" >"$GPU_LEASE_FILE"
  if [[ ${OLLAMA_UNIFY_GPU_LEASE_SUPERVISED:-0} == 1 && -n ${OMNI_GPU_DRAIN_FILE:-} ]]; then
    "$PYTHON_BIN" "$SCRIPT_DIR/gpu_lease.py" starting \
      || die "could not establish supervised startup admission gate"
  fi
  if [[ ${OLLAMA_UNIFY_GPU_LEASE_SUPERVISED:-0} != 1 ]]; then
    setsid docker gpu heartbeat "$LEASE_TOKEN" --watch \
      >"$LOG_DIR/gpu-heartbeat.log" 2>&1 &
    HEARTBEAT_PID=$!
  fi

  local depth_arguments layer_count=99
  local -a loop_arguments=()
  depth_arguments=$("$PYTHON_BIN" -m qwen_omni_adapters.recurrence "$COMP_MODEL_GGUF") \
    || die "invalid comprehension recurrence configuration"
  if [[ -n "$depth_arguments" ]]; then
    read -r -a loop_arguments <<<"$depth_arguments"
    layer_count=all
    COMP_SPEC_ARGS=()
  fi
  log "starting CUDA comprehension on exact reservation $gpu_uuid"
  CUDA_VISIBLE_DEVICES="$gpu_uuid" \
  HIP_VISIBLE_DEVICES=-1 \
  ROCR_VISIBLE_DEVICES=-1 \
  "$LLAMA_BIN_DIR/llama-server" \
    -m "$COMP_MODEL_GGUF" \
    --mmproj "$COMP_PROJECTOR_GGUF" \
    --host 127.0.0.1 --port "$COMP_PORT" \
    --jinja -ngl "$layer_count" -c "$COMP_CONTEXT_TOKENS" \
    --parallel "$COMP_PARALLEL_SLOTS" \
    "${COMP_SERVER_ARGS[@]}" \
    "${loop_arguments[@]}" \
    "${COMP_SPEC_ARGS[@]}" \
    >"$LOG_DIR/comprehension.log" 2>&1 &
  COMP_PID=$!
  wait_http "http://127.0.0.1:$COMP_PORT/health" "CUDA comprehension" 1200 "$COMP_PID"
  local residency_started=$SECONDS
  while ! nvidia-smi \
    --query-compute-apps=pid,gpu_uuid,used_memory \
    --format=csv,noheader,nounits \
    | awk -F, -v pid="$COMP_PID" -v uuid="$gpu_uuid" '
        { gsub(/^ +| +$/, "", $1); gsub(/^ +| +$/, "", $2) }
        $1 == pid && $2 == uuid { found=1 }
        END { exit !found }
      '; do
    kill -0 "$COMP_PID" 2>/dev/null \
      || die "comprehension exited before CUDA residency verification"
    (( SECONDS - residency_started < 120 )) \
      || die "comprehension did not become resident on reserved GPU $gpu_uuid"
    sleep 1
  done
  if [[ ${OLLAMA_UNIFY_GPU_LEASE_SUPERVISED:-0} != 1 ]]; then
    docker gpu ready "$LEASE_TOKEN" >/dev/null
  fi
  log "CUDA comprehension is resident on its exact reservation"

  local pointing_url=""
  if [[ "$POINTING_ENABLED" == 1 ]]; then
    log "starting broker-scoped on-demand CUDA pointing control plane"
    CUDA_VISIBLE_DEVICES="$gpu_uuid" \
    HIP_VISIBLE_DEVICES=-1 \
    ROCR_VISIBLE_DEVICES=-1 \
    OLLAMA_UNIFY_GPU_LEASE="$LEASE_TOKEN" \
    OMNI_POINTING_GPU_UUID="$gpu_uuid" \
    OMNI_POINTING_HOST=127.0.0.1 \
    OMNI_POINTING_PORT="$POINTING_PORT" \
    "$POINTING_PYTHON" "$REPO_ROOT/runtime/pointing_server.py" \
      >"$LOG_DIR/pointing.log" 2>&1 &
    POINTING_PID=$!
    wait_http "http://127.0.0.1:$POINTING_PORT/healthz" "pointing control plane" 60 "$POINTING_PID"
    pointing_url="http://127.0.0.1:$POINTING_PORT"
  fi

  log "starting broker-coordinated CUDA TTS wrapper"
  CUDA_VISIBLE_DEVICES="$gpu_uuid" \
  HIP_VISIBLE_DEVICES=-1 \
  ROCR_VISIBLE_DEVICES=-1 \
  OLLAMA_UNIFY_GPU_LEASE="$LEASE_TOKEN" \
  OMNI_OLLAMA_MODEL="$MODEL" \
  OMNI_COMPONENT_CACHE="$CACHE_DIR" \
  OMNI_TTS_MODEL_GGUF="$CACHE_DIR/tts-model.gguf" \
  OMNI_TTS_PROJECTOR_GGUF="$CACHE_DIR/tts-projector.gguf" \
  LLAMA_TTS_BIN="$LLAMA_BIN_DIR/llama-tts" \
  OMNI_TTS_GPU_LAYERS=-1 \
  OMNI_TTS_CONTEXT_TOKENS="$TTS_CONTEXT_TOKENS" \
  OMNI_TTS_STREAM_FRAMES="${OMNI_TTS_STREAM_FRAMES:-2}" \
  OMNI_TTS_PERSISTENT="${OMNI_TTS_PERSISTENT:-1}" \
  OMNI_TTS_WARM_SPEAKER_FILE="${OMNI_TTS_WARM_SPEAKER_FILE:-$SCRIPT_DIR/voices/female_voice.wav}" \
  OMNI_TTS_GPU_UUID="$gpu_uuid" \
  OMNI_TTS_ACTIVE_PID_FILE="$TTS_ACTIVE_PID_FILE" \
  OMNI_TTS_HOST=127.0.0.1 \
  OMNI_TTS_PORT="$TTS_PORT" \
  "$PYTHON_BIN" "$REPO_ROOT/runtime/tts_server.py" \
    >"$LOG_DIR/tts.log" 2>&1 &
  TTS_PID=$!
  wait_http "http://127.0.0.1:$TTS_PORT/healthz" "TTS wrapper" 60 "$TTS_PID"

  log "starting unified Omni adapter"
  OMNI_COMPREHENSION_URL="http://127.0.0.1:$COMP_PORT/v1/chat/completions" \
  OMNI_COMPREHENSION_MODEL="$ADAPTER_COMPREHENSION_MODEL" \
  OMNI_COMPREHENSION_CONTEXT_TOKENS="$COMP_CONTEXT_TOKENS" \
  OMNI_COMPREHENSION_DISABLE_THINKING="$ADAPTER_COMPREHENSION_DISABLE_THINKING" \
  OMNI_COMPREHENSION_REPEAT_PENALTY="$ADAPTER_COMPREHENSION_REPEAT_PENALTY" \
  OMNI_INKLING_NATIVE_REASONING="$INKLING_NATIVE" \
  OMNI_LANGUAGE_API="$ADAPTER_LANGUAGE_API" \
  OMNI_LANGUAGE_URL="$ADAPTER_LANGUAGE_URL" \
  OMNI_LANGUAGE_MODEL="$ADAPTER_LANGUAGE_MODEL" \
  OMNI_LANGUAGE_DISABLE_THINKING="$ADAPTER_LANGUAGE_DISABLE_THINKING" \
  OMNI_LANGUAGE_LLAMA_CONTEXT_PROBE="$ADAPTER_LANGUAGE_CONTEXT_PROBE" \
  OMNI_TTS_URL="http://127.0.0.1:$TTS_PORT/synthesize" \
  OMNI_DECISION_PLANE_ENABLED="$decision_ready" \
  OMNI_DECISION_PLANE_URL="http://127.0.0.1:$LAYA_PORT" \
  OMNI_DECISION_TRACE_FILE="$RUNTIME_ROOT/decision-traces.jsonl" \
  OMNI_ADAPTER_HOST=127.0.0.1 \
  OMNI_ADAPTER_PORT="$ADAPTER_PORT" \
  "$PYTHON_BIN" "$REPO_ROOT/runtime/adapter_server.py" \
    >"$LOG_DIR/adapter.log" 2>&1 &
  ADAPTER_PID=$!
  wait_http "http://127.0.0.1:$ADAPTER_PORT/healthz" "Omni adapter" 60 "$ADAPTER_PID"

  local portal_token=""
  portal_token=$(initialize_portal_token)

  log "starting authenticated phone portal"
  OMNI_MODEL="$MODEL" \
  OMNI_PORTAL_TOKEN="$portal_token" \
  OMNI_ADAPTER_URL="http://127.0.0.1:$ADAPTER_PORT/api/chat" \
  OMNI_ADAPTER_HEALTH_URL="http://127.0.0.1:$ADAPTER_PORT/healthz" \
  OMNI_COMPREHENSION_HEALTH_URL="http://127.0.0.1:$COMP_PORT/health" \
  OMNI_TTS_HEALTH_URL="http://127.0.0.1:$TTS_PORT/healthz" \
  OMNI_PORTAL_SESSION_LOG_DIR="$SESSION_LOG_DIR" \
  OMNI_POINTING_URL="$pointing_url" \
  OMNI_DECISION_PLANE_ENABLED="$decision_ready" \
  OMNI_DECISION_PLANE_URL="http://127.0.0.1:$LAYA_PORT" \
  OMNI_DECISION_TRACE_FILE="$RUNTIME_ROOT/decision-traces.jsonl" \
  OMNI_PORTAL_HOST=127.0.0.1 \
  OMNI_PORTAL_PORT="$PORTAL_PORT" \
  "$PYTHON_BIN" "$REPO_ROOT/portal/app.py" \
    >"$LOG_DIR/portal.log" 2>&1 &
  PORTAL_PID=$!
  wait_http "http://127.0.0.1:$PORTAL_PORT/healthz" "phone portal" 60 "$PORTAL_PID"

  if [[ ${OLLAMA_UNIFY_GPU_LEASE_SUPERVISED:-0} == 1 && -n ${OMNI_GPU_DRAIN_FILE:-} ]]; then
    log "waiting for parent readiness before admitting local smoke requests"
    local admission_started=$SECONDS
    while [[ -e "$OMNI_GPU_DRAIN_FILE" ]]; do
      (( SECONDS - admission_started < 60 )) || die "parent did not reopen supervised admission"
      sleep 0.2
    done
  fi

  log "running local pre-tunnel smoke gate"
  "$PYTHON_BIN" "$REPO_ROOT/portal/smoke.py" \
    --endpoint "http://127.0.0.1:$PORTAL_PORT" \
    --token-file "$TOKEN_FILE" \
    --model "$MODEL" --text --tts --stream \
    >"$LOG_DIR/pre-tunnel-smoke.log" 2>&1 &
  SMOKE_PID=$!
  wait "$SMOKE_PID"
  SMOKE_PID=""

  start_public_tunnel

  local public_url=""
  local started=$SECONDS
  while (( SECONDS - started < 120 )); do
    public_url=$(grep -Eo 'https://[-a-z0-9]+\.trycloudflare\.com' "$LOG_DIR/cloudflared.log" | tail -1 || true)
    if [[ -n "$public_url" ]]; then break; fi
    if [[ -n "$TUNNEL_PID" ]]; then
      kill -0 "$TUNNEL_PID" 2>/dev/null || die "cloudflared exited before publishing a URL"
    fi
    sleep 1
  done
  [[ -n "$public_url" ]] || die "cloudflared did not publish a quick-tunnel URL"

  local access_url="${public_url}/#access=${portal_token}"
  printf '%s\n' "$access_url" >"$ACCESS_URL_FILE"
  chmod 600 "$ACCESS_URL_FILE"
  log "public portal ready"
  if [[ -t 1 || ${OMNI_PRINT_ACCESS_URL:-0} == 1 ]]; then
    printf '%s\n' "$access_url"
  else
    printf 'portal ready at %s; protected access URL saved in %s\n' \
      "$public_url" "$ACCESS_URL_FILE"
  fi

  while true; do
    local pid label
    if [[ -n "$LAYA_PID" ]] && ! kill -0 "$LAYA_PID" 2>/dev/null; then
      log "Laya decision plane exited; continuing with the deliberative fallback"
      wait "$LAYA_PID" 2>/dev/null || true
      LAYA_PID=""
    fi
    if [[ -n "$POINTING_PID" ]] && ! kill -0 "$POINTING_PID" 2>/dev/null; then
      die "pointing control plane exited; inspect $LOG_DIR/pointing.log"
    fi
    for pid in "$COMP_PID" "$TTS_PID" "$ADAPTER_PID" "$PORTAL_PID" "$TUNNEL_PID"; do
      [[ -n "$pid" ]] || continue
      if ! kill -0 "$pid" 2>/dev/null; then
        label="deployment child"
        die "$label pid $pid exited; inspect $LOG_DIR"
      fi
    done
    sleep 5
  done
}

require_adopted_pid() {
  local variable=$1
  local label=$2
  local value=${!variable:-}
  [[ "$value" =~ ^[0-9]+$ ]] && kill -0 "$value" 2>/dev/null \
    || die "cannot adopt missing $label pid from $variable"
  printf -v "$variable" '%s' "$value"
}

run_adopted_foreground() {
  cd "$REPO_ROOT"
  mkdir -p "$RUNTIME_ROOT" "$STATE_DIR" "$LOG_DIR"
  chmod 700 "$RUNTIME_ROOT" "$STATE_DIR" "$LOG_DIR" 2>/dev/null || true

  COMP_PID=${OMNI_ADOPT_COMP_PID:-}
  TTS_PID=${OMNI_ADOPT_TTS_PID:-}
  ADAPTER_PID=${OMNI_ADOPT_ADAPTER_PID:-}
  PORTAL_PID=${OMNI_ADOPT_PORTAL_PID:-}
  TUNNEL_PID=${OMNI_ADOPT_TUNNEL_PID:-}
  HEARTBEAT_PID=${OMNI_ADOPT_HEARTBEAT_PID:-}
  POINTING_PID=${OMNI_ADOPT_POINTING_PID:-}
  if [[ -n "$POINTING_PID" ]]; then
    require_adopted_pid POINTING_PID "pointing control plane"
  fi
  SMOKE_PID=""
  require_adopted_pid COMP_PID "comprehension"
  require_adopted_pid TTS_PID "TTS wrapper"
  require_adopted_pid ADAPTER_PID "adapter"
  require_adopted_pid PORTAL_PID "portal"
  require_adopted_pid TUNNEL_PID "Cloudflare tunnel"
  require_adopted_pid HEARTBEAT_PID "GPU heartbeat"
  [[ -s "$GPU_LEASE_FILE" ]] || die "cannot adopt without the scoped GPU lease token"
  LEASE_TOKEN=$(sed -n '1p' "$GPU_LEASE_FILE")
  docker gpu status | jq -e --arg token "$LEASE_TOKEN" '
    .leases[]? | select(.token == $token and .owner == "robit-omni-phone-portal" and .state == "active")
  ' >/dev/null || die "cannot adopt an inactive or foreign GPU lease"

  printf '%s\n' "$$" >"$SUPERVISOR_PID_FILE"
  trap cleanup EXIT
  trap 'cleanup; exit 0' INT TERM
  log "adopted live CUDA workers, adapter, refreshed portal, and existing Cloudflare tunnel"

  while true; do
    local pid
    for pid in "$COMP_PID" "$TTS_PID" "$ADAPTER_PID" "$PORTAL_PID" "$TUNNEL_PID"; do
      kill -0 "$pid" 2>/dev/null \
        || die "adopted deployment child pid $pid exited; inspect $LOG_DIR"
    done
    sleep 5
  done
}

case ${1:---daemon} in
  --daemon)
    start_daemon
    ;;
  --foreground)
    run_foreground
    ;;
  --adopt)
    run_adopted_foreground
    ;;
  --stop)
    stop_daemon
    ;;
  --status)
    show_status
    ;;
  *)
    die "usage: $0 [--daemon|--foreground|--adopt|--status|--stop]"
    ;;
esac
