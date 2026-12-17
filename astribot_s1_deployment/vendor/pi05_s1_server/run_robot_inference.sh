#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
PYTHON="${PI05_PYTHON:-$HERE/.venv/bin/python}"
CHECKPOINT="${PI05_CHECKPOINT:-$HERE/ckpts}"
PORT="${PI05_PORT:-8765}"
DEVICE="${PI05_DEVICE:-cuda:0}"
PROMPT="put the small plush strawberry in woven basket"
SEED=11
OUTPUT="chunk_seed11.json"
OBSERVATION="observation_seed11.json"
WAIT_SECONDS="${PI05_START_TIMEOUT:-300}"
CHECK_ROBOT=false
CAPTURE_TIMEOUT=20
ROLLOUT=false
ROLLOUT_ARGS=()
NORM_STATS=""

usage() {
  cat <<'EOF'
Usage: ./run_robot_inference.sh [options]
  --checkpoint DIR    Model checkpoint (default: ./ckpts or $PI05_CHECKPOINT)
  --prompt TEXT       Task instruction
  --instruction TEXT  Alias for --prompt
  --seed N            Random seed (default: 11)
  --output FILE       Output chunk (default: chunk_seed11.json)
  --observation FILE  Save inputs and capture metadata (default: observation_seed11.json)
  --port PORT         Local server port (default: 8765)
  --device DEVICE     Inference device (default: cuda:0)
  --check-robot       Check live camera/joint data without loading a model
  --capture-timeout N Capture timeout in seconds (default: 20)
  --execute           Run observe/infer/SDK execute loop (moves the robot)
  --dry-run           Run rollout validation with live observations, no SDK control
  --max-chunks N      Number of loop iterations (default: 10)
  --execute-steps N   Execute first N of 32 predicted steps (default: 8)
  --speed FACTOR      Execution speed, 0 < factor <= 1 (default: 0.25)
  --fps HZ           Training action frequency (default: 30)
  --state-type MODE   desired/current SDK state (Cartesian default: desired)
  --take-control      Transfer control from an existing SDK owner
  --rtc               Prefetch next chunk during execution (joint25 only)
  --rtc-lead N        Start prefetch N steps before end (default: 5)
  --rtc-guidance W    Maximum continuity guidance (default: 5)
  --log-dir DIR       Override action_record run directory
  --norm-stats FILE   Original Cartesian checkpoint normalization JSON
  --help              Show this help

Set ROS_MASTER_URI and ROS_IP to match the robot network. The defaults are
http://192.168.0.10:11311 and 192.168.0.20 for the current wired connection.
EOF
}
while (($#)); do
  case "$1" in
    --help) usage; exit 0 ;;
    --check-robot) CHECK_ROBOT=true; shift ;;
    --execute) ROLLOUT=true; shift ;;
    --dry-run) ROLLOUT=true; ROLLOUT_ARGS+=(--dry-run); shift ;;
    --take-control) ROLLOUT_ARGS+=(--take-control); shift ;;
    --rtc) ROLLOUT_ARGS+=(--rtc); shift ;;
    --max-chunks|--execute-steps|--speed|--fps|--control-hz|--log-dir|--state-type|--rtc-lead|--rtc-guidance)
      if (($# < 2)); then echo "Missing value for $1" >&2; exit 2; fi
      ROLLOUT_ARGS+=("$1" "$2"); shift 2 ;;
    --checkpoint|--prompt|--instruction|--seed|--output|--observation|--port|--device|--capture-timeout|--norm-stats)
      if (($# < 2)); then echo "Missing value for $1" >&2; exit 2; fi
      case "$1" in
        --checkpoint) CHECKPOINT="$2" ;;
        --prompt|--instruction) PROMPT="$2" ;;
        --seed) SEED="$2" ;;
        --output) OUTPUT="$2" ;;
        --observation) OBSERVATION="$2" ;;
        --port) PORT="$2" ;;
        --device) DEVICE="$2" ;;
        --capture-timeout) CAPTURE_TIMEOUT="$2" ;;
        --norm-stats) NORM_STATS="$2" ;;
      esac
      shift 2 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

export ROS_MASTER_URI="${ROS_MASTER_URI:-http://192.168.0.10:11311}"
export ROS_IP="${ROS_IP:-192.168.0.20}"
unset ROS_HOSTNAME
if [[ "$CHECK_ROBOT" == true ]]; then
  exec "${ROS_PYTHON:-/usr/bin/python3}" "$HERE/robot_observation.py" --check --timeout "$CAPTURE_TIMEOUT"
fi

[[ -x "$PYTHON" ]] || { echo "Python not found: $PYTHON" >&2; exit 1; }
[[ -f "$CHECKPOINT/model.safetensors" ]] || {
  echo "Checkpoint weights not found: $CHECKPOINT/model.safetensors" >&2
  echo "Complete the target checkpoint download or pass --checkpoint DIR." >&2
  exit 1
}
CHECKPOINT="$(cd -- "$CHECKPOINT" && pwd -P)"
[[ "$PORT" =~ ^[0-9]+$ ]] && ((10#$PORT > 0 && 10#$PORT <= 65535)) || { echo "Invalid port: $PORT" >&2; exit 2; }
[[ "$WAIT_SECONDS" =~ ^[0-9]+$ ]] && ((10#$WAIT_SECONDS > 0)) || { echo "Invalid PI05_START_TIMEOUT: $WAIT_SECONDS" >&2; exit 2; }

URL="http://127.0.0.1:$PORT"
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

health() {
  "$PYTHON" -c 'import json,sys,urllib.request
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(sys.argv[1] + "/health", timeout=2) as response:
        data = json.load(response)
    print(json.dumps(data))
except Exception:
    sys.exit(1)' "$URL"
}
check_health() {
  "$PYTHON" -c 'import json,os,sys
d=json.loads(sys.argv[1]); expected=os.path.realpath(sys.argv[2])
if not d.get("ready") or os.path.realpath(d.get("checkpoint", "")) != expected or d.get("device") != sys.argv[3]:
    print("Existing server does not match requested checkpoint/device: " + str(d), file=sys.stderr)
    sys.exit(1)
if d.get("action_space") not in ("absolute_joint25", "absolute_cartesian29"):
    print("Existing server uses the old action contract; restart it with current code.", file=sys.stderr)
    sys.exit(1)
if sys.argv[4] and os.path.realpath(d.get("norm_stats") or "") != os.path.realpath(sys.argv[4]):
    print("Existing server does not use requested --norm-stats; restart it.", file=sys.stderr)
    sys.exit(1)' "$1" "$CHECKPOINT" "$DEVICE" "$NORM_STATS"
}

if info="$(health)"; then
  check_health "$info"
  echo "Using existing server: $info"
else
  echo "Starting server with checkpoint: $CHECKPOINT"
  SERVER_ARGS=(--checkpoint "$CHECKPOINT" --device "$DEVICE" --host 127.0.0.1 --port "$PORT")
  if [[ -n "$NORM_STATS" ]]; then SERVER_ARGS+=(--norm-stats "$NORM_STATS"); fi
  "$HERE/start_server.sh" "${SERVER_ARGS[@]}" &
  SERVER_PID=$!
  deadline=$((SECONDS + WAIT_SECONDS))
  while :; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      status=0
      wait "$SERVER_PID" || status=$?
      SERVER_PID=""
      if ((status == 137)); then
        echo "Server was killed by SIGKILL (exit 137). Check host RAM/OOM logs; this is not evidence of a port conflict." >&2
        free -h >&2 || true
      else
        echo "Server exited before becoming ready (exit $status); check the error above." >&2
      fi
      exit 1
    fi
    if info="$(health)"; then
      check_health "$info"
      break
    fi
    if ((SECONDS >= deadline)); then
      echo "Server did not become ready within $WAIT_SECONDS seconds." >&2
      exit 1
    fi
    sleep 1
  done
  echo "Server ready: $info"
fi

echo "Capturing robot observation via $ROS_MASTER_URI (ROS_IP=$ROS_IP)"
if [[ "$ROLLOUT" == true ]]; then
  bash "$HERE/run_robot_sdk.sh" --url "$URL" --prompt "$PROMPT" --seed "$SEED" \
    --output "$OUTPUT" --observation "$OBSERVATION" --capture-timeout "$CAPTURE_TIMEOUT" "${ROLLOUT_ARGS[@]}"
  exit 0
fi
"$PYTHON" "$HERE/infer_client.py" --source robot --url "$URL" \
  --prompt "$PROMPT" --seed "$SEED" --output "$OUTPUT" --save-observation "$OBSERVATION" \
  --capture-timeout "$CAPTURE_TIMEOUT"
echo "Observation saved to $OBSERVATION"
