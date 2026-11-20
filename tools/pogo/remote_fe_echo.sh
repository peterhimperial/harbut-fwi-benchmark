#!/usr/bin/env bash
# Run from a regular terminal on the local FE host.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
local_dir="$root/data/pogo/echo/full"
stem=a0_50k_echo_full
remote_dir=gwTomography-echo-fe

case "${1:-}" in
  launch)
    ssh remote-fe-host "mkdir -p '$remote_dir'"
    rsync -avP "$local_dir/$stem.pogo-inp" "$local_dir/$stem".block-*.pogo-block \
      "remote-fe-host:$remote_dir/"
    ssh remote-fe-host bash -s <<'REMOTE'
set -euo pipefail
cd "$HOME/gwTomography-echo-fe"
command -v pogoSolve3d
stem=a0_50k_echo_full
threads=$(( $(nproc) / 4 ))
(( threads > 0 )) || threads=1
for first in 61 110 159 208; do
    last=$((first + 48))
    log="shots-${first}-${last}.log"
    if [[ -e "$log" ]]; then
        printf 'Existing log %s. Check that job before relaunching.\n' "$log" >&2
        exit 1
    fi
    nohup pogoSolve3d "$stem" --setStartShot "$first" --setStopShot "$last" \
        --setNGpus 1 --setNumThreads "$threads" --setShotNumbersPadded \
        --printTimeStamps --setColoursOff >"$log" 2>&1 </dev/null &
    pid=$!
    printf '%s\n' "$pid" >"shots-${first}-${last}.pid"
    # Wait until Pogo has selected and loaded a GPU before starting the next job.
    for (( attempt=0; attempt<90; attempt++ )); do
        if grep -q 'Starting explicit time stepping' "$log"; then break; fi
        if ! kill -0 "$pid" 2>/dev/null; then tail -n 20 "$log" >&2; exit 1; fi
        sleep 2
    done
    if ! grep -q 'Starting explicit time stepping' "$log"; then
        printf 'Job %s has not reached time stepping. Inspect %s.\n' "$pid" "$log" >&2
        exit 1
    fi
    printf 'Started shots %d–%d (PID %d, log %s)\n' "$first" "$last" "$pid"
    grep -A 1 'Using cards:' "$log" | tail -n 2
done
REMOTE
    ;;
  fetch-when-ready)
    while :; do
        status=0
        ssh -o BatchMode=yes -o ConnectTimeout=10 remote-fe-host bash -s <<'CHECK_REMOTE' || status=$?
set -euo pipefail
cd "$HOME/gwTomography-echo-fe"
stem=a0_50k_echo_full
pending=0
for first in 61 110 159 208; do
    last=$((first + 48))
    log="shots-${first}-${last}.log"
    pid_file="shots-${first}-${last}.pid"
    if [[ ! -s "$pid_file" || ! -f "$log" ]]; then
        printf 'Waiting for remote batch %d-%d to launch.\n' "$first" "$last"
        pending=1
        continue
    fi
    read -r pid < "$pid_file"
    if ps -p "$pid" -o args= | grep -q "pogoSolve3d.*$stem"; then
        pending=1
        continue
    fi
    if ! tail -n 1 "$log" | grep -Eq 'Done\.[[:space:]]*$'; then
        printf 'Remote batch %d-%d stopped without a completion message.\n' "$first" "$last" >&2
        tail -n 10 "$log" >&2
        exit 11
    fi
    for (( shot=first; shot<=last; shot++ )); do
        printf -v file '%s-%03d.pogo-hist' "$stem" "$shot"
        if [[ ! -s "$file" ]] || (( $(stat -c %s "$file") < 61200000 )); then
            printf 'Missing or incomplete history on remote-fe-host: %s\n' "$file" >&2
            exit 11
        fi
    done
done
if (( pending )); then exit 10; fi
CHECK_REMOTE
        case "$status" in
            0)
                if bash "$0" fetch; then break; fi
                printf '%s Remote transfer interrupted. Retrying.\n' "$(date -Is)" >&2
                ;;
            10|255)
                printf '%s Waiting for all four remote-fe-host batches.\n' "$(date -Is)"
                ;;
            *)
                exit "$status"
                ;;
        esac
        sleep 60
    done
    ;;
  fetch)
    # Run only once the four remote runs have finished. Existing histories
    # are preserved, including any that the local processor finished.
    rsync -av --progress --partial-dir=.rsync-partial --ignore-existing \
      -e "ssh -o BatchMode=yes -o ConnectTimeout=10" \
      "remote-fe-host:$remote_dir/$stem-*.pogo-hist" "$local_dir/"
    ;;
  *)
    printf 'Usage: bash %s launch|fetch|fetch-when-ready\n' "$0" >&2
    exit 2
    ;;
esac
