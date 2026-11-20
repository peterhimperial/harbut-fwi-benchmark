#!/usr/bin/env bash
# Start from the local host using the benchmark Python environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
stem=a0_50k_echo_full
histories=data/pogo/echo/full
python_cmd="${PYTHON:-python}"
export MPLBACKEND=Agg
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p data/processed/echo
exec 9>data/processed/echo/comparison.lock
flock -n 9 || { printf 'An Echo comparison watcher is already running.\n' >&2; exit 1; }

# Check the actual reconstruction imports now, before waiting for the data.
"$python_cmd" -c 'from pogopy.files.pogo_hist import PogoHist; from harbut_fwi_benchmark import production_harbut, production_fwi'
# If all remote histories are already local, the watcher can run offline.
remote_complete=1
for (( number=61; number<=256; number++ )); do
    printf -v name '%s/%s-%03d.pogo-hist' "$histories" "$stem" "$number"
    if [[ ! -s "$name" ]] || (( $(stat -c %s "$name") < 61200000 )); then
        remote_complete=0
        break
    fi
done
if (( ! remote_complete )); then
    bash tools/pogo/remote_fe_echo.sh fetch-when-ready
fi
printf 'Waiting for 256 Echo histories and the local Pogo process to finish.\n'
while :; do
    ready=0
    for (( number=1; number<=256; number++ )); do
        printf -v name '%s/%s-%03d.pogo-hist' "$histories" "$stem" "$number"
        if [[ -s "$name" ]] && (( $(stat -c %s "$name") >= 61200000 )); then
            (( ready+=1 ))
        fi
    done
    if (( ready == 256 )) && ! pgrep -f '[p]ogoSolve3d[^[:space:]]*[[:space:]].*a0_50k_echo_full' >/dev/null; then
        break
    fi
    printf '%s  %s/256 histories present\n' "$(date -Is)" "$ready"
    sleep 60
done

# Publish the measurement file only after extraction succeeds.
mkdir -p data/measurements
temporary=$(mktemp data/measurements/.echo.XXXXXX.npz)
trap 'rm -f -- "$temporary"' EXIT
"$python_cmd" -u tools/pogo/extract_measurements.py "$histories" "$stem" "$temporary" --case-id echo
mv -- "$temporary" data/measurements/echo.npz
"$python_cmd" -u scripts/run_echo_comparison.py
