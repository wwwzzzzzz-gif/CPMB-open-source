#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/CPMB_phi
launch="$PWD/qasper_launcher.OsNoPZcv"
printf "waiting_for_smoke\n" > "$launch/formal.status"
while true; do
    smoke=$(cat results/smoke_main_v2/status)
    case "$smoke" in
        completed) break ;;
        failed:*) printf "blocked_smoke_%s\n" "$smoke" > "$launch/formal.status"; exit 1 ;;
    esac
    runner=$(cat "$launch/smoke_main_v2.pid")
    if ! kill -0 "$runner" 2>/dev/null || [[ $(ps -o stat= -p "$runner") == *Z* ]]; then
        printf "blocked_smoke_exited\n" > "$launch/formal.status"
        exit 1
    fi
    sleep 5
done
available=$(df -BG --output=avail "$PWD" | tail -1)
available=${available//[!0-9]/}
if (( available < 280 )); then
    printf "blocked_disk_%sGiB\n" "$available" > "$launch/formal.status"
    exit 1
fi
printf "formal_launched\n" > "$launch/formal.status"
if bash run_qasper_main_v2.sh formal; then
    printf "completed\n" > "$launch/formal.status"
else
    status=$?
    printf "failed:%s\n" "$status" > "$launch/formal.status"
    exit "$status"
fi
