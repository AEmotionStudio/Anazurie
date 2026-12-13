#!/usr/bin/env bash
# Run a command and record its peak GPU memory, peak resident memory and wall time.
#
#   scripts/measure.sh <report.json> <command> [args...]
#
# GPU memory is the peak of the whole card's "memory.used" while the command
# runs, minus what was in use before it started. Resident memory is the peak
# summed RSS of the command and all of its descendants.
set -uo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <report.json> <command> [args...]" >&2
  exit 2
fi

report=$1
shift
mkdir -p "$(dirname "$report")"

gpu_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' '
}

# Sum RSS (kB) of a process and every descendant.
tree_rss_kb() {
  local pids="$1" all="$1" kids
  while [ -n "$pids" ]; do
    kids=$(ps -o pid= --ppid "$(echo "$pids" | tr ' ' ',')" 2>/dev/null | tr '\n' ' ')
    kids=$(echo "$kids" | xargs)
    all="$all $kids"
    pids="$kids"
  done
  ps -o rss= -p "$(echo "$all" | xargs | tr ' ' ',')" 2>/dev/null | awk '{s+=$1} END {print s+0}'
}

gpu_base=$(gpu_used)
gpu_base=${gpu_base:-0}
start=$(date +%s.%N)

"$@" &
cmd_pid=$!

peak_gpu=$gpu_base
peak_rss=0
while kill -0 "$cmd_pid" 2>/dev/null; do
  g=$(gpu_used)
  g=${g:-0}
  [ "$g" -gt "$peak_gpu" ] && peak_gpu=$g
  r=$(tree_rss_kb "$cmd_pid")
  [ "$r" -gt "$peak_rss" ] && peak_rss=$r
  sleep 0.5
done

wait "$cmd_pid"
status=$?
end=$(date +%s.%N)

awk -v s="$start" -v e="$end" -v gb="$gpu_base" -v gp="$peak_gpu" -v r="$peak_rss" -v st="$status" 'BEGIN {
  printf "{\n"
  printf "  \"exit_code\": %d,\n", st
  printf "  \"wall_seconds\": %.1f,\n", e - s
  printf "  \"gpu_mib_before\": %d,\n", gb
  printf "  \"gpu_mib_peak_total\": %d,\n", gp
  printf "  \"gpu_mib_peak_added\": %d,\n", gp - gb
  printf "  \"ram_mib_peak\": %d\n", r / 1024
  printf "}\n"
}' | tee "$report" >&2

exit "$status"
