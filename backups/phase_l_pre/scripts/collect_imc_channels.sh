#!/usr/bin/env bash
# Phase I1: which memory channels actually carry traffic? Reads the CPU's per-channel memory-controller (uncore IMC)
# CAS counters with `perf stat` while a STREAM run generates load. Read-only: no sysctl, BIOS, module or frequency change.
# usage: sudo scripts/collect_imc_channels.sh        (run when nothing heavy is running; ~30 s)
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT_FILE:-$ROOT/logs/phase_i1_hw_raw_after/imc_channels.txt}"
STREAM="$ROOT/tools/stream/stream_omp"
EV=""
for i in 0 1 2 3 4 5; do
  [ -d "/sys/bus/event_source/devices/uncore_imc_$i" ] && EV="$EV -e uncore_imc_$i/cas_count_read/ -e uncore_imc_$i/cas_count_write/"
done
{
  echo "# perf stat, system-wide, per memory-controller channel (values in MiB, scale = 64 B per CAS)"
  echo "# date: $(date -Is)"
  echo "## idle 5 s"
  perf stat -a -x, $EV -- sleep 5 2>&1
  echo "## STREAM, 10 threads (OMP_PROC_BIND=spread)"
  OMP_NUM_THREADS=10 OMP_PROC_BIND=spread OMP_PLACES=threads perf stat -a -x, $EV -- "$STREAM" 2>&1 | grep -vE "^(-|Your|Each|Increase|you are|WARNING|For best|precision)"
} > "$OUT"
chown "${SUDO_USER:-$(id -un)}:" "$OUT" 2>/dev/null || true
chmod a+r "$OUT"
echo "written: $OUT"
