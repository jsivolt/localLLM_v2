#!/usr/bin/env bash
# Phase I1: read-only memory/platform hardware inventory. Requires root only to read the SMBIOS tables.
# usage: sudo scripts/collect_hw_info.sh
# Writes logs/phase_i1_hw_raw/*.txt (owned by the invoking user). Nothing is modified: no BIOS/XMP/voltage/frequency
# changes, no kernel modules are loaded, no device is written to.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT_DIR:-$ROOT/logs/phase_i1_hw_raw_after}"
mkdir -p "$OUT"

dmidecode                         > "$OUT/dmidecode_all.txt"      2>&1
dmidecode -t memory               > "$OUT/dmidecode_memory.txt"   2>&1
dmidecode -t baseboard -t bios -t processor -t system > "$OUT/dmidecode_board_bios_cpu.txt" 2>&1
lshw -class memory -class bus -sanitize > "$OUT/lshw_memory_bus.txt" 2>&1
lspci -vvnn                       > "$OUT/lspci_vvnn.txt"         2>&1
dmesg 2>/dev/null | grep -iE "edac|dimm|memory|smbios|dmi:|ecc|mce" > "$OUT/dmesg_memory.txt"
if command -v turbostat >/dev/null 2>&1; then
  # package/core temperature and frequency snapshot (reads MSRs; needs the msr module already loaded)
  timeout 20 turbostat --quiet --show Core,CPU,Avg_MHz,Busy%,Bzy_MHz,CoreTmp,PkgTmp --interval 1 --num_iterations 3 \
    > "$OUT/turbostat_idle.txt" 2>&1 || true
fi
chown -R "${SUDO_USER:-$(id -un)}:" "$OUT" 2>/dev/null || true
chmod -R a+rX "$OUT"
echo "done: $(ls "$OUT" | wc -l) files in $OUT"
