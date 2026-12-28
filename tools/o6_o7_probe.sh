#!/usr/bin/env bash
# Phase O6/O7: read-only reachability probes of the DOCUMENTED real-device endpoints (TCP connect only; nothing is sent, no credentials used).
# Endpoints come from the project's agentHW reports: Camera MCP on the camera (192.168.1.136:8766) and the printer MCP host AI-05 (192.168.8.112:8790).
OUT="${1:-/home/sihot/localLLM_v2/results/phase_o/o6_o7_probe.log}"
{
  echo "== probe $(date -Is) host=$(hostname) =="
  ip -4 -br addr | grep -v '^lo'
  for t in 192.168.1.136:8766 192.168.8.112:8790; do
    h=${t%:*}; p=${t#*:}
    echo "-- $t route: $(ip route get "$h" 2>&1 | head -1)"
    for i in 1 2 3; do
      if timeout 4 bash -c "echo > /dev/tcp/$h/$p" 2>/tmp/o67probe.err; then echo "   try $i: OPEN"; else echo "   try $i: FAILED ($(tr -d '\n' </tmp/o67probe.err | sed 's/.*: //'))"; fi
      sleep 2
    done
    echo "   icmp: $(ping -c 2 -W 2 "$h" 2>&1 | tail -2 | tr '\n' ' ')"
  done
  echo "-- local RTSP/printer credentials present on AI-06: $(ls /home/sihot/localLLM_v2/configs 2>/dev/null | grep -ciE 'rtsp|bambu|printer_cred|access_code') files (0 = none)"
} | tee -a "$OUT"
rm -f /tmp/o67probe.err
