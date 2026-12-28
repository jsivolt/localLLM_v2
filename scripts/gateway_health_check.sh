#!/usr/bin/env bash
# Health check for the unified stack: gateway (8088) -> unified llama-server (8091). Does not replace scripts/health_check.sh (production 8090).
# Exit 0 healthy, 1 degraded, 2 down. Never prints keys.
cd "$(dirname "$0")/.."
GW=${GW_URL:-http://127.0.0.1:8088}; BE=${BE_URL:-http://127.0.0.1:8091}
rc=0
g=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "$GW/health" || true)
b=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "$BE/health" || true)
echo "gateway $GW/health -> ${g:-000}"; echo "backend $BE/health -> ${b:-000}"
[ "$b" = 200 ] || rc=2
[ "$g" = 200 ] || rc=2
if [ $rc = 0 ] && [ -f configs/gateway_client_keys.json ]; then
  K=$(python3 -c "import json;print(json.load(open('configs/gateway_client_keys.json'))['admin'])")
  python3 - "$GW" "$K" <<'EOF'
import json, sys, urllib.request
gw, k = sys.argv[1], sys.argv[2]
r = urllib.request.Request(gw + "/api/status", headers={"Authorization": "Bearer " + k})
s = json.load(urllib.request.urlopen(r, timeout=5))
res = s["resources"]
print("queue=%d running=%d background_paused=%s resources_healthy=%s conditions=%s" % (s["scheduler"]["queue_length"], s["scheduler"]["running_count"], s["scheduler"]["background_paused"], res["healthy"], [c["condition"] for c in res["conditions"]]))
sys.exit(0 if res["healthy"] else 1)
EOF
  rc=$?
fi
exit $rc
