#!/usr/bin/env bash
# End-to-end checks against the deployed stack (kind), through the public gateway.
#
#   scripts/integration-test.sh
#
# Needs: kubectl access to the cluster, curl, openssl, python3, and the dev CA from
# scripts/make-dev-certs.sh. It creates three temporary keys (it-main-<run>,
# it-burst-<run>, it-quota-<run>) and revokes them on exit. The ids are new each run
# because the gateway keeps limits per key id for the UTC day, even across a
# revoke and re-add; key changes take ~1 min to reach the gateway
# (kubelet sync), so a full run takes ~4–5 minutes. Exit status: 0 if every check
# passed.
set -uo pipefail

cd "$(dirname "$0")/.."
GATEWAY=${GATEWAY:-https://localhost:18080}
CA=${CA:-secrets/tls/ca.crt}
KUBECTL=${KUBECTL:-kubectl}
export KUBECTL
TMP=$(mktemp -d)
chmod 700 "$TMP"
FAILED=0
RUN=$(date +%H%M%S)
ID_MAIN=it-main-$RUN ID_BURST=it-burst-$RUN ID_QUOTA=it-quota-$RUN

pass() { printf '  PASS  %s\n' "$*"; }
fail() { printf '  FAIL  %s\n' "$*"; FAILED=$((FAILED + 1)); }
check() { if [[ $1 == "$2" ]]; then pass "$3 ($1)"; else fail "$3: want $2, got $1"; fi; }

# req KEY BODY [extra curl args...] → status code; headers in $TMP/h, body in $TMP/b
req() {
  local key=$1 body=$2; shift 2
  local auth=()
  [[ -n $key ]] && auth=(-H "Authorization: Bearer $key")
  curl -s -o "$TMP/b" -D "$TMP/h" -w '%{http_code}' --cacert "$CA" "${auth[@]}" "$@" \
    "$GATEWAY/v1/completions" -d "$body"
}
header() { grep -i "^$1:" "$TMP/h" | tail -1 | cut -d' ' -f2- | tr -d '\r'; }
json() { python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {"d": d}))' "$TMP/b" "$1" 2>/dev/null; }

cleanup() {
  for id in "$ID_MAIN" "$ID_BURST" "$ID_QUOTA"; do
    scripts/api-keys.sh revoke "$id" >/dev/null 2>&1 || true
  done
  rm -rf "$TMP"
}
trap cleanup EXIT

[[ -f $CA ]] || { echo "no CA at $CA: run scripts/make-dev-certs.sh" >&2; exit 2; }

echo "== setup: temporary keys"
MAIN=$(scripts/api-keys.sh add "$ID_MAIN" --rpm 600 --burst 100 --tokens-per-day 100000 2>/dev/null) || exit 2
BURST=$(scripts/api-keys.sh add "$ID_BURST" --rpm 6 --burst 5 --tokens-per-day 100000 2>/dev/null) || exit 2
QUOTA=$(scripts/api-keys.sh add "$ID_QUOTA" --rpm 600 --burst 100 --tokens-per-day 20 2>/dev/null) || exit 2
start=$SECONDS
for key in "$MAIN" "$BURST" "$QUOTA"; do
  # '{}' is invalid input: 400 means the key was accepted, without generating.
  until [[ $(req "$key" '{}') == 400 ]]; do
    (( SECONDS - start > 180 )) && { echo "keys not active after 180s" >&2; exit 1; }
    sleep 2
  done
done
echo "  keys active after $((SECONDS - start))s"

echo "== TLS"
check "$(curl -s -o /dev/null -w '%{http_code}' --cacert "$CA" "$GATEWAY/healthz")" 200 "HTTPS with the CA"
plain=$(curl -s --max-time 5 "${GATEWAY/https:/http:}/healthz")
[[ $plain == *"HTTP request to an HTTPS server"* ]] && pass "plain HTTP refused (400)" || fail "plain HTTP: got '$plain'"
curl -s -o /dev/null --max-time 5 "$GATEWAY/healthz"
check $? 60 "client without the CA refused (curl exit code)"
hostport=${GATEWAY#https://}
proto=$(openssl s_client -connect "$hostport" -servername "${hostport%%:*}" -CAfile "$CA" </dev/null 2>/dev/null | grep -m1 "Protocol" | awk '{print $NF}')
check "$proto" TLSv1.3 "negotiated protocol"

echo "== API keys"
check "$(req "" '{"model":"tinyllama","prompt":"Hi"}')" 401 "no key"
[[ $(header WWW-Authenticate) == Bearer* ]] && pass "WWW-Authenticate: Bearer" || fail "WWW-Authenticate missing"
check "$(req "isk_$(openssl rand -hex 32)" '{"model":"tinyllama","prompt":"Hi"}')" 401 "wrong key"

echo "== completion"
code=$(req "$MAIN" '{"model":"tinyllama","prompt":"The capital of France is","max_tokens":8}')
check "$code" 200 "valid request"
tokens=$(json 'd["usage"]["completion_tokens"]')
[[ -n $tokens && $tokens -le 8 ]] && pass "usage.completion_tokens $tokens <= max_tokens 8" || fail "usage: $(cat "$TMP/b")"
[[ $(header X-Request-Id) == "$(json 'd["id"]')" ]] && pass "X-Request-Id matches the body id" || fail "X-Request-Id mismatch"

echo "== validation at the edge (never forwarded)"
ids=()
for case in \
  '400|{"model":"gpt-4","prompt":"Hi"}|unknown model' \
  '400|{"model":"tinyllama","prompt":""}|empty prompt' \
  '400|{"model":"tinyllama","prompt":"Hi","max_token":5}|unknown field' \
  '400|{"model":"tinyllama","prompt":"Hi","max_tokens":129}|max_tokens over the limit' \
  '400|{"model":"tinyllama","prompt":"Hi","timeout_ms":5}|timeout_ms too small'; do
  IFS='|' read -r want body name <<<"$case"
  check "$(req "$MAIN" "$body")" "$want" "$name"
  ids+=("$(header X-Request-Id)")
done
big=$(python3 -c 'print("{\"model\":\"tinyllama\",\"prompt\":\"" + "x"*70000 + "\"}")')
check "$(req "$MAIN" "$big")" 413 "70 KB body"
ids+=("$(header X-Request-Id)")
check "$(curl -s -o /dev/null -w '%{http_code}' --cacert "$CA" -H "Authorization: Bearer $MAIN" "$GATEWAY/v1/completions")" 405 "GET"
leaked=0
flog=$("$KUBECTL" logs deploy/frontend --since=10m 2>/dev/null)
for id in "${ids[@]}"; do [[ $flog == *"$id"* ]] && leaked=$((leaked + 1)); done
check "$leaked" 0 "rejected request ids found in frontend logs"

echo "== timeout"
code=$(req "$MAIN" '{"model":"tinyllama","prompt":"Write a long story about a fox and a crow.","max_tokens":128,"timeout_ms":1000}')
check "$code" 504 "timeout_ms 1000 with 128 tokens"

echo "== rate limit: burst 5, 6/min, 20 requests at once"
# The setup probe took one request from the burst key (invalid requests count too);
# at 6/min the bucket is full again 10s later.
sleep 11
for i in $(seq 20); do
  curl -s -o /dev/null -w '%{http_code}\n' --cacert "$CA" -H "Authorization: Bearer $BURST" \
    "$GATEWAY/v1/completions" -d '{"model":"tinyllama","prompt":"Hi","max_tokens":1}' &
done > "$TMP/burst"
wait
check "$(grep -c '^200$' "$TMP/burst") x 200, $(grep -c '^429$' "$TMP/burst") x 429" "5 x 200, 15 x 429" "burst"
req "$BURST" '{"model":"tinyllama","prompt":"Hi","max_tokens":1}' >/dev/null
[[ -n $(header Retry-After) && $(header X-RateLimit-Limit) == 6 && $(header X-RateLimit-Remaining) == 0 ]] \
  && pass "429 headers: Retry-After $(header Retry-After), X-RateLimit-Limit 6, Remaining 0" \
  || fail "429 headers: $(tr -d '\r' < "$TMP/h" | grep -i 'retry-after\|x-ratelimit' | tr '\n' ' ')"

echo "== token quota: 20 per day"
used=0 last=""
for mt in 8 1; do
  while :; do
    code=$(req "$QUOTA" "{\"model\":\"tinyllama\",\"prompt\":\"Tell me about foxes\",\"max_tokens\":$mt}")
    [[ $code == 200 ]] || { last=$code; break; }
    used=$((used + $(json 'd["usage"]["completion_tokens"]')))
  done
done
check "$last" 429 "refused once the quota is used"
check "$used" 20 "tokens charged before refusal"
check "$(json 'd["error"]["type"]')" quota_exceeded "error type"
check "$(req "$MAIN" '{"model":"tinyllama","prompt":"Hi","max_tokens":1}')" 200 "another key unaffected"

echo "== metrics"
m=$("$KUBECTL" exec deploy/gateway -- wget -qO- localhost:9100/metrics 2>/dev/null)
[[ $m == *"gateway_tokens_total{key_id=\"$ID_QUOTA\"} 20"* ]] && pass "gateway_tokens_total{key_id=\"$ID_QUOTA\"} = 20" || fail "gateway_tokens_total for $ID_QUOTA"
[[ $m == *"key_id=\"$ID_MAIN\",status=\"200\""* ]] && pass "gateway_requests_total carries key_id" || fail "key_id label missing"
[[ $m != *"$MAIN"* && $("$KUBECTL" logs deploy/gateway --since=15m 2>/dev/null) != *"$MAIN"* ]] \
  && pass "the key itself is in neither metrics nor logs" || fail "the key leaked into metrics or logs"

echo "== revocation without restart"
restarts=$("$KUBECTL" get pod -l app=gateway -o jsonpath='{.items[0].status.containerStatuses[0].restartCount}')
scripts/api-keys.sh revoke "$ID_MAIN" >/dev/null 2>&1
start=$SECONDS
until [[ $(req "$MAIN" '{}') == 401 ]]; do
  (( SECONDS - start > 150 )) && break
  sleep 1
done
took=$((SECONDS - start))
(( took <= 150 )) && pass "revoked key refused after ${took}s" || fail "revoked key still accepted after 150s"
check "$("$KUBECTL" get pod -l app=gateway -o jsonpath='{.items[0].status.containerStatuses[0].restartCount}')" "$restarts" "gateway restarts unchanged"

echo
if (( FAILED == 0 )); then echo "ALL CHECKS PASSED"; else echo "$FAILED CHECK(S) FAILED"; fi
exit $(( FAILED > 0 ))
