#!/usr/bin/env bash
# Manage the gateway's API keys (Phase 8.2) and their limits (8.3).
#
#   scripts/api-keys.sh add <id> [limits]     new key: printed ONCE, only its hash is stored
#   scripts/api-keys.sh limits <id> [limits]  change a key's limits
#   scripts/api-keys.sh revoke <id>           remove a key
#   scripts/api-keys.sh list                  ids and limits in the local key file
#   scripts/api-keys.sh apply                 (re)create the Secret from the local key file
#
#   limits: --rpm N (requests per minute, default 60) --burst N (default 10)
#           --tokens-per-day N (generated tokens per UTC day, default 100000)
#
# The local key file (secrets/api-keys.json, gitignored) holds ids and SHA-256
# hashes, never keys. add and revoke apply the Secret gateway-api-keys right away;
# the gateway picks the change up without a restart (kubelet sync + its 10s re-read).
set -euo pipefail

cd "$(dirname "$0")/.."
KEYS_FILE=${KEYS_FILE:-secrets/api-keys.json}
SECRET=gateway-api-keys
KUBECTL=${KUBECTL:-kubectl}

usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

ensure_file() {
  mkdir -p "$(dirname "$KEYS_FILE")"
  [[ -f $KEYS_FILE ]] || echo '{"keys": []}' > "$KEYS_FILE"
}

apply() {
  # Through `create --dry-run | apply`, so the same command creates or updates.
  "$KUBECTL" create secret generic "$SECRET" --from-file=keys.json="$KEYS_FILE" \
    --dry-run=client -o yaml | "$KUBECTL" apply -f - >/dev/null
  echo "Secret $SECRET applied ($(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["keys"]))' "$KEYS_FILE") keys)." >&2
}

# Runs a small Python edit on the key file: argv = file, then the arguments.
edit() {
  python3 -I - "$KEYS_FILE" "$@" <<'PY'
import json, sys
path, op, *args = sys.argv[1:]
with open(path) as f:
    data = json.load(f)
keys = data["keys"]
ids = [k["id"] for k in keys]
def limits(rpm, burst, tpd):
    return {"requests_per_minute": int(rpm), "burst": int(burst), "tokens_per_day": int(tpd)}
if op == "add":
    kid, sha, *lim = args
    if kid in ids:
        sys.exit(f"key id {kid!r} already exists; revoke it first")
    keys.append({"id": kid, "sha256": sha, **limits(*lim)})
elif op == "limits":
    kid, *lim = args
    if kid not in ids:
        sys.exit(f"no key with id {kid!r}")
    for k in keys:
        if k["id"] == kid:
            for f, v in zip(("requests_per_minute", "burst", "tokens_per_day"), lim):
                if v:
                    k[f] = int(v)
elif op == "revoke":
    (kid,) = args
    if kid not in ids:
        sys.exit(f"no key with id {kid!r}")
    if len(keys) == 1:
        sys.exit("refusing to remove the last key: the gateway rejects an empty key file")
    data["keys"] = [k for k in keys if k["id"] != kid]
elif op == "list":
    for k in keys:
        print(k["id"], *(f"{f}={k.get(f, '-')}" for f in ("requests_per_minute", "burst", "tokens_per_day")))
    sys.exit(0)
with open(path + ".tmp", "w") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
import os
os.replace(path + ".tmp", path)
PY
}

# Parses [--rpm N] [--burst N] [--tokens-per-day N] into RPM, BURST, TPD.
parse_limits() {
  RPM= BURST= TPD=   # empty: not given (add uses the defaults, limits keeps the value)
  while [[ $# -gt 0 ]]; do
    case $1 in
      --rpm) RPM=$2 ;;
      --burst) BURST=$2 ;;
      --tokens-per-day) TPD=$2 ;;
      *) usage ;;
    esac
    shift 2 || usage
  done
  for v in "$RPM" "$BURST" "$TPD"; do
    [[ -z $v || $v =~ ^[1-9][0-9]*$ ]] || { echo "limits must be whole numbers >= 1 (got $v)" >&2; exit 2; }
  done
}

[[ $# -ge 1 ]] || usage
cmd=$1; shift
case $cmd in
  add)
    [[ $# -ge 1 ]] || usage
    id=$1; shift
    parse_limits "$@"
    : "${RPM:=60}" "${BURST:=10}" "${TPD:=100000}"
    [[ $id =~ ^[a-z0-9_-]{1,64}$ && $id != none ]] || { echo "id must be 1-64 of a-z 0-9 - _ (not 'none')" >&2; exit 2; }
    ensure_file
    key="isk_$(openssl rand -hex 32)"
    sha=$(printf '%s' "$key" | sha256sum | cut -d' ' -f1)
    edit add "$id" "$sha" "$RPM" "$BURST" "$TPD"
    apply
    echo "Key for $id (shown once, store it now):" >&2
    echo "$key"
    ;;
  revoke)
    [[ $# -eq 1 ]] || usage
    ensure_file
    edit revoke "$1"
    apply
    echo "Revoked $1." >&2
    ;;
  limits)
    [[ $# -ge 1 ]] || usage
    id=$1; shift
    parse_limits "$@"
    ensure_file
    edit limits "$id" "$RPM" "$BURST" "$TPD"
    apply
    ;;
  list)  ensure_file; edit list ;;
  apply) ensure_file; apply ;;
  *) usage ;;
esac
