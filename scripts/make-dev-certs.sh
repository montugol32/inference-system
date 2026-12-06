#!/usr/bin/env bash
# Dev TLS for the gateway (Phase 8.4): a local CA and a server certificate signed
# by it, stored as the Secret gateway-tls (type kubernetes.io/tls).
#
#   scripts/make-dev-certs.sh          create the CA if missing, issue a new server
#                                      certificate, apply the Secret
#   scripts/make-dev-certs.sh --no-apply   files only
#
# Files (gitignored) in secrets/tls/: ca.crt (give this to clients: curl --cacert),
# ca.key, tls.crt, tls.key. The CA is reused across runs, so clients keep trusting
# re-issued server certificates. The gateway re-reads the Secret: no restart.
set -euo pipefail

cd "$(dirname "$0")/.."
DIR=secrets/tls
SECRET=gateway-tls
KUBECTL=${KUBECTL:-kubectl}
NS=${NAMESPACE:-default}
mkdir -p "$DIR"
umask 077

if [[ ! -f $DIR/ca.key ]]; then
  openssl req -x509 -new -nodes -newkey ec -pkeyopt ec_paramgen_curve:P-256 \
    -keyout "$DIR/ca.key" -out "$DIR/ca.crt" -days 3650 \
    -subj "/CN=inference-system dev CA" \
    -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign" 2>/dev/null
  echo "Created CA $DIR/ca.crt" >&2
fi

# Names a client may use: the host port (localhost:18080) and the in-cluster
# Service DNS names.
SAN="DNS:localhost,IP:127.0.0.1,DNS:gateway,DNS:gateway.$NS,DNS:gateway.$NS.svc,DNS:gateway.$NS.svc.cluster.local"
openssl req -new -nodes -newkey ec -pkeyopt ec_paramgen_curve:P-256 \
  -keyout "$DIR/tls.key" -out "$DIR/tls.csr" -subj "/CN=gateway" 2>/dev/null
openssl x509 -req -in "$DIR/tls.csr" -CA "$DIR/ca.crt" -CAkey "$DIR/ca.key" -CAcreateserial \
  -out "$DIR/tls.crt" -days 90 -extfile <(printf '%s\n' \
    "subjectAltName=$SAN" "basicConstraints=critical,CA:FALSE" \
    "keyUsage=critical,digitalSignature" "extendedKeyUsage=serverAuth") 2>/dev/null
rm -f "$DIR/tls.csr"
echo "Issued $DIR/tls.crt ($(openssl x509 -in "$DIR/tls.crt" -noout -enddate)), SAN: $SAN" >&2

if [[ ${1:-} != --no-apply ]]; then
  "$KUBECTL" -n "$NS" create secret tls "$SECRET" --cert="$DIR/tls.crt" --key="$DIR/tls.key" \
    --dry-run=client -o yaml | "$KUBECTL" apply -f - >/dev/null
  echo "Secret $SECRET applied." >&2
fi
