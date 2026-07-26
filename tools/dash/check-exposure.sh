#!/usr/bin/env bash
# check-exposure.sh — prove the box is not on the internet.
#
#   tools/dash/check-exposure.sh emil.example.com
#
# Run it after setting up the tunnel, and again any time you change ingress,
# add a service, or restart something. It answers four questions:
#
#   1. Is the dashboard bound to loopback only? (not 0.0.0.0)
#   2. What else on this box is listening on a non-loopback address?
#   3. Does the tunnel hostname demand Access auth before serving anything?
#   4. Is the box reachable directly at its public IP on the obvious ports?
#
# Exit code 0 = everything as it should be; 1 = something to look at.
set -uo pipefail
HOSTNAME="${1:-${TUNNEL_HOSTNAME:-}}"
DASH_PORT="${DASH_PORT:-8787}"
rc=0
say() { printf '%s\n' "$*"; }
bad() { printf '  ✗ %s\n' "$*"; rc=1; }
ok()  { printf '  ✓ %s\n' "$*"; }

say "1. dashboard bind"
if ss -ltnp 2>/dev/null | grep -q "127.0.0.1:$DASH_PORT"; then
  ok "emil-dash on 127.0.0.1:$DASH_PORT (loopback)"
elif ss -ltn 2>/dev/null | grep -qE "(0\.0\.0\.0|\*):$DASH_PORT"; then
  bad "emil-dash is bound to ALL interfaces on :$DASH_PORT — restrict it to 127.0.0.1"
else
  say "  · nothing listening on :$DASH_PORT (dashboard not running)"
fi

say
say "2. other listeners on non-loopback addresses"
# Anything here is reachable from your LAN. That is not the same as the
# internet, but it is the list an attacker inside the network would see.
ss -ltn 2>/dev/null | awk 'NR>1 {print $4}' |
  grep -vE '^(127\.|\[::1\]|::1)' | sort -u |
  while read -r addr; do printf '  · %s\n' "$addr"; done

say
say "3. tunnel hostname"
if [[ -z "$HOSTNAME" ]]; then
  say "  · no hostname given; skipping (pass it as \$1)"
else
  # Don't depend on the local resolver: a freshly-routed name is often still
  # negatively cached on the LAN's DNS while the world can already see it.
  edge_ip="$(dig +short "$HOSTNAME" @1.1.1.1 | grep -E '^[0-9.]+$' | head -1)"
  curl_args=(-s -m 10)
  [[ -n "$edge_ip" ]] && curl_args+=(--resolve "$HOSTNAME:443:$edge_ip")
  code="$(curl "${curl_args[@]}" -o /dev/null -w '%{http_code}' "https://$HOSTNAME/")"
  [[ -z "$code" ]] && code=000
  hdrs="$(curl "${curl_args[@]}" -I "https://$HOSTNAME/")"
  body="$(curl "${curl_args[@]}" "https://$HOSTNAME/" | head -c 400)$hdrs"
  case "$code" in
    302|301)
      if grep -qi "cloudflareaccess" <<<"$body"; then
        ok "redirects to Cloudflare Access — auth required before the box is touched"
        grep -oiE 'auth_status[^,]*' <<<"$body" | head -1 | sed 's/^/    /' || true
      else
        bad "redirects somewhere that is not Access ($code)"
      fi ;;
    200)
      if grep -q "emil" <<<"$body"; then
        bad "serving the dashboard WITHOUT auth — the Access policy is missing"
      else
        ok "200 but not the dashboard (Access interstitial?)"
      fi ;;
    403) ok "403 from the edge — Access is refusing unauthenticated requests" ;;
    000) bad "no response — tunnel down, or DNS not routed yet" ;;
    *)   say "  · HTTP $code — check manually" ;;
  esac
fi

say
say "4. what answers on the public IP"
# CAVEAT, and it matters: this probe runs from INSIDE your LAN. Most routers
# hairpin a connection to your own public IP straight back to themselves, so an
# open port here is usually the ROUTER's own service, not a forward to this
# box. The check below fingerprints the banner to tell the two apart — but the
# only conclusive test is from outside (phone on mobile data).
IP="$(curl -s -m 10 https://api.ipify.org || echo '')"
LOCAL_SSH="$(timeout 4 bash -c 'exec 3<>/dev/tcp/127.0.0.1/22; head -1 <&3' 2>/dev/null || true)"
if [[ -z "$IP" ]]; then
  say "  · could not determine public IP; skipping"
else
  say "  public IP $IP  (probed from inside the LAN — see caveat in the source)"
  for port in 22 80 443 8000 8787 25565; do
    if ! timeout 4 bash -c "</dev/tcp/$IP/$port" 2>/dev/null; then
      ok "port $port closed"
      continue
    fi
    banner="$(timeout 4 bash -c "exec 3<>/dev/tcp/$IP/$port; head -1 <&3" 2>/dev/null || true)"
    case "$port:$banner" in
      22:*dropbear*|22:*MikroTik*|22:*ROSSSH*)
        say "  · port 22 open, banner '$banner' — embedded/router SSH, NOT this box (local sshd: '${LOCAL_SSH:-unknown}')" ;;
      22:*)
        if [[ -n "$LOCAL_SSH" && "$banner" == "$LOCAL_SSH" ]]; then
          bad "port 22 reaches THIS BOX's sshd from the public IP — that is a real port-forward"
        else
          say "  · port 22 open, banner '$banner' — not this box's sshd; likely the router"
        fi ;;
      8000:*|8787:*|25565:*)
        bad "port $port open on the public IP — that is a forward to a service on this box; close it" ;;
      *)
        say "  · port $port open — fingerprint it before assuming: curl -sI http://$IP:$port/" ;;
    esac
  done
  say "  → to be sure, re-run the port part from OUTSIDE the network (phone hotspot)."
fi

say
[[ $rc -eq 0 ]] && say "all good." || say "review the ✗ lines above."
exit $rc
