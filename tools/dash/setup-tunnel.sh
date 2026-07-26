#!/usr/bin/env bash
# setup-tunnel.sh — put the dashboard behind a Cloudflare tunnel, safely.
#
# Run AFTER `cloudflared tunnel login` (that step opens a browser and can only
# be done by you). This script is idempotent: re-running it is a no-op except
# for anything that actually changed.
#
#   tools/dash/setup-tunnel.sh emil.example.com
#
# NO ROOT, ANYWHERE. cloudflared lives in ~/.local/bin and runs as a user
# service: the connector dials out to a loopback port and never binds a
# privileged port, so it has nothing to do with root.
#
# What it does, in order:
#   1. installs cloudflared into ~/.local/bin from Cloudflare's official arm64
#      .deb (extracted, not dpkg-installed) if missing
#   2. creates the named tunnel if it doesn't exist yet
#   3. writes ~/.cloudflared/config.yml from the template — one hostname, one
#      loopback port, catch-all 404
#   4. routes the DNS name to the tunnel (a proxied CNAME to <uuid>.cfargotunnel.com)
#   5. enables the cloudflared user service so it comes back after a reboot
#
# What it deliberately does NOT do: create the Access policy. That is done once
# in the Zero Trust dashboard (see README) — until it exists, the hostname is
# publicly reachable, so do that step BEFORE you route DNS if you care.
set -euo pipefail

HOSTNAME="${1:-${TUNNEL_HOSTNAME:-}}"
TUNNEL_NAME="${TUNNEL_NAME:-emil-spark}"
DASH_PORT="${DASH_PORT:-8787}"
CF_DIR="$HOME/.cloudflared"
TEMPLATE="$(dirname "$0")/tunnel/config.yml.template"

if [[ -z "$HOSTNAME" ]]; then
  echo "usage: $0 <hostname>   e.g. $0 emil.example.com" >&2
  exit 2
fi

# 1 — cloudflared, userspace
CFD="$HOME/.local/bin/cloudflared"
if [[ ! -x "$CFD" ]] && ! command -v cloudflared >/dev/null; then
  echo "==> installing cloudflared (arm64) into ~/.local/bin"
  tmp="$(mktemp -d)"
  ver="$(curl -fsSL https://api.github.com/repos/cloudflare/cloudflared/releases/latest |
    python3 -c 'import json,sys;print(json.load(sys.stdin)["tag_name"])')"
  curl -fsSL -o "$tmp/cfd.deb" \
    "https://github.com/cloudflare/cloudflared/releases/download/$ver/cloudflared-linux-arm64.deb"
  dpkg-deb -x "$tmp/cfd.deb" "$tmp/x"
  mkdir -p "$HOME/.local/bin"
  install -m755 "$tmp/x/usr/bin/cloudflared" "$CFD"
  rm -rf "$tmp"
fi
command -v cloudflared >/dev/null || export PATH="$HOME/.local/bin:$PATH"
cloudflared --version

if [[ ! -f "$CF_DIR/cert.pem" ]]; then
  cat >&2 <<'EOF'
!! Not logged in. Run this yourself first (it opens a browser):

     cloudflared tunnel login

   Pick the zone for your domain in the page that opens; it drops a cert.pem
   into ~/.cloudflared/. Then re-run this script.
EOF
  exit 1
fi

# 2 — the tunnel
if cloudflared tunnel list --output json | grep -q "\"name\":\"$TUNNEL_NAME\""; then
  echo "==> tunnel '$TUNNEL_NAME' already exists"
else
  echo "==> creating tunnel '$TUNNEL_NAME'"
  cloudflared tunnel create "$TUNNEL_NAME"
fi
UUID="$(cloudflared tunnel list --output json |
  python3 -c "import json,sys;print(next(t['id'] for t in json.load(sys.stdin) if t['name']=='$TUNNEL_NAME'))")"
echo "    uuid $UUID"

# 3 — ingress config
echo "==> writing $CF_DIR/config.yml  ($HOSTNAME -> 127.0.0.1:$DASH_PORT)"
sed -e "s|<TUNNEL_UUID>|$UUID|g" \
    -e "s|<HOSTNAME>|$HOSTNAME|g" \
    -e "s|127.0.0.1:8787|127.0.0.1:$DASH_PORT|g" \
    "$TEMPLATE" > "$CF_DIR/config.yml"
cloudflared tunnel ingress validate

# 4 — DNS. Deliberately skippable: routing the name is the moment the
# dashboard becomes reachable, so if the Access policy isn't in place yet, run
# with SKIP_DNS=1 and do this last.
if [[ "${SKIP_DNS:-0}" == "1" ]]; then
  echo "==> SKIP_DNS=1 — not routing $HOSTNAME yet."
  echo "    The tunnel runs but nothing resolves to it. Create the Access app,"
  echo "    then: cloudflared tunnel route dns $TUNNEL_NAME $HOSTNAME"
else
  echo "==> routing $HOSTNAME"
  cloudflared tunnel route dns "$TUNNEL_NAME" "$HOSTNAME" || \
    echo "    (route already exists — fine)"
fi

# 5 — user service (no root; see cloudflared.service for why)
echo "==> enabling the cloudflared user service"
mkdir -p "$HOME/.config/systemd/user"
ln -sf "$(cd "$(dirname "$0")" && pwd)/cloudflared.service" "$HOME/.config/systemd/user/cloudflared.service"
systemctl --user daemon-reload
systemctl --user enable --now cloudflared
systemctl --user restart cloudflared
if ! loginctl enable-linger "$USER" 2>/dev/null; then
  echo "    (could not enable linger — user services would stop at logout."
  echo "     run once: sudo loginctl enable-linger $USER)"
fi
sleep 2
systemctl --user status cloudflared --no-pager | head -6

cat <<EOF

Done. https://$HOSTNAME now reaches 127.0.0.1:$DASH_PORT — and nothing else.

Still to do, once, in the Zero Trust dashboard (one.dash.cloudflare.com):
  Access -> Applications -> Add -> Self-hosted
    domain:  $HOSTNAME
    policy:  Allow / Emails / <your address>   (or your existing Pi policy)
  Until that exists, anyone with the URL can read the dashboard.

Check it: tools/dash/check-exposure.sh $HOSTNAME
EOF
