#!/usr/bin/env bash
# Build the frontend into its own release directory and switch to it atomically.
#
#   deploy_frontend.sh            build and activate
#   deploy_frontend.sh status
#   deploy_frontend.sh rollback   switch back to the previous build
#
# The backend picks up the new build without a restart.
set -euo pipefail
STUDIO="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
FRONT="$STUDIO/frontend"
OUT="${QLIB_FRONTEND_RELEASES:-$STUDIO/storage/frontend}"
KEEP="${KEEP:-3}"
export PATH="${NODE_BIN:-/opt/node-v22.22.3-linux-x64/bin}:$PATH"
mkdir -p "$OUT/releases"

point() { ln -sfn "$2" "$OUT/.$1.tmp" && mv -Tf "$OUT/.$1.tmp" "$OUT/$1"; }

case "${1:-deploy}" in
  status)
    for n in current previous; do echo "$n: $(readlink "$OUT/$n" 2>/dev/null || echo none)"; done
    exit 0 ;;
  rollback)
    [[ -L "$OUT/previous" ]] || { echo "no previous build" >&2; exit 1; }
    cur="$(readlink "$OUT/current")"; prev="$(readlink "$OUT/previous")"
    point current "$prev"; point previous "$cur"
    echo "rolled back to $prev"; exit 0 ;;
  deploy) ;;
  *) echo "usage: $0 [deploy|status|rollback]" >&2; exit 2 ;;
esac

id="$(date +%Y%m%dT%H%M%S)-$(git -C "$STUDIO" rev-parse --short HEAD 2>/dev/null || echo nogit)"
build="$OUT/releases/.build-$id"
trap 'rm -rf "$build"' EXIT
cd "$FRONT"
[[ -d node_modules ]] || npm ci
npm run typecheck
npx vite build --outDir "$build" --emptyOutDir
[[ -s "$build/index.html" && -d "$build/assets" ]] || { echo "build output incomplete" >&2; exit 1; }
mv "$build" "$OUT/releases/$id"
[[ -L "$OUT/current" ]] && point previous "$(readlink "$OUT/current")"
point current "releases/$id"
echo "activated releases/$id"

cur="$(basename "$(readlink "$OUT/current")")"; prev="$(basename "$(readlink "$OUT/previous" 2>/dev/null || echo none)")"
ls -1 "$OUT/releases" | sort -r | tail -n +$((KEEP + 1)) | while read -r old; do
  [[ "$old" == "$cur" || "$old" == "$prev" ]] || rm -rf "${OUT:?}/releases/$old"
done
