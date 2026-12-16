#!/usr/bin/env bash
# Create a GitHub release for a version and upload its zip from dist\.
#
#   bash .claude/skills/release/publish.sh <version> <notes.md>
#
# - The repo comes from `git remote get-url origin`, and the tag is v<version> on HEAD.
# - The notes file is Markdown; the text {HASH} in it is replaced by the zip's SHA-256.
# - The GitHub token comes from Git Credential Manager (the login saved by `git push`). It
#   stays in a shell variable and reaches curl on stdin (-K -), so it is never printed or put
#   on a command line.
# - A dropped upload (connection reset) is retried up to 3 times, and any partial asset is
#   removed first. Run this from Git Bash: PowerShell 5.1 can't pipe to `git credential fill`.
set -euo pipefail

VERSION=${1:?usage: publish.sh <version> <notes.md>}
NOTES=${2:?usage: publish.sh <version> <notes.md>}
export PATH="/c/Program Files/Git/cmd:$PATH"
ROOT=$(git rev-parse --show-toplevel)
PY="$ROOT/.venv/Scripts/python.exe"
TAG="v$VERSION"
NAME="InterviewAssistant-$VERSION-win64.zip"
ZIP="$ROOT/dist/$NAME"
WORK=$(cygpath -m "$(mktemp -d)")  # C:/... form: curl and python are Windows programs
trap 'rm -rf "$WORK"' EXIT

REPO=$(git -C "$ROOT" remote get-url origin | sed -E 's#^(https://github.com/|git@github.com:)##; s#\.git$##')
[ -f "$ZIP" ] || { echo "missing $ZIP: run packaging\\build.ps1 first"; exit 1; }
[ -f "$NOTES" ] || { echo "missing notes file $NOTES"; exit 1; }
[ -z "$(git -C "$ROOT" status --porcelain)" ] || { echo "uncommitted changes: commit first"; exit 1; }
SHA=$(git -C "$ROOT" rev-parse HEAD)
[ "$(git -C "$ROOT" rev-parse "origin/$(git -C "$ROOT" branch --show-current)" 2>/dev/null)" = "$SHA" ] \
  || { echo "HEAD is not pushed: push first"; exit 1; }
HASH=$(sha256sum "$ZIP" | cut -d' ' -f1)

TOKEN=$(printf 'protocol=https\nhost=github.com\n\n' | GCM_INTERACTIVE=never git credential fill \
        | sed -n 's/^password=//p')
[ -n "$TOKEN" ] || { echo "no saved GitHub login: run 'git push' once to sign in"; exit 1; }

api() {
  printf 'header = "Authorization: Bearer %s"\n' "$TOKEN" | curl -sS -K - \
    -H "Accept: application/vnd.github+json" -H "X-GitHub-Api-Version: 2022-11-28" \
    -H "User-Agent: interview-assistant-release" "$@"
}
json() {  # json <file> <python expression over d>
  "$PY" -c "import json,sys; d=json.load(open(sys.argv[1], encoding='utf-8')); print($2)" "$1"
}

code=$(api -o /dev/null -w '%{http_code}' "https://api.github.com/repos/$REPO/releases/tags/$TAG")
[ "$code" = 404 ] || { echo "a release for $TAG already exists (HTTP $code)"; exit 1; }

"$PY" - "$NOTES" "$WORK/payload.json" "$TAG" "$SHA" "$HASH" "$VERSION" <<'EOF'
import json, sys
notes, out, tag, sha, digest, version = sys.argv[1:]
body = open(notes, encoding="utf-8").read().replace("{HASH}", digest)
json.dump({"tag_name": tag, "target_commitish": sha, "name": f"Interview Assistant {version}",
           "body": body, "draft": False, "prerelease": False},
          open(out, "w", encoding="utf-8"), ensure_ascii=False)
EOF
api -X POST -H "Content-Type: application/json; charset=utf-8" \
    --data-binary "@$WORK/payload.json" "https://api.github.com/repos/$REPO/releases" \
    > "$WORK/release.json"
ID=$(json "$WORK/release.json" "d.get('id') or ''")
[ -n "$ID" ] || { echo "release not created: $(json "$WORK/release.json" "d.get('message')")"; exit 1; }
echo "release: $(json "$WORK/release.json" "d['html_url']")"

remove_partial() {
  api "https://api.github.com/repos/$REPO/releases/$ID/assets" > "$WORK/assets.json"
  for old in $(json "$WORK/assets.json" "' '.join(str(a['id']) for a in d if a['name'] == '$NAME')"); do
    echo "removing partial upload $old"
    api -X DELETE "https://api.github.com/repos/$REPO/releases/assets/$old"
  done
}

for attempt in 1 2 3; do
  echo "uploading $NAME (attempt $attempt)..."
  if api --http1.1 -X POST -H "Content-Type: application/zip" --data-binary "@$ZIP" \
       --max-time 1800 -o "$WORK/asset.json" \
       "https://uploads.github.com/repos/$REPO/releases/$ID/assets?name=$NAME" \
     && [ "$(json "$WORK/asset.json" "d.get('state')")" = uploaded ]; then
    size=$(json "$WORK/asset.json" "d['size']")
    [ "$size" = "$(stat -c %s "$ZIP")" ] || { echo "uploaded size $size differs from local"; exit 1; }
    echo "asset: $NAME, $size bytes"
    echo "download: $(json "$WORK/asset.json" "d['browser_download_url']")"
    echo "tag $TAG -> $SHA"
    echo "sha256 $HASH"
    exit 0
  fi
  remove_partial
done
echo "upload failed 3 times; the release exists without the zip: rerun only the upload"
exit 1
