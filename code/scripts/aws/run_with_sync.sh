#!/bin/bash
# Run one experiment command and keep its results folder copied to S3, so a spot
# interruption loses at most a few minutes. Run it again on a new machine to resume:
# it first restores the folder from S3, and the search, validation and test scripts
# pick up where they stopped.
#
#   bash run_with_sync.sh s3://<bucket>/<prefix> <results folder> <command ...>
#
# Example (from ~/wallsweep/code, drone chosen by WALLSWEEP_DRONE):
#   WALLSWEEP_DRONE=x500 bash scripts/aws/run_with_sync.sh s3://my-bucket/round3 \
#       results/round3/nsga_s0 uv run python -m wallsweep.nsga --algo nsga --seed 0 \
#       --out results/round3/nsga_s0
set -euo pipefail

DEST="${1:?usage: run_with_sync.sh s3://bucket/prefix <results folder> <command ...>}"
DIR="${2:?missing results folder}"
shift 2
[ "$#" -gt 0 ] || { echo "missing command" >&2; exit 2; }
NAME="$(basename "$DIR")"
EVERY="${SYNC_EVERY_S:-300}"

mkdir -p "$DIR"
aws s3 sync --only-show-errors "$DEST/$NAME" "$DIR"   # restore after an interruption

sync_loop() {
    while true; do
        sleep "$EVERY"
        aws s3 sync --only-show-errors "$DIR" "$DEST/$NAME" || true
    done
}
sync_loop &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true' EXIT

set +e
"$@" 2>&1 | tee -a "$DIR.log"
STATUS=${PIPESTATUS[0]}
set -e
aws s3 sync --only-show-errors "$DIR" "$DEST/$NAME"
aws s3 cp --only-show-errors "$DIR.log" "$DEST/$NAME.log"
if [ "$STATUS" -eq 0 ]; then   # marker read by cloud.sh status / relaunch
    echo "finished $(date -u)" | aws s3 cp --only-show-errors - "$DEST/$NAME.done"
fi
echo "exit $STATUS; results in $DEST/$NAME"
exit "$STATUS"
