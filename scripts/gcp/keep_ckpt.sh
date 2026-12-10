#!/usr/bin/env bash
# 指定した step の再開用チェックポイントを、上書きされない名前で残す (学習を止めずに使える)。
#   nohup bash keep_ckpt.sh 17750 > ~/ktlm-log/keep_ckpt.log 2>&1 &
#
# ckpt_latest.pt は checkpoint_interval (250 step) ごとに上書きされる。train_stdout.log に
# "saved checkpoint to ... (step N," が出たら、その版をハードリンクで ckpt_stepN.pt として固定し
# (後で ckpt_latest.pt が os.replace されても中身は変わらない)、GCS にも同じ名前で送る。
# N は「再開したときに最初に学習する step」。--resume で読めば step N から続きを学習できる。
#
# 本番 (max_steps 19099, decay_steps 1336) の学習率は step 17,763 まで一定で、17,764 から減衰する。
# 17750 はその直前で最後に保存される step (この版は decay 用データにもまだ届いていない)。
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

[ $# -ge 1 ] || { echo "usage: $0 STEP [STEP ...]"; exit 1; }
log() { echo "[keep_ckpt $(date '+%F %T')] $*"; }
STDOUT="$LOG_DIR/train_stdout.log"
pending=("$@")
log "waiting for steps: ${pending[*]} (watching $STDOUT)"

while [ ${#pending[@]} -gt 0 ]; do
    left=()
    for n in "${pending[@]}"; do
        keep="$LOG_DIR/ckpt_step${n}.pt"
        if [ ! -f "$keep" ] && grep -q "^saved checkpoint to .* (step ${n}," "$STDOUT" 2>/dev/null; then
            ln "$LOG_DIR/ckpt_latest.pt" "$keep"
            log "kept $keep ($(du -h "$keep" | cut -f1))"
        fi
        if [ -f "$keep" ]; then
            until gcloud storage cp --no-user-output-enabled "$keep" "$GCS_DIR/ckpt_step${n}.pt"; do
                log "ERROR: upload failed, retry in 60s"; sleep 60
            done
            log "uploaded $GCS_DIR/ckpt_step${n}.pt"
        else
            left+=("$n")
        fi
    done
    pending=("${left[@]}")
    [ ${#pending[@]} -gt 0 ] && sleep 30
done
log "done"
