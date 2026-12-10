#!/usr/bin/env bash
# LOG_DIR のチェックポイントとログを GCS_DIR に送る。
#   ckpt_sync.sh          SYNC_INTERVAL 秒ごとに繰り返す (run.sh が学習と並べて起動する)
#   ckpt_sync.sh --once   1 回だけ送って終わる (学習の終了後や手動の退避に使う)
#
# - ckpt_latest.pt: train.py は .tmp に書いてから os.replace で差し替えるので、ファイルは常に完全。
#   送っている途中に差し替わっても混ざらないよう、ハードリンクで今の版を固定してから送る。
# - model_XXXXX.pt: train.py が直接書くので、最後の変更から 120 秒経ったものだけ送る。
# - log.txt / samples.txt: 小さいので毎回送る。
# 送った版 (mtime) は $LOG_DIR/.gcs_synced に記録し、変わっていなければ送らない。
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

STATE="$LOG_DIR/.gcs_synced"
touch "$STATE"
log() { echo "[ckpt_sync $(date '+%F %T')] $*"; }

synced_mtime() { awk -v n="$1" '$1 == n {print $2}' "$STATE"; }
mark_synced() {
    grep -v "^$1 " "$STATE" > "$STATE.new" || true
    echo "$1 $2" >> "$STATE.new"
    mv "$STATE.new" "$STATE"
}

upload() {  # upload <local file> <name in GCS>
    local t0=$SECONDS
    if gcloud storage cp --no-user-output-enabled "$1" "$GCS_DIR/$2"; then
        log "uploaded $2 ($(du -h "$1" | cut -f1), $((SECONDS - t0))s)"
        return 0
    fi
    log "ERROR: upload failed: $2 (次の回にやり直します)"
    return 1
}

sync_once() {
    local f name mtime
    # 1. ckpt_latest.pt
    f="$LOG_DIR/ckpt_latest.pt"
    if [ -f "$f" ]; then
        mtime=$(stat -c %Y "$f")
        if [ "$mtime" != "$(synced_mtime ckpt_latest.pt)" ]; then
            rm -f "$f.uploading"
            ln "$f" "$f.uploading"   # 同じ inode を固定する (この後 os.replace されても中身は変わらない)
            mtime=$(stat -c %Y "$f.uploading")
            upload "$f.uploading" ckpt_latest.pt && mark_synced ckpt_latest.pt "$mtime"
            rm -f "$f.uploading"
        fi
    fi
    # 2. model_XXXXX.pt (書き終わってから 120 秒以上経ったもの)
    for f in "$LOG_DIR"/model_*.pt; do
        [ -f "$f" ] || continue
        name=$(basename "$f")
        mtime=$(stat -c %Y "$f")
        [ $(( $(date +%s) - mtime )) -ge 120 ] || continue
        [ "$mtime" != "$(synced_mtime "$name")" ] || continue
        upload "$f" "$name" && mark_synced "$name" "$mtime"
    done
    # 3. ログ
    for name in log.txt samples.txt train_stdout.log; do
        f="$LOG_DIR/$name"
        [ -f "$f" ] || continue
        gcloud storage cp --no-user-output-enabled "$f" "$GCS_DIR/$name" || log "ERROR: upload failed: $name"
    done
}

if [ "${1:-}" = "--once" ]; then
    sync_once
    exit 0
fi
log "watching $LOG_DIR -> $GCS_DIR (every ${SYNC_INTERVAL}s)"
# TERM を受けたら、送っている途中のものを送り終えてから止まる
STOP=""
trap 'STOP=1' TERM INT
while [ -z "$STOP" ]; do
    sync_once
    [ -n "$STOP" ] && break
    sleep "$SYNC_INTERVAL" &
    wait $! || true
done
log "stopped"
