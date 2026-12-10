#!/usr/bin/env bash
# 本番学習を tmux の中で起動する (SSH が切れても止まらない)。
#   bash run.sh          tmux セッション ktlm を作り、その中で学習と GCS への同期を動かす
#   tmux attach -t ktlm  様子を見る (抜けるときは Ctrl-b d)
# 常に --resume 付きで起動するので、止まった後に同じコマンドで続きから再開できる
# (ローカルに無ければ、先に setup.sh が GCS からチェックポイントを戻す)。
set -euo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"
source ./config.sh

if [ "${1:-}" != "--inside-tmux" ]; then
    if tmux has-session -t ktlm 2>/dev/null; then
        echo "tmux セッション ktlm はもう動いています: tmux attach -t ktlm"; exit 1
    fi
    tmux new-session -d -s ktlm "bash '$HERE/run.sh' --inside-tmux; echo '[run.sh 終了] Enter で閉じます'; read"
    echo "started: tmux attach -t ktlm で様子を見られます"
    exit 0
fi

mkdir -p "$LOG_DIR"
bash "$HERE/ckpt_sync.sh" > "$LOG_DIR/ckpt_sync.log" 2>&1 &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true' EXIT
echo "ckpt_sync started (pid $SYNC_PID, log: $LOG_DIR/ckpt_sync.log)"

cd "$KTLM_ROOT"
set +e
# shellcheck disable=SC2086
PYTHONPATH="$KTLM_ROOT/src" PYTHONUNBUFFERED=1 "$VENV/bin/python" -u -m kototokgpt.train \
    --data_dir "$DATA_ROOT/data" --log_dir "$LOG_DIR" $TRAIN_ARGS --resume 2>&1 | tee -a "$LOG_DIR/train_stdout.log"
rc=${PIPESTATUS[0]}
set -e
echo "train exited with $rc"

# 終わったら (失敗でも) 最後の状態を送る。model_*.pt の 120 秒待ちを満たすため少し待つ
kill $SYNC_PID 2>/dev/null || true
wait $SYNC_PID 2>/dev/null || true
sleep 125
bash "$HERE/ckpt_sync.sh" --once 2>&1 | tee -a "$LOG_DIR/ckpt_sync.log"
echo "final sync done (rc=$rc)"
exit "$rc"
