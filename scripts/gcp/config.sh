# GCP (g4-standard-48) での本番学習の設定。setup.sh / run.sh / ckpt_sync.sh が読み込む。
# 環境変数で上書きできる (例: GCS_DIR=gs://other-bucket/run2 bash run.sh)

# コードを展開した場所 (src/ と pyproject.toml がある所)
KTLM_ROOT="${KTLM_ROOT:-$HOME/ktlm}"
# 本番用シャード (midorin-Linux/kototoklm-pretrain-10B-shards) の取得先。学習には $DATA_ROOT/data を渡す
DATA_ROOT="${DATA_ROOT:-$HOME/ktlm10b}"
# ログとチェックポイント (ローカル)
LOG_DIR="${LOG_DIR:-$HOME/ktlm-log}"
# Python の venv (イメージの torch をそのまま使うため --system-site-packages で作る)
VENV="${VENV:-$HOME/ktlm-venv}"

# チェックポイントの退避先 (GCS)。バケットはリージョンを VM と同じ us-central1 にする
GCS_BUCKET="${GCS_BUCKET:-gs://kototoklm-580m-517109-ckpt}"
GCS_LOCATION="${GCS_LOCATION:-us-central1}"
GCS_DIR="${GCS_DIR:-$GCS_BUCKET/kototoklm-580m-10b}"
# 何秒ごとに新しいチェックポイントを確認するか
SYNC_INTERVAL="${SYNC_INTERVAL:-60}"

HF_REPO="${HF_REPO:-midorin-Linux/kototoklm-pretrain-10B-shards}"

# 本番の学習引数 (shards の README の推奨: decay の LR 開始と decay データの開始をそろえ、約 1 epoch)
TRAIN_ARGS="${TRAIN_ARGS:---batch_size 16 --max_steps 19099 --decay_steps 1336 --peak_tflops 500}"
