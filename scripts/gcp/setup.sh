#!/usr/bin/env bash
# GCP の VM 上で 1 回だけ実行する準備。何度実行しても安全 (済んだ所は飛ばす)。
#   1. GPU と torch の確認
#   2. venv (イメージの torch を使い、足りないパッケージだけ入れる)
#   3. HF トークンの確認と本番用シャードの取得・sha256 検査
#   4. GCS バケットの作成 (無ければ) と書き込み確認
#   5. ローカルにチェックポイントが無く GCS にあれば、GCS から戻す
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

echo "== 1. GPU / torch"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
PY=""
for cand in python3 python /opt/conda/bin/python /opt/*/bin/python3 /opt/*/*/bin/python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import torch" >/dev/null 2>&1; then
        PY="$(command -v "$cand")"; break
    fi
done
[ -n "$PY" ] || { echo "torch が入った python が見つかりません"; exit 1; }
echo "python with torch: $PY"

echo "== 2. venv: $VENV"
# Ubuntu のイメージには ensurepip (python3.X-venv) と Python.h (python3.X-dev) が入っていないことがある。
# Python.h が無いと torch.compile (Triton が C の補助モジュールを gcc でビルドする) が失敗する
pyver=$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
pyinc=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
need=()
"$PY" -c "import ensurepip" >/dev/null 2>&1 || need+=("python${pyver}-venv")
[ -f "$pyinc/Python.h" ] || need+=("python${pyver}-dev")
if [ ${#need[@]} -gt 0 ]; then
    echo "apt install: ${need[*]}"
    sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${need[@]}"
fi
if [ ! -x "$VENV/bin/pip" ]; then
    rm -rf "$VENV"
    "$PY" -m venv --system-site-packages "$VENV"
fi
# torch はイメージのものを使う (入れ直さない)。それ以外はローカルの uv.lock と同じ版
"$VENV/bin/pip" install -q "datasets==5.2.0" "numpy==2.5.5" "tokenizers==0.23.3" "tqdm"
"$VENV/bin/python" -c "
import torch, triton, numpy, datasets, tokenizers
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__)
print('numpy', numpy.__version__, 'datasets', datasets.__version__, 'tokenizers', tokenizers.__version__)
assert torch.cuda.is_available(), 'CUDA が使えません'
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
assert 'sm_120' in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
"
[ -f "$KTLM_ROOT/src/kototokgpt/train.py" ] || { echo "$KTLM_ROOT にコードがありません (ktlm-gcp.tgz を展開してください)"; exit 1; }

echo "== 3. データ: $HF_REPO -> $DATA_ROOT"
[ -s "$HOME/.cache/huggingface/token" ] || [ -n "${HF_TOKEN:-}" ] || {
    echo "HF トークンがありません。~/.cache/huggingface/token に置くか HF_TOKEN を設定してください"; exit 1; }
if [ ! -f "$DATA_ROOT/VERIFIED" ]; then
    "$VENV/bin/python" - "$HF_REPO" "$DATA_ROOT" <<'EOF'
import hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download
repo, root = sys.argv[1], sys.argv[2]
t0 = time.time()
snapshot_download(repo, repo_type="dataset", local_dir=root, allow_patterns=["data/*", "README.md"])
print(f"download: {time.time() - t0:.0f}s", flush=True)
m = json.load(open(f"{root}/data/shards_manifest.json"))
want = {f["file"]: f["sha256"] for f in m["train"]["files"]}
want[m["val"]["file"]] = m["val"]["sha256"]
def check(name):
    h = hashlib.sha256()
    with open(f"{root}/data/{name}", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return name, h.hexdigest() == want[name]
with ThreadPoolExecutor(8) as ex:
    bad = [n for n, ok in ex.map(check, sorted(want)) if not ok]
assert not bad, f"sha256 mismatch: {bad}"
print(f"sha256 ok: {len(want)} files ({time.time() - t0:.0f}s)")
EOF
    date > "$DATA_ROOT/VERIFIED"
else
    echo "検査済み ($(cat "$DATA_ROOT/VERIFIED"))"
fi
ls "$DATA_ROOT/data" | grep -c "_train_" | xargs echo "train shards:"

echo "== 4. GCS: $GCS_DIR"
# VM のサービスアカウントにはバケットを作る権限が無いことが多い (その場合は手元で作って
# roles/storage.objectAdmin を付ける)。ls はオブジェクトの権限だけで通る
if ! gcloud storage ls "$GCS_BUCKET" >/dev/null 2>&1; then
    gcloud storage buckets create "$GCS_BUCKET" --location="$GCS_LOCATION" \
        --uniform-bucket-level-access --public-access-prevention
fi
echo "write test $(date)" > /tmp/ktlm_gcs_test.txt
gcloud storage cp /tmp/ktlm_gcs_test.txt "$GCS_DIR/.write_test"
gcloud storage rm "$GCS_DIR/.write_test"
echo "GCS に書き込めます"

echo "== 5. チェックポイントの復元"
mkdir -p "$LOG_DIR"
if [ -f "$LOG_DIR/ckpt_latest.pt" ]; then
    echo "ローカルにあります: $LOG_DIR/ckpt_latest.pt"
elif gcloud storage ls "$GCS_DIR/ckpt_latest.pt" >/dev/null 2>&1; then
    echo "GCS から戻します"
    gcloud storage cp "$GCS_DIR/ckpt_latest.pt" "$GCS_DIR/log.txt" "$GCS_DIR/samples.txt" "$LOG_DIR/" || \
        gcloud storage cp "$GCS_DIR/ckpt_latest.pt" "$LOG_DIR/"
    # 戻したものをもう一度送らないよう、同期済みとして記録する
    echo "ckpt_latest.pt $(stat -c %Y "$LOG_DIR/ckpt_latest.pt")" > "$LOG_DIR/.gcs_synced"
else
    echo "チェックポイントはまだありません (最初から学習します)"
fi
echo "setup done"
