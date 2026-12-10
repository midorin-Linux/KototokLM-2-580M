# GCP (g4-standard-48) での本番学習

設定は `config.sh` にまとまっています。どの値も環境変数で上書きできます。

| 項目 | 既定値 |
|---|---|
| コード | `~/ktlm` |
| データ | `~/ktlm10b/data` |
| ログとチェックポイント | `~/ktlm-log` |
| GCS の保存先 | `gs://kototoklm-580m-517109-ckpt/kototoklm-580m-10b` |
| 学習引数 | `--batch_size 16 --max_steps 19099 --decay_steps 1336 --peak_tflops 500` |

## 1. コードを VM に送る (ローカルで)

```bash
gcloud compute scp ktlm-gcp.tgz kototoklm-580m-train:~ --zone us-central1-b
gcloud compute ssh kototoklm-580m-train --zone us-central1-b
```

## 2. 準備 (VM で 1 回)

```bash
mkdir -p ~/ktlm && tar xzf ~/ktlm-gcp.tgz -C ~/ktlm
mkdir -p ~/.cache/huggingface && nano ~/.cache/huggingface/token   # HF トークンを貼って保存
chmod 600 ~/.cache/huggingface/token
bash ~/ktlm/scripts/gcp/setup.sh
```

`setup.sh` は次の順に進みます。何度実行しても問題ありません。

1. GPU と torch を確認します。
2. venv を作ります。torch はイメージに入っているものを使います。イメージに `python3.12-venv` と `python3.12-dev` (Python.h) が無ければ、apt で入れます。Python.h が無いと torch.compile が失敗します。
3. データ (約 40GB) を取得し、sha256 を検査します。
4. GCS に書き込めるかを確かめます。バケットが無ければ作ろうとします。
5. ローカルにチェックポイントがなく GCS にある場合は、GCS から戻します。

VM の既定のサービスアカウントには、バケットを作る権限が無いことがあります。その場合は、手元の gcloud でバケットを作り、サービスアカウントにオブジェクトの読み書き権限だけを付けてください。

```bash
gcloud storage buckets create gs://kototoklm-580m-517109-ckpt --location=us-central1 \
    --uniform-bucket-level-access --public-access-prevention
gcloud storage buckets add-iam-policy-binding gs://kototoklm-580m-517109-ckpt \
    --member=serviceAccount:<VM のサービスアカウント> --role=roles/storage.objectAdmin
```

## 3. 学習

```bash
bash ~/ktlm/scripts/gcp/run.sh   # tmux セッション ktlm の中で起動する
tmux attach -t ktlm              # 様子を見る (抜けるときは Ctrl-b d)
tail -f ~/ktlm-log/ckpt_sync.log # GCS への送信の記録
```

- 学習と並行して `ckpt_sync.sh` が 60 秒ごとに新しいものを GCS に送ります。対象は `ckpt_latest.pt` (250 step、約 37 分ごと、7GB)、`model_XXXXX.pt` (5000 step ごと)、`log.txt`、`samples.txt`、`train_stdout.log` です。
- 学習が終わったときや失敗したときも、最後にもう一度送ります。
- 常に `--resume` 付きで起動します。止まった後は `setup.sh` と `run.sh` を実行し直せば続きから再開します。VM を作り直した場合は、`setup.sh` が GCS からチェックポイントを戻します。
- 手動で送るときは `bash ~/ktlm/scripts/gcp/ckpt_sync.sh --once` を実行します。
