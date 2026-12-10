# KototokLM-2-580M

[build-nanogpt](https://github.com/karpathy/build-nanogpt) の GPT-2 学習コードをベースに、
モデルを RoPE / RMSNorm (Pre-Norm) / SwiGLU / バイアスなし / QK-Norm の構成 (Qwen3 と同じ構造) に置き換え、
[kototok](https://github.com/sahenjp/kototok) トークナイザー (kototok_global_264k) で
約 10B トークンをスクラッチ学習するためのコード。
パラメータ数は本体 308.3M、語彙埋め込み (出力層と共有) を含めると 582.7M です。

重み: [midorin-Linux/KototokLM-2-580M-Base](https://huggingface.co/midorin-Linux/KototokLM-2-580M-Base)

| ファイル | 内容 |
|---|---|
| `src/kototokgpt/tokenizer.py` | kototok のラッパー (tokenizer.json を自動ダウンロード) |
| `src/kototokgpt/prepare_data.py` | FineWeb2-Edu Japanese をトークン化して `.npy` シャードにする (手元で試す用) |
| `src/kototokgpt/model.py` | モデル定義 (lm_head と cross-entropy をチャンク単位でまとめて計算し、巨大な logits を作らない) |
| `src/kototokgpt/jcommonsenseqa.py` | 学習中の評価に使う JCommonsenseQA |
| `src/kototokgpt/train.py` | 学習ループ (WSD 学習率、z-loss、再開用チェックポイント、DDP) |
| `results/` | 本番学習のログ (`log.txt`、`samples.txt`、`train_stdout.log`) |

## 使い方

小さなデータで試す場合:

```sh
uv sync
uv run python -m kototokgpt.prepare_data --max_train_tokens 200000000   # FineWeb2-Edu Japanese から 2 億トークン
uv run python -m kototokgpt.train --max_steps 400 --warmup_steps 40 --decay_steps 40
uv run python -m kototokgpt.train --max_steps 400 --warmup_steps 40 --decay_steps 40 --resume   # 中断したら再開
```

本番と同じデータ・設定で学習する場合 (データは約 40GB):

```sh
uv run hf download midorin-Linux/kototoklm-pretrain-10B-shards --repo-type dataset \
    --include "data/*" --local-dir kototoklm-pretrain-10B-shards
uv run python -m kototokgpt.train --data_dir kototoklm-pretrain-10B-shards/data --batch_size 16
uv run torchrun --standalone --nproc_per_node=8 -m kototokgpt.train \
    --data_dir kototoklm-pretrain-10B-shards/data   # 複数 GPU (DDP)
```

- 学習率などの既定値は本番の設定 (19,099 step、warmup 1,000、decay 1,336) に合わせてあります
- `--batch_size` は文脈長 2,048 で 16GB の GPU なら 1 が目安です (ピーク約 12.2GiB)。小さくしても勾配累積で 1 step あたりのトークン数 (`--total_batch_size`) は変わりません
- ログは `log/log.txt`、生成例は `log/samples.txt`、再開用チェックポイントは `log/ckpt_latest.pt`、重みのスナップショットは `log/model_XXXXX.pt` に出ます

## 学習結果

### 学習設定

| 項目 | 値 |
|---|---|
| モデル | 24 層, 16 ヘッド (head_dim 64), 1,024 次元, SwiGLU 中間次元 2,816, 文脈長 2,048 |
| パラメータ数 | 582.7M (本体 308.3M + 埋め込み 274.3M、埋め込みと出力層は重み共有) |
| 語彙 | 267,818 (計算効率のため 267,904 に切り上げ) |
| データ | [midorin-Linux/kototoklm-pretrain-10B-shards](https://huggingface.co/datasets/midorin-Linux/kototoklm-pretrain-10B-shards) (日本語・英語・中国語、作り方は [kototoklm-pretrain-10B](https://huggingface.co/datasets/midorin-Linux/kototoklm-pretrain-10B)) |
| バッチ | 524,288 トークン/step (B=16 × 勾配累積 16) |
| ステップ数 | 19,099 (10.01B トークン、約 1 epoch) |
| 学習率 | WSD: 最大 1.5e-3、warmup 1,000 step、step 17,763 まで一定、最後の 1,336 step で 0 まで線形減衰 |
| その他 | AdamW (β=0.9, 0.95, weight decay 0.1)、勾配クリップ 1.0、z-loss 1e-4、bf16 |
| ハードウェア | GCP g4-standard-48 (GPU 1 基)。約 8.87 秒/step、約 59K tok/s、MFU 約 45% (ピーク 500 TFLOPS として計算) |

学習は step 7,000 で 1 度止まり、再開用チェックポイントから続きを学習しました。

### 学習曲線

val loss は検証データの先頭 163,840 トークン (80 系列) で測っています。JCommonsenseQA は validation の 1,119 問で、ランダムに選んだ場合の正解率は 0.20 です。

| step | val loss | JCommonsenseQA acc_norm | JCommonsenseQA acc_sum |
|---|---|---|---|
| 0 | 12.702 | 0.172 | 0.159 |
| 2500 | 3.223 | 0.472 | 0.498 |
| 5000 | 3.034 | 0.517 | 0.547 |
| 7500 | 2.956 | 0.530 | 0.559 |
| 10000 | 2.906 | 0.547 | 0.584 |
| 12500 | 2.872 | 0.567 | 0.581 |
| 15000 | 2.848 | 0.557 | 0.602 |
| 17500 | 2.833 | 0.576 | 0.597 |
| 18000 | 2.686 | 0.558 | 0.592 |
| 18500 | 2.608 | 0.585 | 0.608 |
| 19000 | 2.542 | 0.598 | 0.630 |
| 19098 (最終) | **2.536** | **0.591** | **0.627** |

decay に入った step 17,764 以降で val loss が大きく下がっています。

JCommonsenseQA は [KototokLM-300M](https://github.com/midorin-Linux/KototokLM-300M) と同じ評価方法です
(`<BOS>質問：{q}\n答え：{choice}` の選択肢部分の損失で選ぶ)。300M は acc_norm 0.464、acc_sum 0.506 でした。
val loss は検証データが違うので 300M とは比べられません。

### 生成例 (最終 step、top-k 50)

> 日本の首都は東京ですが、東京には都内だけでも24の都県が有ります。 都内の大都市と地方の大都市を合わせた数、つまり都内大都市人口合計は東京都の人口全体の8割にもなります。…

> 人工知能の発展により、私たちの生活はより便利になりました。しかし、人工知能の研究で、機械学習には高いコストがかかるという問題が発生しています。…

> The theory of relativity states that any two observers see the same light source in identical time — that is, there are no coincidences in light or time between them. …

文法的にはおおむね自然ですが、事実関係は不正確です。ほかの step の生成例は [results/samples.txt](results/samples.txt) にあります。

## ライセンス

コードは [MIT License](LICENSE) です。学習データの本文・ライセンス・帰属表示は、元のデータセットに従います。

## 免責事項

コード自体は karpathy/build-nanogpt を使用、参考にし手打ちで作成されたものですが、コメントなどは AI を使用しております。
また実際にトレーニングに使われた完全なリポジトリではないです。ローカルでの学習・評価・生成・保存ができる最小限のコードとなっております。
