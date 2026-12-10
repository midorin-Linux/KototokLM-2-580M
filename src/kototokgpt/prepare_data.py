"""
FineWeb2-Edu Japanese dataset (for LLM pretraining)
https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese

FineWeb2 の日本語 3.76 億文書から「教育的」と判定された文書を抽出したデータセット。
build-nanogpt の edu_fineweb10B (英語) を日本語に置き換えたものにあたる。

KototokLM-2-580M の本番学習にはこのスクリプトの出力ではなく、日本語・英語・中国語を混ぜた
midorin-Linux/kototoklm-pretrain-10B-shards (作り方は midorin-Linux/kototoklm-pretrain-10B) を使った。
このスクリプトは手元で小さく学習を試すためのもの。

データセットをストリーミングで読み込み、kototok でトークン化して
shard_size トークンごとの .npy (uint32) シャードとしてディスクに保存する。
kototok は語彙が 267,818 で uint16 (最大 65,535) に収まらないため uint32 で保存する。

- train: sample_10BT の train split (約 1,350 万文書)
- val:   同じ config の test split (約 7,700 文書、train とは別の文書)

実行:
$ uv run python -m kototokgpt.prepare_data
小さく試す場合 (train を 2 億トークンで打ち切る):
$ uv run python -m kototokgpt.prepare_data --max_train_tokens 200000000
"""

import argparse
import os
import sys

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from kototokgpt.tokenizer import get_tokenizer

DATASET = "hotchpotch/fineweb-2-edu-japanese"
SHARD_PREFIX = "fineweb2edu_ja"


def write_datafile(filename, tokens_np):
    np.save(filename, tokens_np)


def iter_text_batches(dataset, batch_size):
    batch = []
    for doc in dataset:
        text = doc["text"]
        if not text:
            continue
        batch.append(text)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def build_split(enc, hf_split, out_split, args):
    """hf_split をトークン化して out_split ('train' or 'val') のシャードとして書き出す"""
    dataset = load_dataset(DATASET, name=args.config, split=hf_split, streaming=True)
    max_tokens = args.max_train_tokens if out_split == "train" else None

    shard_size = args.shard_size
    shard_index = 0
    token_count = 0  # 現在のシャードに入っているトークン数
    total_tokens = 0
    all_tokens_np = np.empty((shard_size,), dtype=np.uint32)
    progress_bar = None
    done = False

    def flush(n):
        nonlocal shard_index
        filename = os.path.join(args.data_dir, f"{SHARD_PREFIX}_{out_split}_{shard_index:06d}")
        write_datafile(filename, all_tokens_np[:n])
        shard_index += 1

    for texts in iter_text_batches(dataset, args.batch_docs):
        for ids in enc.encode_batch(texts):
            # 各文書の先頭に EOT を置いて文書を区切る (build-nanogpt と同じ)
            tokens = np.empty((len(ids) + 1,), dtype=np.uint32)
            tokens[0] = enc.eot
            tokens[1:] = ids
            if max_tokens is not None and total_tokens + len(tokens) > max_tokens:
                tokens = tokens[: max_tokens - total_tokens]
                done = True
            total_tokens += len(tokens)

            # 文書をシャードに詰める。溢れた分は次のシャードへ
            while len(tokens) > 0:
                if progress_bar is None:
                    progress_bar = tqdm(total=shard_size, unit="tokens",
                                        desc=f"{out_split} shard {shard_index}")
                remainder = shard_size - token_count
                take = min(remainder, len(tokens))
                all_tokens_np[token_count : token_count + take] = tokens[:take]
                token_count += take
                progress_bar.update(take)
                tokens = tokens[take:]
                if token_count == shard_size:
                    progress_bar.close()
                    progress_bar = None
                    flush(shard_size)
                    token_count = 0
            if done:
                break
        if done:
            break

    # 残りを最後のシャードとして書き出す
    if token_count != 0:
        if progress_bar is not None:
            progress_bar.close()
        flush(token_count)
    print(f"{out_split}: {total_tokens:,} tokens in {shard_index} shards")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="sample_10BT",
                        help="dataset config (sample_10BT / default / small_tokens / small_tokens_cleaned)")
    parser.add_argument("--data_dir", default="fineweb2_edu_ja", help="シャードの出力先ディレクトリ")
    parser.add_argument("--shard_size", type=int, default=int(1e8), help="1 シャードあたりのトークン数")
    parser.add_argument("--max_train_tokens", type=int, default=None, help="train をこのトークン数で打ち切る")
    parser.add_argument("--batch_docs", type=int, default=1024, help="一度にまとめてエンコードする文書数")
    parser.add_argument("--skip_val", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    enc = get_tokenizer()
    assert enc.n_vocab < 2**32, "token dictionary too large for uint32"

    if not args.skip_val:
        build_split(enc, "test", "val", args)
    if not args.skip_train:
        build_split(enc, "train", "train", args)


if __name__ == "__main__":
    main()
    # --max_train_tokens でストリーミングを途中で打ち切ると、Python の通常の終了処理の最中に
    # 読み込み用のネイティブスレッドが動いていて "Fatal Python error: PyGILState_Release" で
    # 異常終了することがある (Python 3.14 で確認)。シャードは np.save で書き終えて閉じているので、
    # 出力を flush してから終了処理を飛ばして終了する
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
