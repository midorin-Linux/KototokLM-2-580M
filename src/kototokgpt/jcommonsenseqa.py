"""
JCommonsenseQA (JGLUE) による日本語の常識推論評価。build-nanogpt の hellaswag.py の日本語版。
https://huggingface.co/datasets/sbintuitions/JCommonsenseQA  (CC BY-SA 4.0)

各問題は質問 1 つと選択肢 5 つ、正解ラベルからなる:
{"q_id": 8939, "question": "電子機器で使用される最も主要な電子回路基板の事をなんと言う？",
 "choice0": "掲示板", "choice1": "パソコン", "choice2": "マザーボード", "choice3": "ハードディスク",
 "choice4": "まな板", "label": 2}

HellaSwag と同じく「補完スタイル」で評価する。つまり
  <|endoftext|>質問：{question}\n答え：{choice}
の 5 本を作り、選択肢部分のトークンの平均損失が最小のもの (acc_norm) と、
合計損失が最小のもの (acc_sum) の両方をモデルの予測として記録する。
ランダムに選んだ場合の正解率は 20%。validation split は 1,119 問。
"""

import torch
from datasets import load_dataset

from kototokgpt.tokenizer import get_tokenizer

DATASET = "sbintuitions/JCommonsenseQA"
NUM_CHOICES = 5

_enc = None
_cache = {}


def _get_enc():
    global _enc
    if _enc is None:
        _enc = get_tokenizer()
    return _enc


def render_example(example):
    """
    1 問を (選択肢数, T) のテンソルに変換する
    - tokens: 文脈 + 選択肢のトークン (選択肢ごとに 1 行)
    - mask: 選択肢部分 (尤度を評価する部分) が 1
    - label: 正解の選択肢の index
    """
    enc = _get_enc()
    ctx = f"質問：{example['question']}\n答え："
    label = example["label"]
    endings = [example[f"choice{i}"] for i in range(NUM_CHOICES)]

    # 学習データの各文書は EOT から始まるので、評価時も EOT を先頭に置く
    ctx_tokens = [enc.eot] + enc.encode(ctx)
    tok_rows, mask_rows = [], []
    for end in endings:
        end_tokens = enc.encode(end)
        tok_rows.append(ctx_tokens + end_tokens)
        mask_rows.append([0] * len(ctx_tokens) + [1] * len(end_tokens))

    # 長さが揃わないのでゼロ埋めする
    max_len = max(len(row) for row in tok_rows)
    tokens = torch.zeros((NUM_CHOICES, max_len), dtype=torch.long)
    mask = torch.zeros((NUM_CHOICES, max_len), dtype=torch.long)
    for i, (tok_row, mask_row) in enumerate(zip(tok_rows, mask_rows)):
        tokens[i, : len(tok_row)] = torch.tensor(tok_row)
        mask[i, : len(mask_row)] = torch.tensor(mask_row)

    data = {"label": label, "ctx_tokens": ctx_tokens}
    return data, tokens, mask, label


def iterate_examples(split="validation"):
    # "val" は hellaswag.py との互換のため
    if split == "val":
        split = "validation"
    if split not in _cache:
        _cache[split] = list(load_dataset(DATASET, split=split))
    yield from _cache[split]


if __name__ == "__main__":
    # 動作確認: 最初の数問をレンダリングして表示する
    enc = _get_enc()
    for i, example in enumerate(iterate_examples("validation")):
        data, tokens, mask, label = render_example(example)
        print(f"--- example {i} (label={label}) ---")
        for j in range(NUM_CHOICES):
            n = len(data["ctx_tokens"]) + int(mask[j].sum())
            print(f"{'*' if j == label else ' '} {enc.decode(tokens[j, :n].tolist())!r}")
        if i == 2:
            break
