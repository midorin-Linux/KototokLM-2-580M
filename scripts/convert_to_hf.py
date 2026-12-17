"""kototokgpt のチェックポイントを Hugging Face transformers の Qwen3 形式 (safetensors) に変換する。

kototokgpt の構造 (QK-Norm -> RoPE (rotate_half)、SwiGLU、RMSNorm、Pre-Norm、バイアス無し、
埋め込みと lm_head の重み共有) は Qwen3 と同じなので、重みの名前を付け替えるだけで変換できる。
  c_attn (q,k,v をまとめた Linear) -> q_proj / k_proj / v_proj
  mlp.c_fc (gate, up をまとめた Linear) -> gate_proj / up_proj

トークナイザーは kototok の tokenizer.json に <|endoftext|> (id 267817) を特殊トークンとして足し、
学習時と同じく文の先頭に自動で付くようにする (add_special_tokens=True のとき)。

使い方:
  python scripts/convert_to_hf.py --ckpt log/ckpt_latest.pt --out_dir hf_out [--dtype bfloat16] [--verify]
--verify は元のモデルと変換後のモデルの logits・損失・トークナイザーの一致を確かめる (CPU でも動く)。
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kototokgpt.model import GPT, GPTConfig  # noqa: E402
from kototokgpt.tokenizer import EOT_TEXT, download_tokenizer_json, get_tokenizer  # noqa: E402


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = GPTConfig(**ck["config"])
    info = {k: ck[k] for k in ("step", "val_loss") if k in ck}
    if "step" not in info and "args" in ck:
        info["step"] = ck.get("step")
    return ck["model"], cfg, info


def to_hf_state_dict(sd, cfg):
    """kototokgpt の state_dict を Qwen3ForCausalLM の名前に付け替える (fp32 のまま)"""
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    C, I = cfg.n_embd, cfg.intermediate_size
    out = {"model.embed_tokens.weight": sd["transformer.wte.weight"],
           "model.norm.weight": sd["transformer.ln_f.weight"]}
    for i in range(cfg.n_layer):
        p, q = f"transformer.h.{i}.", f"model.layers.{i}."
        qw, kw, vw = sd[p + "attn.c_attn.weight"].split(C, dim=0)
        gate, up = sd[p + "mlp.c_fc.weight"].split(I, dim=0)
        out.update({
            q + "input_layernorm.weight": sd[p + "ln_1.weight"],
            q + "self_attn.q_proj.weight": qw,
            q + "self_attn.k_proj.weight": kw,
            q + "self_attn.v_proj.weight": vw,
            q + "self_attn.q_norm.weight": sd[p + "attn.q_norm.weight"],
            q + "self_attn.k_norm.weight": sd[p + "attn.k_norm.weight"],
            q + "self_attn.o_proj.weight": sd[p + "attn.c_proj.weight"],
            q + "post_attention_layernorm.weight": sd[p + "ln_2.weight"],
            q + "mlp.gate_proj.weight": gate,
            q + "mlp.up_proj.weight": up,
            q + "mlp.down_proj.weight": sd[p + "mlp.c_proj.weight"],
        })
    # lm_head は embed_tokens と共有 (tie_word_embeddings) なので保存しない
    used = {"transformer.wte.weight", "transformer.ln_f.weight", "lm_head.weight"}
    used |= {f"transformer.h.{i}.{n}" for i in range(cfg.n_layer) for n in (
        "ln_1.weight", "ln_2.weight", "attn.c_attn.weight", "attn.c_proj.weight",
        "attn.q_norm.weight", "attn.k_norm.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")}
    unused = set(sd) - used
    assert not unused, f"変換していない重みがあります: {sorted(unused)}"
    assert torch.equal(sd["lm_head.weight"], sd["transformer.wte.weight"]), "lm_head と wte が共有されていません"
    return {k: v.contiguous() for k, v in out.items()}


def make_config(cfg, eot, dtype):
    from transformers import Qwen3Config
    hd = cfg.n_embd // cfg.n_head
    kw = dict(
        vocab_size=cfg.vocab_size, hidden_size=cfg.n_embd, intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.n_layer, num_attention_heads=cfg.n_head, num_key_value_heads=cfg.n_head,
        head_dim=hd, hidden_act="silu", max_position_embeddings=cfg.block_size,
        rms_norm_eps=cfg.norm_eps, tie_word_embeddings=True, attention_bias=False, attention_dropout=0.0,
        use_sliding_window=False, bos_token_id=eot, eos_token_id=eot, pad_token_id=eot,
        architectures=["Qwen3ForCausalLM"], dtype=dtype,
    )
    try:  # transformers 5 系は rope_parameters、4 系は rope_theta
        config = Qwen3Config(**kw, rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta})
    except TypeError:
        config = Qwen3Config(**kw, rope_theta=cfg.rope_theta)
    return config


def save_tokenizer(out_dir, eot, max_len):
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast
    tok = Tokenizer.from_file(download_tokenizer_json())
    n = tok.get_vocab_size(with_added_tokens=True)
    assert n == eot, (n, eot)
    tok.add_special_tokens([AddedToken(EOT_TEXT, special=True, normalized=False)])
    assert tok.token_to_id(EOT_TEXT) == eot
    # 学習では各文書の先頭に EOT を置いたので、推論でも先頭に付ける
    tok.post_processor = TemplateProcessing(single=f"{EOT_TEXT} $A", pair=f"{EOT_TEXT} $A {EOT_TEXT} $B",
                                            special_tokens=[(EOT_TEXT, eot)])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token=EOT_TEXT, eos_token=EOT_TEXT,
                                   pad_token=EOT_TEXT, unk_token=None, model_max_length=max_len,
                                   clean_up_tokenization_spaces=False)
    fast.save_pretrained(out_dir)
    # transformers 5 系は tokenizer_class を "TokenizersBackend" と書くが、4 系はこの名前を知らない。
    # どちらでも読める PreTrainedTokenizerFast にする。clean_up_tokenization_spaces は 4 系の decode が
    # 空白を書き換えないよう明示する
    path = os.path.join(out_dir, "tokenizer_config.json")
    tc = json.load(open(path))
    tc["tokenizer_class"] = "PreTrainedTokenizerFast"
    tc["clean_up_tokenization_spaces"] = False
    # 4 系の PreTrainedTokenizerFast は token_type_ids も返し、Qwen3 の generate(**inputs) がエラーになるので出さない
    tc["model_input_names"] = ["input_ids", "attention_mask"]
    json.dump(tc, open(path, "w"), indent=2, ensure_ascii=False)
    return fast


def verify(gpt_sd, cfg, hf_sd_fp32, out_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3ForCausalLM
    torch.manual_seed(0)
    enc = get_tokenizer()
    texts = ["吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。",
             "The theory of relativity states that the laws of physics are the same for all observers.",
             "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
             "日本の首都は東京です。人工知能の発展により、私たちの生活は大きく変わりつつあります。"]
    ids = [[enc.eot] + enc.encode(t) for t in texts]

    # 1. トークナイザー: HF 版が学習時と同じ id 列 (先頭に EOT) を返すか
    hf_tok = AutoTokenizer.from_pretrained(out_dir)
    for t, want in zip(texts, ids):
        got = hf_tok(t)["input_ids"]
        assert got == want, f"tokenizer mismatch: {t[:20]} {got[:8]} vs {want[:8]}"
        assert hf_tok.decode(got, skip_special_tokens=True) == t
    print(f"tokenizer ok: {len(texts)} texts (EOT が先頭に付く、往復一致)")

    # 2. 名前の付け替えが正しいか: fp32 同士で logits を比べる
    gpt = GPT(cfg)
    gpt.load_state_dict(gpt_sd)
    gpt.eval()
    config = make_config(cfg, enc.eot, "float32")
    hf = Qwen3ForCausalLM(config)
    missing, unexpected = hf.load_state_dict(hf_sd_fp32, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    hf.tie_weights()
    hf.eval()
    for x in ids:
        xt = torch.tensor([x])
        with torch.no_grad():
            a = gpt(xt)[0].float()
            b = hf(xt).logits.float()
        a = a[..., :b.shape[-1]] if a.shape[-1] != b.shape[-1] else a
        diff = (a - b).abs().max().item()
        assert a.shape == b.shape and diff < 1e-3, f"logits mismatch: max diff {diff}"
    print(f"fp32 logits ok (max abs diff < 1e-3, 最後の diff {diff:.2e})")

    # 3. 保存したもの (from_pretrained) で損失を比べる
    saved = AutoModelForCausalLM.from_pretrained(out_dir)
    saved.eval()
    tot_a = tot_b = 0.0
    for x in ids:
        xt = torch.tensor([x])
        with torch.no_grad():
            la = torch.nn.functional.cross_entropy(gpt(xt)[0][0, :-1].float(), xt[0, 1:]).item()
            lb = saved(xt.to(saved.device), labels=xt).loss.item()
        tot_a += la
        tot_b += lb
    print(f"loss: original fp32 {tot_a / len(ids):.4f} | saved ({saved.dtype}) {tot_b / len(ids):.4f}")
    assert abs(tot_a - tot_b) / len(ids) < 0.05, "保存したモデルの損失が元と大きく違います"

    # 4. 生成 (greedy) の例
    prompt = "日本の首都は"
    inp = hf_tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = saved.generate(**inp, max_new_tokens=30, do_sample=False)
    print("generate:", repr(hf_tok.decode(out[0], skip_special_tokens=True)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="ckpt_latest.pt または model_XXXXX.pt")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()

    from safetensors.torch import save_file
    from transformers import GenerationConfig

    gpt_sd, cfg, info = load_checkpoint(a.ckpt)
    print(f"loaded {a.ckpt}: {info} config={cfg}")
    enc = get_tokenizer()
    hf_sd = to_hf_state_dict(gpt_sd, cfg)
    os.makedirs(a.out_dir, exist_ok=True)

    dtype = getattr(torch, a.dtype)
    save_file({k: v.to(dtype) for k, v in hf_sd.items()}, os.path.join(a.out_dir, "model.safetensors"),
              metadata={"format": "pt"})
    make_config(cfg, enc.eot, a.dtype).save_pretrained(a.out_dir)
    # transformers 5 系は RoPE の θ を rope_parameters に書くが、4 系は最上位の rope_theta を読む
    # (無いと Qwen3 の既定値 1,000,000 になり、エラー無しで出力がおかしくなる)。両方に書いておく
    path = os.path.join(a.out_dir, "config.json")
    c = json.load(open(path))
    c.setdefault("rope_theta", cfg.rope_theta)
    json.dump(c, open(path, "w"), indent=2)
    GenerationConfig(bos_token_id=enc.eot, eos_token_id=enc.eot, pad_token_id=enc.eot).save_pretrained(a.out_dir)
    save_tokenizer(a.out_dir, enc.eot, cfg.block_size)
    n_params = sum(v.numel() for v in hf_sd.values())
    with open(os.path.join(a.out_dir, "conversion_info.json"), "w") as f:
        json.dump({"source": os.path.basename(a.ckpt), **info, "dtype": a.dtype, "n_params": n_params}, f, indent=1)
    print(f"saved to {a.out_dir}: {n_params:,} params ({a.dtype})")
    print(sorted(os.listdir(a.out_dir)))

    if a.verify:
        verify(gpt_sd, cfg, hf_sd, a.out_dir)


if __name__ == "__main__":
    main()
