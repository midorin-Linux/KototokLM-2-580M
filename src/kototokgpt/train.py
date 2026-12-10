"""
KototokLM-2-580M: build-nanogpt (karpathy) の GPT-2 学習コードをベースに、582.7M パラメータの
モデル (kototokgpt.model の GPTConfig) を kototok トークナイザーで学習するように改造したもの。

- tokenizer: kototok_global_264k (https://github.com/sahenjp/kototok)、語彙 267,818
- 学習データ (本番): midorin-Linux/kototoklm-pretrain-10B-shards (日本語・英語・中国語の約 10B トークン)。
  --data_dir にその data/ を渡す
- 学習データ (手元で試す用): kototokgpt.prepare_data で FineWeb2-Edu Japanese から作るシャード
- 評価: 検証損失 + JCommonsenseQA (HellaSwag の代わり)

既定値は本番の設定 (10B トークン、約 1 epoch) に合わせてある。小さなデータで試すときは
--max_steps / --warmup_steps / --decay_steps を小さくする。

usage:
  uv run python -m kototokgpt.prepare_data --max_train_tokens 200000000            # 試し用のデータを作る
  uv run python -m kototokgpt.train --max_steps 400 --warmup_steps 40 --decay_steps 40   # 試しに学習
  uv run python -m kototokgpt.train --data_dir kototoklm-pretrain-10B-shards/data --batch_size 16   # 本番と同じ設定
  uv run python -m kototokgpt.train --resume          # log_dir/ckpt_latest.pt から再開
  uv run torchrun --standalone --nproc_per_node=8 -m kototokgpt.train   # DDP (例: 8 GPU)
"""
import os
# 語彙が大きく、lm_head まわりで数百 MB 〜 GB 単位の確保・解放が繰り返されるので、そのままだと
# GPU メモリが断片化して OOM になりやすい。torch を import する前に設定する
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import destroy_process_group, init_process_group
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from kototokgpt.jcommonsenseqa import iterate_examples, render_example
from kototokgpt.model import GPT, GPTConfig
from kototokgpt.tokenizer import get_tokenizer


def load_tokens(filename):
    # kototok の語彙は uint16 に収まらないので、シャードは uint32 で保存されている
    return torch.from_numpy(np.load(filename).astype(np.int64))


def list_shards(data_root, split):
    assert split in {'train', 'val'}
    shards = sorted(s for s in os.listdir(data_root) if f"_{split}_" in s and s.endswith(".npy"))
    assert len(shards) > 0, f"no shards found for split {split}"
    return [os.path.join(data_root, s) for s in shards]


def load_val_set(data_root, T, num_tokens):
    """検証用の固定データ。val シャードの先頭から num_tokens トークンを取り、長さ T の系列に並べた
    x, y (どちらも (num_tokens // T, T)) を返す。B や GPU 数によらず毎回同じトークンで評価するためのもの。
    系列 i は tokens[i*T : (i+1)*T] (y は 1 つずらしたもの)"""
    assert num_tokens > 0 and num_tokens % T == 0, f"--val_tokens ({num_tokens}) must be a positive multiple of seq_len ({T})"
    chunks, n = [], 0
    for shard in list_shards(data_root, "val"):
        chunks.append(load_tokens(shard)[:num_tokens + 1 - n])
        n += len(chunks[-1])
        if n == num_tokens + 1:
            break
    assert n == num_tokens + 1, f"val split has only {n - 1:,} tokens, fewer than --val_tokens ({num_tokens:,})"
    tokens = torch.cat(chunks)
    return tokens[:-1].view(-1, T), tokens[1:].view(-1, T)


class DataLoaderLite:
    def __init__(self, B, T, process_rank, num_processes, split, data_root):
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.shards = list_shards(data_root, split)
        if process_rank == 0:
            print(f"found {len(self.shards)} shards for split {split}")
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position+B*T+1]
        x = (buf[:-1]).view(B, T) # inputs
        y = (buf[1:]).view(B, T) # targets
        self.current_position += B * T * self.num_processes
        # if loading the next batch would be out of bounds, advance to next shard
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = B * T * self.process_rank
        return x, y

    # --- 学習の再開用 ---
    # 各 rank の位置は B*T*process_rank ずつずれているので、rank 0 から見た位置で保存する
    def state_dict(self):
        return {
            'current_shard': self.current_shard,
            'current_position': self.current_position - self.B * self.T * self.process_rank,
        }

    def load_state_dict(self, state):
        self.current_shard = state['current_shard'] % len(self.shards)
        self.tokens = load_tokens(self.shards[self.current_shard])
        base_position = state['current_position']
        # B, T や GPU 数を変えて再開した場合に、次のバッチがシャードの終端をはみ出すなら次のシャードへ進む
        if base_position + (self.B * self.T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            base_position = 0
        self.current_position = base_position + self.B * self.T * self.process_rank


def predict_choices(tokens, mask, logits):
    """JCommonsenseQA 用: 選択肢部分の損失が最小の選択肢 index を
    (平均損失=acc_norm, 合計損失=acc_sum) のタプルで返す"""
    shift_logits = logits[..., :-1, :].contiguous().float()
    shift_tokens = tokens[..., 1:].contiguous()
    shift_losses = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_tokens.view(-1), reduction='none')
    shift_losses = shift_losses.view(tokens.size(0), -1)
    shift_mask = mask[..., 1:].contiguous() # we must shift mask, so we start at the last prompt token
    sum_loss = (shift_losses * shift_mask).sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)
    return avg_loss.argmin().item(), sum_loss.argmin().item()


def get_wsd_lr(it, max_lr, min_lr, warmup_steps, decay_steps, max_steps):
    """WSD (Warmup-Stable-Decay) 学習率スケジュール:
    warmup_steps まで線形昇温 -> max_steps - decay_steps まで一定 -> max_steps に向けて min_lr まで線形減衰"""
    if warmup_steps > 0 and it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    decay_start = max_steps - decay_steps
    if decay_steps == 0 or it < decay_start:
        return max_lr
    if it >= max_steps:
        return min_lr
    decay_ratio = (it - decay_start) / decay_steps
    return min_lr + (1.0 - decay_ratio) * (max_lr - min_lr)


def get_gpu_peak_tflops(device):
    """既知の GPU の BF16 Tensor Core ピーク性能 (TFLOPS、密行列) を返す。未知なら None"""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None
    name = torch.cuda.get_device_name(device).upper()
    table = [
        ("H200", 989.0),
        ("H100 NVL", 835.0),
        ("H100 PCIE", 756.0),
        ("H100", 989.0), # SXM5 (GCP a3-highgpu 等)
        ("A100", 312.0),
        ("L40S", 362.0),
        ("L4", 121.0),
        ("A10G", 125.0),
        ("RTX PRO 6000", 500.0), # Blackwell (GCP g4-standard)。本番で MFU の計算に使った値
    ]
    for key, tflops in table:
        if key in name:
            return tflops
    return None


DEFAULT_PROMPTS = [
    "日本の首都は",
    "人工知能の発展により、私たちの生活は",
    "The theory of relativity states that",
    "def fibonacci(n):\n",
]


parser = argparse.ArgumentParser(description="train the KototokLM-2-580M model with the kototok tokenizer")
parser.add_argument("--data_dir", default="fineweb2_edu_ja", help="学習・検証シャードのディレクトリ (本番は kototoklm-pretrain-10B-shards の data/、試し用は kototokgpt.prepare_data の出力)")
parser.add_argument("--log_dir", default="log", help="ログとチェックポイントの出力先")
parser.add_argument("--total_batch_size", type=int, default=524288, help="1 step あたりのトークン数 (2**19, ~0.5M)")
# 学習時の loss は chunked cross-entropy で計算し (B, T, vocab) の logits を作らないので、VRAM は
# 主にパラメータ・勾配・AdamW の状態 (580M で約 9.3GB) と各層の activation で決まる。
# T=2048 だと 16GB の GPU では B=1 まで (ピーク約 12.2GiB)。VRAM が大きければ増やすと少し速くなる
# (勾配累積の回数が減るだけで学習結果は同等)
parser.add_argument("--batch_size", type=int, default=1, help="micro batch size (B)")
parser.add_argument("--seq_len", type=int, default=2048, help="sequence length (T)。モデルの文脈長 (block_size) にもなる")
parser.add_argument("--max_lr", type=float, default=1.5e-3, help="WSD の一定期間の学習率")
parser.add_argument("--min_lr", type=float, default=0.0, help="WSD の減衰終点の学習率")
parser.add_argument("--warmup_steps", type=int, default=1000, help="線形 warmup の step 数 (0.52B トークン)")
parser.add_argument("--decay_steps", type=int, default=1336,
                    help="終盤の線形減衰の step 数 (0.7B トークン、0 で減衰なし)。本番は shards の decay 用データの開始とそろえて 1,336")
parser.add_argument("--max_steps", type=int, default=19099,
                    help="19,099 steps は 0.5M batch で 10.01B トークン (kototoklm-pretrain-10B-shards の約 1 epoch)")
parser.add_argument("--z_loss_weight", type=float, default=1e-4, help="学習時の z-loss 係数 (0 で無効。検証損失には含めない)")
parser.add_argument("--log_interval", type=int, default=50, help="train loss・lr・norm・tok/s・MFU を記録する間隔")
parser.add_argument("--eval_interval", type=int, default=500, help="検証損失・JCommonsenseQA・生成を行う間隔")
parser.add_argument("--peak_tflops", type=float, default=None, help="MFU 計算用の GPU 1 基あたり BF16 ピーク TFLOPS (省略時は GPU 名から自動推定)")
parser.add_argument("--val_tokens", type=int, default=163840,
                    help="検証損失に使うトークン数 (seq_len の倍数)。val シャードの先頭から固定で取るので、"
                         "B や GPU 数を変えても同じデータで評価される。既定の 163,840 は T=2048 で 80 系列")
parser.add_argument("--checkpoint_interval", type=int, default=250,
                    help="再開用チェックポイント (log_dir/ckpt_latest.pt、optimizer の状態込み) を上書き保存する間隔")
parser.add_argument("--snapshot_interval", type=int, default=5000,
                    help="モデルの重みだけのスナップショット (log_dir/model_XXXXX.pt) を残す間隔")
parser.add_argument("--resume", action="store_true", help="log_dir/ckpt_latest.pt から学習を再開する (無ければ最初から始める)")
parser.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS, help="途中経過の生成に使う固定プロンプト (既定 4 本)")
args = parser.parse_args()

# set up DDP (distributed data parallel).
# torchrun command sets the env variables RANK, LOCAL_RANK, and WORLD_SIZE
ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
if ddp:
    # use of DDP atm demands CUDA, we set the device appropriately according to rank
    assert torch.cuda.is_available(), "for now i think we need CUDA for DDP"
    init_process_group(backend='nccl')
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
else:
    # vanilla, non-DDP run
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    master_process = True
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    print(f"using device: {device}")
device_type = "cuda" if device.startswith("cuda") else "cpu"

torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)

enc = get_tokenizer()
# 語彙数 (267,818) を 128 の倍数に切り上げて GPU に優しい形にする (build-nanogpt で 50257 -> 50304 にしたのと同じ)
vocab_size = ((enc.n_vocab + 127) // 128) * 128

B, T = args.batch_size, args.seq_len
assert args.total_batch_size % (B * T * ddp_world_size) == 0, "make sure total_batch_size is divisible by B * T * ddp_world_size"
grad_accum_steps = args.total_batch_size // (B * T * ddp_world_size)
if master_process:
    print(f"total desired batch size: {args.total_batch_size}")
    print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")

train_loader = DataLoaderLite(B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split="train", data_root=args.data_dir)
# 検証データは固定 (全 rank で同じものを読み、系列を rank ごとに分担する。VRAM 節約のため CPU に置き、評価時に転送する)
val_x, val_y = load_val_set(args.data_dir, T, args.val_tokens)
val_x, val_y = val_x[ddp_rank::ddp_world_size], val_y[ddp_rank::ddp_world_size]
if master_process:
    print(f"validation: {args.val_tokens:,} tokens ({args.val_tokens // T} sequences of {T}) from the start of the val split")

torch.set_float32_matmul_precision('high')

raw_model = GPT(GPTConfig(block_size=T, vocab_size=vocab_size)) # compile も DDP もしていない素のモデル
raw_model.to(device)
total_params = sum(p.numel() for p in raw_model.parameters())
emb_params = raw_model.transformer.wte.weight.numel()
body_params = total_params - emb_params
flops_per_token = raw_model.estimate_flops_per_token(T)
peak_tflops = args.peak_tflops if args.peak_tflops is not None else get_gpu_peak_tflops(device)
if master_process:
    print(f"vocab size: {enc.n_vocab} (padded to {vocab_size}), eot id: {enc.eot}")
    print(
        f"parameters: total={total_params:,} ({total_params/1e6:.2f}M) | "
        f"body={body_params:,} ({body_params/1e6:.2f}M) | "
        f"emb={emb_params:,} ({emb_params/1e6:.2f}M)"
    )
    peak_info = f"peak BF16: {peak_tflops:.1f} TFLOPS/GPU" if peak_tflops is not None else "peak BF16: unknown (pass --peak_tflops for MFU)"
    print(f"estimated FLOPs/token: {flops_per_token/1e9:.3f}G | {peak_info}")
# torch.compile は学習時のみ有効化する (評価と生成は非 compile の raw_model で行い、
# 動的シェイプの再コンパイルや DDP ラッパー経由の不要な呼び出しを避ける)。
# DDP は compile したモデルを包む (build-nanogpt と同じ順番)。
# 保存・読み込み・optimizer にも raw_model を使う (compile すると state_dict のキーに _orig_mod. が付くため)
model = torch.compile(raw_model)
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

max_lr = args.max_lr
min_lr = args.min_lr
warmup_steps = args.warmup_steps
decay_steps = args.decay_steps
max_steps = args.max_steps
assert warmup_steps >= 0 and decay_steps >= 0 and warmup_steps + decay_steps <= max_steps, (
    f"invalid WSD schedule: warmup_steps ({warmup_steps}) + decay_steps ({decay_steps}) > max_steps ({max_steps})"
)

def get_lr(it):
    return get_wsd_lr(it, max_lr, min_lr, warmup_steps, decay_steps, max_steps)

optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=max_lr, device_type=device_type, verbose=master_process)

log_dir = args.log_dir
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "log.txt")
samples_file = os.path.join(log_dir, "samples.txt")
ckpt_path = os.path.join(log_dir, "ckpt_latest.pt")
tokenizer_info = {'name': 'kototok_global_264k', 'eot': enc.eot, 'n_vocab': enc.n_vocab}

# チェックポイントと照合する設定 (違っていたら警告する)
RESUME_CHECK_KEYS = [
    "total_batch_size", "seq_len", "max_lr", "min_lr", "warmup_steps", "decay_steps",
    "max_steps", "z_loss_weight", "data_dir", "val_tokens",
]

def get_rng_state():
    """再現性のため PyTorch の CPU / CUDA 乱数状態をまとめて取得する"""
    return {
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state, device):
    """保存した乱数状態を復元する (GPU 数が変わった場合は先頭デバイスの状態を使う)"""
    torch.set_rng_state(state['torch'])
    cuda_states = state.get('cuda')
    if torch.cuda.is_available() and cuda_states is not None:
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        else:
            torch.cuda.set_rng_state(cuda_states[0], device=device)


def save_checkpoint(next_step):
    """学習を再開するのに必要なものを保存する。書き込み中に落ちても壊れないよう一時ファイル経由で置き換える"""
    checkpoint = {
        'model': raw_model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'config': asdict(raw_model.config),
        'tokenizer': tokenizer_info,
        'step': next_step, # 次に実行する step
        'train_loader': train_loader.state_dict(),
        'rng': get_rng_state(),
        'args': vars(args),
    }
    tmp_path = ckpt_path + ".tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, ckpt_path)

start_step = 0
if args.resume and os.path.exists(ckpt_path):
    # GPU のメモリを一時的に圧迫しないよう CPU に読み込んでからモデル・optimizer にコピーする
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert checkpoint['config'] == asdict(raw_model.config), \
        f"model config mismatch: checkpoint {checkpoint['config']} vs current {asdict(raw_model.config)}"
    raw_model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    train_loader.load_state_dict(checkpoint['train_loader'])
    if 'rng' in checkpoint:
        set_rng_state(checkpoint['rng'], device)
    elif master_process:
        print("warning: checkpoint has no RNG state; continuing with initial seed")
    start_step = checkpoint['step']
    if master_process:
        for k in RESUME_CHECK_KEYS:
            old, new = checkpoint['args'].get(k), getattr(args, k)
            if old != new:
                print(f"warning: --{k} changed since the checkpoint ({old} -> {new})")
        print(f"resumed from {ckpt_path} at step {start_step}")
    del checkpoint
elif os.path.exists(ckpt_path):
    # 学習を誤って上書きしないように止める
    raise SystemExit(f"{ckpt_path} already exists. pass --resume to continue training, or use another --log_dir")
elif args.resume and master_process:
    print(f"no checkpoint found at {ckpt_path}, starting from scratch")

if master_process:
    if start_step > 0 and os.path.exists(log_file):
        # チェックポイント以降のログはやり直すので消し、それ以前のログは残す
        with open(log_file) as f:
            lines = [line for line in f if int(line.split()[0]) < start_step]
        with open(log_file, "w") as f:
            f.writelines(lines)
    else:
        open(log_file, "w").close()
        open(samples_file, "w").close()

for step in range(start_step, max_steps):
    last_step = (step == max_steps - 1)
    eval_now = step % args.eval_interval == 0 or last_step

    if eval_now:
        raw_model.eval()
        with torch.no_grad():
            # 検証損失: 固定の val_tokens トークン全体での平均 (B や GPU 数によらない)。
            # バッチごと・rank ごとに系列数が違っても正しく平均になるよう、損失の総和を集めて総トークン数で割る
            val_loss_sum = torch.zeros((), device=device)
            for i in range(0, val_x.size(0), B):
                x, y = val_x[i:i + B].to(device), val_y[i:i + B].to(device)
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    _, loss = raw_model(x, y)
                val_loss_sum += loss.detach() * y.numel()
            if ddp:
                dist.all_reduce(val_loss_sum, op=dist.ReduceOp.SUM)
            val_loss = val_loss_sum.item() / args.val_tokens
            if master_process:
                print(f"validation loss: {val_loss:.4f}")
                with open(log_file, "a") as f:
                    f.write(f"{step} val {val_loss:.4f}\n")
                if step > 0 and (step % args.snapshot_interval == 0 or last_step):
                    # モデルの重みだけのスナップショット (推論用、上書きせずに残す)
                    torch.save({
                        'model': raw_model.state_dict(),
                        'config': asdict(raw_model.config), # dict にしておくと torch.load(weights_only=True) で読める
                        'tokenizer': tokenizer_info,
                        'step': step,
                        'val_loss': val_loss,
                    }, os.path.join(log_dir, f"model_{step:05d}.pt"))

            # JCommonsenseQA (HellaSwag の代わり、5 択なのでランダムだと 0.20)
            # 問題を rank ごとに分担する (i % ddp_world_size == ddp_rank の問題だけ解く)
            num_correct_norm, num_correct_sum, num_total = 0, 0, 0
            for i, example in enumerate(iterate_examples("validation")):
                if i % ddp_world_size != ddp_rank:
                    continue
                _, tokens, mask, label = render_example(example)
                tokens, mask = tokens.to(device), mask.to(device)
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, _ = raw_model(tokens)
                pred_norm, pred_sum = predict_choices(tokens, mask, logits)
                num_correct_norm += int(pred_norm == label)
                num_correct_sum += int(pred_sum == label)
                num_total += 1
            if ddp:
                stats = torch.tensor([num_correct_norm, num_correct_sum, num_total], dtype=torch.long, device=device)
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                num_correct_norm, num_correct_sum, num_total = stats.tolist()
            acc_norm = num_correct_norm / num_total
            acc_sum = num_correct_sum / num_total
            if master_process:
                print(
                    f"JCommonsenseQA accuracy: "
                    f"acc_norm={num_correct_norm}/{num_total}={acc_norm:.4f} | "
                    f"acc_sum={num_correct_sum}/{num_total}={acc_sum:.4f}"
                )
                with open(log_file, "a") as f:
                    f.write(f"{step} jcqa_norm {acc_norm:.4f}\n")
                    f.write(f"{step} jcqa_sum {acc_sum:.4f}\n")

            # 生成 (step 0 はノイズなので飛ばす。固定プロンプト 4 本を master_process のみ実行し samples.txt にも記録)
            if step > 0 and master_process:
                max_new_tokens = 48
                sample_rng = torch.Generator(device=device).manual_seed(42)
                sample_lines = []
                for i, prompt in enumerate(args.prompts):
                    # 学習データの各文書は EOT から始まるので、プロンプトの前にも EOT を置く
                    xgen = torch.tensor([enc.eot] + enc.encode(prompt), dtype=torch.long, device=device).unsqueeze(0)
                    target_len = min(xgen.size(1) + max_new_tokens, T)
                    while xgen.size(1) < target_len:
                        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                            logits, _ = raw_model(xgen)
                        probs = F.softmax(logits[:, -1, :].float(), dim=-1)
                        # top-k sampling of 50 (huggingface pipeline default)
                        topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
                        ix = torch.multinomial(topk_probs, 1, generator=sample_rng)
                        xgen = torch.cat((xgen, torch.gather(topk_indices, -1, ix)), dim=1)
                    text = enc.decode(xgen[0, 1:].tolist()) # 先頭の EOT は表示しない
                    print(f"sample {i}: {text}")
                    sample_lines.append(f"--- step {step} prompt {i} ---\n{text}\n")
                with open(samples_file, "a") as f:
                    f.writelines(sample_lines)

    # do one step of the optimization (評価時間を dt / tok/sec / MFU に混ぜないようここから計測)
    if device_type == "cuda" and eval_now:
        torch.cuda.synchronize()
    t0 = time.time()
    model.train()
    optimizer.zero_grad()
    loss_accum = 0.0
    for micro_step in range(grad_accum_steps):
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        if ddp:
            # 勾配の all-reduce は勾配累積の最後の micro step だけで行う
            model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            _, loss = model(x, y, z_loss_weight=args.z_loss_weight)
        # 勾配累積なので、平均になるよう損失を割っておく
        loss = loss / grad_accum_steps
        loss_accum += loss.detach()
        loss.backward()
    if ddp:
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    if device_type == "cuda":
        torch.cuda.synchronize() # wait for the GPU to finish work
    dt = time.time() - t0
    tokens_per_sec = B * T * grad_accum_steps * ddp_world_size / dt
    mfu = (tokens_per_sec * flops_per_token) / (peak_tflops * 1e12 * ddp_world_size) if peak_tflops else None
    if master_process:
        if step % args.log_interval == 0 or step == start_step or last_step:
            mfu_str = f"{mfu * 100:.2f}%" if mfu is not None else "n/a"
            mfu_log = f"{mfu:.4f}" if mfu is not None else "na"
            print(
                f"step {step:5d} | loss: {loss_accum.item():.6f} | lr {lr:.4e} | "
                f"norm: {norm:.4f} | dt: {dt*1000:.2f}ms | tok/sec: {tokens_per_sec:.2f} | mfu: {mfu_str}"
            )
            with open(log_file, "a") as f:
                f.write(
                    f"{step} train {loss_accum.item():.6f} lr={lr:.6e} norm={norm:.4f} "
                    f"tok_s={tokens_per_sec:.2f} mfu={mfu_log}\n"
                )
        # 再開用チェックポイントを保存する (この step の更新が終わった後なので、再開は step + 1 から)
        if (step + 1) % args.checkpoint_interval == 0 or last_step:
            t_save = time.time()
            save_checkpoint(step + 1)
            print(f"saved checkpoint to {ckpt_path} (step {step + 1}, {time.time() - t_save:.1f}s)")

if ddp:
    destroy_process_group()
