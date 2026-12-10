"""
KototokLM-2-580M のモデル定義。build-nanogpt (karpathy) の train_gpt2.py (GPT-2) をベースに、
RoPE / RMSNorm (Pre-Norm) / SwiGLU / バイアスなし / QK-Norm に置き換えたもの。
語彙は kototok_global_264k (267,818) を 128 の倍数に切り上げた 267,904。

既定の構成 (GPTConfig):
  24 層, d_model 1,024, 16 ヘッド (head_dim 64, MHA), SwiGLU 中間次元 2,816, 文脈長 2,048
  本体 308.3M + 埋め込み (lm_head と共有) 274.3M = 合計 582.7M パラメータ
"""
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

def precompute_rope(head_dim, max_seq_len, theta):
    """RoPE の回転角 (cos, sin) を前計算する。どちらも (max_seq_len, head_dim // 2)"""
    assert head_dim % 2 == 0
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()

def apply_rope(x, cos, sin):
    """x: (B, nh, T, hs) に RoPE をかける。cos, sin: (T, hs // 2)
    前半と後半の次元をペアにして回転する (rotate_half 方式、HF の Llama と同じ並び)。精度のため fp32 で計算する"""
    x1, x2 = x.float().chunk(2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat((y1, y2), dim=-1).type_as(x)

# --- fused / chunked cross-entropy ---
# 語彙が 267,904 と大きいので、lm_head の出力 (B*T, vocab) をそのまま作ると、B*T トークンあたり
# vocab 個の logits (と backward 用の softmax 等) が VRAM を大きく占める。
# そこで lm_head と cross-entropy をまとめて、行 (トークン) を CE_CHUNK_SIZE ずつに分けて計算する。
# forward の中で各チャンクの logits -> loss -> 勾配まで求めてしまい (Liger Kernel の
# FusedLinearCrossEntropy と同じ方式)、logits は保持しない。backward で lm_head を再計算しないので
# 計算量は通常の実装と同じで、必要なメモリはトークン数によらずほぼ一定になる。
#
# チャンクのループはモデル全体の torch.compile から外している (torch.compiler.disable)。
# 1 つのグラフにすると Inductor が全チャンクの行列積をループの先頭にまとめて並べ替え、
# 全チャンクの logits が同時に確保されてしまうため。代わりにチャンク内の softmax / 勾配の計算を
# 別に compile して 1 カーネルに融合し、行列積は cuBLAS を直接呼ぶ。
CE_CHUNK_SIZE = 1024

@torch.compile(dynamic=False)
def _ce_chunk_loss(logits, targets, z_loss_weight=0.0):
    """1 チャンク分の loss の和 (z_loss_weight > 0 なら z-loss を含む)。logits: (n, V), targets: (n, 1)"""
    logits = logits.float()
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    loss_sum = (lse - logits.gather(1, targets)).sum()
    if z_loss_weight != 0.0:
        loss_sum = loss_sum + (lse * lse).sum() * z_loss_weight
    return loss_sum

@torch.compile(dynamic=False)
def _ce_chunk_loss_and_grad(logits, targets, inv_n, z_loss_weight=0.0):
    """1 チャンク分の loss の和 (CE + z-loss) と、mean loss の logits に対する勾配。
    z-loss は z_loss_weight * logsumexp(logits)^2 で、勾配には (2 * z_loss_weight * lse * softmax) / N が加わる。
    fp32 の中間結果は VRAM に書き出されず、logits と同じ dtype (bf16) の勾配だけが出力される"""
    logits_f = logits.float()
    lse = torch.logsumexp(logits_f, dim=-1, keepdim=True)
    loss_sum = (lse - logits_f.gather(1, targets)).sum()
    probs = torch.exp(logits_f - lse)
    onehot = torch.arange(logits.size(1), device=logits.device) == targets
    if z_loss_weight != 0.0:
        loss_sum = loss_sum + (lse * lse).sum() * z_loss_weight
        grad = (probs * (1.0 + 2.0 * z_loss_weight * lse) - onehot.float()) * inv_n
    else:
        grad = (probs - onehot.float()) * inv_n
    return loss_sum, grad.to(logits.dtype)

def _addmm_fp32_(acc, a, b):
    """acc (fp32) += a @ b。a, b が bf16 でも結果を丸めずに fp32 の acc へ足し込む。
    CUDA では cuBLAS の addmm (beta=1, 出力 fp32) 1 回で済み、チャンクごとの加算コストがほぼ無い"""
    if a.dtype == acc.dtype:
        acc.addmm_(a, b)
    elif acc.is_cuda:
        torch.addmm(acc, a, b, out_dtype=acc.dtype, out=acc)
    else:
        acc.add_((a @ b).to(acc.dtype))

def _chunked_linear_cross_entropy(h, weight, targets, chunk_size, compute_grad, z_loss_weight=0.0):
    """h: (N, C), weight: (V, C), targets: (N,)
    mean の cross-entropy (+ z-loss) と、compute_grad なら h, weight に対する勾配を返す"""
    device_type = h.device.type
    # autocast 中ならその dtype (bf16) で行列積を行う。softmax と loss は fp32
    dtype = torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else h.dtype
    h_c, w_c = h.to(dtype), weight.to(dtype)
    N = h.size(0)
    loss_sum = torch.zeros((), dtype=torch.float32, device=h.device)
    grad_h = torch.empty_like(h_c) if compute_grad else None
    grad_w = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device) if compute_grad else None
    for start in range(0, N, chunk_size):
        hc = h_c[start:start + chunk_size]
        tc = targets[start:start + chunk_size].unsqueeze(1)
        logits = hc @ w_c.t() # (n, V)
        if not compute_grad:
            loss_sum += _ce_chunk_loss(logits, tc, z_loss_weight)
            continue
        chunk_loss, g = _ce_chunk_loss_and_grad(logits, tc, 1.0 / N, z_loss_weight)
        del logits # 次のチャンクの前に解放する
        loss_sum += chunk_loss
        torch.mm(g, w_c, out=grad_h[start:start + chunk_size])
        _addmm_fp32_(grad_w, g.t(), hc) # weight の勾配は fp32 で累積する
    loss = loss_sum / N
    if not compute_grad:
        return loss, None, None
    return loss, grad_h.to(h.dtype), grad_w.to(weight.dtype)

class ChunkedLinearCrossEntropy(torch.autograd.Function):

    @staticmethod
    def forward(ctx, h, weight, targets, chunk_size, z_loss_weight):
        loss, grad_h, grad_w = _chunked_linear_cross_entropy(
            h, weight, targets, chunk_size, compute_grad=True, z_loss_weight=z_loss_weight
        )
        ctx.save_for_backward(grad_h, grad_w)
        return loss

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        grad_h, grad_w = ctx.saved_tensors
        # 勾配は forward で計算済みなので、上流の勾配 (スカラー、勾配累積なら 1/grad_accum_steps) を掛けるだけ。
        # 保存した勾配はもう使わないので、新たに確保せず in-place で掛ける (weight の勾配は 580M で約 1.1GB ある)
        return grad_h.mul_(grad_output), grad_w.mul_(grad_output), None, None, None

@torch.compiler.disable
def linear_cross_entropy(h, weight, targets, chunk_size=CE_CHUNK_SIZE, z_loss_weight=0.0):
    """F.cross_entropy(h @ weight.T, targets) (+ z-loss) と同じ値を、(N, V) の logits を作らずに計算する"""
    if torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad):
        return ChunkedLinearCrossEntropy.apply(h, weight, targets, chunk_size, z_loss_weight)
    # 検証時など勾配が要らないときは loss だけ計算する
    return _chunked_linear_cross_entropy(h, weight, targets, chunk_size, compute_grad=False, z_loss_weight=z_loss_weight)[0]

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        # QK-Norm: q, k をヘッドごとに (head_dim 次元で) RMSNorm して attention logits の発散を防ぐ
        self.q_norm = nn.RMSNorm(config.n_embd // config.n_head, eps=config.norm_eps)
        self.k_norm = nn.RMSNorm(config.n_embd // config.n_head, eps=config.norm_eps)
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x, cos, sin):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)
        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        # nh is "number of heads", hs is "head size", and C (number of channels) = nh * hs
        # e.g. in GPT-2 (124M), n_head=12, hs=64, so nh*hs=C=768 channels in the Transformer
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        # QK-Norm の後に、位置情報を q, k を回転させて入れる (RoPE)
        q, k = self.q_norm(q), self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True) # flash attention
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side
        # output projection
        y = self.c_proj(y)
        return y

class MLP(nn.Module):
    """SwiGLU: c_proj(silu(gate) * up)。gate と up の射影は 1 つの Linear (c_fc) にまとめて計算する"""

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 2 * config.intermediate_size, bias=False)
        self.c_proj  = nn.Linear(config.intermediate_size, config.n_embd, bias=False)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        gate, up = self.c_fc(x).chunk(2, dim=-1)
        x = F.silu(gate) * up
        x = self.c_proj(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.RMSNorm(config.n_embd, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.RMSNorm(config.n_embd, eps=config.norm_eps)
        self.mlp = MLP(config)

    # Pre-Norm: 各サブ層の入力を正規化し、残差には正規化前の x をそのまま足す
    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln_1(x), cos, sin)
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 2048 # max sequence length
    vocab_size: int = 267904 # kototok 267,817 + 1 <|endoftext|> token = 267,818, padded up to a multiple of 128
    n_layer: int = 24 # number of layers
    n_head: int = 16 # number of heads (head_dim = 1024 / 16 = 64)
    n_embd: int = 1024 # embedding dimension
    rope_theta: float = 10000.0 # RoPE の基底
    norm_eps: float = 1e-6 # RMSNorm の epsilon
    # SwiGLU の中間次元。None なら 8/3 * n_embd を 128 の倍数に切り上げる
    # (行列が 3 つになるので、4 * n_embd の GELU MLP とパラメータ数がほぼ同じになる。n_embd=1024 なら 2816)
    intermediate_size: int | None = None

    def __post_init__(self):
        if self.intermediate_size is None:
            self.intermediate_size = ((8 * self.n_embd // 3 + 127) // 128) * 128

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.RMSNorm(config.n_embd, eps=config.norm_eps),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight sharing scheme
        self.transformer.wte.weight = self.lm_head.weight

        # RoPE の cos, sin。学習するものではないので state_dict には入れない (persistent=False)
        rope_cos, rope_sin = precompute_rope(config.n_embd // config.n_head, config.block_size, config.rope_theta)
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        # init params
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, z_loss_weight=0.0):
        # idx is of shape (B, T)
        B, T = idx.size()
        assert T <= self.config.block_size, f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        # forward the token embeddings (位置情報は各層の attention で RoPE として入れる)
        x = self.transformer.wte(idx) # token embeddings of shape (B, T, n_embd)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        # forward the blocks of the transformer
        for block in self.transformer.h:
            x = block(x, cos, sin)
        # forward the final norm and the classifier
        x = self.transformer.ln_f(x)
        if targets is not None:
            # 学習・検証: lm_head と cross-entropy (+ z-loss) をチャンク単位でまとめて計算し、logits は作らない (None を返す)
            loss = linear_cross_entropy(
                x.view(-1, x.size(-1)), self.lm_head.weight, targets.view(-1), z_loss_weight=z_loss_weight
            )
            return None, loss
        logits = self.lm_head(x) # (B, T, vocab_size)
        return logits, None

    # note: build-nanogpt の from_pretrained (OpenAI GPT-2 の重みの読み込み) は削除した。
    # GPT-2 の重みは GPT-2 BPE (語彙 50,257) 用なので、kototok の語彙とは互換性がない。

    def estimate_flops_per_token(self, seq_len=None):
        """1 トークンあたりの学習 FLOPs (forward + backward) を概算する。
        全 Linear と出力層 (lm_head) の行列積 6*N_matmul に、causal attention (6*L*d*T) を足す。
        580M 構成・T=2048 で約 3.80 GFLOPs/token"""
        T = self.config.block_size if seq_len is None else seq_len
        matmul_params = sum(p.numel() for p in self.parameters() if p.dim() >= 2)
        return 6 * matmul_params + 6 * self.config.n_layer * self.config.n_embd * T

    def configure_optimizers(self, weight_decay, learning_rate, device_type, verbose=True):
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, norms don't (there are no biases).
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        if verbose:
            print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
            print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        if verbose:
            print(f"using fused AdamW: {use_fused}")
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
        return optimizer
