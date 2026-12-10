"""
kototok (https://github.com/sahenjp/kototok) tokenizer wrapper.

kototok_global_264k の Hugging Face 形式 tokenizer.json を使う。Rust のビルドは不要で、
`tokenizers` ライブラリから直接読み込める。

配布されている tokenizer.json には特殊トークンが無いので、GPT-2 の <|endoftext|> に相当する
文書区切りトークン (EOT) を語彙の末尾 (id = 267817) に追加する。EOT は HF tokenizer 側には
登録せず、エンコード結果に手動で付け足す。こうすると本文中にたまたま "<|endoftext|>" という
文字列が含まれていても特殊トークンとして解釈されない (tiktoken の encode_ordinary と同じ挙動)。
"""

import hashlib
import os
import urllib.request

from tokenizers import Tokenizer

# 再現性のため、kototok リポジトリのコミットとファイルのハッシュを固定する
KOTOTOK_COMMIT = "a1cb63af3e52cd0450768af8d15875efc618b0a4"
KOTOTOK_MODEL = "kototok_global_264k_hf"
TOKENIZER_URL = (
    f"https://raw.githubusercontent.com/sahenjp/kototok/{KOTOTOK_COMMIT}"
    f"/models/{KOTOTOK_MODEL}/tokenizer.json"
)
TOKENIZER_SHA256 = "4a09405cc539ad88d356267fbaf8cd68a79cbb95847e9e8e2d6ed21ab4eff255"
CACHE_DIR = os.environ.get(
    "KOTOTOKGPT_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "kototokgpt")
)
EOT_TEXT = "<|endoftext|>"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_tokenizer_json():
    """tokenizer.json をキャッシュにダウンロードしてパスを返す (ダウンロード済みなら何もしない)"""
    path = os.path.join(CACHE_DIR, KOTOTOK_MODEL, "tokenizer.json")
    if os.path.exists(path) and _sha256(path) == TOKENIZER_SHA256:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"downloading kototok tokenizer from {TOKENIZER_URL}")
    tmp_path = path + ".tmp"
    urllib.request.urlretrieve(TOKENIZER_URL, tmp_path)
    digest = _sha256(tmp_path)
    if digest != TOKENIZER_SHA256:
        os.remove(tmp_path)
        raise RuntimeError(f"sha256 mismatch for kototok tokenizer.json: {digest}")
    os.replace(tmp_path, path)
    return path


class KototokTokenizer:
    """tiktoken の Encoding に近いインターフェースで kototok を扱う薄いラッパー"""

    def __init__(self, tokenizer_path=None):
        if tokenizer_path is None:
            tokenizer_path = os.environ.get("KOTOTOK_TOKENIZER") or download_tokenizer_json()
        self._tok = Tokenizer.from_file(tokenizer_path)
        self.n_base_vocab = self._tok.get_vocab_size(with_added_tokens=True)  # 267,817
        self.eot = self.n_base_vocab  # 267,817: 追加の文書区切りトークン
        self.n_vocab = self.n_base_vocab + 1  # 267,818

    def encode(self, text):
        """テキストをトークン id 列にする (EOT は付けない)"""
        return self._tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts):
        """複数のテキストを並列 (Rust 側のスレッド) でエンコードする"""
        return [e.ids for e in self._tok.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids):
        """id 列をテキストに戻す。EOT は "<|endoftext|>" として表示する"""
        pieces, buf = [], []
        for i in ids:
            if i == self.eot:
                pieces.append(self._tok.decode(buf, skip_special_tokens=False))
                pieces.append(EOT_TEXT)
                buf = []
            elif i < self.n_base_vocab:
                buf.append(i)
            # 語彙の水増し分 (n_vocab 以上の id) は学習しないはずだが、出ても無視する
        pieces.append(self._tok.decode(buf, skip_special_tokens=False))
        return "".join(pieces)


def get_tokenizer():
    return KototokTokenizer()


if __name__ == "__main__":
    enc = get_tokenizer()
    text = "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。"
    ids = enc.encode(text)
    print(f"vocab: base={enc.n_base_vocab}, eot={enc.eot}, total={enc.n_vocab}")
    print(f"{len(text)} chars -> {len(ids)} tokens: {ids}")
    print([enc.decode([i]) for i in ids])
    assert enc.decode(ids) == text
    assert enc.decode(ids + [enc.eot] + ids) == text + EOT_TEXT + text
    print("roundtrip OK")
