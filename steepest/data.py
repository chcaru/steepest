"""Char-level corpus: resolution, download, cache, and batching.

Factored out of the training driver so nothing hardcodes an absolute path. The
corpus location resolves in this order:

    1. an explicit path or a bare registered name (the experiments' --corpus flag)
    2. the STEEPEST_CORPUS environment variable
    3. ./data/text8 (relative to the current working directory)

The corpus is never fetched implicitly. download_text8() (wired to the
experiments' --download flag) fetches text8.zip from mattmahoney.net and unzips
it to the resolved location. The uint8-encoded .npy cache is written next to the
corpus file, so the cache path is never absolute-hardcoded either.

TWO CORPORA, ONE SCALE. `fil9` is the full 713,069,767-byte filtering of
enwik9; `text8` is *by construction* its first 100,000,000 bytes. That is not a
claim taken on faith -- `scripts/corpus_verify.py` checks the published MD5,
compares the two files byte-for-byte over the whole 100 MB overlap, and checks
that the alphabets are the same 27 characters. Because the overlap is exact:

  * token ids are identical (ids come from `sorted(set(raw))` over the same
    27-character alphabet, so ' ' -> 0, 'a' -> 1, ... on both files);
  * the validation window [90M, 95M) is the SAME TEXT on both, so every `val`
    ever written to the ledger stays on one scale; and
  * fil9's train set is a strict SUPERSET of text8's, not a substitution.

The corpus is nonetheless recorded in the ledger's `harness` string. The step
budget was left out of that label and had to be found and fixed four separate
times; a corpus axis that is invisible to the label would be the fifth
instance of the same bug, so it is visible from the start.
"""
import os
import shutil
import urllib.request
import zipfile

import numpy as np
import torch

DEV = 'cuda'
TEXT8_URL = 'http://mattmahoney.net/dc/text8.zip'
DEFAULT_CORPUS = os.path.join('data', 'text8')

# The alphabet both corpora must have. A corpus whose alphabet differs would
# silently renumber every token id and make the whole ledger incomparable, so
# this is asserted at load time rather than assumed.
ALPHABET = b' abcdefghijklmnopqrstuvwxyz'

# Registered short names, so `--corpus fil9` works without a path. Anything
# containing a separator, or naming a file that exists, is used verbatim.
KNOWN = {'text8', 'fil9'}

# The validation window. Held FIXED across corpora on purpose: it is the one
# thing that must not move if val losses are to remain comparable.
VAL_LO, VAL_HI = 90_000_000, 95_000_000

# text8's length. A corpus this size or smaller is the historical setup and
# keeps the historical train set; anything longer is an extension.
HISTORICAL_LEN = 100_000_000


def resolve_corpus_path(corpus=None):
    """Resolve the corpus: --corpus (path or registered name), then
    $STEEPEST_CORPUS, then ./data/text8."""
    if corpus:
        if (corpus in KNOWN and os.sep not in corpus and '/' not in corpus
                and not os.path.exists(corpus)):
            return os.path.join('data', corpus)
        return corpus
    env = os.environ.get('STEEPEST_CORPUS')
    if env:
        return env
    return DEFAULT_CORPUS


def corpus_tag(corpus=None):
    """The short name that goes into the ledger's `harness` string.

    `None` must map to `text8`, byte-for-byte, or every historical row is
    orphaned from its own harness label.
    """
    return os.path.basename(resolve_corpus_path(corpus))


def download_text8(corpus=None):
    """Fetch and unzip text8 to the resolved corpus path. Explicit, never silent."""
    dest = resolve_corpus_path(corpus)
    dest_dir = os.path.dirname(os.path.abspath(dest))
    os.makedirs(dest_dir, exist_ok=True)
    if os.path.exists(dest):
        print(f"corpus already present at {dest}", flush=True)
        return dest
    zip_path = dest + '.zip'
    print(f"downloading {TEXT8_URL} -> {zip_path}", flush=True)
    req = urllib.request.Request(TEXT8_URL, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as resp, open(zip_path, 'wb') as f:
        shutil.copyfileobj(resp, f)
    print(f"unzipping -> {dest}", flush=True)
    with zipfile.ZipFile(zip_path) as z:
        member = 'text8' if 'text8' in z.namelist() else z.namelist()[0]
        with z.open(member) as src, open(dest, 'wb') as out:
            shutil.copyfileobj(src, out)
    os.remove(zip_path)
    print(f"corpus ready at {dest}", flush=True)
    return dest


def load_text8(corpus=None):
    """Load the corpus as a uint8 token array, caching a .npy next to it."""
    path = resolve_corpus_path(corpus)
    cache = path + '.npy'
    if os.path.exists(cache):
        return np.load(cache, mmap_mode=None)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"corpus not found at '{path}'.\n"
            f"Fetch text8 with the experiment's --download flag (downloads "
            f"{TEXT8_URL}, ~30 MB zipped / 100 MB unzipped), or point --corpus / "
            f"the STEEPEST_CORPUS environment variable at an existing file.\n"
            f"For fil9, see scripts/build_fil9.py.")
    raw = open(path, 'rb').read()
    chars = sorted(set(raw))
    if bytes(chars) != ALPHABET:
        raise ValueError(
            f"corpus '{path}' has a {len(chars)}-character alphabet "
            f"{bytes(chars)!r}, not the expected 27-character {ALPHABET!r}.\n"
            f"Token ids come from sorted(set(raw)), so a different alphabet "
            f"renumbers every token and makes this corpus incomparable with "
            f"every row already in the ledger.")
    stoi = {c: i for i, c in enumerate(chars)}
    arr = np.frombuffer(raw, dtype=np.uint8)
    lut = np.zeros(256, dtype=np.uint8)
    for c, i in stoi.items():
        lut[c] = i
    arr = lut[arr]
    np.save(cache, arr)
    return arr


load_corpus = load_text8


class Data:
    """Train/val tensors on the GPU, plus uniform random-window batching.

    Storage is uint8, not int64. The tokens are 0..26 either way, so the values
    are unchanged and `.long()` on the gathered batch reproduces the old
    tensors exactly -- but fil9's 708M training tokens would be 5.7 GB as
    int64 and are 708 MB as uint8. `scripts/data_guard.py` pins the "unchanged"
    claim against the old implementation instead of asserting it.

    `use_tail` is the corpus extension. It defaults to `None`, meaning *decide
    from the corpus length*, because the alternative -- a flag the caller must
    remember -- is exactly the footgun this program has already paid for four
    times with the step budget. text8 is exactly `HISTORICAL_LEN` bytes and so
    keeps its historical train set of `arr[:split_at]`: `len(self.tr)` is
    unchanged, `torch.randint` draws the same windows from the same generator
    state, and every batch matches the old implementation bit for bit. Any
    corpus longer than that appends `arr[val_end:]`, making the train set a
    strict superset of the old one while leaving the validation window
    untouched. Passing `True` or `False` overrides the decision explicitly.
    """

    def __init__(self, arr, T, B, split_at=VAL_LO, val_end=VAL_HI,
                 use_tail=None):
        if use_tail is None:
            use_tail = len(arr) > HISTORICAL_LEN
        head = arr[:split_at]
        if use_tail and len(arr) > val_end:
            # One 256-token window straddles the seam at `split_at`, out of
            # ~618M. Recorded rather than papered over.
            tr = np.concatenate([head, arr[val_end:]])
        else:
            tr = head
        self.tr = torch.from_numpy(np.ascontiguousarray(tr)).to(DEV)
        self.va = torch.from_numpy(arr[split_at:val_end].copy()).to(DEV)
        self.T, self.B = T, B
        self.vocab = int(arr.max()) + 1
        self.n_train, self.n_val = len(self.tr), len(self.va)

    def batch(self, split, gen):
        d = self.tr if split == 'train' else self.va
        i = torch.randint(len(d) - self.T - 1, (self.B,), device=DEV, generator=gen)
        idx = i[:, None] + torch.arange(self.T + 1, device=DEV)[None, :]
        chunk = d[idx].long()
        return chunk[:, :-1], chunk[:, 1:]

