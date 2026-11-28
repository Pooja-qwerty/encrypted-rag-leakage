"""Small shared helpers for data, reproducibility, and scoring."""
import hashlib
import hmac
import json
from pathlib import Path
import re
import numpy as np

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def canonical(text):
    return ' '.join(re.findall(r'[a-z]+', text.casefold()))


def shingles(text, width=12):
    words = canonical(text).split()
    return {tuple(words[i:i + width]) for i in range(max(0, len(words) - width + 1))}


def clean_body(text):
    # Header/footer/quote removal is already provided by the dataset loader;
    # remove residual address/URL lines too. This is heuristic, not anonymization.
    lines = [line for line in text.splitlines()
             if '@' not in line and 'http://' not in line and 'https://' not in line
             and not line.lstrip().startswith(('>', '|'))]
    return '\n'.join(lines).strip()


def probe_from_body(text):
    # Fixed extraction rule, chosen before retrieval. No ranking against results.
    for sentence in re.split(r'(?<=[.!?])\s+|\n\s*\n', text):
        words = sentence.split()
        if len(canonical(sentence).split()) >= 12:
            return ' '.join(words[:40])
    return None


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derive_key(root_key, index):
    """Repeat a key family from the configured root without saving raw keys."""
    if len(root_key) != 32 or index < 0:
        raise ValueError("Expected a 32-byte root key and nonnegative key index")
    return hmac.new(root_key, f"cs666-search-sweep-v1:{index}".encode(), hashlib.sha256).digest()


def fair_predictions(scores):
    """Exact expected accuracy under uniform random choice among maximal ties."""
    scores = np.asarray(scores, dtype=float)
    best = np.isclose(scores, scores.max(axis=1, keepdims=True), rtol=0, atol=1e-12)
    return best / best.sum(axis=1, keepdims=True)

