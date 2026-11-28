"""Local IronCore Alloy vector encryption; keys stay outside result files."""
from __future__ import annotations

import os
import math
import secrets
from pathlib import Path

from ironcore_alloy import (
    RotatableSecret,
    Secret,
    Standalone,
    StandaloneConfiguration,
    StandaloneSecret,
    StandardSecrets,
    VectorSecret,
)

DEFAULT_SECRET_PATH = "rag-chunks"
DEFAULT_DERIVATION_PATH = "cs666-demo"
DEFAULT_TENANT_ID = "tenant-cs666"
APPROXIMATION_FACTOR = float(os.environ.get("CLOAK_APPROXIMATION_FACTOR", "7.2"))


def _parse_secret_bytes(raw: str) -> bytes:
    raw = raw.strip()
    if raw.startswith("0x"):
        raw = raw[2:]
    if len(raw) == 64 and all(c in "0123456789abcdefABCDEF" for c in raw):
        return bytes.fromhex(raw)
    raise ValueError(
        "CLOAK_VECTOR_SECRET must be 32 bytes as 64 hex characters (optional 0x prefix)."
    )


def load_vector_secret_bytes() -> bytes:
    """
    Load the 32-byte standalone vector secret.
    If CLOAK_VECTOR_SECRET is unset, generates one and prints a warning (ephemeral demo only).
    """
    raw = os.environ.get("CLOAK_VECTOR_SECRET", "").strip()
    if raw:
        return _parse_secret_bytes(raw)

    env_file = Path(".env")
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "CLOAK_VECTOR_SECRET":
                value = val.strip().strip('"').strip("'")
                if value:
                    return _parse_secret_bytes(value)

    key = secrets.token_bytes(32)
    print(
        "WARNING: CLOAK_VECTOR_SECRET not set — using a one-off random key for this SDK instance."
    )
    return key


def build_standalone_sdk(
    key_bytes: bytes | None = None, approximation_factor: float | None = None,
) -> Standalone:
    if key_bytes is None:
        key_bytes = load_vector_secret_bytes()
    if len(key_bytes) != 32:
        raise ValueError("Vector secret must be exactly 32 bytes.")
    factor = APPROXIMATION_FACTOR if approximation_factor is None else approximation_factor
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("Approximation factor must be finite and positive")

    std = StandaloneSecret(1, Secret(key_bytes))
    vector_secrets = {
        DEFAULT_SECRET_PATH: VectorSecret(
            factor,
            RotatableSecret(std, None),
        ),
    }
    config = StandaloneConfiguration(
        StandardSecrets(None, []),
        {},
        vector_secrets,
    )
    return Standalone(config)


import numpy as np
from ironcore_alloy import AlloyMetadata, PlaintextVector

def _row_to_plain(row: np.ndarray) -> PlaintextVector:
    v = np.asarray(row, dtype=np.float64)
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n
    return PlaintextVector(
        plaintext_vector=v.astype(np.float32).tolist(),
        secret_path=DEFAULT_SECRET_PATH,
        derivation_path=DEFAULT_DERIVATION_PATH,
    )


async def encrypt_index(
    vectors: np.ndarray,
    sdk: Standalone | None = None,
    metadata: AlloyMetadata | None = None,
) -> list[EncryptedVector]:
    sdk = sdk or build_standalone_sdk()
    meta = metadata or AlloyMetadata.new_simple(DEFAULT_TENANT_ID)
    vec = sdk.vector()
    batch = {str(i): _row_to_plain(vectors[i]) for i in range(len(vectors))}
    result = await vec.encrypt_batch(batch, meta)
    if result.failures:
        raise RuntimeError(f"encrypt_batch failures: {result.failures}")
    return [result.successes[str(i)] for i in range(len(vectors))]


async def retrieve(index, queries, record_ids, factor=None, key=None, top_k=3):
    """Generate SDK ciphertexts, then search a cached normalized matrix."""
    if factor is not None:
        from ironcore_alloy import AlloyMetadata
        sdk = build_standalone_sdk(key_bytes=key, approximation_factor=factor)
        metadata = AlloyMetadata.new_simple(DEFAULT_TENANT_ID)
        encrypted = await encrypt_index(index, sdk, metadata)
        index_matrix = np.asarray([row.encrypted_vector for row in encrypted], dtype=float)
        query_rows = []
        for start in range(0, len(queries), 100):
            batch = {str(i): _row_to_plain(queries[i]) for i in range(start, min(start + 100, len(queries)))}
            encrypted_queries = await sdk.vector().generate_query_vectors(batch, metadata)
            for i in range(start, min(start + 100, len(queries))):
                pack = list(encrypted_queries[str(i)])
                if len(pack) != 1:
                    raise ValueError('Expected one active query vector key')
                query_rows.append(pack[0].encrypted_vector)
        query_matrix = np.asarray(query_rows, dtype=float)
    else:
        index_matrix, query_matrix = index, queries
    index_norm = np.linalg.norm(index_matrix, axis=1, keepdims=True)
    query_norm = np.linalg.norm(query_matrix, axis=1, keepdims=True)
    if np.any(index_norm == 0):
        raise ValueError('Zero index norm during cosine search')
    # Absent-topic probes may be out of vocabulary. Keep those requests in the
    # denominator: zero plaintext queries have equal scores and opaque-ID ties.
    normalized_queries = np.divide(query_matrix, query_norm, out=np.zeros_like(query_matrix), where=query_norm > 0)
    scores = normalized_queries @ (index_matrix / index_norm).T
    # Stable ranking: opaque record ID breaks exact score ties.
    positions = np.argsort(record_ids)
    return positions[np.argsort(-scores[:, positions], axis=1, kind='stable')[:, :top_k]]

