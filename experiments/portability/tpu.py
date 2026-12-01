"""Score the staged human S5 panel with the BF16 Qwen3 checkpoint on TPU."""

import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from levanter.layers.attention import AttentionMask
from levanter.models.qwen import Qwen3Config
from transformers import AutoTokenizer

REV = "c0676b2012b8b9c526deb26ff517f6b92b6d375d"


def main():
    start = time.monotonic()
    device = jax.devices()[0]
    if device.platform != "tpu":
        raise RuntimeError(f"Expected TPU, found {device}")
    ckpt = snapshot_download(
        "marin-dna/marin-dna-exp135-m5.1",
        revision=REV,
        allow_patterns=["*.json", "model.safetensors"],
    )
    with (Path(ckpt) / "model.safetensors").open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "da8fcb8dc0c2eef3206c9636c608bea39c227f87ff7c690aeb749a1bba63d02e"
        )
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    cfg = Qwen3Config()
    model = cfg.hf_checkpoint_converter(ckpt).load_pretrained(
        cfg.model_type, dtype=jnp.bfloat16
    )
    batch, pos = hax.Axis("batch", 2), model.config.max_Pos
    nuc = jnp.array([tokenizer.encode(b, add_special_tokens=False)[0] for b in "acgt"])
    assert np.array_equal(nuc, [3, 4, 5, 6])

    @eqx.filter_jit
    def score(weights, ids):
        logits = weights(hax.named(ids, (batch, pos)), AttentionMask.causal())
        logits = logits.rearrange((batch, pos, weights.Vocab)).array
        probs = jax.nn.log_softmax(logits[:, 127:-1, nuc].astype(jnp.float32), axis=-1)
        targets = ids[:, 128:] - 3
        values = jnp.take_along_axis(probs, targets[..., None], axis=-1)[..., 0]
        return (values[1] - values[0]).sum()

    rows = pd.read_parquet("s5-harness.parquet")
    for r in rows.itertuples():
        seqs = [r.context + tail for tail in (r.ref_completion, r.alt_completion)]
        ids = np.array([tokenizer.encode(seq) for seq in seqs], dtype=np.int32)
        expected = np.array(
            [[2] + ["acgt".index(b) + 3 for b in seq.lower()] for seq in seqs]
        )
        np.testing.assert_array_equal(ids, expected)
        assert ids.shape == (2, 256) and np.flatnonzero(ids[0] != ids[1]).tolist() == [
            128
        ]
        value = float(score(model, jnp.asarray(ids)))
        assert np.isfinite(value)
        print(
            "S5_ROW",
            json.dumps([r.chrom, r.pos, r.ref, r.alt, r.strand, value]),
            flush=True,
        )
    print(
        "S5_RUN",
        json.dumps(
            dict(
                device=device.device_kind,
                seconds=time.monotonic() - start,
                python=platform.python_version(),
                jax=jax.__version__,
                levanter=version("marin-levanter"),
                checkpoint=REV,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("data",))
    with jax.set_mesh(mesh):
        main()
