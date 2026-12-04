"""Stream raw WikiText-103 lines through GPT-2 BPE into little-endian uint16."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_rows(rows, path, enc, chunk_tokens=2_000_000):
    path = Path(path)
    temporary = path.with_suffix(".bin.tmp")
    count, buffer = 0, []
    with temporary.open("wb") as f:
        for row in rows:
            if not row["text"].strip():
                continue
            ids = enc.encode_ordinary(row["text"])
            if ids and (min(ids) < 0 or max(ids) >= 50257):
                raise ValueError("token outside GPT-2 vocabulary")
            buffer.extend(ids)
            if len(buffer) >= chunk_tokens:
                np.asarray(buffer, dtype="<u2").tofile(f)
                count += len(buffer)
                buffer.clear()
        np.asarray(buffer, dtype="<u2").tofile(f)
        count += len(buffer)
    if count == 0:
        raise ValueError("empty token stream")
    os.replace(temporary, path)
    return dict(tokens=count, bytes=path.stat().st_size, sha256=sha256(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/wikitext103")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not args.check:
        from datasets import load_dataset
        meta = dict(dataset="Salesforce/wikitext", config="wikitext-103-raw-v1",
                    tokenizer="gpt2", vocab_size=enc.n_vocab, dtype="<u2", splits={})
        for source, target in (("train", "train"), ("validation", "val"), ("test", "test")):
            rows = load_dataset(meta["dataset"], meta["config"], split=source, streaming=True)
            meta["splits"][target] = write_rows(rows, out / f"{target}.bin", enc)
            print(target, meta["splits"][target], flush=True)
        (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for split in ("train", "val", "test"):
        path = out / f"{split}.bin"
        data = np.memmap(path, dtype="<u2", mode="r")
        if len(data) == 0 or int(data.max()) >= enc.n_vocab:
            raise ValueError(f"invalid {split} tokens")
        print(split, len(data), "tokens", sha256(path), repr(enc.decode(data[:120].tolist())))
        data._mmap.close()


if __name__ == "__main__":
    main()
