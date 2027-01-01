"""Export the verified public corpus locally for arabic_sentiment.prepare."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from .prepare import DATASET

REVISION = "36a4fddbeb19029993871bc286e89e0296f2e558"
FILES = {
    "train": ("train-00000-of-00001-be509c50eead48d9.parquet",
              "8964979e966ab361a5d2cc2bf14aaecc2f0c5afd3ba9c46ca30497d58ed8bfc7"),
    "test": ("test-00000-of-00001-3b8479288762201e.parquet",
             "af339ec8cc9a0f3d2f87bfa4c518db2756e379eaf52d86e4a9a126835a29182f"),
}


def verify(payload, expected):
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Corpus checksum mismatch")


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path("data") / REVISION
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for split, (filename, expected) in FILES.items():
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data/{filename}"
        with urlopen(url, timeout=60) as response:
            payload = response.read()
        verify(payload, expected)
        table = pq.read_table(pa.BufferReader(payload), columns=["tweet", "label"])
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in table.to_pylist())
        path = root / f"{split}.jsonl"
        if path.exists() and path.read_bytes() == content.encode():
            continue
        with path.open("xb") as output:
            output.write(content.encode())


if __name__ == "__main__":
    main()
