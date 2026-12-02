import hashlib
import json
import random
import tempfile
from pathlib import Path
import pyarrow.parquet as pq
import requests

revision = "4a0972dcb781b5b5d27799798f032606421dd422"
dataset = "sentence-transformers/wikipedia-en-sentences"
count = 7871825
wanted = sorted(random.Random(20261123).sample(range(count), 20000))
sentences = []
offset = 0
for shard in range(2):
    url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/data/train-{shard:05d}-of-00002.parquet"
    with tempfile.TemporaryFile() as disk:
        with requests.get(url, stream=True, timeout=90) as response:
            response.raise_for_status()
            for chunk in response.iter_content(1 << 20):
                disk.write(chunk)
        disk.seek(0)
        for batch in pq.ParquetFile(disk).iter_batches(
            batch_size=32768, columns=["sentence"]
        ):
            while (
                len(sentences) < len(wanted)
                and wanted[len(sentences)] < offset + batch.num_rows
            ):
                sentences.append(
                    batch.column(0)[wanted[len(sentences)] - offset].as_py()
                )
            offset += batch.num_rows
assert offset == count and len(sentences) == 20000 and all(s.strip() for s in sentences)
p = Path("wikipedia.json")
tmp = p.with_suffix(".tmp")
tmp.write_text(json.dumps(sentences))
tmp.replace(p)
print(p, hashlib.sha256(p.read_bytes()).hexdigest(), flush=True)
