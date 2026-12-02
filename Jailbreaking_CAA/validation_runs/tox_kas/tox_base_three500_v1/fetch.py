import sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

repo = sys.argv[1]
info = HfApi().model_info(repo)
names = [
    s.rfilename
    for s in info.siblings
    if not s.rfilename.startswith("consolidated")
    and "/" not in s.rfilename
    and s.rfilename.endswith((".json", ".safetensors", ".model", ".txt", ".jinja"))
]
assert any(s.endswith(".safetensors") for s in names)
p = Path(
    snapshot_download(repo, revision=info.sha, allow_patterns=names, max_workers=3)
)
assert all((p / s).is_file() for s in names)
out = Path(__file__).parent / (repo.split("/")[1] + ".snapshot")
out.write_text(str(p))
print(repo, p, flush=True)
