from pathlib import Path
import hashlib
import importlib.util
import importlib.metadata


def verify():
    repository = Path(__file__).resolve().parents[2]
    canonical = repository / "lm-evaluation-harness/lm_eval"
    installed = Path(importlib.util.find_spec("lm_eval").origin).parent
    files = [
        Path(p)
        for p in [
            "models/huggingface.py",
            "evaluator.py",
            "evaluator_utils.py",
            "api/task.py",
            "api/model.py",
            "api/metrics.py",
            "api/instance.py",
            "tasks/__init__.py",
        ]
    ]
    files.extend(
        f.relative_to(canonical)
        for f in (canonical / "tasks/tinyBenchmarks").iterdir()
        if f.suffix in [".py", ".yaml"]
    )
    hashes = {}
    for relative in sorted(files):
        expected = (canonical / relative).read_bytes()
        actual = (installed / relative).read_bytes()
        assert expected == actual, str(relative)
        hashes[str(relative)] = hashlib.sha256(actual).hexdigest()
    return dict(
        version=importlib.metadata.version("lm_eval"), files=hashes, verified=True
    )


if __name__ == "__main__":
    import json
    import sys

    result = verify()
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2))
    print(
        "Verified installed harness core and TinyBenchmarks definitions:",
        len(result["files"]),
    )
