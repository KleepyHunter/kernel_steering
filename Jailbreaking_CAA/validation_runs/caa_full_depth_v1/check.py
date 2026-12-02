from pathlib import Path

for m in ["gemma", "qwen", "mistral"]:
    print(
        m,
        [
            (d.name, len(list(d.glob("grid*"))), int((d / "test.json").exists()))
            for d in sorted(Path(m).glob("*"))
        ],
    )
