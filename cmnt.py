import io
import tokenize
from pathlib import Path

EXCLUDED = {".git", ".venv", "venv", "__pycache__"}

for path in Path(".").rglob("*.py"):
    if any(part in EXCLUDED for part in path.parts):
        continue

    source = path.read_bytes()
    tokens = tokenize.tokenize(io.BytesIO(source).readline)

    cleaned = [
        token for token in tokens
        if token.type != tokenize.COMMENT
    ]

    path.write_bytes(tokenize.untokenize(cleaned))

print("All Python comments removed.")