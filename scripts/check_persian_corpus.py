import json
from pathlib import Path

path = Path("data/corpora/persian_train.jsonl")

count = 0
total_chars = 0

with path.open("r", encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue

        record = json.loads(line)
        text = record.get("text", "")

        if text.strip():
            count += 1
            total_chars += len(text)

print(f"Documents: {count}")
print(f"Total characters: {total_chars:,}")
print(f"Average characters per document: {total_chars // count if count else 0}")