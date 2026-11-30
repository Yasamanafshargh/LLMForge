
import json
from pathlib import Path
from datasets import load_dataset

OUTPUT_PATH = Path("data/corpora/persian_train.jsonl")
MAX_DOCUMENTS = 5000
MAX_CHARS_PER_DOCUMENT = 5000

def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        "ErfanMoosaviMonazzah/mOSCAR-Persian",
        split="train",
        streaming=True,
    )

    seen = set()
    saved = 0

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for item in dataset:
            text = item.get("text", "")

            if not isinstance(text, str):
                continue

            text = text.strip()

            if len(text) < 50:
                continue

            text = text[:MAX_CHARS_PER_DOCUMENT]

            if text in seen:
                continue

            seen.add(text)

            file.write(
                json.dumps({"text": text}, ensure_ascii=False) + "\n"
            )

            saved += 1

            if saved % 500 == 0:
                print(f"Downloaded {saved} documents...")

            if saved >= MAX_DOCUMENTS:
                break

    print(f"\nFinished! Saved {saved} documents.")
    print(f"Output: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
