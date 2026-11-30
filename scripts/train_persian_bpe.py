
import json
from pathlib import Path

from llmforge.tokenization.bpe.bpe_trainer import BPETrainer

CORPUS_PATH = Path("data/corpora/persian_train.jsonl")
MODEL_PATH = Path(
    "src/llmforge/tokenization/bpe/models/persian_bpe_v2.json"
)

NUM_MERGES = 500


def load_corpus():
    texts = []

    with CORPUS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            text = record.get("text", "").strip()

            if text:
                texts.append(text)

    return texts


def main():
    print("Loading Persian corpus...")
    corpus = load_corpus()
    print(f"Loaded {len(corpus)} documents.")

    print(f"\nTraining BPE with {NUM_MERGES} merges...")
    trainer = BPETrainer()
    trainer.train(corpus, num_merges=NUM_MERGES)

    print("\nBuilding model...")
    model = trainer.build_model(
        config={
            "language": "persian",
            "algorithm": "BPE",
            "num_merges": NUM_MERGES,
            "corpus_documents": len(corpus),
        }
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))

    print("\nTraining completed!")
    print(f"Vocabulary size: {len(model.vocabulary)}")
    print(f"Merge rules: {len(model.merges)}")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
