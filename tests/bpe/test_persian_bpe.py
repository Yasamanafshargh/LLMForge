
from llmforge.tokenization.bpe.bpe_trainer import BPETrainer
from llmforge.tokenization.bpe.bpe_tokenizer import BPETokenizer
from llmforge.tokenization.pre_tokenization import WordPreTokenizer


# Persian training corpus
corpus = [
    "من در حال یادگیری هوش مصنوعی هستم.",
    "کتاب‌ها و داده‌های فارسی را بررسی می‌کنم.",
    "یادگیری ماشین و پردازش زبان طبیعی بسیار جالب هستند.",
    "هوش مصنوعی می‌تواند متن فارسی را پردازش کند.",
    "من داده‌های فارسی را برای آموزش مدل آماده می‌کنم.",
    "کتاب‌ها، داده‌ها و متن‌های فارسی منابع آموزشی هستند.",
]

# Train BPE
print("=" * 60)
print("TRAINING BPE")
print("=" * 60)

trainer = BPETrainer()
merges = trainer.train(corpus, num_merges=40)

print("\nLEARNED MERGES:")
for index, (left, right) in enumerate(merges):
    print(f"{index + 1}. {repr(left)} + {repr(right)} -> {repr(left + right)}")

# Build model and tokenizer
model = trainer.build_model()
tokenizer = BPETokenizer.from_model(model)

print("\n" + "=" * 60)
print("MODEL INFORMATION")
print("=" * 60)

print("Initial vocabulary size:", len(trainer.initial_vocabulary))
print("Final vocabulary size:", len(model.vocabulary))
print("Number of merges:", len(model.merges))

# Test Persian sentences
test_sentences = [
    "من در حال یادگیری هوش مصنوعی هستم.",
    "کتاب‌ها و داده‌های فارسی را بررسی می‌کنم.",
    "پردازش زبان طبیعی",
    "می‌توانم داده‌های جدید را تحلیل کنم.",
]

print("\n" + "=" * 60)
print("TOKENIZATION AND RECONSTRUCTION")
print("=" * 60)

for text in test_sentences:
    result = tokenizer.tokenize_with_spacing(text)

    # Reconstruct the original text using preserved separators
    reconstructed = "".join(
        separator + token
        for separator, token in zip(result.separators, result.tokens)
    ) + result.separators[-1]

    print("\nOriginal:      ", text)
    print("BPE tokens:    ", result.tokens)
    print("Reconstructed: ", reconstructed)
    print("Exact match:   ", reconstructed == text)
