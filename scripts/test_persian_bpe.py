
from llmforge.tokenization.bpe.bpe_model import BPEModel
from llmforge.tokenization.bpe.bpe_tokenizer import BPETokenizer

MODEL_PATH = "src/llmforge/tokenization/bpe/models/persian_bpe_v1.json"

model = BPEModel.load(MODEL_PATH)
tokenizer = BPETokenizer.from_model(model)

test_texts = [
    "من به هوش مصنوعی و یادگیری ماشین علاقه دارم.",
    "پردازش زبان طبیعی یکی از شاخه‌های هوش مصنوعی است.",
    "مدل‌های یادگیری عمیق می‌توانند متن فارسی را تحلیل کنند.",
    "امروز یک پروژه جدید برای تحلیل داده طراحی کردم.",
]

for text in test_texts:
    tokens = tokenizer.tokenize(text)

    print("\nOriginal:", text)
    print("Tokens:", tokens)
    print("Token count:", len(tokens))
