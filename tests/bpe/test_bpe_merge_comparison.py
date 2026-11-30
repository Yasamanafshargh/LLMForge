
from contextlib import redirect_stdout
from io import StringIO

from llmforge.tokenization.bpe.bpe_trainer import BPETrainer
from llmforge.tokenization.bpe.bpe_tokenizer import BPETokenizer

training_corpus = [
    "من یادگیری ماشین را دوست دارم.",
    "هوش مصنوعی و پردازش زبان طبیعی جالب هستند.",
    "داده‌های فارسی برای آموزش مدل استفاده می‌شوند.",
    "کتاب‌های آموزشی درباره برنامه‌نویسی هستند.",
    "کامپیوترها اطلاعات را پردازش می‌کنند.",
    "شبکه‌های عصبی در یادگیری عمیق کاربرد دارند.",
    "تحلیل داده‌ها در علوم کامپیوتر مهم است.",
]

test_words = [
    "دانشگاه",
    "دانشجو",
    "رباتیک",
    "بینایی",
    "ماشین‌ها",
    "پردازشگر",
    "خودکارسازی",
    "یادگیری‌ها",
    "هوشمندانه",
    "الگوریتم‌ها",
]

merge_counts = [10, 20, 40, 60, 100]

for num_merges in merge_counts:

    trainer = BPETrainer()

    # Hide individual merge messages
    with redirect_stdout(StringIO()):
        trainer.train(training_corpus, num_merges=num_merges)

    tokenizer = BPETokenizer.from_model(trainer.build_model())

    print("\n" + "=" * 60)
    print(f"NUMBER OF MERGES: {num_merges}")
    print("=" * 60)

    total_bpe_tokens = 0
    total_characters = 0

    for word in test_words:
        tokens = tokenizer.tokenize(word)

        total_bpe_tokens += len(tokens)
        total_characters += len(word)

        print(f"{word:15} -> {tokens}")

    print("-" * 60)
    print("Total characters:", total_characters)
    print("Total BPE tokens:", total_bpe_tokens)
    print(
        "Token reduction:",
        round(
            (1 - total_bpe_tokens / total_characters) * 100,
            2
        ),
        "%"
    )
    print("Vocabulary size:", len(trainer.build_model().vocabulary))
