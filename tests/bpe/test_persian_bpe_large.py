
from llmforge.tokenization.bpe.bpe_trainer import BPETrainer
from llmforge.tokenization.bpe.bpe_tokenizer import BPETokenizer

corpus = [
    "من در حال یادگیری هوش مصنوعی هستم.",
    "هوش مصنوعی یکی از شاخه‌های مهم علوم کامپیوتر است.",
    "یادگیری ماشین به کامپیوترها امکان یادگیری از داده‌ها را می‌دهد.",
    "پردازش زبان طبیعی یکی از کاربردهای هوش مصنوعی است.",
    "پردازش متن فارسی چالش‌های خاص خودش را دارد.",
    "کتاب‌ها منابع مهمی برای یادگیری هستند.",
    "داده‌های فارسی برای آموزش مدل‌های زبانی استفاده می‌شوند.",
    "مدل‌های یادگیری عمیق می‌توانند متن را تحلیل کنند.",
    "من داده‌های جدید را بررسی و تحلیل می‌کنم.",
    "می‌توانیم با استفاده از الگوریتم‌های مختلف متن را پردازش کنیم.",
    "زبان فارسی دارای ساختار دستوری و واژگان خاصی است.",
    "یادگیری عمیق از شبکه‌های عصبی مصنوعی استفاده می‌کند.",
    "مدل زبانی باید بتواند کلمات و جمله‌های فارسی را درک کند.",
    "کتاب‌های آموزشی درباره برنامه‌نویسی و هوش مصنوعی هستند.",
    "تحلیل داده‌ها در علم داده اهمیت زیادی دارد.",
]

trainer = BPETrainer()
merges = trainer.train(corpus, num_merges=100)

tokenizer = BPETokenizer.from_model(trainer.build_model())

test_words = [
    "پردازش",
    "طبیعی",
    "یادگیری",
    "کتاب‌ها",
    "داده‌های",
    "می‌توانم",
    "کامپیوترها",
    "شبکه‌های",
]

print("\n" + "=" * 50)
print("PERSIAN BPE RESULTS")
print("=" * 50)

for word in test_words:
    print(f"{word:15} -> {tokenizer.tokenize(word)}")

print("\nVocabulary size:", len(trainer.build_model().vocabulary))
print("Merge count:", len(merges))
