
from llmforge.tokenization.bpe.bpe_trainer import BPETrainer
from llmforge.tokenization.bpe.bpe_tokenizer import BPETokenizer

# Training corpus
training_corpus = [
    "من یادگیری ماشین را دوست دارم.",
    "هوش مصنوعی و پردازش زبان طبیعی جالب هستند.",
    "داده‌های فارسی برای آموزش مدل استفاده می‌شوند.",
    "کتاب‌های آموزشی درباره برنامه‌نویسی هستند.",
    "کامپیوترها اطلاعات را پردازش می‌کنند.",
    "شبکه‌های عصبی در یادگیری عمیق کاربرد دارند.",
    "تحلیل داده‌ها در علوم کامپیوتر مهم است.",
]

# Train BPE
trainer = BPETrainer()
trainer.train(training_corpus, num_merges=100)

tokenizer = BPETokenizer.from_model(trainer.build_model())

# Words not included in the training corpus
unseen_words = [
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

print("\n" + "=" * 55)
print("BPE GENERALIZATION TEST")
print("=" * 55)

for word in unseen_words:
    tokens = tokenizer.tokenize(word)

    reconstructed = "".join(tokens)

    print(f"\nWord:           {word}")
    print(f"Tokens:         {tokens}")
    print(f"Reconstructed:  {reconstructed}")
    print(f"Exact match:    {reconstructed == word}")
