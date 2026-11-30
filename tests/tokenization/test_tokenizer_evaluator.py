
from llmforge.evaluation import TokenizerEvaluator
from llmforge.tokenization.bpe.bpe_trainer import BPETrainer
from llmforge.tokenization.bpe.bpe_tokenizer import BPETokenizer


def test_persian_bpe_evaluation():
    training_corpus = [
        "من در حال یادگیری هوش مصنوعی هستم.",
        "پردازش زبان طبیعی یکی از شاخه‌های هوش مصنوعی است.",
        "مدل‌های یادگیری ماشین با داده‌ها آموزش می‌بینند.",
        "شبکه‌های عصبی برای تحلیل اطلاعات استفاده می‌شوند.",
        "پردازشگرها می‌توانند داده‌های پیچیده را تحلیل کنند.",
        "الگوریتم‌های هوشمند در سیستم‌های کامپیوتری کاربرد دارند.",
        "یادگیری عمیق یکی از روش‌های یادگیری ماشین است.",
    ]

    evaluation_texts = [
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

    trainer = BPETrainer()
    trainer.train(training_corpus, num_merges=60)

    model = trainer.build_model()
    tokenizer = BPETokenizer.from_model(model)

    evaluator = TokenizerEvaluator()
    results = evaluator.evaluate(
        tokenizer=tokenizer,
        model=model,
        texts=evaluation_texts,
    )

    print("\n--- BPE Evaluation Results ---")
    print(results)

    assert results.total_words > 0
    assert results.total_tokens > 0
    assert results.vocabulary_size > 0
    assert 0 <= results.reconstruction_accuracy <= 100
    assert 0 <= results.single_token_word_rate <= 100
    assert 0 <= results.multi_subword_word_rate <= 100

    assert (
        results.single_token_word_rate
        + results.multi_subword_word_rate
    ) == 100.0

    assert results.total_tokens >= results.total_words

    assert results.average_tokens_per_word == (
        results.total_tokens / results.total_words
    )
