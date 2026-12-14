
from llmforge.core.pipeline import Pipeline
from llmforge.cleaning.persian_stage import PersianNormalizationStage
from llmforge.chunking.sentence_transform import SentenceChunkTransform
from llmforge.tokenization import TokenizerFactory
from llmforge.tokenization.tokenization_stage import TokenizationStage
from llmforge.encoding.encoder import TokenEncodingStage
from llmforge.tokenization.vocabulary import Vocabulary
from llmforge.morphology.stage import MorphologyStage
from llmforge.preprocessing import SpecialTokenDetector

class PipelineFactory:

    @staticmethod
    def create(
        pipeline_type,
        documents=None,
        morphology_language="persian",
        morphology_mode="both",
        tokenizer_type="basic",
        bpe_num_merges=100,
    ):

        if pipeline_type == "special_token_detection":
            return Pipeline([
                SpecialTokenDetector()
            ])

        if pipeline_type == "normalization":
            return Pipeline([
                PersianNormalizationStage()
            ])

        if pipeline_type == "normalization_chunking":
            return Pipeline([
                PersianNormalizationStage(),
                SentenceChunkTransform(),
            ])
            
        if pipeline_type in ("tokenization", "morphology"):

            if tokenizer_type == "bpe":
                if not documents:
                    raise ValueError(
                        "Documents are required to train the BPE tokenizer."
                    )

                tokenizer = TokenizerFactory.create(
                    tokenizer_type="bpe",
                    corpus=[document.text for document in documents],
                    num_merges=bpe_num_merges,
                )
            else:
                tokenizer = TokenizerFactory.create(tokenizer_type)

            stages = [
                TokenizationStage(tokenizer=tokenizer)
            ]

            if pipeline_type == "morphology":
                stages.append(
                    MorphologyStage(
                        language=morphology_language,
                        mode=morphology_mode,
                    )
                )

            return Pipeline(stages)
            return Pipeline([
                TokenizationStage(),
                MorphologyStage(
                    language=morphology_language,
                    mode=morphology_mode,
                ),
            ])

        if pipeline_type in (
            "full_preprocessing",
            "full_preprocessing_morphology",
        ):

            if documents is None:
                raise ValueError(
                    "Documents are required to build the vocabulary."
                )

            if tokenizer_type == "bpe":
                if not documents:
                    raise ValueError(
                        "Documents are required to train the BPE tokenizer."
                    )

                normalizer = PersianNormalizationStage()
                chunker = SentenceChunkTransform()

                bpe_corpus = []

                for document in documents:
                    detected = SpecialTokenDetector().process(
                        document.model_copy(deep=True)
                    )

                    normalized = normalizer.process(detected)
                    chunks = chunker.transform(normalized)
                    bpe_corpus.extend(chunk.text for chunk in chunks)

                tokenizer = TokenizerFactory.create(
                    tokenizer_type="bpe",
                    corpus=bpe_corpus,
                    num_merges=bpe_num_merges,
                )

            else:
                tokenizer = TokenizerFactory.create(tokenizer_type)
            vocabulary = Vocabulary()

            normalizer = PersianNormalizationStage()
            chunker = SentenceChunkTransform()

            morphology_enabled = (
                pipeline_type == "full_preprocessing_morphology"
            )

            morphology = None

            if morphology_enabled:
                morphology = MorphologyStage(
                    language=morphology_language,
                    mode=morphology_mode,
                )

            # Build vocabulary from the exact tokens that will be encoded.
            all_tokens = []

            for document in documents:

                detected = SpecialTokenDetector().process(
                    document.model_copy(deep=True)
                )

                normalized = normalizer.process(detected)
                chunks = chunker.transform(normalized)

                for chunk in chunks:
                    tokens = tokenizer.tokenize(chunk.text)
                    chunk.tokens = tokens

                    if morphology is not None:
                        chunk = morphology.process(chunk)

                    all_tokens.extend(chunk.tokens)

            vocabulary.build(all_tokens)

            stages = [
                SpecialTokenDetector(),
                PersianNormalizationStage(),
                SentenceChunkTransform(),
                TokenizationStage(tokenizer=tokenizer),
            ]

            if morphology is not None:
                stages.append(morphology)

            stages.append(
                TokenEncodingStage(
                    tokenizer=tokenizer,
                    vocabulary=vocabulary,
                    use_existing_tokens=True,
                )
            )

            return Pipeline(stages)

        raise ValueError(
            f"Unknown pipeline type: {pipeline_type}"
        )
