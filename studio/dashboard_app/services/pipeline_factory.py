
from llmforge.core.pipeline import Pipeline
from llmforge.cleaning.persian_stage import PersianNormalizationStage
from llmforge.chunking.sentence_transform import SentenceChunkTransform
from llmforge.tokenization.basic_tokenizer import BasicTokenizer
from llmforge.tokenization.tokenization_stage import TokenizationStage
from llmforge.encoding.encoder import TokenEncodingStage
from llmforge.tokenization.vocabulary import Vocabulary
from llmforge.morphology.stage import MorphologyStage


class PipelineFactory:

    @staticmethod
    def create(
        pipeline_type,
        documents=None,
        morphology_language="persian",
        morphology_mode="both",
    ):

        if pipeline_type == "normalization":
            return Pipeline([
                PersianNormalizationStage()
            ])

        if pipeline_type == "normalization_chunking":
            return Pipeline([
                PersianNormalizationStage(),
                SentenceChunkTransform(),
            ])

        if pipeline_type == "tokenization":
            return Pipeline([
                TokenizationStage()
            ])

        if pipeline_type == "morphology":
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

            tokenizer = BasicTokenizer()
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

                normalized = normalizer.process(
                    document.model_copy(deep=True)
                )

                chunks = chunker.transform(normalized)

                for chunk in chunks:
                    tokens = tokenizer.tokenize(chunk.text)
                    chunk.tokens = tokens

                    if morphology is not None:
                        chunk = morphology.process(chunk)

                    all_tokens.extend(chunk.tokens)

            vocabulary.build(all_tokens)

            stages = [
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
