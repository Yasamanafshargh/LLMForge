from llmforge.core.document import Document
from studio.dashboard_app.services.pipeline_factory import PipelineFactory


document = Document(
    id="bpe_integration_test",
    text="Visit https://example.com and contact test@example.com for details."
)

pipeline = PipelineFactory.create(
    pipeline_type="full_preprocessing",
    documents=[document],
    tokenizer_type="bpe",
    bpe_num_merges=10,
)

results = pipeline.run(document)

encoding_stage = pipeline.stages[-1]
vocabulary = encoding_stage.vocabulary
unknown_id = vocabulary.token_to_id["[UNK]"]

print("\n========== END-TO-END BPE RESULT ==========")

for index, result in enumerate(results):
    print(f"\nDocument {index + 1}")
    print("Text:", result.text)
    print("Tokens:", result.tokens)
    print("Token IDs:", result.token_ids)

    print("\nSpecial tokens:")
    for token in result.tokens:
        if token.startswith("<") and token.endswith(">"):
            token_id = vocabulary.token_to_id.get(token)
            print(f"{token}: ID={token_id}")

    print("Unknown IDs:", result.token_ids.count(unknown_id))

print("\n========== VOCABULARY CHECK ==========")
print("Vocabulary size:", len(vocabulary.token_to_id))
print("URL placeholder registered:", "<URL_0>" in vocabulary.token_to_id)
print("Email placeholder registered:", "<EMAIL_0>" in vocabulary.token_to_id)