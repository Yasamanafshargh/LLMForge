from django.shortcuts import render
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib import messages
from .services.dataset_service import DatasetService
from .forms import DatasetUploadForm
from .models import Dataset
from llmforge.stopwords import StopWordAnalyzer
import json
from .forms import ExperimentRunForm
from .services.pipeline_service import PipelineService
from llmforge.core.document import Document
from dashboard_app.services.pipeline_factory import PipelineFactory
from collections import Counter
from dashboard_app.models import Experiment, StageExecution
import traceback
from llmforge.similarity.cosine_similarity import CosineSimilarity
from llmforge.tokenization import BasicTokenizer
from llmforge.vectorization.bow_vectorizer import BagOfWordsVectorizer
from llmforge.weighting.tfidf import TFIDFVectorizer
from llmforge.similarity.cosine_similarity import CosineSimilarity
from django.db.models import Sum

def dashboard(request):
    dataset_count = Dataset.objects.count()
    experiment_count = Experiment.objects.count()

    total_documents = (
        Dataset.objects.aggregate(total=Sum("document_count"))["total"] or 0
    )

    completed_experiments = Experiment.objects.filter(
        status="completed"
    ).count()

    failed_experiments = Experiment.objects.filter(
        status="failed"
    ).count()

    running_experiments = Experiment.objects.filter(
        status="running"
    ).count()

    stage_execution_count = StageExecution.objects.count()

    recent_experiments = (
        Experiment.objects
        .select_related("dataset")
        .order_by("-created_at")[:5]
    )

    context = {
        "dataset_count": dataset_count,
        "experiment_count": experiment_count,
        "total_documents": total_documents,
        "completed_experiments": completed_experiments,
        "failed_experiments": failed_experiments,
        "running_experiments": running_experiments,
        "stage_execution_count": stage_execution_count,
        "recent_experiments": recent_experiments,
    }

    return render(
        request,
        "dashboard_app/dashboard.html",
        context,
    )

def dataset_list(request):
    datasets = Dataset.objects.order_by("-created_at")

    return render(
        request,
        "dashboard_app/dataset_list.html",
        {"datasets": datasets},
    )

def dataset_detail(request, dataset_id):
    dataset = get_object_or_404(Dataset, id=dataset_id)

    documents = DatasetService().load(dataset)

    if dataset.document_count != len(documents):
        dataset.document_count = len(documents)
        dataset.save(update_fields=["document_count"])

    analyzer = StopWordAnalyzer()

    document_results = []

    for document in documents:
        result = analyzer.analyze(document.text)

        document_results.append({
            "document": document,
            "analysis": result,
            "frequencies": sorted(
                result.frequencies.items(),
                key=lambda item: (-item[1], item[0]),
            ),
        })

    # Dataset-level statistics
    total_tokens = sum(
        item["analysis"].total_tokens
        for item in document_results
    )

    # Dataset-wide stop word frequencies
    dataset_frequencies = Counter()

    for item in document_results:
        dataset_frequencies.update(
            item["analysis"].frequencies
        )

    top_stop_words = dataset_frequencies.most_common(10)

    total_stop_words = sum(
        item["analysis"].stop_word_count
        for item in document_results
    )

    stop_word_percentage = (
        (total_stop_words / total_tokens) * 100
        if total_tokens > 0
        else 0.0
    )

    return render(
        request,
        "dashboard_app/dataset_detail.html",
        {
            "dataset": dataset,
            "document_results": document_results,
            "total_tokens": total_tokens,
            "total_stop_words": total_stop_words,
            "stop_word_percentage": round(stop_word_percentage, 2),
            "top_stop_words": top_stop_words,
        },
    )
def pipeline_explorer(request):
    print("PIPELINE VIEW METHOD:", request.method)
    print("PIPELINE POST DATA:", request.POST.dict())

    context = {
        "input_text": "",
        "normalized_text": None,
        "trace_json": None,
        "execution_time": None,
        "execution_status": None,
    }

    if request.method == "POST":
        input_text = request.POST.get("input_text", "").strip()
        context["input_text"] = input_text

        if not input_text:
            messages.error(request, "Please enter some text to normalize.")
        else:
            try:
                document = Document(
                    id="normalization_demo",
                    text=input_text,
                    metadata={},
                )

                pipeline = PipelineFactory.create("normalization")

                processed_documents, trace = pipeline.run_with_trace(document)
                normalizer = pipeline.stages[0].normalizer

                _, normalization_steps = normalizer.normalize_with_steps(
                    input_text
                )

                stage = pipeline.stages[0]
                normalizer = stage.normalizer

                normalization_config = {
                    "Unicode Normalization (NFC)": normalizer.normalize_unicode,
                    "Arabic Yeh → Persian Yeh": normalizer.normalize_yeh,
                    "Arabic Kaf → Persian Kaf": normalizer.normalize_kaf,
                    "Arabic Digits → Persian Digits": normalizer.normalize_digits,
                    "Whitespace Normalization": normalizer.normalize_whitespace,
                }

                context.update({
                    "normalized_text": processed_documents[0].text,
                    "trace_json": json.dumps(
                        trace.to_dict(),
                        ensure_ascii=False,
                        indent=2,
                        default=str,
                    ),
                    "execution_time": round(trace.total_duration_ms, 4),
                    "execution_status": "Completed",
                    "normalization_config": normalization_config,
                    "normalization_steps": normalization_steps,
                })

            except Exception as exc:
                print("NORMALIZATION ERROR:", type(exc).__name__, str(exc))

                messages.error(
                    request,
                    f"Normalization failed: {exc}",
                )
    return render(
        request,
        "dashboard_app/pipeline_explorer.html",
        context,
    )

def run_experiment(request):
    if request.method == "POST":
        form = ExperimentRunForm(request.POST)

        if form.is_valid():
            dataset = form.cleaned_data["dataset"]
            pipeline_type = form.cleaned_data["pipeline_type"]
            experiment_name = form.cleaned_data["name"]
            morphology_language = form.cleaned_data["morphology_language"]
            morphology_mode = form.cleaned_data["morphology_mode"]
            tokenizer_type = form.cleaned_data["tokenizer_type"]
            bpe_num_merges = form.cleaned_data["bpe_num_merges"]  

            try:
                # Load dataset documents
                documents = DatasetService().load(dataset)

                if not documents:
                    raise ValueError("The selected dataset contains no documents.")

                # Update document count
                if dataset.document_count != len(documents):
                    dataset.document_count = len(documents)
                    dataset.save(update_fields=["document_count"])

                # Create and execute pipeline
                pipeline = PipelineFactory.create(
                    pipeline_type,
                    documents=documents,
                    morphology_language=morphology_language,
                    morphology_mode=morphology_mode,
                    tokenizer_type=tokenizer_type,
                    bpe_num_merges=bpe_num_merges if bpe_num_merges is not None else 100,
                )
                result = PipelineService().execute(
                    pipeline=pipeline,
                    documents=documents,
                    dataset=dataset,
                    experiment_name=experiment_name,
                    configuration={
                        "pipeline_type": pipeline_type,
                        "morphology_language": morphology_language,
                        "morphology_mode": morphology_mode,
                        "tokenizer_type": tokenizer_type,
                        "bpe_num_merges": bpe_num_merges if bpe_num_merges is not None else 100,
                    },
                )

                messages.success(
                    request,
                    f"Experiment '{experiment_name}' completed successfully."
                )

                return redirect(
                    "experiment_history"
                )

            except Exception as exc:
                print("\n========== EXPERIMENT EXECUTION ERROR ==========")
                traceback.print_exc()
                print("================================================\n")

                messages.error(
                    request,
                    f"Experiment execution failed: {exc}"
                )

    else:
        form = ExperimentRunForm()

    return render(
        request,
        "dashboard_app/run_experiment.html",
        {"form": form},
    )

def experiment_history(request):
    experiments = (
        Experiment.objects
        .select_related("dataset")
        .order_by("-created_at")
    )

    return render(
        request,
        "dashboard_app/experiment_history.html",
        {
            "experiments": experiments,
        },
    )

def experiment_detail(request, experiment_id):
    experiment = get_object_or_404(
        Experiment,
        id=experiment_id,
    )

    stage_executions = experiment.stage_executions.all()

    special_token_statistics = {}

    for stage in stage_executions:
        if stage.stage_name != "SpecialTokenDetector":
            continue

        for document in stage.output_documents:
            special_tokens = document.get(
                "metadata", {}
            ).get("special_tokens", [])

            statistics = Counter(
                item["type"]
                for item in special_tokens
            )

            special_token_statistics[document["id"]] = {
                "counts": dict(statistics),
                "total": len(special_tokens),
            }

    return render(
        request,
        "dashboard_app/experiment_detail.html",
        {
            "experiment": experiment,
            "stage_executions": stage_executions,
            "special_token_statistics": special_token_statistics,
        },
    )
    
def dataset_upload(request):

    if request.method == "POST":
        form = DatasetUploadForm(
            request.POST,
            request.FILES,
        )

        if form.is_valid():
            dataset = form.save(commit=False)

            dataset_format = dataset.source_file.name.rsplit(
                ".", 1
            )[-1].lower()

            dataset.file_format = dataset_format
            dataset.save()

            messages.success(
                request,
                f"Dataset '{dataset.name}' uploaded successfully."
            )

            return redirect("dataset_upload")

    else:
        form = DatasetUploadForm()

    return render(
        request,
        "dashboard_app/dataset_upload.html",
        {"form": form},
    )



def cosine_similarity_lab(request):

    context = {
        "input_sentences": (
            "Machine learning is interesting.\n"
            "Deep learning uses neural networks.\n"
            "Machine learning is powerful."
        ),
        "tokenized_documents": None,
        "vocabulary": None,
        "bow_vectors": None,
        "tfidf_vectors": None,
        "similarity_matrix": None,
        "error": None,
    }

    if request.method == "POST":

        input_sentences = request.POST.get(
            "input_sentences", ""
        ).strip()

        context["input_sentences"] = input_sentences

        try:
            sentences = [
                line.strip()
                for line in input_sentences.splitlines()
                if line.strip()
            ]

            if len(sentences) < 2:
                raise ValueError(
                    "Please enter at least two sentences."
                )

            # 1. Tokenization
            tokenizer = BasicTokenizer()

            tokenized_documents = [
                tokenizer.tokenize(sentence)
                for sentence in sentences
            ]

            # 2. Bag of Words
            bow_vectorizer = BagOfWordsVectorizer(mode="count")

            bow_vectors = bow_vectorizer.fit_transform(
                tokenized_documents
            )

            # 3. TF-IDF
            tfidf_vectorizer = TFIDFVectorizer()

            tfidf_vectors = tfidf_vectorizer.fit_transform(
                bow_vectors
            )

            # 4. Cosine Similarity
            similarity_matrix = CosineSimilarity.calculate_matrix(
                tfidf_vectors
            )
            # 5. Conclusion and interpretation

            document_pairs = []

            for i in range(len(sentences)):
                for j in range(i + 1, len(sentences)):
                    score = float(similarity_matrix[i][j])

                    document_pairs.append({
                        "document_1": i + 1,
                        "document_2": j + 1,
                        "sentence_1": sentences[i],
                        "sentence_2": sentences[j],
                        "score": score,
                    })

            most_similar = max(
                document_pairs,
                key=lambda pair: pair["score"]
            )

            least_similar = min(
                document_pairs,
                key=lambda pair: pair["score"]
            )

            context["conclusion"] = {
                "most_similar": most_similar,
                "least_similar": least_similar,
            }

            # Store intermediate results for the UI
            context["tokenized_documents"] = list(
                zip(sentences, tokenized_documents)
            )

            context["vocabulary"] = (
                bow_vectorizer.get_feature_names_out()
            )

            context["bow_vectors"] = bow_vectors
            context["tfidf_vectors"] = tfidf_vectors
            context["similarity_matrix"] = similarity_matrix

        except (ValueError, TypeError, RuntimeError) as exc:
            context["error"] = str(exc)

    return render(
        request,
        "dashboard_app/cosine_similarity.html",
        context,
    )
