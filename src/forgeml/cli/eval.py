"""forge eval — model evaluation and benchmarking commands."""

from __future__ import annotations

from pathlib import Path

import typer

from forgeml.cli import callbacks
from forgeml.cli._error_handler import handle_errors
from forgeml.cli.console import json_output

eval_app = typer.Typer(
    name="eval",
    help="Evaluate and benchmark models.",
    no_args_is_help=True,
)


@eval_app.command("llm")
@handle_errors
def eval_llm(
    model: str | None = typer.Option(  # noqa: UP007
        None,
        "--model",
        "-m",
        help="Path to HuggingFace model directory or model name.",
    ),
    tasks: str = typer.Option(
        "",
        "--tasks",
        "-t",
        help="Comma-separated benchmark tasks (e.g. arc_challenge,hellaswag).",
    ),
    num_fewshot: int = typer.Option(
        0,
        "--num-fewshot",
        "-n",
        help="Number of few-shot examples.",
    ),
    batch_size: str = typer.Option(
        "1",
        "--batch-size",
        "-b",
        help="Batch size for evaluation (integer or 'auto').",
    ),
    limit: int | None = typer.Option(  # noqa: UP007
        None,
        "--limit",
        "-l",
        help="Max samples per task (useful for quick testing).",
    ),
    list_tasks: bool = typer.Option(
        False,
        "--list-tasks",
        help="List available lm-eval benchmark tasks and exit.",
    ),
    output: Path | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Save results as JSON to this file path.",
    ),
) -> None:
    """Evaluate a HuggingFace model using lm-eval-harness benchmarks.

    Requires the lm-eval package: pip install lm-eval
    """
    from forgeml.cli.console import console, error, info, success

    if list_tasks:
        from forgeml.evaluation.lm_eval import POPULAR_BENCHMARKS, list_available_tasks

        console.print("[bold]Popular benchmarks:[/bold]")
        console.print("  " + "  ".join(POPULAR_BENCHMARKS))
        console.print()

        groups = list_available_tasks()
        console.print("[bold]All task groups (use group name directly, e.g. --tasks mmlu):[/bold]")
        for group_name, subtasks in groups.items():
            count = len(subtasks)
            if count > 1:
                console.print(f"  {group_name:<25}({count} subtasks)")
            elif count == 1:
                console.print(f"  {group_name:<25}(1 task)")
            else:
                console.print(f"  {group_name}")
        return

    if not model:
        error("--model is required for evaluation. Use --list-tasks to browse benchmarks.")
        raise typer.Exit(code=2)

    if not tasks:
        error("No tasks specified. Use --tasks or --list-tasks to see available benchmarks.")
        raise typer.Exit(code=2)

    task_list = [t.strip() for t in tasks.split(",") if t.strip()]

    # Parse batch_size — supports "auto" or integer
    bs: int | str
    if batch_size == "auto":
        bs = "auto"
    else:
        try:
            bs = int(batch_size)
        except ValueError:
            error(f"Invalid batch size: '{batch_size}'. Must be an integer or 'auto'.")
            raise typer.Exit(code=2) from None

    info(f"Model: {model}")
    info(f"Tasks: {', '.join(task_list)}")
    info(f"Few-shot: {num_fewshot}")
    if limit:
        info(f"Limit: {limit} samples/task")
    console.print()

    from forgeml.evaluation.lm_eval import LMEvalEvaluator
    from forgeml.exceptions import EvaluationError
    from forgeml.utils.progress import rich_model_loading

    evaluator = LMEvalEvaluator()

    try:
        with rich_model_loading("Running lm-eval benchmarks"):
            result = evaluator.evaluate(
                model,
                tasks=task_list,
                num_fewshot=num_fewshot,
                batch_size=bs,
                limit=limit,
            )
    except EvaluationError as exc:
        error(str(exc))
        raise typer.Exit(code=7) from None

    console.print()
    table = evaluator.format_results(result)
    console.print(table)
    console.print()
    success(f"Evaluation completed in {result.duration_seconds:.1f}s")

    # JSON output for agent consumption
    if callbacks.json_mode:
        json_output(result.to_dict())

    if output:
        import json

        output.write_text(json.dumps(result.to_dict(), indent=2, default=str))
        console.print(f"Results saved to {output}")


@eval_app.command("gguf-perplexity")
@handle_errors
def eval_gguf_perplexity(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to GGUF model file.",
    ),
    dataset: str | None = typer.Option(  # noqa: UP007
        None,
        "--dataset",
        "-d",
        help="Path to text file for perplexity evaluation.",
    ),
    context_size: int = typer.Option(
        512,
        "--context-size",
        "-c",
        help="Context window size for evaluation.",
    ),
    output: Path | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Save results as JSON to this file path.",
    ),
) -> None:
    """Measure perplexity of a GGUF model using llama-perplexity.

    Requires llama.cpp binaries to be installed.
    """
    from forgeml.cli.console import console, error, info, success
    from forgeml.exceptions import EvaluationError

    model_path = Path(model).resolve()
    if not model_path.exists():
        error(f"Model file not found: {model_path}")
        raise typer.Exit(code=6)

    info(f"Model: {model_path}")
    if dataset:
        info(f"Dataset: {dataset}")
    info(f"Context size: {context_size}")
    console.print()

    from forgeml.evaluation.perplexity import GGUFPerplexityEvaluator

    evaluator = GGUFPerplexityEvaluator()

    try:
        with console.status("[cyan]Running perplexity evaluation...[/cyan]"):
            result = evaluator.evaluate(
                str(model_path),
                dataset_path=dataset,
                context_size=context_size,
            )
    except EvaluationError as exc:
        error(str(exc))
        raise typer.Exit(code=7) from None

    console.print()
    table = evaluator.format_results(result)
    console.print(table)
    console.print()
    success(f"Perplexity evaluation completed in {result.duration_seconds:.1f}s")

    if output:
        import json

        output.write_text(json.dumps(result.to_dict(), indent=2, default=str))
        console.print(f"Results saved to {output}")


@eval_app.command("gguf-compare")
@handle_errors
def eval_gguf_compare(
    models: list[str] = typer.Option(
        ...,
        "--models",
        "-m",
        help="Paths to GGUF model files to compare (specify multiple times).",
    ),
    dataset: str | None = typer.Option(  # noqa: UP007
        None,
        "--dataset",
        "-d",
        help="Path to text file for perplexity evaluation.",
    ),
    context_size: int = typer.Option(
        512,
        "--context-size",
        "-c",
        help="Context window size for evaluation.",
    ),
) -> None:
    """Compare perplexity across multiple GGUF model files.

    Useful for comparing different quantization levels of the same model.
    Produces a Rich table with model name, file size, perplexity, and tokens/sec.
    """
    from forgeml.cli.console import console, error, info, success
    from forgeml.exceptions import EvaluationError

    if len(models) < 2:
        error("At least 2 models are required for comparison. Use --models multiple times.")
        raise typer.Exit(code=2)

    info(f"Comparing {len(models)} models:")
    for m in models:
        info(f"  {m}")
    if dataset:
        info(f"Dataset: {dataset}")
    console.print()

    from forgeml.evaluation.perplexity import compare_models

    try:
        with console.status("[cyan]Running perplexity comparison...[/cyan]"):
            table = compare_models(
                models,
                dataset_path=dataset,
                context_size=context_size,
            )
    except EvaluationError as exc:
        error(str(exc))
        raise typer.Exit(code=7) from None

    console.print()
    console.print(table)
    console.print()
    success("Comparison complete.")


@eval_app.command("audio")
@handle_errors
def eval_audio(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to trained audio model directory.",
    ),
    dataset: str | None = typer.Option(  # noqa: UP007
        None,
        "--dataset",
        "-d",
        help="Path to audio dataset or HuggingFace dataset name.",
    ),
    metric: str = typer.Option(
        "wer",
        "--metric",
        help="Evaluation metric: wer (Word Error Rate) or cer (Character Error Rate).",
    ),
    max_samples: int | None = typer.Option(  # noqa: UP007
        None,
        "--max-samples",
        "-n",
        help="Maximum number of samples to evaluate.",
    ),
    output: Path | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Save results as JSON to this file path.",
    ),
) -> None:
    """Evaluate an audio ASR model using WER/CER metrics.

    Requires the trained model directory and a test dataset with reference
    transcriptions.
    """
    from forgeml.cli.console import console, error, info, success

    model_path = Path(model).resolve()
    if not model_path.exists():
        error(f"Model path does not exist: {model_path}")
        raise typer.Exit(code=9)

    if metric not in ("wer", "cer"):
        error(f"Invalid metric: '{metric}'. Must be 'wer' or 'cer'.")
        raise typer.Exit(code=2)

    info(f"Model: {model_path}")
    info(f"Metric: {metric.upper()}")
    if dataset:
        info(f"Dataset: {dataset}")
    if max_samples:
        info(f"Max samples: {max_samples}")
    console.print()

    from forgeml.evaluation.audio_eval import compute_cer, compute_wer

    # For now, provide a placeholder evaluation that uses the model's
    # transcribe capability with reference data
    try:
        # Try to load a simple test dataset
        references: list[str] = []
        hypotheses: list[str] = []

        if dataset:
            # Load test data with references
            from forgeml.data.audio_loader import AudioLoader

            loader = AudioLoader()
            test_data = loader.load_audio_data(
                path=dataset if Path(dataset).exists() else None,
                dataset_name=dataset if not Path(dataset).exists() else None,
                max_samples=max_samples,
            )

            references = test_data.get("transcriptions", [])

            # Transcribe each audio sample
            from forgeml.backends.whisper import WhisperBackend

            backend = WhisperBackend()
            info("Transcribing audio samples...")

            import tempfile

            for i, audio in enumerate(test_data.get("audio", [])):
                if max_samples and i >= max_samples:
                    break
                # Save audio to temp file for transcription
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    import soundfile as sf

                    sr = test_data.get("sample_rates", [16000])[0]
                    sf.write(tmp.name, audio, sr)
                    hyp = backend.transcribe(str(model_path), tmp.name)
                    hypotheses.append(hyp)

        if references and hypotheses:
            if metric == "wer":
                score = compute_wer(references, hypotheses)
            else:
                score = compute_cer(references, hypotheses)

            console.print()
            info(f"{metric.upper()}: {score:.4f} ({score * 100:.2f}%)")
            info(f"Evaluated on {len(references)} samples")
            console.print()
            success("Audio evaluation complete.")

            if output:
                import json

                from forgeml.evaluation.results import EvalResult

                audio_result = EvalResult(
                    task_name=f"audio-{metric}",
                    metrics={metric: score},
                    model_path=str(model_path),
                )
                output.write_text(json.dumps(audio_result.to_dict(), indent=2, default=str))
                console.print(f"Results saved to {output}")
        else:
            info("No reference transcriptions available for evaluation.")
            info("Provide a dataset with transcriptions using --dataset.")

    except Exception as exc:
        error(f"Audio evaluation failed: {exc}")
        raise typer.Exit(code=7) from None


@eval_app.command("ml")
@handle_errors
def eval_ml(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to trained ML model file (joblib, json, cbm, txt).",
    ),
    test_data: str | None = typer.Option(  # noqa: UP007
        None,
        "--test-data",
        "-d",
        help="Path to test data CSV/Parquet file for evaluation.",
    ),
    target_column: str = typer.Option(
        "target",
        "--target",
        "-t",
        help="Name of the target column in test data.",
    ),
    output: Path | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Save results as JSON to this file path.",
    ),
) -> None:
    """Evaluate a trained classical ML model on test data.

    Shows classification metrics (accuracy, F1, AUC) or regression metrics
    (RMSE, MAE, R2) depending on the model type.
    """
    from forgeml.cli.console import console, error, info, success

    model_path = Path(model).resolve()
    if not model_path.exists():
        error(f"Model file not found: {model_path}")
        raise typer.Exit(code=6)

    info(f"Model: {model_path}")

    # Load model metadata
    import json

    meta_path = model_path.parent / "model_meta.json"
    problem_type = "classification"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        problem_type = meta.get("problem_type", "classification")
        info(f"Algorithm: {meta.get('algorithm', 'unknown')}")
        info(f"Problem type: {problem_type}")
    console.print()

    if not test_data:
        info("No test data specified. Use --test-data to provide evaluation data.")
        return

    try:
        from forgeml.data.tabular_loader import TabularLoader
        from forgeml.evaluation.ml_eval import evaluate_classification, evaluate_regression

        loader = TabularLoader()
        data = loader.load_tabular_data(
            path=test_data,
            target_column=target_column,
            val_split=0.0,
            test_split=0.0,
        )

        X = data["X_train"]  # noqa: N806
        y_true = data["y_train"]

        # Load model and predict
        suffix = model_path.suffix.lower()
        if suffix == ".joblib":
            import joblib

            ml_model = joblib.load(str(model_path))
            y_pred = ml_model.predict(X)
        elif suffix == ".json":
            # Could be XGBoost or Prophet
            algorithm = meta.get("algorithm", "xgboost") if meta_path.exists() else "xgboost"
            if algorithm == "prophet":
                info("Prophet models cannot be evaluated with tabular test data.")
                info("Use time series specific evaluation tools.")
                return
            import xgboost as xgb

            if problem_type == "classification":
                ml_model = xgb.XGBClassifier()
            else:
                ml_model = xgb.XGBRegressor()
            ml_model.load_model(str(model_path))
            y_pred = ml_model.predict(X)
        elif suffix == ".cbm":
            from catboost import CatBoostClassifier, CatBoostRegressor

            if problem_type == "classification":
                ml_model = CatBoostClassifier()
            else:
                ml_model = CatBoostRegressor()
            ml_model.load_model(str(model_path))
            y_pred = ml_model.predict(X)
        elif suffix == ".txt":
            import joblib

            joblib_path = model_path.parent / "model.joblib"
            if joblib_path.exists():
                ml_model = joblib.load(str(joblib_path))
                y_pred = ml_model.predict(X)
            else:
                error("Cannot load LightGBM model without joblib companion file.")
                raise typer.Exit(code=6)
        else:
            error(f"Unsupported model format: {suffix}")
            raise typer.Exit(code=6)

        # Evaluate
        console.print()
        if problem_type == "classification":
            metrics = evaluate_classification(y_true, y_pred)
            info("Classification Metrics:")
            for k, v in metrics.items():
                info(f"  {k}: {v:.4f}")
        else:
            metrics = evaluate_regression(y_true, y_pred)
            info("Regression Metrics:")
            for k, v in metrics.items():
                info(f"  {k}: {v:.4f}")

        console.print()
        success(f"Evaluation completed on {len(y_true)} samples.")

        if output:
            import json as json_mod

            from forgeml.evaluation.results import EvalResult

            ml_result = EvalResult(
                task_name=f"ml-{problem_type}",
                metrics={k: float(v) for k, v in metrics.items()},
                model_path=str(model_path),
            )
            output.write_text(json_mod.dumps(ml_result.to_dict(), indent=2, default=str))
            console.print(f"Results saved to {output}")

    except Exception as exc:
        error(f"ML evaluation failed: {exc}")
        raise typer.Exit(code=7) from None


@eval_app.command("gguf-benchmark")
@handle_errors
def eval_gguf_benchmark(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to GGUF model file.",
    ),
) -> None:
    """Run llama-bench on a GGUF model for performance benchmarking.

    Measures prompt processing and token generation speeds.
    Requires llama.cpp binaries to be installed.
    """
    from forgeml.cli.console import console, error, info, success
    from forgeml.exceptions import EvaluationError

    model_path = Path(model).resolve()
    if not model_path.exists():
        error(f"Model file not found: {model_path}")
        raise typer.Exit(code=6)

    info(f"Model: {model_path}")
    console.print()

    from forgeml.evaluation.perplexity import run_benchmark

    try:
        with console.status("[cyan]Running llama-bench...[/cyan]"):
            output = run_benchmark(str(model_path))
    except EvaluationError as exc:
        error(str(exc))
        raise typer.Exit(code=7) from None

    console.print()
    console.print("[bold]Benchmark Results:[/bold]")
    console.print()
    console.print(output)
    console.print()
    success("Benchmark complete.")
