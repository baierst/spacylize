"""Command-line interface for Spacylize.

This module provides the main CLI application for Spacylize, enabling users
to generate, validate, clean, split, train, and evaluate SpaCy NER datasets
using LLM-powered data generation.
"""

import webbrowser
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import typer
from thinc.util import gpu_is_available

from spacylize.annotator import DataAnnotator
from spacylize.cleaner import DataCleaner
from spacylize.evaluator import MIN_SUPPORT, WEAK_MARGIN, ModelEvaluator
from spacylize.generator import DataGenerator
from spacylize.splitter import DataSplitter
from spacylize.trainer import ModelTrainer, install_model, is_model_available
from spacylize.validator import DataValidator

app = typer.Typer(
    name="spacylize",
    help="""
    Spacylize: LLM-powered data generation and training for SpaCy.
    """,
)


def _print_version(value: bool) -> None:
    """Print the installed version and exit (for --version)."""
    if value:
        typer.echo(f"spacylize {version('spacylize')}")
        raise typer.Exit()


@app.callback()
def main(
    show_version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Show the version and exit.",
            callback=_print_version,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Spacylize: LLM-powered data generation and training for SpaCy."""


@app.command(
    name="generate",
    help="Generate training data using an LLM.",
)
def generate_data(
    llm_config_path: Annotated[
        Path,
        typer.Option(
            "--llm-config-path",
            help="Path to the LLM configuration YAML file.",
        ),
    ],
    prompt_config_path: Annotated[
        Path,
        typer.Option(
            "--prompt-config-path",
            help="Path to the prompt configuration YAML file.",
        ),
    ],
    n_samples: Annotated[
        int,
        typer.Option(
            "--n-samples",
            "-n",
            help="Number of samples to generate.",
        ),
    ] = 10,
    output_path: Annotated[
        Path,
        typer.Option(
            "--output-path",
            "-o",
            help="Path to save the generated SpaCy data (.spacy format).",
        ),
    ] = Path("data/output.spacy"),
    topic_check: Annotated[
        bool,
        typer.Option(
            "--topic-check",
            help="Score each sample against the configured domain with a local "
            "decision model (ollama pull nimble).",
        ),
    ] = False,
    append: Annotated[
        bool,
        typer.Option(
            "--append",
            help="Add the samples to an existing output file instead of "
            "overwriting it.",
        ),
    ] = False,
) -> None:
    """
    Generates training data using an LLM based on a prompt configuration.
    """
    typer.echo("Generating training data...")
    typer.echo(f"  LLM config path: {llm_config_path}")
    typer.echo(f"  Prompt config path: {prompt_config_path}")
    typer.echo(f"  Number of samples: {n_samples}")
    typer.echo(f"  Output path: {output_path}")

    if output_path.exists() and not append:
        typer.confirm(f"Are you sure you want to overwrite {output_path}?", abort=True)
    try:
        generator = DataGenerator(
            llm_config_path=llm_config_path,
            prompt_config_path=prompt_config_path,
            n_samples=n_samples,
            output_path=output_path,
            topic_check=topic_check,
            append=append,
        )
        generator.run()
    except Exception as e:
        typer.echo(f"[Error] {e}")
        raise typer.Exit(code=1)


@app.command(
    name="annotate",
    help="Annotate provided texts with an LLM, e.g. for a reference set.",
)
def annotate_data(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Text file (.txt) with one text per line.",
            exists=True,
            dir_okay=False,
        ),
    ],
    llm_config_path: Annotated[
        Path,
        typer.Option(
            "--llm-config-path",
            help="Path to the LLM configuration YAML file.",
        ),
    ],
    prompt_config_path: Annotated[
        Path,
        typer.Option(
            "--prompt-config-path",
            help="Prompt configuration YAML file with the task and labels.",
        ),
    ],
    output_path: Annotated[
        Path,
        typer.Option(
            "--output-path",
            "-o",
            help="Where to write the annotated data (.spacy).",
        ),
    ] = Path("data/annotated.spacy"),
) -> None:
    """
    Annotates texts with an LLM; check the result before using it.
    """
    if output_path.exists():
        typer.confirm(f"Are you sure you want to overwrite {output_path}?", abort=True)
    try:
        annotator = DataAnnotator(
            llm_config_path, prompt_config_path, input_path, output_path
        )
        annotator.run()
        typer.echo(f"Annotated data: {output_path}")
        for line, reason in annotator.skipped:
            typer.echo(f"Skipped line {line}: {reason}")
        typer.echo("Check the annotations (e.g. with validate) before using them.")
    except Exception as e:
        typer.echo(f"[Error] {e}")
        raise typer.Exit(code=1)


@app.command(
    name="validate",
    help="Validate a SpaCy dataset and produce a quality report.",
)
def validate_dataset(
    dataset: Annotated[
        Path,
        typer.Option(
            "--dataset",
            "-d",
            help="Path to the SpaCy dataset (.spacy) to validate.",
            exists=True,
            file_okay=True,
            dir_okay=False,
        ),
    ],
    output_folder: Annotated[
        Path,
        typer.Option(
            "--output-folder",
            "-o",
            help="Folder where the validation report files will be written.",
            file_okay=False,
            dir_okay=True,
        ),
    ],
    open_dashboard: Annotated[
        bool,
        typer.Option(
            "--open",
            help="Open the HTML dashboard in the browser.",
        ),
    ] = False,
    prompt_config_path: Annotated[
        Path | None,
        typer.Option(
            "--prompt-config",
            "--prompt-config-path",
            help="Prompt configuration YAML used to create the dataset. If given, "
            "the dataset labels and document lengths are checked against it.",
            exists=True,
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
) -> None:
    """
    CLI entry point for validating a SpaCy dataset.
    """
    try:
        validator = DataValidator(
            dataset_path=dataset,
            output_folder=output_folder,
            prompt_config_path=prompt_config_path,
        )
        validator.run()
        if open_dashboard:
            webbrowser.open(validator.html_path.resolve().as_uri())
    except Exception as e:
        typer.echo(f"[Error] {e}")
        raise typer.Exit(code=1)


@app.command(
    name="clean",
    help="Remove the documents selected in the validation report.",
)
def clean(
    dataset: Annotated[
        Path,
        typer.Option(
            "--dataset",
            "-d",
            help="Path to the SpaCy dataset (.spacy).",
            exists=True,
            file_okay=True,
            dir_okay=False,
        ),
    ],
    remove: Annotated[
        str,
        typer.Option(
            "--remove",
            "-r",
            help="Comma-separated document numbers to remove, e.g. 3,7,12 (as in "
            "the report).",
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Where to write the cleaned dataset. Overwrites the dataset if "
            "not given.",
        ),
    ] = None,
) -> None:
    """
    CLI entry point for cleaning a SpaCy dataset.
    """
    if output is None:
        typer.confirm(f"Are you sure you want to overwrite {dataset}?", abort=True)
    try:
        ids = {int(i) for i in remove.split(",") if i.strip()}
        cleaner = DataCleaner(dataset, ids, output)
        cleaner.run()
        typer.echo(f"Removed {cleaner.removed} of {cleaner.total} documents.")
    except Exception as e:
        typer.echo(f"[Error] {e}")
        raise typer.Exit(code=1)


@app.command(
    name="split",
    help="Split a SpaCy dataset into named sets, e.g. train/dev/test.",
)
def split_dataset(
    input_file: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Path to the SpaCy dataset (.spacy).",
            exists=True,
            file_okay=True,
            dir_okay=False,
        ),
    ],
    output_folder: Annotated[
        Path,
        typer.Option(
            "--output-folder",
            "-o",
            help="Folder where the sets are written as <name>.spacy.",
            file_okay=False,
            dir_okay=True,
        ),
    ],
    splits: Annotated[
        list[str] | None,
        typer.Option(
            "--split",
            "-s",
            help="A set as NAME=FRACTION, repeatable, e.g. -s train=0.8 -s dev=0.1 "
            "-s test=0.1. The fractions must sum to 1. Default: train=0.8, dev=0.2.",
        ),
    ] = None,
    seed: Annotated[
        int, typer.Option("--seed", help="Random seed for reproducibility.")
    ] = 42,
) -> None:
    """
    CLI entry point for splitting a SpaCy dataset.
    """
    try:
        fractions = {}
        for item in splits or ["train=0.8", "dev=0.2"]:
            name, sep, fraction = item.partition("=")
            name = name.strip()
            if not sep or not name:
                raise ValueError(f"Invalid split '{item}', expected NAME=FRACTION.")
            if name in fractions:
                raise ValueError(f"Duplicate split name '{name}'.")
            fractions[name] = float(fraction)
        splitter = DataSplitter(input_file, fractions, output_folder, seed)
        for name, path in splitter.run().items():
            typer.echo(f"{name}: {splitter.counts[name]} documents -> {path}")
    except Exception as e:
        typer.echo(f"[Error] {e}")
        raise typer.Exit(code=1)


@app.command(
    name="train",
    help="Train a SpaCy pipeline; the config and a run record are saved with it.",
)
def train_pipeline(
    train_path: Annotated[
        Path,
        typer.Option(
            "--train",
            "-t",
            help="Training data (.spacy).",
            exists=True,
            file_okay=True,
            dir_okay=False,
        ),
    ],
    dev_path: Annotated[
        Path,
        typer.Option(
            "--dev",
            "-d",
            help="Dev data (.spacy), used to pick the best model.",
            exists=True,
            file_okay=True,
            dir_okay=False,
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Folder for the model, its config.cfg and run.json.",
            file_okay=False,
            dir_okay=True,
        ),
    ] = Path("model"),
    config_path: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="spaCy training config (.cfg), e.g. config.cfg of an earlier run. "
            "A default config is generated if not given.",
            exists=True,
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
    base_model: Annotated[
        str | None,
        typer.Option(
            "--base-model",
            "-b",
            help="spaCy model or model path to fine-tune, e.g. en_core_web_sm "
            "(offers to download it if missing). Trains a new pipeline if not "
            "given.",
        ),
    ] = None,
    gpu_id: Annotated[
        int,
        typer.Option(
            "--gpu-id",
            help="GPU to train on, -1 for the CPU. With --transformer, a "
            "GPU is used if available.",
        ),
    ] = -1,
    transformer: Annotated[
        bool,
        typer.Option(
            "--transformer",
            help="Train a transformer model (roberta-base): more accurate on "
            "realistic texts, much slower without a GPU. Needs the transformers "
            "extra.",
        ),
    ] = False,
) -> None:
    """
    CLI entry point for training a SpaCy pipeline.
    """
    if transformer and gpu_id == -1 and gpu_is_available():
        gpu_id = 0
        typer.echo("Training the transformer on the GPU.")
    if base_model and not is_model_available(base_model):
        typer.confirm(
            f"Base model '{base_model}' is not installed. Download it now?",
            abort=True,
        )
        try:
            install_model(base_model)
        except Exception as e:
            typer.echo(f"[Error] {e}")
            raise typer.Exit(code=1)
    if output.exists() and any(output.iterdir()):
        typer.confirm(f"Are you sure you want to overwrite {output}?", abort=True)
    try:
        trainer = ModelTrainer(
            train_path, dev_path, output, config_path, base_model, gpu_id, transformer
        )
        best = trainer.run()
        typer.echo(f"Best model: {best}")
        if trainer.main_score is not None:
            typer.echo(f"Dev score ({trainer.task}): {trainer.main_score:.3f}")
        typer.echo(
            f"Config: {output / 'config.cfg'}, run record: {output / 'run.json'}"
        )
    except Exception as e:
        typer.echo(f"[Error] {e}")
        raise typer.Exit(code=1)


@app.command(
    name="evaluate",
    help="Evaluate a trained SpaCy model.",
)
def evaluate_model(
    model_path: Annotated[
        Path,
        typer.Option(
            "--model",
            "-m",
            help="Trained model, e.g. model/model-best.",
            exists=True,
            file_okay=False,
        ),
    ],
    data_path: Annotated[
        Path,
        typer.Option(
            "--data",
            "-d",
            help="Annotated data to evaluate on (.spacy), ideally a reference "
            "set of realistic texts.",
            exists=True,
            dir_okay=False,
        ),
    ],
    output_folder: Annotated[
        Path,
        typer.Option("--output-folder", "-o", help="Folder for the JSON report."),
    ] = Path("reports"),
) -> None:
    """
    CLI entry point for evaluating a trained SpaCy pipeline.
    """
    try:
        evaluator = ModelEvaluator(model_path, data_path, output_folder)
        report = evaluator.run()
        typer.echo(
            f"{'label':<20}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}"
        )
        support = {**evaluator.support, "overall": sum(evaluator.support.values())}
        rows = {**evaluator.scores["labels"], "overall": evaluator.scores["overall"]}
        for label, s in rows.items():
            typer.echo(
                f"{label:<20}{s['p']:>10.3f}{s['r']:>10.3f}{s['f']:>10.3f}"
                f"{support.get(label, 0):>10}"
            )
        if evaluator.errors:
            typer.echo("\nErrors per label:")
            for label, counts in sorted(evaluator.errors.items()):
                details = ", ".join(f"{n} {kind}" for kind, n in counts.items())
                typer.echo(f"  {label}: {details}")
        if evaluator.weak_labels:
            typer.echo(
                f"\nWeak labels (at least {MIN_SUPPORT} examples, F1 at least "
                f"{WEAK_MARGIN} below overall): {', '.join(evaluator.weak_labels)}"
            )
            typer.echo(
                "Improve their descriptions and examples in the prompt config "
                "(see the errors above), then generate more data and train again."
            )
        typer.echo(f"Report: {report}")
    except Exception as e:
        typer.echo(f"[Error] {e}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
