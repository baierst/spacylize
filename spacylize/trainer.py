"""Model training module.

Trains a spaCy pipeline with spaCy's own config system and trainer. Every run
saves the full config and a run record next to the model, so it can be
reproduced or tuned.
"""

import hashlib
import importlib
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urljoin

import spacy
from spacy import about
from spacy.cli.download import get_latest_version, get_model_filename
from spacy.cli.init_config import init_config
from spacy.cli.train import train
from spacy.tokens import Doc
from thinc.api import Config

from spacylize.analysis import detect_task
from spacylize.data import load_docs, save_docs
from spacylize.evaluator import label_scores

# The main score of each task in spaCy's evaluation
MAIN_SCORE = {"ner": "ents_f", "textcat": "cats_score"}

# Package for transformer models, installed with the "transformers" extra
TRANSFORMERS_PACKAGE = "spacy_transformers"

# Early stopping of the generated default config: steps without a better dev
# score. Synthetic dev data is easy, so longer training rarely helps.
PATIENCE = 800


class ModelTrainer:
    """Train a spaCy pipeline for the task of the training data.

    The output folder holds ``config.cfg`` (the full config used), ``run.json``
    (versions, data hashes and scores), and spaCy's ``model-best`` and
    ``model-last``. Pass the saved ``config.cfg`` back with ``config_path`` to
    rerun or tune a training.

    Attributes:
        task: The detected task, 'ner' or 'textcat', filled by :meth:`run`.
        scores: Scores of the best model on the dev set, filled by :meth:`run`.
    """

    def __init__(
        self,
        train_path: Path | str,
        dev_path: Path | str,
        output_path: Path | str,
        config_path: Path | str | None = None,
        base_model: str | None = None,
        gpu_id: int = -1,
        transformer: bool = False,
    ) -> None:
        """Initialize the ModelTrainer.

        The task ('ner' or 'textcat') is detected from the training data.

        Args:
            train_path: Training data (.spacy or .txt).
            dev_path: Dev data (.spacy or .txt), used to pick the best model.
            output_path: Folder for the model, config and run record.
            config_path: spaCy training config (.cfg). A default config for the
                task is generated if None.
            base_model: Installed spaCy model name or model path to fine-tune.
                Trains a new pipeline if None.
            gpu_id: GPU to train on, -1 for the CPU.
            transformer: Train a transformer model (roberta-base) instead of the
                small default model: more accurate, much slower without a GPU.

        Raises:
            ValueError: If transformer is combined with a config or base model.
        """
        if transformer and (config_path or base_model):
            raise ValueError(
                "A transformer model is trained from a generated config; "
                "it cannot be combined with a config or base model."
            )
        self.train_path = Path(train_path)
        self.dev_path = Path(dev_path)
        self.output_path = Path(output_path)
        self.config_path = Path(config_path) if config_path else None
        self.base_model = base_model
        self.gpu_id = gpu_id
        self.transformer = transformer
        self.task = ""
        self.scores: dict = {}
        self._base_version: str | None = None

    def run(self) -> Path:
        """Train the pipeline and write the config and run record.

        Returns:
            Path: Path of the best model.

        Raises:
            ValueError: If the task cannot be detected, train and dev data have
                different tasks, or the base model has no component for the task.
        """
        train_docs = load_docs(self.train_path)
        dev_docs = load_docs(self.dev_path)
        self.task = detect_task(train_docs)
        dev_task = detect_task(dev_docs)
        if dev_task != self.task:
            raise ValueError(f"Train data is {self.task} but dev data is {dev_task}.")

        self.output_path.mkdir(parents=True, exist_ok=True)
        config = self._build_config(
            self._as_spacy(self.train_path, train_docs, "train"),
            self._as_spacy(self.dev_path, dev_docs, "dev"),
        )
        config_file = self.output_path / "config.cfg"
        config.to_disk(config_file)

        train(config_file, self.output_path, use_gpu=self.gpu_id)

        best = self.output_path / "model-best"
        meta = json.loads((best / "meta.json").read_text(encoding="utf8"))
        self.scores = meta.get("performance", {})
        self._write_run_record(len(train_docs), len(dev_docs))
        return best

    @property
    def main_score(self) -> float | None:
        """The main dev score of the best model (F-score for NER, macro F for textcat)."""
        return self.scores.get(MAIN_SCORE.get(self.task, ""))

    @property
    def dev_scores(self) -> dict | None:
        """Overall and per-label dev scores of the best model.

        None if the config's ``score_weights`` leave out the per-label scores.
        """
        try:
            return label_scores(self.scores, self.task)
        except KeyError:
            return None

    def _as_spacy(self, path: Path, docs: list[Doc], name: str) -> Path:
        """The data as a .spacy file for spaCy's trainer; a .txt file is converted.

        The converted file is saved in the output folder as ``data/<name>.spacy``.
        """
        if path.suffix != ".txt":
            return path
        return save_docs(docs, self.output_path / "data" / f"{name}.spacy")

    def _build_config(self, train_path: Path, dev_path: Path) -> Config:
        """Load or generate the config, add the base model and the data paths."""
        if self.config_path:
            config = spacy.util.load_config(self.config_path, interpolate=False)
        elif self.transformer:
            require_transformers()
            config = init_config(
                lang="en", pipeline=[self.task], optimize="accuracy", gpu=True
            )
            config["training"]["patience"] = PATIENCE
        else:
            config = init_config(lang="en", pipeline=[self.task], optimize="efficiency")
            config["training"]["patience"] = PATIENCE

        if self.base_model:
            base = spacy.load(self.base_model)
            if self.task not in base.pipe_names:
                raise ValueError(
                    f"Base model '{self.base_model}' has no '{self.task}' component "
                    f"(it has: {', '.join(base.pipe_names) or 'none'})."
                )
            self._base_version = base.meta.get("version")
            config["nlp"]["lang"] = base.lang
            config["components"][self.task] = {"source": self.base_model}
            # Source the shared tok2vec too if the component listens to it
            if "tok2vec" in base.pipe_names and self.task in getattr(
                base.get_pipe("tok2vec"), "listening_components", []
            ):
                config["components"]["tok2vec"] = {"source": self.base_model}
                config["nlp"]["pipeline"] = ["tok2vec", self.task]
            else:
                config["components"].pop("tok2vec", None)
                config["nlp"]["pipeline"] = [self.task]
            if base.vocab.vectors.shape[0]:
                config["initialize"]["vectors"] = self.base_model

        config["paths"]["train"] = str(train_path)
        config["paths"]["dev"] = str(dev_path)
        return config

    def _write_run_record(self, n_train: int, n_dev: int) -> None:
        """Write run.json with everything needed to reproduce the run."""
        record = {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "task": self.task,
            "versions": {
                "spacylize": version("spacylize"),
                "spacy": spacy.__version__,
                "python": platform.python_version(),
            },
            "base_model": (
                {"name": self.base_model, "version": self._base_version}
                if self.base_model
                else None
            ),
            "data": {
                "train": _file_record(self.train_path, n_train),
                "dev": _file_record(self.dev_path, n_dev),
            },
            "gpu_id": self.gpu_id,
            "config": "config.cfg",
            "scores": self.scores,
        }
        (self.output_path / "run.json").write_text(
            json.dumps(record, indent=2), encoding="utf8"
        )


def require_transformers() -> None:
    """Raise a helpful error if the package for transformer models is missing.

    Raises:
        RuntimeError: If spacy-transformers is not installed.
    """
    if importlib.util.find_spec(TRANSFORMERS_PACKAGE) is None:
        raise RuntimeError(
            "Transformer models need spacy-transformers: pip install "
            "'spacylize[transformers]' (or uv sync --extra transformers)."
        )


def is_model_available(name: str) -> bool:
    """Whether ``name`` is an installed spaCy model package or a model folder."""
    return Path(name).exists() or spacy.util.is_package(name)


def install_model(name: str) -> None:
    """Download and install the spaCy model package that fits the installed spaCy.

    Uses pip if available, else uv (environments created by uv have no pip).
    """
    filename = get_model_filename(name, get_latest_version(name))
    url = urljoin(about.__download_url__ + "/", filename)
    if importlib.util.find_spec("pip"):
        installer = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        installer = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError(f"Cannot install '{name}': neither pip nor uv is available.")
    subprocess.run([*installer, url], check=True)
    importlib.invalidate_caches()


def _file_record(path: Path, n_docs: int) -> dict:
    """Path, SHA-256 and number of documents of a data file."""
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "docs": n_docs,
    }
