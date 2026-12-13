import json
from pathlib import Path
from unittest.mock import patch

import pytest
import spacy
from spacy.cli.init_config import init_config
from spacy.tokens import DocBin

from spacylize.trainer import (
    PATIENCE,
    ModelTrainer,
    install_model,
    is_model_available,
    require_transformers,
)

COLORS = ["red", "blue", "green", "black", "white"]


def write_ner_data(path: Path, n: int = 10, label: str = "COLOR") -> Path:
    nlp = spacy.blank("en")
    doc_bin = DocBin()
    for i in range(n):
        color = COLORS[i % len(COLORS)]
        text = f"The phone {i} comes in {color} today."
        doc = nlp.make_doc(text)
        start = text.find(color)
        doc.ents = [doc.char_span(start, start + len(color), label=label)]
        doc_bin.add(doc)
    doc_bin.to_disk(path)
    return path


def write_textcat_data(path: Path, n: int = 10) -> Path:
    nlp = spacy.blank("en")
    doc_bin = DocBin()
    for i in range(n):
        doc = nlp.make_doc("A fast laptop." if i % 2 else "Bake fresh bread.")
        doc.cats = {"TECH": 1.0} if i % 2 else {"FOOD": 1.0}
        doc_bin.add(doc)
    doc_bin.to_disk(path)
    return path


def short_config(tmp_path: Path, task: str) -> Path:
    """A default config that trains only a few steps, to keep tests fast."""
    config = init_config(lang="en", pipeline=[task], optimize="efficiency")
    config["training"]["max_steps"] = 2
    config["training"]["eval_frequency"] = 1
    path = tmp_path / f"{task}.cfg"
    config.to_disk(path)
    return path


def train_ner(tmp_path: Path, name: str = "model", **kwargs: object) -> ModelTrainer:
    tmp_path.mkdir(parents=True, exist_ok=True)
    trainer = ModelTrainer(
        write_ner_data(tmp_path / "train.spacy"),
        write_ner_data(tmp_path / "dev.spacy", n=4),
        tmp_path / name,
        config_path=short_config(tmp_path, "ner"),
        **kwargs,
    )
    trainer.run()
    return trainer


def test_trains_ner_and_saves_config_and_run_record(tmp_path: Path):
    trainer = ModelTrainer(
        write_ner_data(tmp_path / "train.spacy"),
        write_ner_data(tmp_path / "dev.spacy", n=4),
        tmp_path / "model",
        config_path=short_config(tmp_path, "ner"),
    )
    best = trainer.run()

    assert best == tmp_path / "model" / "model-best"
    assert (tmp_path / "model" / "model-last").exists()
    assert trainer.task == "ner"
    assert "ents_f" in trainer.scores
    assert spacy.load(best).get_pipe("ner").labels == ("COLOR",)

    # The saved config points to the data and keeps the seed
    config = spacy.util.load_config(tmp_path / "model" / "config.cfg")
    assert config["paths"]["train"] == str(tmp_path / "train.spacy")
    assert config["paths"]["dev"] == str(tmp_path / "dev.spacy")
    assert config["system"]["seed"] == 0

    record = json.loads((tmp_path / "model" / "run.json").read_text())
    assert record["task"] == "ner"
    assert record["base_model"] is None
    assert record["data"]["train"]["docs"] == 10
    assert record["data"]["dev"]["docs"] == 4
    assert len(record["data"]["train"]["sha256"]) == 64
    assert record["scores"] == trainer.scores
    # Per-label dev scores come from model-best's meta.json
    assert "COLOR" in trainer.dev_scores["labels"]


def test_trains_textcat(tmp_path: Path):
    trainer = ModelTrainer(
        write_textcat_data(tmp_path / "train.spacy"),
        write_textcat_data(tmp_path / "dev.spacy", n=4),
        tmp_path / "model",
        config_path=short_config(tmp_path, "textcat"),
    )
    best = trainer.run()

    assert trainer.task == "textcat"
    assert set(spacy.load(best).get_pipe("textcat").labels) == {"FOOD", "TECH"}


def test_default_config_is_generated(tmp_path: Path):
    trainer = ModelTrainer(
        write_ner_data(tmp_path / "train.spacy"),
        write_ner_data(tmp_path / "dev.spacy", n=4),
        tmp_path / "model",
    )
    trainer.task = "ner"
    config = trainer._build_config(trainer.train_path, trainer.dev_path)

    assert config["nlp"]["pipeline"] == ["tok2vec", "ner"]
    assert config["paths"]["train"] == str(tmp_path / "train.spacy")
    assert config["training"]["patience"] == PATIENCE


def test_fine_tunes_base_model(tmp_path: Path):
    base = train_ner(tmp_path / "base", name="base")
    base_model = str(base.output_path / "model-best")

    data = tmp_path / "new"
    data.mkdir()
    trainer = ModelTrainer(
        write_ner_data(data / "train.spacy", label="SHADE"),
        write_ner_data(data / "dev.spacy", n=4, label="SHADE"),
        data / "model",
        config_path=short_config(data, "ner"),
        base_model=base_model,
    )
    best = trainer.run()

    # The base labels stay, the new ones are added
    assert set(spacy.load(best).get_pipe("ner").labels) == {"COLOR", "SHADE"}
    record = json.loads((data / "model" / "run.json").read_text())
    assert record["base_model"]["name"] == base_model


def test_base_model_without_task_component(tmp_path: Path):
    base_path = tmp_path / "blank"
    spacy.blank("en").to_disk(base_path)
    trainer = ModelTrainer(
        write_ner_data(tmp_path / "train.spacy"),
        write_ner_data(tmp_path / "dev.spacy", n=4),
        tmp_path / "model",
        base_model=str(base_path),
    )

    with pytest.raises(ValueError, match="has no 'ner' component"):
        trainer.run()


def test_train_and_dev_tasks_must_match(tmp_path: Path):
    trainer = ModelTrainer(
        write_ner_data(tmp_path / "train.spacy"),
        write_textcat_data(tmp_path / "dev.spacy"),
        tmp_path / "model",
    )

    with pytest.raises(ValueError, match="dev data is textcat"):
        trainer.run()


def test_is_model_available(tmp_path: Path):
    assert is_model_available(str(tmp_path))
    assert not is_model_available("no_such_spacy_model")


def test_install_model_installs_matching_wheel():
    with (
        patch("spacylize.trainer.get_latest_version", return_value="3.8.0"),
        patch("spacylize.trainer.subprocess.run") as mock_run,
    ):
        install_model("en_core_web_sm")

    cmd = mock_run.call_args.args[0]
    assert cmd[-1].endswith(
        "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
    )
    assert "install" in cmd


def test_rerun_with_saved_config(tmp_path: Path):
    first = train_ner(tmp_path)
    saved = first.output_path / "config.cfg"

    second = ModelTrainer(
        first.train_path,
        first.dev_path,
        tmp_path / "rerun",
        config_path=saved,
    )
    second.run()

    assert (tmp_path / "rerun" / "config.cfg").read_text() == saved.read_text()


def test_trains_on_txt_data(tmp_path: Path):
    lines = [
        f"The phone {i} comes in [{c}](COLOR) today." for i, c in enumerate(COLORS)
    ]
    (tmp_path / "train.txt").write_text("\n".join(lines * 2))
    (tmp_path / "dev.txt").write_text("\n".join(lines[:2]))

    trainer = ModelTrainer(
        tmp_path / "train.txt",
        tmp_path / "dev.txt",
        tmp_path / "model",
        config_path=short_config(tmp_path, "ner"),
    )
    trainer.run()

    # The text files are converted for spaCy's trainer, next to the model
    config = spacy.util.load_config(tmp_path / "model" / "config.cfg")
    assert config["paths"]["train"] == str(tmp_path / "model" / "data" / "train.spacy")
    record = json.loads((tmp_path / "model" / "run.json").read_text())
    assert record["data"]["train"]["path"] == str(tmp_path / "train.txt")
    assert record["data"]["train"]["docs"] == 10


def transformer_trainer(tmp_path: Path) -> ModelTrainer:
    trainer = ModelTrainer(
        write_ner_data(tmp_path / "train.spacy"),
        write_ner_data(tmp_path / "dev.spacy", n=4),
        tmp_path / "model",
        transformer=True,
    )
    trainer.task = "ner"
    return trainer


def test_transformer_requests_spacys_transformer_config(tmp_path: Path):
    trainer = transformer_trainer(tmp_path)
    config = init_config(lang="en", pipeline=["ner"], optimize="efficiency")

    with (
        patch("spacylize.trainer.require_transformers") as mock_require,
        patch("spacylize.trainer.init_config", return_value=config) as mock_init,
    ):
        trainer._build_config(trainer.train_path, trainer.dev_path)

    mock_require.assert_called_once()
    mock_init.assert_called_once_with(
        lang="en", pipeline=["ner"], optimize="accuracy", gpu=True
    )
    assert config["training"]["patience"] == PATIENCE


def test_transformer_config(tmp_path: Path):
    pytest.importorskip("spacy_transformers")
    trainer = transformer_trainer(tmp_path)

    config = trainer._build_config(trainer.train_path, trainer.dev_path)

    assert config["nlp"]["pipeline"] == ["transformer", "ner"]
    assert config["components"]["transformer"]["model"]["name"] == "roberta-base"


def test_transformer_needs_spacy_transformers():
    with (
        patch("spacylize.trainer.importlib.util.find_spec", return_value=None),
        pytest.raises(RuntimeError, match=r"spacylize\[transformers\]"),
    ):
        require_transformers()


def test_transformer_cannot_be_combined_with_a_base_model(tmp_path: Path):
    with pytest.raises(ValueError, match="cannot be combined"):
        ModelTrainer(
            "train.spacy", "dev.spacy", tmp_path, base_model="x", transformer=True
        )
