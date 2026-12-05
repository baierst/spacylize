import json
from pathlib import Path

from test_trainer import short_config, train_ner, write_ner_data, write_textcat_data

from spacylize.evaluator import ModelEvaluator
from spacylize.trainer import ModelTrainer


def test_evaluates_ner(tmp_path: Path):
    model = train_ner(tmp_path).output_path / "model-best"
    test = write_ner_data(tmp_path / "test.spacy", n=5)

    evaluator = ModelEvaluator(model, test, tmp_path / "reports")
    report_path = evaluator.run()

    assert report_path == tmp_path / "reports" / "test_eval.json"
    assert evaluator.task == "ner"
    assert set(evaluator.scores["overall"]) == {"p", "r", "f"}

    report = json.loads(report_path.read_text())
    assert report["docs"] == 5
    assert report["task"] == "ner"
    assert report["overall"] == evaluator.scores["overall"]


def test_evaluates_textcat(tmp_path: Path):
    trainer = ModelTrainer(
        write_textcat_data(tmp_path / "train.spacy"),
        write_textcat_data(tmp_path / "dev.spacy", n=4),
        tmp_path / "model",
        config_path=short_config(tmp_path, "textcat"),
    )
    model = trainer.run()
    test = write_textcat_data(tmp_path / "test.spacy", n=4)

    evaluator = ModelEvaluator(model, test, tmp_path / "reports")
    evaluator.run()

    assert evaluator.task == "textcat"
    assert set(evaluator.scores["labels"]) == {"FOOD", "TECH"}
