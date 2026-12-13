import json
from pathlib import Path

import spacy
from spacy.tokens import Doc
from spacy.training import Example
from test_trainer import short_config, train_ner, write_ner_data, write_textcat_data

from spacylize.evaluator import ModelEvaluator, ner_errors, weak_labels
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


def test_weak_labels_need_support_and_a_clear_gap():
    scores = {
        "overall": {"p": 0.8, "r": 0.8, "f": 0.8},
        "labels": {
            "BRAND": {"p": 0.9, "r": 0.9, "f": 0.9},
            "MODEL": {"p": 0.6, "r": 0.6, "f": 0.6},
            "COLOR": {"p": 0.7, "r": 0.7, "f": 0.7},
            "SIZE": {"p": 0.75, "r": 0.75, "f": 0.75},
            "MATERIAL": {"p": 0.2, "r": 0.2, "f": 0.2},
        },
    }
    support = {"BRAND": 30, "MODEL": 30, "COLOR": 30, "SIZE": 30, "MATERIAL": 3}

    # SIZE is too close to overall, MATERIAL has too few examples
    assert weak_labels(scores, support) == ["MODEL", "COLOR"]


def test_counts_ner_errors_per_label_and_type():
    nlp = spacy.blank("en")

    def doc(text: str, ents: list[tuple[str, str]]) -> Doc:
        d = nlp.make_doc(text)
        spans = []
        for part, label in ents:
            start = text.index(part)
            spans.append(d.char_span(start, start + len(part), label=label))
        d.ents = spans
        return d

    text = "Sony WH-1000XM5 headphones in Black with case"
    reference = doc(
        text,
        [
            ("Sony", "BRAND"),
            ("WH-1000XM5", "MODEL"),
            ("headphones", "TYPE"),
            ("Black", "COLOR"),
        ],
    )
    predicted = doc(
        text,
        [
            ("Sony", "BRAND"),
            ("WH-1000XM5 headphones", "MODEL"),
            ("Black", "TYPE"),
            ("case", "TYPE"),
        ],
    )

    errors = ner_errors([Example(predicted, reference)])

    assert errors == {
        "MODEL": {"boundary": 1},
        "TYPE": {"wrong_label": 1, "spurious": 1},
        "COLOR": {"wrong_label": 1},
    }


def test_evaluates_a_txt_reference_set(tmp_path: Path):
    trainer = train_ner(tmp_path)
    reference = tmp_path / "reference.txt"
    reference.write_text("# reference\nThe phone 1 comes in [red](COLOR) today.\n")

    evaluator = ModelEvaluator(
        trainer.output_path / "model-best", reference, tmp_path / "reports"
    )
    report = json.loads(evaluator.run().read_text())

    assert evaluator.support == {"COLOR": 1}
    assert report["support"] == {"COLOR": 1}
    # One example is too few for a weak label
    assert report["weak_labels"] == []
