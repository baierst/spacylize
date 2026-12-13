from pathlib import Path
from unittest.mock import patch

import pytest

from spacylize.annotator import DataAnnotator
from spacylize.data import load_docs
from spacylize.prompt_config import NERStructuredConfig, TextCatStructuredConfig

NER_CONFIG = NERStructuredConfig(
    entities=["BRAND", {"name": "MODEL", "description": "model without brand"}],
    domain="phones",
    tone="casual",
    length="1 sentence",
)
TEXTCAT_CONFIG = TextCatStructuredConfig(
    categories=[
        {"name": "TECH", "description": "devices"},
        {"name": "FOOD", "description": "groceries"},
    ],
    domain="products",
    tone="casual",
    length="1 sentence",
)


def annotate(tmp_path: Path, config, texts: list[str], answers: list, output: str):
    """Annotate texts with a mocked LLM; returns the annotator and its LLM mock."""
    input_path = tmp_path / "texts.txt"
    input_path.write_text("# a comment\n" + "\n".join(texts) + "\n")
    with (
        patch("spacylize.annotator.load_llm_config"),
        patch("spacylize.annotator.load_structured_config", return_value=config),
        patch("spacylize.annotator.LLMClient") as client_cls,
    ):
        client_cls.return_value.generate.side_effect = answers
        annotator = DataAnnotator(
            Path("llm.yaml"), Path("prompt.yaml"), input_path, tmp_path / output
        )
        annotator.run()
    return annotator, client_cls.return_value


def test_annotates_ner_and_marks_changed_texts(tmp_path: Path):
    annotator, llm = annotate(
        tmp_path,
        NER_CONFIG,
        ["Apple iPhone 15 in blue", "Sony Xperia 1"],
        [
            "[Apple](BRAND) [iPhone 15](MODEL) in [blue](COLOR)",
            "[Sony](BRAND) [Xperia 1 V](MODEL)",  # the LLM changed the text
        ],
        "ref.txt",
    )

    # The prompt has the label descriptions and the text, the comment is skipped
    prompt = llm.generate.call_args_list[0].args[0]
    assert "- MODEL: model without brand" in prompt
    assert "Apple iPhone 15 in blue" in prompt
    assert llm.generate.call_count == 2

    # Unconfigured labels are dropped, a changed text is kept to annotate by hand
    assert (tmp_path / "ref.txt").read_text().splitlines() == [
        "[Apple](BRAND) [iPhone 15](MODEL) in blue",
        "# CHECK: annotate by hand (the LLM changed the text)",
        "Sony Xperia 1",
    ]
    assert annotator.to_check == [2]
    assert len(load_docs(tmp_path / "ref.txt")) == 2


def test_annotates_textcat_and_comments_out_unknown_categories(tmp_path: Path):
    annotator, _ = annotate(
        tmp_path,
        TEXTCAT_CONFIG,
        ["A fast laptop.", "Fresh bread.", "A red shirt."],
        ["tech", "FOOD.", "CLOTHING"],
        "ref.txt",
    )

    assert (tmp_path / "ref.txt").read_text().splitlines() == [
        "A fast laptop.\tTECH",
        "Fresh bread.\tFOOD",
        "# CHECK: annotate by hand (unknown category 'CLOTHING')",
        "# A red shirt.\t<CATEGORY>",
    ]
    assert annotator.to_check == [3]
    docs = load_docs(tmp_path / "ref.txt")
    assert [doc.cats for doc in docs] == [
        {"FOOD": 0.0, "TECH": 1.0},
        {"FOOD": 1.0, "TECH": 0.0},
    ]


def test_failed_calls_are_marked_and_three_in_a_row_abort(tmp_path: Path):
    with pytest.raises(RuntimeError):
        annotate(
            tmp_path,
            NER_CONFIG,
            ["Apple iPhone", "a", "b", "c"],
            ["[Apple](BRAND) iPhone", *[RuntimeError("down")] * 3],
            "ref.spacy",
        )

    # The texts so far are saved; a .spacy file has only the annotated ones
    docs = load_docs(tmp_path / "ref.spacy")
    assert [doc.text for doc in docs] == ["Apple iPhone"]


def test_saves_every_few_texts(tmp_path: Path):
    output = tmp_path / "ref.txt"
    saved = []

    def answer(prompt: str, system: str) -> str:
        # What is on disk while the run is still going
        saved.append(len(load_docs(output)) if output.exists() else 0)
        return "[Apple](BRAND) iPhone"

    with patch("spacylize.annotator.SAVE_EVERY", 2):
        annotate(tmp_path, NER_CONFIG, ["Apple iPhone"] * 5, answer, "ref.txt")

    assert saved == [0, 0, 2, 2, 4]
    assert len(load_docs(output)) == 5
