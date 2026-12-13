from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import spacy
from spacy.tokens import DocBin

from spacylize.generator import DataGenerator


@pytest.fixture(autouse=True)
def mock_prompt_rendering():
    """Render a fixed prompt instead of reading a prompt config file."""
    prompt = MagicMock()
    prompt.user.content = "user prompt"
    prompt.system.content = "system prompt"
    with (
        patch(
            "spacylize.generator.load_structured_config",
            return_value=MagicMock(labels=["PERSON"], task="ner"),
        ),
        patch("spacylize.generator.render_prompt", return_value=prompt),
    ):
        yield


def test_parse_annotated_text_single_entity():
    from spacylize.generator import NERParser

    text = "Hello [John Doe](PERSON), welcome!"
    clean_text, entities = NERParser.parse(text)

    assert clean_text == "Hello John Doe, welcome!"
    assert entities == [(6, 14, "PERSON")]


def test_parse_annotated_text_multiple_entities():
    from spacylize.generator import NERParser

    text = "[Alice](PERSON) works at [OpenAI](ORG)."
    clean_text, entities = NERParser.parse(text)

    assert clean_text == "Alice works at OpenAI."
    assert entities == [
        (0, 5, "PERSON"),
        (15, 21, "ORG"),
    ]


@patch("spacylize.generator.load_llm_config")
@patch("spacylize.generator.load_prompt_config")
@patch("spacylize.generator.LLMClient")
@patch.object(DocBin, "to_disk")
def test_run_generates_docs(
    mock_to_disk,
    mock_llm_client_cls,
    mock_load_prompt_config,
    mock_load_llm_config,
    tmp_path,
):
    # --- Mock LLM config ---
    mock_load_llm_config.return_value = MagicMock(
        model="test-model",
        api_key="test-key",
        api_base="http://test",
        max_tokens=100,
    )

    # --- Mock prompt config ---
    mock_prompt = MagicMock()
    mock_prompt.user.content = "user prompt"
    mock_prompt.system.content = "system prompt"
    mock_prompt.temperature = 0.9
    mock_load_prompt_config.return_value = mock_prompt

    # --- Mock LLM client ---
    mock_llm_client = MagicMock()
    mock_llm_client.generate.return_value = "Hello [John](PERSON)."
    mock_llm_client_cls.return_value = mock_llm_client

    output_path = tmp_path / "docs.spacy"

    generator = DataGenerator(
        llm_config_path=Path("llm.yaml"),
        prompt_config_path=Path("prompt.yaml"),
        n_samples=2,
        output_path=output_path,
    )

    assert generator.run() == output_path

    assert mock_llm_client.generate.call_count == 2
    mock_llm_client.generate.assert_called_with(
        "user prompt", "system prompt", temperature=0.9
    )
    mock_to_disk.assert_called_once_with(output_path)


@patch("spacylize.generator.load_llm_config")
@patch("spacylize.generator.load_prompt_config")
@patch("spacylize.generator.LLMClient")
def test_data_generator_saves_rendered_prompts(
    mock_llm_client_cls,
    mock_load_prompt_config,
    mock_load_llm_config,
    tmp_path,
):
    """Test that DataGenerator saves rendered prompts to output folder."""
    # --- Mock LLM config ---
    mock_load_llm_config.return_value = MagicMock(
        model="test-model",
        api_key="test-key",
        api_base="http://test",
        max_tokens=100,
    )

    # --- Mock prompt config ---
    mock_prompt = MagicMock()
    mock_prompt.user.content = "user prompt"
    mock_prompt.system.content = "system prompt"
    mock_load_prompt_config.return_value = mock_prompt

    # --- Mock LLM client ---
    mock_llm_client = MagicMock()
    mock_llm_client_cls.return_value = mock_llm_client

    output_path = tmp_path / "docs.spacy"

    DataGenerator(
        llm_config_path=Path("llm.yaml"),
        prompt_config_path=Path("prompt.yaml"),
        n_samples=1,
        output_path=output_path,
    )

    # Verify load_prompt_config was called with output_folder parameter
    mock_load_prompt_config.assert_called_once()
    call_args = mock_load_prompt_config.call_args

    # Check that output_folder was passed as keyword argument
    assert "output_folder" in call_args.kwargs
    assert call_args.kwargs["output_folder"] == tmp_path


@patch("spacylize.generator.load_llm_config")
@patch("spacylize.generator.load_prompt_config")
@patch("spacylize.generator.LLMClient")
def test_run_skips_failed_samples_and_saves_on_abort(
    mock_llm_client_cls, mock_load_prompt_config, mock_load_llm_config, tmp_path
):
    mock_llm_client = MagicMock()
    mock_llm_client.generate.side_effect = [
        "Hello [John](PERSON).",
        RuntimeError("connection refused"),
        "Hi [Anna](PERSON).",
        RuntimeError("connection refused"),
        RuntimeError("connection refused"),
        RuntimeError("connection refused"),
    ]
    mock_llm_client_cls.return_value = mock_llm_client
    output_path = tmp_path / "docs.spacy"

    generator = DataGenerator(
        llm_config_path=Path("llm.yaml"),
        prompt_config_path=Path("prompt.yaml"),
        n_samples=10,
        output_path=output_path,
    )

    # One failure is skipped, three in a row abort the run
    with pytest.raises(RuntimeError):
        generator.run()

    docs = list(DocBin().from_disk(output_path).get_docs(spacy.blank("en").vocab))
    assert [doc.text for doc in docs] == ["Hello John.", "Hi Anna."]


@patch(
    "spacylize.generator.topic_score",
    MagicMock(side_effect=[0.9, ConnectionError("nimble not available")]),
)
@patch("spacylize.generator.load_llm_config")
@patch("spacylize.generator.load_prompt_config")
@patch("spacylize.generator.LLMClient")
def test_run_scores_topic_and_skips_when_unavailable(
    mock_llm_client_cls, mock_load_prompt_config, mock_load_llm_config, tmp_path
):
    mock_llm_client = MagicMock()
    mock_llm_client.generate.side_effect = [
        "Hello [John](PERSON).",
        "Hi [Anna](PERSON).",
    ]
    mock_llm_client_cls.return_value = mock_llm_client
    output_path = tmp_path / "docs.spacy"

    DataGenerator(
        llm_config_path=Path("llm.yaml"),
        prompt_config_path=Path("prompt.yaml"),
        n_samples=2,
        output_path=output_path,
        topic_check=True,
    ).run()

    # The first sample is scored, then the topic check is skipped
    docs = list(DocBin().from_disk(output_path).get_docs(spacy.blank("en").vocab))
    assert [doc.user_data.get("topic_score") for doc in docs] == [0.9, None]


@patch("spacylize.generator.load_llm_config")
@patch("spacylize.generator.load_prompt_config")
@patch("spacylize.generator.LLMClient")
def test_run_drops_unconfigured_labels(
    mock_llm_client_cls, mock_load_prompt_config, mock_load_llm_config, tmp_path
):
    mock_llm_client = MagicMock()
    mock_llm_client.generate.return_value = "[John](PERSON) uses [iOS](OS)."
    mock_llm_client_cls.return_value = mock_llm_client
    output_path = tmp_path / "docs.spacy"

    DataGenerator(
        llm_config_path=Path("llm.yaml"),
        prompt_config_path=Path("prompt.yaml"),
        n_samples=1,
        output_path=output_path,
    ).run()

    doc = next(DocBin().from_disk(output_path).get_docs(spacy.blank("en").vocab))
    assert [(e.text, e.label_) for e in doc.ents] == [("John", "PERSON")]


@patch("spacylize.generator.load_llm_config")
@patch("spacylize.generator.load_prompt_config")
@patch("spacylize.generator.LLMClient")
def test_run_appends_to_existing_file(
    mock_llm_client_cls, mock_load_prompt_config, mock_load_llm_config, tmp_path
):
    nlp = spacy.blank("en")
    output_path = tmp_path / "docs.spacy"
    DocBin(docs=[nlp.make_doc("Old sample.")]).to_disk(output_path)
    mock_llm_client = MagicMock()
    mock_llm_client.generate.return_value = "Hello [John](PERSON)."
    mock_llm_client_cls.return_value = mock_llm_client

    DataGenerator(
        llm_config_path=Path("llm.yaml"),
        prompt_config_path=Path("prompt.yaml"),
        n_samples=1,
        output_path=output_path,
        append=True,
    ).run()

    docs = list(DocBin().from_disk(output_path).get_docs(nlp.vocab))
    assert [doc.text for doc in docs] == ["Old sample.", "Hello John."]


@patch("spacylize.generator.topic_score")
@patch("spacylize.generator.load_llm_config")
@patch("spacylize.generator.load_prompt_config")
@patch("spacylize.generator.LLMClient")
def test_run_skips_topic_check_without_domain(
    mock_llm_client_cls,
    mock_load_prompt_config,
    mock_load_llm_config,
    mock_topic_score,
    tmp_path,
):
    mock_llm_client_cls.return_value.generate.return_value = "Hello [John](PERSON)."
    mock_load_prompt_config.return_value.domain = None
    output_path = tmp_path / "docs.spacy"

    DataGenerator(
        llm_config_path=Path("llm.yaml"),
        prompt_config_path=Path("prompt.yaml"),
        n_samples=1,
        output_path=output_path,
        topic_check=True,
    ).run()

    # The samples are kept, without a topic score
    mock_topic_score.assert_not_called()
    docs = list(DocBin().from_disk(output_path).get_docs(spacy.blank("en").vocab))
    assert [doc.user_data.get("topic_score") for doc in docs] == [None]


@patch("spacylize.generator.SAVE_EVERY", 2)
@patch("spacylize.generator.load_llm_config")
@patch("spacylize.generator.load_prompt_config")
@patch("spacylize.generator.LLMClient")
def test_run_saves_every_few_samples_as_txt(
    mock_llm_client_cls, mock_load_prompt_config, mock_load_llm_config, tmp_path
):
    output_path = tmp_path / "docs.txt"
    saved = []

    def answer(*args: object, **kwargs: object) -> str:
        # What is on disk while the run is still going
        lines = output_path.read_text().splitlines() if output_path.exists() else []
        saved.append(len(lines))
        return "Hello [John](PERSON)."

    mock_llm_client_cls.return_value.generate.side_effect = answer

    DataGenerator(
        llm_config_path=Path("llm.yaml"),
        prompt_config_path=Path("prompt.yaml"),
        n_samples=5,
        output_path=output_path,
    ).run()

    assert saved == [0, 0, 2, 2, 4]
    assert output_path.read_text().splitlines() == ["Hello [John](PERSON)."] * 5


@patch("spacylize.generator.topic_score", return_value=0.5)
@patch("spacylize.generator.load_llm_config")
@patch("spacylize.generator.load_prompt_config")
@patch("spacylize.generator.LLMClient")
def test_run_uses_the_configured_topic_model(
    mock_llm_client_cls,
    mock_load_prompt_config,
    mock_load_llm_config,
    mock_topic_score,
    tmp_path,
):
    mock_load_llm_config.return_value.topic_model = "ollama/other"
    mock_load_llm_config.return_value.topic_api_base = "http://gpu:11434"
    mock_load_prompt_config.return_value.domain = "phones"
    mock_llm_client_cls.return_value.generate.return_value = "Hello [John](PERSON)."

    DataGenerator(
        llm_config_path=Path("llm.yaml"),
        prompt_config_path=Path("prompt.yaml"),
        n_samples=1,
        output_path=tmp_path / "docs.spacy",
        topic_check=True,
    ).run()

    mock_topic_score.assert_called_once_with(
        "Hello John.", "phones", "ollama/other", "http://gpu:11434"
    )
