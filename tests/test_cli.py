from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from spacylize.cli import app

runner = CliRunner()


def test_generate_command_success(tmp_path):
    prompt_config_path = tmp_path / "prompt.yaml"
    prompt_config_path.write_text("dummy: config")

    llm_config_path = tmp_path / "llm.yaml"
    llm_config_path.write_text("dummy: config")

    with patch("spacylize.cli.DataGenerator") as mock_generator:
        instance = mock_generator.return_value

        result = runner.invoke(
            app,
            [
                "generate",
                "--llm-config-path",
                llm_config_path,
                "--prompt-config-path",
                prompt_config_path,
                "--n-samples",
                "10",
                "--output-path",
                str(tmp_path / "out.spacy"),
            ],
        )

        assert result.exit_code == 0
        mock_generator.assert_called_once()
        instance.run.assert_called_once()


def test_generate_command_failure(tmp_path):
    prompt_config_path = tmp_path / "prompt.yaml"
    prompt_config_path.write_text("dummy: config")

    llm_config_path = tmp_path / "llm.yaml"
    llm_config_path.write_text("dummy: config")

    with patch("spacylize.cli.DataGenerator") as mock_generator:
        mock_generator.side_effect = Exception("Boom")

        result = runner.invoke(
            app,
            [
                "generate",
                "--llm-config-path",
                llm_config_path,
                "--prompt-config-path",
                prompt_config_path,
            ],
        )

        assert result.exit_code == 1
        assert "[Error]" in result.output


def test_validate_command(tmp_path):
    # Create a dummy dataset file so Typer passes validation
    dataset_file = tmp_path / "data.spacy"
    dataset_file.touch()

    output_folder = tmp_path / "reports"

    with patch("spacylize.cli.DataValidator") as mock_validator:
        instance = mock_validator.return_value

        result = runner.invoke(
            app,
            [
                "validate",
                "--dataset",
                str(dataset_file),
                "--output-folder",
                str(output_folder),
            ],
        )

        assert result.exit_code == 0

        mock_validator.assert_called_once_with(
            dataset_path=dataset_file,
            output_folder=output_folder,
            prompt_config_path=None,
        )
        instance.run.assert_called_once()


def test_split_command(tmp_path):
    dataset_file = tmp_path / "data.spacy"
    dataset_file.touch()
    output_folder = tmp_path / "splits"

    with patch("spacylize.cli.DataSplitter") as mock_split:
        result = runner.invoke(
            app,
            [
                "split",
                "--input",
                str(dataset_file),
                "--output-folder",
                str(output_folder),
                "--split",
                "train=0.8",
                "--split",
                "dev=0.1",
                "--split",
                "test=0.1",
                "--seed",
                "123",
            ],
        )

        assert result.exit_code == 0
        mock_split.assert_called_once_with(
            dataset_file,
            {"train": 0.8, "dev": 0.1, "test": 0.1},
            output_folder,
            123,
        )
        mock_split.return_value.run.assert_called_once()


def test_split_command_default_splits(tmp_path):
    dataset_file = tmp_path / "data.spacy"
    dataset_file.touch()

    with patch("spacylize.cli.DataSplitter") as mock_split:
        result = runner.invoke(
            app, ["split", "-i", str(dataset_file), "-o", str(tmp_path / "splits")]
        )

        assert result.exit_code == 0
        assert mock_split.call_args.args[1] == {"train": 0.8, "dev": 0.2}


def test_split_command_invalid_split(tmp_path):
    dataset_file = tmp_path / "data.spacy"
    dataset_file.touch()

    with patch("spacylize.cli.DataSplitter") as mock_split:
        result = runner.invoke(
            app,
            ["split", "-i", str(dataset_file), "-o", str(tmp_path), "-s", "train"],
        )

        assert result.exit_code == 1
        assert "[Error]" in result.output
        mock_split.assert_not_called()


def test_train_command(tmp_path):
    train_file, dev_file = tmp_path / "train.spacy", tmp_path / "dev.spacy"
    train_file.touch()
    dev_file.touch()
    output = tmp_path / "model"

    with (
        patch("spacylize.cli.ModelTrainer") as mock_trainer,
        patch("spacylize.cli.is_model_available", return_value=True),
    ):
        instance = mock_trainer.return_value
        instance.run.return_value = output / "model-best"
        instance.task = "ner"
        instance.dev_scores = {
            "overall": {"p": 0.8, "r": 0.8, "f": 0.8},
            "labels": {
                "BRAND": {"p": 0.9, "r": 0.9, "f": 0.9},
                "MODEL": {"p": 0.6, "r": 0.6, "f": 0.6},
            },
        }

        result = runner.invoke(
            app,
            [
                "train",
                "--train",
                str(train_file),
                "--dev",
                str(dev_file),
                "--output",
                str(output),
                "--base-model",
                "en_core_web_sm",
            ],
        )

    assert result.exit_code == 0
    mock_trainer.assert_called_once_with(
        train_file, dev_file, output, None, "en_core_web_sm", -1, False
    )
    instance.run.assert_called_once()
    assert "Dev scores (ner)" in result.output
    assert "0.600" in result.output


def test_train_command_offers_to_download_base_model(tmp_path):
    train_file, dev_file = tmp_path / "train.spacy", tmp_path / "dev.spacy"
    train_file.touch()
    dev_file.touch()
    args = ["train", "-t", str(train_file), "-d", str(dev_file)]
    args += ["-o", str(tmp_path / "model"), "-b", "en_core_web_sm"]

    with (
        patch("spacylize.cli.ModelTrainer") as mock_trainer,
        patch("spacylize.cli.is_model_available", return_value=False),
        patch("spacylize.cli.install_model") as mock_install,
    ):
        # "n" aborts without installing or training
        assert runner.invoke(app, args, input="n\n").exit_code == 1
        mock_install.assert_not_called()
        mock_trainer.assert_not_called()

        mock_trainer.return_value.main_score = None
        mock_trainer.return_value.dev_scores = None
        assert runner.invoke(app, args, input="y\n").exit_code == 0
        mock_install.assert_called_once_with("en_core_web_sm")
        mock_trainer.return_value.run.assert_called_once()


@pytest.mark.parametrize(("gpu_available", "gpu_id"), [(True, 0), (False, -1)])
def test_train_command_transformer_uses_a_gpu_if_available(
    tmp_path, gpu_available, gpu_id
):
    train_file, dev_file = tmp_path / "train.spacy", tmp_path / "dev.spacy"
    train_file.touch()
    dev_file.touch()
    output = tmp_path / "model"
    args = ["train", "-t", str(train_file), "-d", str(dev_file), "-o", str(output)]

    with (
        patch("spacylize.cli.ModelTrainer") as mock_trainer,
        patch("spacylize.cli.gpu_is_available", return_value=gpu_available),
    ):
        mock_trainer.return_value.main_score = None
        mock_trainer.return_value.dev_scores = None
        result = runner.invoke(app, [*args, "--transformer"])

    assert result.exit_code == 0
    mock_trainer.assert_called_once_with(
        train_file, dev_file, output, None, None, gpu_id, True
    )


def test_train_command_requires_dev(tmp_path):
    train_file = tmp_path / "train.spacy"
    train_file.touch()

    with patch("spacylize.cli.ModelTrainer") as mock_trainer:
        result = runner.invoke(app, ["train", "--train", str(train_file)])

    assert result.exit_code != 0
    mock_trainer.assert_not_called()


def test_train_command_asks_before_overwriting(tmp_path):
    train_file, dev_file = tmp_path / "train.spacy", tmp_path / "dev.spacy"
    train_file.touch()
    dev_file.touch()
    output = tmp_path / "model"
    output.mkdir()
    (output / "config.cfg").touch()
    args = ["train", "-t", str(train_file), "-d", str(dev_file), "-o", str(output)]

    with patch("spacylize.cli.ModelTrainer") as mock_trainer:
        assert runner.invoke(app, args, input="n\n").exit_code == 1
        mock_trainer.assert_not_called()


def test_evaluate_command(tmp_path):
    model, data = tmp_path / "model-best", tmp_path / "test.spacy"
    model.mkdir()
    data.touch()

    with patch("spacylize.cli.ModelEvaluator") as mock_evaluator:
        instance = mock_evaluator.return_value
        instance.run.return_value = tmp_path / "reports" / "test_eval.json"
        instance.scores = {
            "overall": {"p": 0.8, "r": 0.6, "f": 0.686},
            "labels": {
                "COLOR": {"p": 0.9, "r": 0.9, "f": 0.9},
                "MODEL": {"p": 0.5, "r": 0.4, "f": 0.444},
            },
        }
        instance.support = {"COLOR": 20, "MODEL": 12}
        instance.errors = {"MODEL": {"boundary": 5, "missed": 2}}
        instance.weak_labels = ["MODEL"]

        result = runner.invoke(
            app, ["evaluate", "-m", str(model), "-d", str(data), "-o", str(tmp_path)]
        )

    assert result.exit_code == 0
    mock_evaluator.assert_called_once_with(model, data, tmp_path)
    assert "0.444" in result.output
    assert "MODEL: 5 boundary, 2 missed" in result.output
    assert "below overall): MODEL" in result.output
    # The support column, with the total in the overall row
    assert result.output.splitlines()[3].endswith("32")


def test_evaluate_command_error_exits_cleanly(tmp_path):
    model, data = tmp_path / "model-best", tmp_path / "test.spacy"
    model.mkdir()
    data.touch()

    with patch("spacylize.cli.ModelEvaluator") as mock_evaluator:
        mock_evaluator.return_value.run.side_effect = RuntimeError("boom")

        result = runner.invoke(app, ["evaluate", "-m", str(model), "-d", str(data)])

        assert result.exit_code == 1
        assert "[Error] boom" in result.output


def test_clean_command(tmp_path):
    dataset_file = tmp_path / "data.spacy"
    dataset_file.touch()

    with patch("spacylize.cli.DataCleaner") as mock_clean:
        mock_clean.return_value.removed = 2
        mock_clean.return_value.total = 10
        # Overwriting the dataset asks for confirmation; "n" aborts
        args = ["clean", "--dataset", str(dataset_file), "--remove", "1,3"]
        result = runner.invoke(app, args, input="n\n")
        assert result.exit_code == 1
        mock_clean.assert_not_called()

        result = runner.invoke(app, args, input="y\n")

    assert result.exit_code == 0
    assert "Removed 2 of 10 documents" in result.stdout
    mock_clean.assert_called_once_with(dataset_file, {1, 3}, None)
    mock_clean.return_value.run.assert_called_once()


def test_generate_asks_before_overwriting(tmp_path):
    for name in ("prompt.yaml", "llm.yaml", "out.spacy"):
        (tmp_path / name).write_text("x")
    args = [
        "generate",
        "--llm-config-path",
        str(tmp_path / "llm.yaml"),
        "--prompt-config-path",
        str(tmp_path / "prompt.yaml"),
        "--output-path",
        str(tmp_path / "out.spacy"),
    ]

    with patch("spacylize.cli.DataGenerator") as mock_generator:
        # The output exists: "n" aborts, --append does not ask
        assert runner.invoke(app, args, input="n\n").exit_code == 1
        mock_generator.assert_not_called()

        assert runner.invoke(app, args + ["--append"]).exit_code == 0
        assert mock_generator.call_args.kwargs["append"] is True


def test_annotate_command(tmp_path):
    texts = tmp_path / "texts.txt"
    texts.write_text("Apple iPhone\n")
    output = tmp_path / "ref.txt"
    args = [
        "annotate",
        "--input",
        str(texts),
        "--llm-config-path",
        "llm.yaml",
        "--prompt-config-path",
        "prompt.yaml",
        "--output-path",
        str(output),
    ]

    with patch("spacylize.cli.DataAnnotator") as mock_annotator:
        mock_annotator.return_value.to_check = [2, 5]
        result = runner.invoke(app, args)

        assert result.exit_code == 0
        mock_annotator.assert_called_once_with(
            Path("llm.yaml"), Path("prompt.yaml"), texts, output
        )
        assert "2 texts are marked '# CHECK'" in result.output

        # An existing output is only overwritten after confirmation
        output.touch()
        assert runner.invoke(app, args, input="n\n").exit_code == 1
        assert mock_annotator.call_count == 1
