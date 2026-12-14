"""Train the NER example with spacylize's Python API.

Run it from the repository root:

    python examples/python_api/train_ner.py
    python examples/python_api/train_ner.py --n-samples 20
"""

import argparse
from pathlib import Path

from spacylize import (
    DataCleaner,
    DataGenerator,
    DataSplitter,
    DataValidator,
    ModelEvaluator,
    ModelTrainer,
)
from spacylize.trainer import install_model, is_model_available

# We reuse the configs and the reference set of the NER example.
NER_EXAMPLE = Path("examples/ner")
LLM_CONFIG = NER_EXAMPLE / "llm.yaml"
PROMPT_CONFIG = NER_EXAMPLE / "prompt.yaml"
REFERENCE_SET = NER_EXAMPLE / "reference.spacy"

OUTPUT = Path("examples/python_api")
BASE_MODEL = "en_core_web_sm"


def main(n_samples: int) -> None:
    generator = DataGenerator(
        llm_config_path=LLM_CONFIG,
        prompt_config_path=PROMPT_CONFIG,
        n_samples=n_samples,
        output_path=OUTPUT / "data" / "data.spacy",
        topic_check=True,
    )
    dataset = generator.run()

    validator = DataValidator(dataset, OUTPUT / "reports", PROMPT_CONFIG)
    reports = validator.run()
    print(f"Validation report: {reports['html']}")

    cleaner = DataCleaner(
        dataset,
        remove=validator.documents_with_issues(),
        output_path=OUTPUT / "data" / "clean.spacy",
    )
    clean_dataset = cleaner.run()
    print(f"Removed {cleaner.removed} of {cleaner.total} documents")

    # No test split needed: the reference set is our test set.
    splitter = DataSplitter(clean_dataset, {"train": 0.8, "dev": 0.2}, OUTPUT / "data")
    splits = splitter.run()

    if not is_model_available(BASE_MODEL):
        install_model(BASE_MODEL)

    trainer = ModelTrainer(
        splits["train"],
        splits["dev"],
        OUTPUT / "model",
        base_model=BASE_MODEL,
    )
    model = trainer.run()

    evaluator = ModelEvaluator(model, REFERENCE_SET, OUTPUT / "reports")
    evaluator.run()

    print("\nResults on the reference set:")
    for label, scores in evaluator.scores["labels"].items():
        print(f"  {label:<18} F1 {scores['f']:.2f}")
    print(f"  {'overall':<18} F1 {evaluator.scores['overall']['f']:.2f}")

    if evaluator.weak_labels:
        print(f"\nWeak labels: {', '.join(evaluator.weak_labels)}")
        print("Improve their descriptions or examples in prompt.yaml and run again.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the NER example.")
    parser.add_argument("--n-samples", type=int, default=200)
    args = parser.parse_args()
    main(args.n_samples)
