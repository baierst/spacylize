"""Annotation of provided texts with an LLM.

Provided texts (a .txt file, one text per line), e.g. real texts for a reference
set to evaluate on, get their labels from an LLM and are saved as a .spacy dataset.
"""

from pathlib import Path

import spacy
import typer
from jinja2 import Environment, FileSystemLoader
from loguru import logger
from spacy.tokens import Doc, DocBin

from spacylize.generator import NERDocumentBuilder, NERParser
from spacylize.llm import LLMClient
from spacylize.llm_config import load_llm_config
from spacylize.prompt_config import load_structured_config

SYSTEM_PROMPT = {
    "ner": "You annotate texts for Named Entity Recognition (NER) training data. "
    "You copy each text exactly and only add the annotation markers.",
    "textcat": "You classify texts for text classification training data.",
}

# Save the annotated texts every this many texts
SAVE_EVERY = 10


class DataAnnotator:
    """Annotate texts (one per line) with the labels of a prompt configuration.

    Attributes:
        skipped: (line number, reason) of the texts the LLM could not annotate,
            filled by :meth:`run`.
    """

    def __init__(
        self,
        llm_config_path: Path,
        prompt_config_path: Path,
        input_path: Path | str,
        output_path: Path | str,
    ) -> None:
        """Initialize the DataAnnotator.

        Args:
            llm_config_path: LLM configuration YAML file.
            prompt_config_path: Prompt configuration YAML file with the task and
                labels (with descriptions and examples).
            input_path: Text file with one text per line. Empty lines and lines
                starting with ``#`` are skipped.
            output_path: Where to write the annotated dataset (.spacy).
        """
        llm_config = load_llm_config(llm_config_path)
        self.llm_client = LLMClient(
            model=llm_config.model,
            api_key=llm_config.api_key,
            api_base=llm_config.api_base,
            max_tokens=llm_config.max_tokens,
            think=llm_config.think,
        )
        self.config = load_structured_config(prompt_config_path)
        self.task = self.config.task
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.skipped: list[tuple[int, str]] = []
        env = Environment(
            loader=FileSystemLoader(Path(__file__).parent / "templates"),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self.template = env.get_template(f"{self.task}_annotate.jinja2")

    def run(self) -> Path:
        """Annotate every text and write the output file.

        A text whose annotation fails (the LLM changed the text, gave an unknown
        category, or the call failed) is left out and listed in ``skipped``.
        The run stops after 3 failed LLM calls in a row.

        Returns:
            Path: The written file.
        """
        nlp = spacy.blank("en")
        lines = [
            (number, line.strip())
            for number, line in enumerate(
                self.input_path.read_text(encoding="utf8").splitlines(), 1
            )
            if line.strip() and not line.lstrip().startswith("#")
        ]
        docs: list[Doc] = []
        self.skipped = []
        failures = 0
        try:
            with typer.progressbar(lines, label="Annotating") as bar:
                for number, text in bar:
                    prompt = self.template.render(**self.config.model_dump(), text=text)
                    try:
                        answer = self.llm_client.generate(
                            prompt, SYSTEM_PROMPT[self.task]
                        )
                        failures = 0
                    except Exception as e:
                        failures += 1
                        if failures == 3:
                            raise
                        logger.warning(f"LLM call failed: {e}")
                        self.skipped.append((number, "the LLM call failed"))
                        continue
                    doc, reason = self._to_doc(nlp, text, answer.strip())
                    if doc is None:
                        self.skipped.append((number, reason))
                        continue
                    docs.append(doc)
                    if len(docs) % SAVE_EVERY == 0:
                        self._save(docs)
        finally:
            self._save(docs)
        return self.output_path

    def _save(self, docs: list[Doc]) -> None:
        """Write the annotated documents to the output file."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        DocBin(docs=docs, store_user_data=True).to_disk(self.output_path)

    def _to_doc(
        self, nlp: spacy.Language, text: str, answer: str
    ) -> tuple[Doc | None, str]:
        """Build the annotated doc from the LLM's answer.

        Returns:
            tuple: (doc, "") or (None, the reason it failed).
        """
        if self.task == "ner":
            parsed = NERParser.parse(answer)
            if parsed[0].split() != text.split():
                return None, "the LLM changed the text"
            doc = NERDocumentBuilder.build(nlp, parsed)
            doc.ents = [e for e in doc.ents if e.label_ in self.config.labels]
            return doc, ""

        by_name = {label.lower(): label for label in self.config.labels}
        label = by_name.get(answer.strip(" .\"'").lower())
        if label is None:
            return None, f"unknown category '{answer[:40]}'"
        doc = nlp.make_doc(text)
        doc.cats = {name: float(name == label) for name in self.config.labels}
        return doc, ""
