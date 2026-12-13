"""Annotation of provided texts with an LLM.

Real texts, e.g. for a reference set to evaluate on, get their labels from an
LLM. The result is a text file to correct by hand (see :mod:`spacylize.data`).
"""

from pathlib import Path

import spacy
import typer
from jinja2 import Environment, FileSystemLoader
from loguru import logger
from spacy.tokens import Doc

from spacylize.data import make_ner_doc, parse_inline, save_docs, to_line
from spacylize.llm import LLMClient
from spacylize.llm_config import load_llm_config
from spacylize.prompt_config import load_structured_config

SYSTEM_PROMPT = {
    "ner": "You annotate texts for Named Entity Recognition (NER) training data. "
    "You copy each text exactly and only add the annotation markers.",
    "textcat": "You classify texts for text classification training data.",
}

# Comment written above a document the LLM could not annotate
CHECK = "# CHECK: annotate by hand ({reason})"

# Save the annotated texts every this many texts
SAVE_EVERY = 10


class DataAnnotator:
    """Annotate texts (one per line) with the labels of a prompt configuration.

    Attributes:
        to_check: Positions (1-based) of the texts to annotate by hand,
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
            output_path: Where to write the annotated texts (.txt to correct by
                hand, or .spacy).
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
        self.to_check: list[int] = []
        env = Environment(
            loader=FileSystemLoader(Path(__file__).parent / "templates"),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self.template = env.get_template(f"{self.task}_annotate.jinja2")

    def run(self) -> Path:
        """Annotate every text and write the output file.

        A text whose annotation fails (the LLM changed the text, gave an unknown
        category, or the call failed) is kept without labels and listed in
        ``to_check``; in a .txt output it is marked with a ``# CHECK`` comment.
        The run stops after 3 failed LLM calls in a row.

        Returns:
            Path: The written file.
        """
        nlp = spacy.blank("en")
        lines = [
            line.strip()
            for line in self.input_path.read_text(encoding="utf8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        results: list[tuple[Doc | None, str, str | None]] = []
        failures = 0
        try:
            with typer.progressbar(lines, label="Annotating") as bar:
                for text in bar:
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
                        results.append((None, text, "the LLM call failed"))
                        continue
                    results.append(self._to_doc(nlp, text, answer.strip()))
                    if len(results) % SAVE_EVERY == 0:
                        self._save(results)
        finally:
            self._save(results)
        return self.output_path

    def _to_doc(self, nlp: spacy.Language, text: str, answer: str) -> tuple:
        """Build the annotated doc from the LLM's answer.

        Returns:
            tuple: (doc or None, text, reason to check or None).
        """
        if self.task == "ner":
            clean_text, _ = parse_inline(answer)
            if clean_text.split() != text.split():
                return None, text, "the LLM changed the text"
            doc = make_ner_doc(nlp, answer)
            doc.ents = [e for e in doc.ents if e.label_ in self.config.labels]
            return doc, text, None

        by_name = {label.lower(): label for label in self.config.labels}
        label = by_name.get(answer.strip(" .\"'").lower())
        if label is None:
            return None, text, f"unknown category '{answer[:40]}'"
        doc = nlp.make_doc(text)
        doc.cats = {name: float(name == label) for name in self.config.labels}
        return doc, text, None

    def _save(self, results: list) -> None:
        """Write the annotated texts; mark the ones to check in a .txt file."""
        self.to_check = [i for i, (doc, _, _) in enumerate(results, 1) if doc is None]
        if self.output_path.suffix != ".txt":
            save_docs(
                [doc for doc, _, _ in results if doc is not None], self.output_path
            )
            return

        out = []
        for doc, text, reason in results:
            if doc is not None:
                out.append(to_line(doc))
            elif self.task == "ner":
                # Keep the text without labels, to annotate by hand
                out += [CHECK.format(reason=reason), text]
            else:
                # A textcat line needs a category: write it commented out
                out += [CHECK.format(reason=reason), f"# {text}\t<CATEGORY>"]
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text("\n".join(out) + "\n", encoding="utf8")
