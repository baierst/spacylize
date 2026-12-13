"""Reading and writing datasets.

A dataset is a spaCy binary file (.spacy) or a text file (.txt) with one
document per line, so annotated data can be read, written and corrected by hand:

- NER: inline annotations, e.g. ``The [Sony](BRAND) [WH-1000XM5](MODEL) in [Black](COLOR)``
- textcat: the text and its category separated by a tab, e.g. ``A fast laptop.<TAB>TECH``

Empty lines and lines starting with ``#`` are skipped in text files.
"""

import re
from pathlib import Path

import spacy
from spacy.language import Language
from spacy.tokens import Doc, DocBin

# Inline NER annotation: [entity text](LABEL)
INLINE_PATTERN = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")


def parse_inline(text: str) -> tuple[str, list[tuple[int, int, str]]]:
    """Split inline-annotated text into the plain text and its entity spans.

    Args:
        text: Text with inline ``[entity text](LABEL)`` annotations.

    Returns:
        tuple: (plain text, entities), each entity as (start, end, label) with
            character offsets into the plain text.
    """
    entities = []
    clean_text = ""
    last_end = 0
    for match in INLINE_PATTERN.finditer(text):
        clean_text += text[last_end : match.start()]
        start = len(clean_text)
        clean_text += match.group(1)
        entities.append((start, len(clean_text), match.group(2)))
        last_end = match.end()
    return clean_text + text[last_end:], entities


def to_inline(doc: Doc) -> str:
    """Write a document's entities as inline annotations.

    Args:
        doc: A spaCy Doc with entities.

    Returns:
        str: The text with ``[entity text](LABEL)`` annotations.
    """
    parts = []
    last = 0
    for ent in doc.ents:
        parts.append(doc.text[last : ent.start_char])
        parts.append(f"[{ent.text}]({ent.label_})")
        last = ent.end_char
    parts.append(doc.text[last:])
    return "".join(parts)


def make_ner_doc(nlp: Language, text: str) -> Doc:
    """Build a Doc from inline-annotated text.

    Entities that do not align with token boundaries are dropped.

    Args:
        nlp: spaCy pipeline, used for tokenization.
        text: Text with inline ``[entity text](LABEL)`` annotations.

    Returns:
        Doc with the plain text and its entities.
    """
    clean_text, entities = parse_inline(text)
    doc = nlp.make_doc(clean_text)
    spans = [doc.char_span(start, end, label=label) for start, end, label in entities]
    doc.ents = [span for span in spans if span is not None]
    return doc


def load_docs(path: Path | str, nlp: Language | None = None) -> list[Doc]:
    """Load a dataset from a .spacy or .txt file.

    Args:
        path: Dataset file. Text files have one document per line (see the
            module docstring).
        nlp: spaCy pipeline for the vocab and tokenizer. A blank English one if
            None.

    Returns:
        list: The documents.
    """
    path = Path(path)
    nlp = nlp or spacy.blank("en")
    if path.suffix != ".txt":
        return list(DocBin().from_disk(path).get_docs(nlp.vocab))

    docs = []
    for line in path.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        text, tab, label = line.rpartition("\t")
        if tab:
            doc = nlp.make_doc(text.strip())
            doc.cats = {label.strip(): 1.0}
        else:
            doc = make_ner_doc(nlp, line)
        docs.append(doc)
    _complete_cats(docs)
    return docs


def save_docs(docs: list[Doc], path: Path | str) -> Path:
    """Write a dataset to a .spacy or .txt file.

    Args:
        docs: The documents.
        path: Output file; the suffix decides the format.

    Returns:
        Path: The written file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != ".txt":
        DocBin(docs=docs, store_user_data=True).to_disk(path)
        return path

    lines = [to_line(doc) for doc in docs]
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path


def to_line(doc: Doc) -> str:
    """One document as a line of a .txt dataset.

    Args:
        doc: A spaCy Doc with entities or categories.

    Returns:
        str: The inline-annotated text (NER) or the text and its top category
            separated by a tab (textcat), without line breaks.
    """
    if doc.cats:
        return f"{' '.join(doc.text.split())}\t{top_category(doc)}"
    return " ".join(to_inline(doc).splitlines())


def _complete_cats(docs: list[Doc]) -> None:
    """Give every textcat document a score for every category (0 for the others).

    spaCy's textcat expects all categories on every document.
    """
    labels = sorted({label for doc in docs for label in doc.cats})
    for doc in docs:
        if doc.cats:
            doc.cats = {label: doc.cats.get(label, 0.0) for label in labels}


def top_category(doc: Doc) -> str:
    """The category with the highest score of a textcat document."""
    return max(doc.cats, key=lambda label: doc.cats[label])
