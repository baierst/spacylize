"""Parsing of inline NER annotations written by LLMs.

E.g. ``The [Sony](BRAND) [WH-1000XM5](MODEL) in [Black](COLOR)``.
"""

import re

from spacy.language import Language
from spacy.tokens import Doc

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
