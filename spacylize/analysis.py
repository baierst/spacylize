"""Dataset analysis helpers used by the validator.

Provides duplicate detection, diversity metrics, label quality checks, the topic
check, the length check and the per-document issues shown in the report.
"""

import re
from collections import Counter, defaultdict
from itertools import pairwise

import spacy
from spacy.tokens import Doc


def detect_task(docs: list[Doc]) -> str:
    """Detect the task of a dataset from its annotations.

    Args:
        docs: List of spaCy Doc objects.

    Returns:
        str: 'textcat' if documents have categories, 'ner' if they have entities.

    Raises:
        ValueError: If the dataset is empty, has no annotations, or mixes
            categories and entities.
    """
    if not docs:
        raise ValueError("Dataset is empty, cannot detect task type.")
    has_cats = any(doc.cats for doc in docs)
    has_ents = any(doc.ents for doc in docs)
    if has_cats and has_ents:
        raise ValueError(
            "Dataset mixes categories and entities, cannot detect task type."
        )
    if has_cats:
        return "textcat"
    if has_ents:
        return "ner"
    raise ValueError(
        "Could not detect task type. Dataset has no entities or categories."
    )


def diversity(docs: list[Doc]) -> dict:
    """Compute lexical diversity metrics.

    Args:
        docs: List of spaCy Doc objects.

    Returns:
        dict: distinct-1/2 ratios and the most repeated 3-word openings.
    """
    tokens = [[t.lower_ for t in doc if not (t.is_punct or t.is_space)] for doc in docs]
    unigrams = [t for toks in tokens for t in toks]
    bigrams = [b for toks in tokens for b in pairwise(toks)]

    def distinct(items: list) -> float:
        return round(len(set(items)) / len(items), 3) if items else 0

    openings = Counter(" ".join(toks[:3]) for toks in tokens if len(toks) >= 3)
    return {
        "distinct_1": distinct(unigrams),
        "distinct_2": distinct(bigrams),
        "top_openings": openings.most_common(5),
    }


def label_quality(docs: list[Doc], task: str) -> dict:
    """Check label quality.

    For NER: unique entity values per label and entity texts used with several
    labels. For textcat: documents with no or several positive categories.

    Args:
        docs: List of spaCy Doc objects.
        task: 'ner' or 'textcat'.

    Returns:
        dict: Label quality statistics.
    """
    if task == "textcat":
        positives = [sum(score > 0.5 for score in doc.cats.values()) for doc in docs]
        return {
            "no_category": positives.count(0),
            "multiple_categories": sum(p > 1 for p in positives),
        }

    values: defaultdict[str, Counter[str]] = defaultdict(Counter)
    labels_by_text: defaultdict[str, set[str]] = defaultdict(set)
    for doc in docs:
        for ent in doc.ents:
            text = ent.text.lower()
            values[ent.label_][text] += 1
            labels_by_text[text].add(ent.label_)

    return {
        "by_label": {
            label: {
                "total": sum(counts.values()),
                "unique": len(counts),
                "values": counts.most_common(),
            }
            for label, counts in sorted(values.items())
        },
        "conflicts": [
            {"text": text, "labels": sorted(labels)}
            for text, labels in sorted(labels_by_text.items())
            if len(labels) > 1
        ],
    }


def check_labels(docs: list[Doc], task: str, labels: list[str]) -> dict:
    """Compare the labels in the dataset with the configured labels.

    Args:
        docs: List of spaCy Doc objects.
        task: 'ner' or 'textcat'.
        labels: List of configured labels.

    Returns:
        dict: 'counts' as the number of uses per configured label, 'missing' as
        configured labels that are never used, and 'unknown' as labels in the data
        that are not configured. A textcat label counts as used when it is a
        positive category (score > 0.5).
    """
    counts: Counter[str] = Counter()
    for doc in docs:
        if task == "textcat":
            counts.update(label for label, score in doc.cats.items() if score > 0.5)
        else:
            counts.update(ent.label_ for ent in doc.ents)

    return {
        "counts": {label: counts[label] for label in labels},
        "missing": [label for label in labels if counts[label] == 0],
        "unknown": sorted(set(counts) - set(labels)),
    }


def off_topic_ids(docs: list[Doc]) -> set[int]:
    """Indices of documents with a topic score below 0.5, as stored by generate.

    Args:
        docs: List of spaCy Doc objects.

    Returns:
        set: Document indices. Empty if no document has a topic score.
    """
    return {
        i for i, doc in enumerate(docs) if doc.user_data.get("topic_score", 1) < 0.5
    }


def duplicate_ids(texts: list[str]) -> set[int]:
    """Indices of documents that repeat an earlier one.

    Texts are compared after lower-casing and removing punctuation and extra
    whitespace, so copies that differ only in these still count.

    Args:
        texts: List of document texts.

    Returns:
        set: All but the first document of each group of duplicates.
    """
    seen, ids = set(), set()
    for i, text in enumerate(texts):
        key = " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())
        if key in seen:
            ids.add(i)
        seen.add(key)
    return ids


# A document is too short below half the expected minimum, and too long above
# twice the expected maximum
LENGTH_TOLERANCE = 2


def parse_length(length: str) -> tuple[int, int, str] | None:
    """Read the expected length of a prompt config, e.g. "2-3 sentences".

    Args:
        length: A number or a range, with the unit sentences, paragraphs or
            words. "a" and "one" count as 1, e.g. "a short paragraph".

    Returns:
        tuple: Minimum, maximum and unit ('sentence', 'paragraph' or 'word'),
        or None if the text cannot be read.
    """
    unit = r"\b[^\d]*?\b(sentence|paragraph|word)s?\b"
    text = length.lower()
    match = re.search(r"(\d+)(?:\s*(?:-|–|to)\s*(\d+))?" + unit, text)
    if match:
        low = int(match[1])
        return low, int(match[2] or low), match[3]
    match = re.search(r"\b(?:an?|one)" + unit, text)
    return (1, 1, match[1]) if match else None


def check_length(docs: list[Doc], lengths: list[str]) -> dict:
    """Compare the length of each document with the configured lengths.

    A document is fine if it fits any of the configured lengths, within
    ``LENGTH_TOLERANCE``. Nothing is checked if a length cannot be read.

    Args:
        docs: List of spaCy Doc objects.
        lengths: Configured lengths, see :func:`parse_length`.

    Returns:
        dict: 'expected' as the configured lengths, 'not_understood' as the
        lengths that cannot be read, and 'too_short' and 'too_long' as
        document indices.
    """
    parsed = [parse_length(length) for length in lengths]
    ranges = [r for r in parsed if r is not None]
    result: dict = {
        "expected": lengths,
        "not_understood": [t for t, r in zip(lengths, parsed) if r is None],
        "too_short": [],
        "too_long": [],
    }
    if result["not_understood"] or not ranges:
        return result

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    for i, doc in enumerate(docs):
        size = {
            "sentence": len(list(nlp(doc.text).sents)),
            "paragraph": sum(bool(line.strip()) for line in doc.text.splitlines()),
            "word": sum(not (t.is_punct or t.is_space) for t in doc),
        }
        short = [size[unit] * LENGTH_TOLERANCE < low for low, _, unit in ranges]
        long = [size[unit] > high * LENGTH_TOLERANCE for _, high, unit in ranges]
        if all(long):
            result["too_long"].append(i)
        elif all(a or b for a, b in zip(short, long)):
            result["too_short"].append(i)
    return result


# Issues that find_issues can report for a document
ISSUES = (
    "duplicate",
    "off-topic",
    "label conflict",
    "unknown label",
    "leftover markup",
    "too short",
    "too long",
)


def find_issues(
    docs: list[Doc],
    task: str,
    labels: list[str] | None = None,
    lengths: list[str] | None = None,
) -> dict[int, list[str]]:
    """Run the validator checks on each document.

    Args:
        docs: List of spaCy Doc objects.
        task: 'ner' or 'textcat'.
        labels: Optional configured labels, to find unknown labels.
        lengths: Optional configured lengths, to find too short and too long
            documents.

    Returns:
        dict: Document index -> list of issues, only for documents with issues.
    """
    if not docs:
        return {}
    issues = defaultdict(list)
    for i in duplicate_ids([doc.text for doc in docs]):
        issues[i].append("duplicate")
    for i in off_topic_ids(docs):
        issues[i].append("off-topic")
    conflicts = {c["text"] for c in label_quality(docs, task).get("conflicts", [])}
    for i, doc in enumerate(docs):
        if any(e.text.lower() in conflicts for e in doc.ents):
            issues[i].append("label conflict")
        if labels is not None:
            used = {e.label_ for e in doc.ents} | {
                c for c, s in doc.cats.items() if s > 0.5
            }
            if used - set(labels):
                issues[i].append("unknown label")
        if "[" in doc.text:
            issues[i].append("leftover markup")
    if lengths is not None:
        found = check_length(docs, lengths)
        for i in found["too_short"]:
            issues[i].append("too short")
        for i in found["too_long"]:
            issues[i].append("too long")
    return dict(sorted(issues.items()))
