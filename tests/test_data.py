from pathlib import Path

import spacy

from spacylize.data import load_docs, parse_inline, save_docs, to_inline, to_line


def test_parse_inline_and_back():
    text = "The [Sony](BRAND) [WH-1000XM5](MODEL) in [Black](COLOR)."
    clean_text, entities = parse_inline(text)

    assert clean_text == "The Sony WH-1000XM5 in Black."
    assert entities == [(4, 8, "BRAND"), (9, 19, "MODEL"), (23, 28, "COLOR")]

    nlp = spacy.blank("en")
    doc = nlp.make_doc(clean_text)
    doc.ents = [doc.char_span(s, e, label=label) for s, e, label in entities]
    assert to_inline(doc) == text


def test_ner_txt_round_trip_skips_comments_and_empty_lines(tmp_path: Path):
    path = tmp_path / "ref.txt"
    path.write_text(
        "# a comment\n\n[Apple](BRAND) [iPhone 15](MODEL), [256GB](STORAGE)\n"
        "No entities here.\n"
    )

    docs = load_docs(path)

    assert [doc.text for doc in docs] == ["Apple iPhone 15, 256GB", "No entities here."]
    assert [(e.text, e.label_) for e in docs[0].ents] == [
        ("Apple", "BRAND"),
        ("iPhone 15", "MODEL"),
        ("256GB", "STORAGE"),
    ]
    out = save_docs(docs, tmp_path / "out.txt")
    assert out.read_text().splitlines() == [
        "[Apple](BRAND) [iPhone 15](MODEL), [256GB](STORAGE)",
        "No entities here.",
    ]


def test_textcat_txt_gives_every_doc_all_categories(tmp_path: Path):
    path = tmp_path / "cats.txt"
    path.write_text("A fast laptop.\tTECH\nBake fresh bread.\tFOOD\n")

    docs = load_docs(path)

    assert docs[0].cats == {"FOOD": 0.0, "TECH": 1.0}
    assert docs[1].cats == {"FOOD": 1.0, "TECH": 0.0}
    assert [to_line(doc) for doc in docs] == [
        "A fast laptop.\tTECH",
        "Bake fresh bread.\tFOOD",
    ]


def test_spacy_round_trip(tmp_path: Path):
    nlp = spacy.blank("en")
    doc = nlp.make_doc("Hello Anna.")
    doc.ents = [doc.char_span(6, 10, label="PERSON")]

    docs = load_docs(save_docs([doc], tmp_path / "docs.spacy"))

    assert [(e.text, e.label_) for e in docs[0].ents] == [("Anna", "PERSON")]


def test_to_line_keeps_one_document_per_line():
    doc = spacy.blank("en").make_doc("Line one.\nLine two.")

    assert to_line(doc) == "Line one. Line two."
