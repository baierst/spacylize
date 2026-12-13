import spacy

from spacylize.data import make_ner_doc, parse_inline


def test_parse_inline():
    text = "The [Sony](BRAND) [WH-1000XM5](MODEL) in [Black](COLOR)."
    clean_text, entities = parse_inline(text)

    assert clean_text == "The Sony WH-1000XM5 in Black."
    assert entities == [(4, 8, "BRAND"), (9, 19, "MODEL"), (23, 28, "COLOR")]


def test_make_ner_doc_drops_misaligned_entities():
    doc = make_ner_doc(spacy.blank("en"), "[Apple](BRAND) i[Phone](MODEL) in black")

    assert doc.text == "Apple iPhone in black"
    assert [(e.text, e.label_) for e in doc.ents] == [("Apple", "BRAND")]
