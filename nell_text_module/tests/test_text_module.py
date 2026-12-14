"""Run with:  python -m pytest -q"""
from text_module.associate import link_region
from text_module.evaluate import cer, wer
from text_module.normalise import Normaliser
from text_module.regions import TextRegion
from text_module.schema import ShapeRecord

N = Normaliser()


def test_abbreviation():
    assert N.normalise("Kd.") == ("Customer", "abbreviation")
    assert N.normalise("prod")[0] == "Product"


def test_synonym_and_german():
    assert N.normalise("Client") == ("Customer", "synonym")
    assert N.normalise("Warenkorb")[0] == "Cart"


def test_fuzzy_catches_small_ocr_error():
    norm, note = N.normalise("Bestelung")          # one letter missing
    assert norm == "Order" and note.startswith("fuzzy")


def test_unknown_word_is_kept_not_invented():
    assert N.normalise("Gutschein") == ("Gutschein", "no match")


def test_metrics():
    assert cer("Kunde", "Kunde") == 0
    assert round(cer("Kunbe", "Kunde"), 2) == 0.2
    assert wer("gibt aus", "gibt auf") == 0.5


BOX = ShapeRecord("s1", "class_box", [0, 0, 100, 60], [50, 30], 0.9)
ARROW = ShapeRecord("a1", "arrow", [100, 25, 200, 35], [150, 30], 0.8, [100, 30], [200, 30])


def test_text_inside_box_is_linked_to_box():
    r = TextRegion("t", [20, 10, 80, 30], None, None)
    assert link_region(r, [BOX, ARROW]) == ("s1", "inside_shape")


def test_label_above_arrow_is_linked_to_arrow():
    r = TextRegion("t", [130, 5, 170, 20], None, None)
    assert link_region(r, [BOX, ARROW]) == ("a1", "near_arrow")


def test_far_text_stays_unlinked():
    r = TextRegion("t", [500, 400, 540, 420], None, None)
    assert link_region(r, [BOX, ARROW]) == (None, "unlinked")
