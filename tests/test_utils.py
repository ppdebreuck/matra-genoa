from matra_genoa.utils import convert_to_formula, preprocess_data, reconstruct, valid
from matra_genoa import Vocab


def test_preprocess_data_shapes():
    vocab = Vocab()
    vocab.add_prop("BAND_GAP")
    x_tokens, x_embeddings, y_tokens, y_values = preprocess_data(
        "AMT 2 STOP ELMS Li O STOP FRAC C*0.5000 C*0.5000 STOP BAND_GAP C*1.2000 STOP GLOBALSTOP",
        vocab.get,
    )
    assert x_tokens.shape[0] == y_tokens.shape[0]
    assert x_embeddings.shape[0] == x_tokens.shape[0]
    assert y_values.shape[0] == y_tokens.shape[0]


def test_valid_accepts_fraction_style_sequence():
    assert valid("AMT 2 STOP ELMS Li O STOP FRAC C*0.5000 C*0.5000 STOP")


def test_convert_to_formula():
    formulas = convert_to_formula(
        ["AMT 2 STOP ELMS Li O STOP STOICH 1 1 STOP GLOBALSTOP"],
        frac=False,
    )
    assert formulas == ["Li1O1"]


def test_reconstruct_invalid_sequence_returns_none():
    assert reconstruct("AMT 2 STOP ELMS Li O STOP") is None
