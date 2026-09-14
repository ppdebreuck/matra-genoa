import torch

from matra_genoa import Vocab
from matra_genoa.data import GenoaDataset, batch_padding


def test_dataset_item_shapes():
    vocab = Vocab()
    vocab.add_prop("BAND_GAP")
    dataset = GenoaDataset(
        data=["AMT 2 STOP ELMS Li O STOP STOICH 1 1 STOP BAND_GAP C*1.0000 STOP GLOBALSTOP"],
        vocab=vocab,
    )

    x_tokens, x_embeddings, y_tokens, y_values, pad_mask = dataset[0]
    assert x_tokens.ndim == 1
    assert x_embeddings.ndim == 2
    assert y_tokens.ndim == 1
    assert y_values.ndim == 1
    assert pad_mask.shape[0] == x_tokens.shape[0]


def test_batch_padding_shapes():
    vocab = Vocab()
    dataset = GenoaDataset(
        data=[
            "AMT 2 STOP ELMS Li O STOP STOICH 1 1 STOP GLOBALSTOP",
            "AMT 3 STOP ELMS Na Cl O STOP STOICH 1 1 1 STOP GLOBALSTOP",
        ],
        vocab=vocab,
    )
    batch = [dataset[0], dataset[1]]
    x_tokens, x_embeddings, y_tokens, y_values, pad_mask = batch_padding(batch)

    assert isinstance(x_tokens, torch.Tensor)
    assert isinstance(x_embeddings, torch.Tensor)
    assert isinstance(y_tokens, torch.Tensor)
    assert isinstance(y_values, torch.Tensor)
    assert isinstance(pad_mask, torch.Tensor)
    assert x_tokens.shape[0] == 2
    assert x_embeddings.shape[0] == 2
