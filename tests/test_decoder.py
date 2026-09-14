import torch

from matra_genoa.decoder import MatraGenoaDecoder, PositionalEmbedding, positional_encoding, rope_encoding


def test_positional_embedding_matches_manual_construction():
    layer = PositionalEmbedding(vocab_size=10, d_model=4)
    tokens = torch.randint(low=0, high=9, size=(2, 3))
    value_embeddings = torch.ones(size=(2, 3, 4))

    token_embeddings = layer.embedding(tokens)
    token_embeddings *= torch.sqrt(torch.tensor(4, dtype=torch.float32))
    expected = token_embeddings + positional_encoding(150, 4)[:3, :].unsqueeze(0) + value_embeddings
    actual = layer(tokens, value_embeddings)[0]

    assert actual.shape == (2, 3, 4)
    assert torch.allclose(expected, actual)


def test_rope_encoding_shape():
    encoding = rope_encoding(10, 8)
    assert encoding.shape == (10, 8)


def test_genoa_decoder_output_shapes():
    decoder = MatraGenoaDecoder(vocab_size=32, d_model=16, num_heads=2)
    tokens = torch.randint(low=1, high=10, size=(4, 6))
    embeddings = torch.randn(4, 6, 16)
    pad_mask = torch.zeros((4, 6), dtype=torch.bool)

    logits, amt = decoder(tokens, embeddings, pad_mask)

    assert logits.shape == (4, 6, 32)
    assert amt.shape == (4, 6)
