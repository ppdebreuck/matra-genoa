"""Small dataset helpers used by public inference APIs."""

from __future__ import annotations

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from matra_genoa.utils import permute_seq, preprocess_data


class GenoaDataset(Dataset):
    """Sequence dataset used to batch public inference requests."""

    def __init__(
        self,
        filename: str | None = None,
        data: list[str] | None = None,
        vocab=None,
        vmin: float = 0,
        vmax: float = 20,
        d_model: int = 128,
        train: bool = True,
        shuffle: bool = False,
        **kwargs,
    ):
        self.vmin = vmin
        self.vmax = vmax
        self.d_model = d_model
        self.vocab = vocab
        self.train = train
        self.shuffle = shuffle

        if filename is None and data is None:
            raise ValueError("Please provide either `filename` or `data`.")
        if filename is not None and data is not None:
            raise ValueError("Provide only one of `filename` or `data`.")

        if filename is not None:
            with open(filename, "r") as file:
                self.data = [line.strip() for line in file]
        else:
            self.data = list(data)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data[idx]
        if self.shuffle and self.train:
            text = permute_seq(text)

        x_tokens, x_embeddings, y_tokens, y_values = preprocess_data(
            model_input_text=text,
            tokenizer=self.vocab.get,
            d_model=self.d_model,
            minimum_value=self.vmin,
            maximum_value=self.vmax,
        )

        if self.train:
            x_tokens = x_tokens[:-1]
            x_embeddings = x_embeddings[:-1, :]
            y_tokens = y_tokens[1:]
            y_values = y_values[1:]
            pad_mask = torch.zeros(x_tokens.shape[0], device=x_tokens.device)
            return x_tokens, x_embeddings, y_tokens, y_values, pad_mask

        pad_mask = torch.zeros(x_tokens.shape[0], device=x_tokens.device)
        return x_tokens, x_embeddings, pad_mask


def pad_tensor(tensors, padding_value: float = 0.0, third_dim: bool = True):
    max_len = max(tensor.shape[0] for tensor in tensors)
    if third_dim:
        embed_dim = tensors[0].shape[1]
        padded = torch.full((len(tensors), max_len, embed_dim), padding_value)
    else:
        padded = torch.full((len(tensors), max_len), padding_value)

    for index, tensor in enumerate(tensors):
        length = tensor.shape[0]
        padded[index, :length] = tensor

    return padded


def batch_padding(batch, train: bool = True):
    """Collate variable-length Genoa sequences into a batch."""

    if train:
        x_tokens_list, x_embeddings_list, y_tokens_list, y_values_list, pad_mask = zip(*batch)
    else:
        x_tokens_list, x_embeddings_list, pad_mask = zip(*batch)

    x_tokens_padded = pad_sequence(x_tokens_list, batch_first=True, padding_value=0)
    x_embeddings_padded = pad_tensor(x_embeddings_list, third_dim=True, padding_value=0.0)
    pad_mask_padded = pad_tensor(pad_mask, padding_value=1, third_dim=False).bool()

    if not train:
        return x_tokens_padded, x_embeddings_padded, pad_mask_padded

    y_tokens_padded = pad_sequence(y_tokens_list, batch_first=True, padding_value=0)
    y_values_padded = pad_tensor(y_values_list, third_dim=False, padding_value=float("inf"))
    return (
        x_tokens_padded,
        x_embeddings_padded,
        y_tokens_padded,
        y_values_padded,
        pad_mask_padded,
    )
