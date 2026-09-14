"""Decoder blocks and loss helpers for Matra Genoa."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def positional_encoding(length: int, depth: int) -> torch.Tensor:
    depth = depth // 2
    positions = torch.arange(length).unsqueeze(1)
    depths = torch.arange(depth).unsqueeze(0) / depth
    angle_rates = 1 / (10000**depths)
    angle_rads = positions * angle_rates
    return torch.cat([torch.sin(angle_rads), torch.cos(angle_rads)], dim=-1).float()


class PositionalEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, max_len: int = 150):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.register_buffer("pos_encoding", positional_encoding(length=max_len, depth=d_model))

    def forward(self, x, v):
        length = x.shape[1]
        x = self.embedding(x)
        x *= torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32))
        x = x + self.pos_encoding[:length, :]
        x = x + v
        return (x,)


def rope_encoding(length: int, depth: int) -> torch.Tensor:
    half_depth = depth // 2
    positions = torch.arange(length).unsqueeze(1)
    freqs = torch.arange(half_depth).unsqueeze(0).float() / half_depth * torch.pi * 2
    angles = positions * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, max_len: int = 100):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.register_buffer("rope_encoding", rope_encoding(length=max_len, depth=d_model))

    def forward(self, x, v):
        length = x.shape[1]
        x = self.embedding(x)
        x *= torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32))

        half_dim = self.d_model // 2
        x_first, x_second = x[:, :, :half_dim], x[:, :, half_dim:]
        encodings = self.rope_encoding[:length, :]
        sin_encoding = encodings[:, :half_dim].unsqueeze(0)
        cos_encoding = encodings[:, half_dim:].unsqueeze(0)

        rotated_first = x_first * cos_encoding - x_second * sin_encoding
        rotated_second = x_first * sin_encoding + x_second * cos_encoding
        return torch.cat([rotated_first, rotated_second], dim=-1) + v


class ConvPositionalEncoding(nn.Module):
    def __init__(self, depth: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(
            depth, depth, kernel_size, padding=kernel_size // 2, groups=depth
        )
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 0)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        return x.permute(0, 2, 1)


class ConvolutionalPositionalEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, kernel_size: int = 3, **kwargs):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.conv_positional_encoding = ConvPositionalEncoding(d_model, kernel_size)

    def forward(self, x, v):
        x = self.embedding(x)
        return self.conv_positional_encoding(x) + v


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len: int, model_dim: int):
        super().__init__()
        self.positional_encoding = nn.Parameter(torch.zeros(1, max_len, model_dim))

    def forward(self, x):
        return x + self.positional_encoding[:, : x.size(1), :]


class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, max_len: int = 100):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.positional_encoding = LearnablePositionalEncoding(max_len, d_model)

    def forward(self, x, v):
        x = self.embedding(x)
        return self.positional_encoding(x) + v


def select_embedding(embedding_keyword: str):
    if embedding_keyword == "rope":
        return RotaryPositionalEmbedding
    if embedding_keyword == "convolution":
        return ConvolutionalPositionalEmbedding
    if embedding_keyword == "attention":
        return LearnablePositionalEmbedding
    return PositionalEmbedding


class BaseAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, **kwargs):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
            **kwargs,
        )
        self.layernorm = nn.LayerNorm(embed_dim)


class GlobalSelfAttention(BaseAttention):
    def forward(self, x, pad_mask):
        x_ln = self.layernorm(x)
        attn_output, _ = self.mha(x_ln, x_ln, x_ln, key_padding_mask=pad_mask)
        return x + attn_output


class CausalSelfAttention(BaseAttention):
    def forward(self, x, pad_mask):
        _, seq_len, _ = x.shape
        attn_mask = torch.triu(torch.ones((seq_len, seq_len), device=x.device), diagonal=1).bool()
        x_ln = self.layernorm(x)
        attn_output, _ = self.mha(x_ln, x_ln, x_ln, attn_mask=attn_mask)
        return x + attn_output


class FeedForward(nn.Module):
    def __init__(self, d_model: int, dff_ratio: int, dropout_rate: float = 0.1):
        super().__init__()
        dff = int(dff_ratio * d_model)
        self.seq = nn.Sequential(
            nn.Linear(d_model, dff),
            nn.GELU(),
            nn.Linear(dff, d_model),
            nn.Dropout(dropout_rate),
        )
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x_ln = self.layer_norm(x)
        return x + self.seq(x_ln)


class GenoaDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dff_ratio: int,
        dropout_rate: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()
        attention_cls = CausalSelfAttention if causal else GlobalSelfAttention
        self.self_attention = attention_cls(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout_rate,
        )
        self.ffn = FeedForward(d_model, dff_ratio, dropout_rate)

    def forward(self, x, pad_mask):
        x = self.self_attention(x[0], pad_mask)
        x = self.ffn(x)
        return (x,)


class Decoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        dff_ratio: int,
        vocab_size: int,
        dropout_rate: float = 0.1,
        embedding: str = "positional",
        causal: bool = True,
        max_len: int = 150,
    ):
        super().__init__()
        embedding_cls = select_embedding(embedding_keyword=embedding)
        self.embedding = embedding_cls(vocab_size=vocab_size, d_model=d_model, max_len=max_len)
        self.dec_layers = nn.ModuleList(
            [
                GenoaDecoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    dff_ratio=dff_ratio,
                    dropout_rate=dropout_rate,
                    causal=causal,
                )
                for _ in range(num_layers)
            ]
        )
        self.layernorm = nn.LayerNorm(d_model)

    def forward(self, x, v, pad_mask):
        x = self.embedding(x, v)
        for layer in self.dec_layers:
            x = layer(x, pad_mask)
        return self.layernorm(x[0])


class MatraGenoaDecoder(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 10,
        num_layers: int = 2,
        d_model: int = 128,
        num_heads: int = 2,
        dff_ratio: int = 1,
        dropout_rate: float = 0.1,
        embedding: str = "positional",
        causal: bool = True,
        max_len: int = 150,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.decoder = Decoder(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            dff_ratio=dff_ratio,
            vocab_size=vocab_size,
            dropout_rate=dropout_rate,
            embedding=embedding,
            causal=causal,
            max_len=max_len,
        )
        self.final_layer = nn.Linear(d_model, vocab_size)
        dff = int(dff_ratio * d_model)
        self.amt_layers = nn.Sequential(
            nn.Linear(d_model, dff // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(dff // 2, dff // 4),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(dff // 4, dff // 8),
            nn.GELU(),
            nn.Linear(dff // 8, dff // 16),
            nn.ReLU(),
            nn.Linear(dff // 16, 1),
        )

    def forward(self, x, v, pad_mask):
        x_dec = self.decoder(x, v, pad_mask)
        logits = self.final_layer(x_dec)
        amt = self.amt_layers(x_dec).squeeze(-1)
        return logits, amt


def token_loss(labels, logits, class_weight=None):
    mask = labels != 0
    loss = F.cross_entropy(
        logits.permute(0, 2, 1),
        labels,
        weight=class_weight,
        reduction="none",
    )
    loss = loss * mask
    return loss.sum() / mask.sum()


def amt_loss(val_true, val_pred):
    mask = ~torch.isinf(val_true)
    val_true = torch.where(mask, val_true, torch.tensor(0.0, device=val_true.device))
    loss = (val_true - val_pred) ** 2
    loss = loss * mask
    return loss.sum() / mask.sum()


def genoa_loss(labels, values, logits, values_pred, token_weight, reg_weight, class_weight):
    return token_weight * token_loss(labels, logits, class_weight) + reg_weight * amt_loss(
        values, values_pred
    )


def genoa_last_loss(labels, values, logits, values_pred, token_weight, reg_weight):
    return token_weight * token_loss(labels, logits) + reg_weight * last_amt_loss(
        values, values_pred
    )


def last_amt_loss(val_true, val_pred):
    mask = ~torch.isinf(val_true)
    val_true = torch.where(mask, val_true, torch.tensor(0.0, device=val_true.device))
    val_true = val_true[:, -1]
    val_pred = val_pred[:, -1]
    loss = (val_true - val_pred) ** 2
    return loss.mean()


def masked_accuracy(labels, pred):
    mask = labels != 0
    predicted = pred.argmax(dim=-1)
    correct = (predicted == labels) * mask
    return correct.sum().float() / mask.sum().float()


def masked_accuracy2(labels, pred):
    predicted = pred.argmax(dim=-1)
    return (predicted == labels).float().mean()


def amt_mae(val_true, val_pred):
    mask = ~torch.isinf(val_true)
    val_true = torch.where(mask, val_true, torch.tensor(0.0, device=val_true.device))
    loss = torch.abs(val_true - val_pred)
    loss = loss * mask
    return loss.sum() / mask.sum()


def last_amt_mae(val_true, val_pred):
    mask = ~torch.isinf(val_true)
    val_true = torch.where(mask, val_true, torch.tensor(0.0, device=val_true.device))
    val_true = val_true[:, -1]
    val_pred = val_pred[:, -1]
    return torch.abs(val_true - val_pred).mean()
