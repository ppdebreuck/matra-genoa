"""Vocabulary utilities for Matra Genoa token sequences."""

from __future__ import annotations

from matra_genoa.constants import ELEMENTS


class Vocab:
    """Tokenizer vocabulary for Genoa sequences."""

    def __init__(self, max_tokens: int = 2000, token2idx: dict[str, int] | None = None):
        if token2idx is None:
            self.token2idx = {
                f"FUTURE_{idx:03d}": idx for idx in range(max_tokens)
            }
            self.last_future = 0
            self.max_tokens = max_tokens
        else:
            self.token2idx = token2idx
            self.last_future = 0
            for token, idx in self.token2idx.items():
                if idx == 0:
                    continue
                if token.startswith("FUTURE_"):
                    self.last_future = idx
                    break
            self.max_tokens = len(self.token2idx)

        self.idx2token = {idx: token for token, idx in self.token2idx.items()}
        self.add("PAD")
        self.add("C*")
        self._set_base_tokens()

    def _set_base_tokens(self) -> None:
        for element in ELEMENTS.values():
            self.add(element)

        for value in range(1, 400):
            self.add(str(value))

        self.add("STOP")

        for value in range(1, 231):
            self.add(f"S{value}")

        for value in range(1, 991):
            self.add(f"W{value}")

        for token in [
            "AMT",
            "ELMS",
            "STOICH",
            "FRAC",
            "SPACEGROUP",
            "WYCKOFF",
            "WYCKOFF_ELEM",
            "WYCKOFF_COORDS",
            "LATTICE",
            "GLOBALSTOP",
        ]:
            self.add_prop(token)

    def add(self, token: str) -> None:
        if token in self.token2idx:
            return

        if self.last_future >= self.max_tokens:
            raise RuntimeError(
                f"Max tokens exceeded ({self.max_tokens}). Create a new Matra model "
                "with a larger vocabulary."
            )

        future_token = f"FUTURE_{self.last_future:03d}"
        self.token2idx[token] = self.token2idx.pop(future_token)
        self.idx2token[self.last_future] = token
        self.last_future += 1

    def add_prop(self, prop: str) -> None:
        self.add(prop.upper())

    def update_props(self, props: list[str]) -> None:
        for prop in props:
            self.add_prop(prop)

    def get(self, key: str) -> int:
        return self.token2idx[key]

    def get_by_idx(self, idx: int) -> str:
        return self.idx2token[idx]

    def as_dict(self) -> dict[str, int]:
        return self.token2idx
