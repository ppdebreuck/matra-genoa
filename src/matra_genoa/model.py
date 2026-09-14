"""Inference-only model wrapper for Matra Genoa."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor, wait
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from pymatgen.core import Structure
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from matra_genoa.checkpoints import (
    DEFAULT_MODEL_NAME,
    available_model_names,
    ensure_checkpoint,
)
from matra_genoa.data import GenoaDataset, batch_padding
from matra_genoa.decoder import MatraGenoaDecoder
from matra_genoa.utils import reconstruct
from matra_genoa.version import __version__
from matra_genoa.vocab import Vocab


@dataclass
class DecodedStructure:
    """Result of reconstructing one Genoa sequence into a pymatgen ``Structure``."""

    sequence: str
    structure: Structure | None
    valid: bool
    bond_consistent: bool
    symm_consistent: bool
    spg_consistent: bool

    @property
    def is_fully_consistent(self) -> bool:
        return self.valid and self.bond_consistent and self.symm_consistent and self.spg_consistent


def _decode_one(sequence: str, verbose: bool) -> DecodedStructure:
    try:
        structure, (valid, bond_ok, symm_ok, spg_ok, _) = reconstruct(
            sequence, get_consistent=True, verbose=verbose
        )
    except Exception:
        structure, (valid, bond_ok, symm_ok, spg_ok) = None, (False, False, False, False)
    return DecodedStructure(sequence, structure, valid, bond_ok, symm_ok, spg_ok)


_DECODE_STAGES = ("valid", "bond_consistent", "symm_consistent", "spg_consistent")


def _decode_stats_update(stats: dict[str, int], result: DecodedStructure) -> None:
    if result.valid:
        stats["valid"] += 1
        if result.bond_consistent:
            stats["bond_consistent"] += 1
            if result.symm_consistent:
                stats["symm_consistent"] += 1
                if result.spg_consistent:
                    stats["spg_consistent"] += 1


def _decode_stats_postfix(stats: dict[str, int], n_done: int) -> dict[str, str]:
    return {
        stage: f"{stats[stage]} ({100 * stats[stage] / n_done:.0f}%)" if n_done else "0"
        for stage in _DECODE_STAGES
    }


def _decode_pct(n: int, total: int) -> str:
    return f"{100 * n / total:.1f}%" if total else "0%"


def _decode_stats_summary(stats: dict[str, int], total: int) -> str:
    return (
        f"Decoded {total} sequences: "
        f"valid={stats['valid']} ({_decode_pct(stats['valid'], total)}) "
        f"bond_consistent={stats['bond_consistent']} ({_decode_pct(stats['bond_consistent'], total)}) "
        f"symm_consistent={stats['symm_consistent']} ({_decode_pct(stats['symm_consistent'], total)}) "
        f"fully_consistent={stats['spg_consistent']} ({_decode_pct(stats['spg_consistent'], total)})"
    )


class MatraGenoa(torch.nn.Module):
    """Inference-only transformer used to generate crystal sequences.

    Public usage is centered on named hosted checkpoints:

    - ``MatraGenoa()`` loads the default ``Matra-Genoa-MPAS`` model.
    - ``MatraGenoa(model_name="Matra-Genoa-MP")`` loads the MP model.
    """

    def __init__(
        self,
        model_name: str | None = DEFAULT_MODEL_NAME,
        *,
        checkpoint_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        verbose: bool = True,
        pretrained: bool = True,
        work_dir: str | Path = "matra_work_dir",
        num_layers: int = 2,
        d_model: int = 128,
        num_heads: int = 4,
        dff_ratio: int = 1,
        dropout_rate: float = 0.1,
        embedding: str = "positional",
        vocab: Vocab | None = None,
        props: list[str] | None = None,
        max_len: int = 150,
        **kwargs,
    ):
        super().__init__()
        self.__matra_version__ = __version__
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name or DEFAULT_MODEL_NAME
        self.checkpoint_path = None

        if pretrained:
            resolved_checkpoint = (
                Path(checkpoint_path)
                if checkpoint_path
                else ensure_checkpoint(
                    self.model_name,
                    root=cache_dir,
                    verbose=verbose,
                )
            )
            checkpoint = torch.load(
                resolved_checkpoint,
                map_location="cpu",
                weights_only=False,
            )
            checkpoint_vocab = Vocab(token2idx=checkpoint["vocab"])
            config = self._config_from_checkpoint(checkpoint)

            self.vocab = checkpoint_vocab
            self.props = config.get("props", [])
            self.config = self._normalize_config(config, work_dir=self.work_dir)
            self.decoder = self._build_decoder(self.config)
            self._load_checkpoint_weights(checkpoint)
            self.checkpoint_path = resolved_checkpoint
            self.eval()
            return

        self.vocab = vocab or Vocab()
        self.props = props or []
        self.config = self._normalize_config(
            {
                "num_layers": num_layers,
                "d_model": d_model,
                "num_heads": num_heads,
                "dff_ratio": dff_ratio,
                "dropout_rate": dropout_rate,
                "embedding": embedding,
                "props": self.props,
                "max_len": max_len,
            },
            work_dir=self.work_dir,
        )
        self.decoder = self._build_decoder(self.config)

    @staticmethod
    def available_models() -> list[str]:
        """Return the hosted model names available to public users."""

        return available_model_names()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, x_tokens, x_embeddings, pad_mask) -> Any:
        return self.decoder(x_tokens, x_embeddings, pad_mask)

    def export_checkpoint(self, path: str | Path) -> None:
        """Save model weights and metadata in the public inference format."""

        payload = {
            "state_dict": self.state_dict(),
            "vocab": self.vocab.as_dict(),
            "config": self.config,
            "__matra_version__": self.__matra_version__,
        }
        torch.save(payload, path)

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        map_location: str | torch.device | None = None,
        **overrides,
    ) -> "MatraGenoa":
        """Load a model from a local checkpoint path."""

        model = cls(
            checkpoint_path=checkpoint_path,
            pretrained=True,
            verbose=False,
            **overrides,
        )
        if map_location is not None:
            model.to(map_location)
        return model

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        cache_dir: str | Path | None = None,
        verbose: bool = True,
    ) -> "MatraGenoa":
        """Explicit named-model constructor mirroring the default ``__init__`` flow."""

        return cls(model_name=model_name, cache_dir=cache_dir, verbose=verbose)

    @staticmethod
    def _config_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
        config = dict(checkpoint.get("config", {}))
        if not config and "hyper_parameters" in checkpoint:
            supported = {
                "work_dir",
                "num_layers",
                "d_model",
                "num_heads",
                "dff_ratio",
                "dropout_rate",
                "embedding",
                "props",
                "max_len",
            }
            config = {
                key: value
                for key, value in checkpoint["hyper_parameters"].items()
                if key in supported
            }
        return config

    @staticmethod
    def _normalize_config(config: dict[str, Any], *, work_dir: Path) -> dict[str, Any]:
        return {
            "work_dir": str(work_dir),
            "num_layers": config.get("num_layers", 2),
            "d_model": config.get("d_model", 128),
            "num_heads": config.get("num_heads", 4),
            "dff_ratio": config.get("dff_ratio", 1),
            "dropout_rate": config.get("dropout_rate", 0.1),
            "embedding": config.get("embedding", "positional"),
            "props": config.get("props", []),
            "max_len": config.get("max_len", 150),
        }

    def _build_decoder(self, config: dict[str, Any]) -> MatraGenoaDecoder:
        return MatraGenoaDecoder(
            vocab_size=self.vocab.max_tokens,
            num_layers=config["num_layers"],
            d_model=config["d_model"],
            num_heads=config["num_heads"],
            dff_ratio=config["dff_ratio"],
            dropout_rate=config["dropout_rate"],
            embedding=config["embedding"],
            max_len=config["max_len"],
        )

    def _load_checkpoint_weights(self, checkpoint: dict[str, Any]) -> None:
        state_dict = checkpoint.get("state_dict", checkpoint)
        if "class_weight" in state_dict:
            state_dict = {
                key: value for key, value in state_dict.items() if key != "class_weight"
            }
        self.load_state_dict(state_dict, strict=False)

    def _predict_tokens(
        self,
        state: list[str],
        batch_size: int,
        n_jobs: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        dataset = GenoaDataset(
            data=state,
            vocab=self.vocab,
            d_model=self.config["d_model"],
            train=False,
        )
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=partial(batch_padding, train=False),
            num_workers=n_jobs,
            pin_memory=self.device.type == "cuda",
        )

        max_len = max(len(seq.split()) for seq in state) + 10
        logits = torch.full((len(state), max_len, self.vocab.max_tokens), 0.0)
        values = torch.full((len(state), max_len), 0.0)

        with torch.no_grad():
            for batch_idx, (x_tokens, x_embeddings, pad_mask) in enumerate(dataloader):
                x_tokens = x_tokens.to(self.device, non_blocking=True)
                x_embeddings = x_embeddings.to(self.device, non_blocking=True)
                pad_mask = pad_mask.to(self.device, non_blocking=True)
                logits_pred, values_pred = self.decoder(
                    x_tokens, x_embeddings, pad_mask
                )
                batch_seq_len = logits_pred.shape[1]
                start = batch_idx * batch_size
                stop = start + logits_pred.shape[0]
                logits[start:stop, :batch_seq_len, :] = logits_pred.cpu()
                values[start:stop, :batch_seq_len] = values_pred.cpu()

        return np.array(logits), np.array(values)

    @staticmethod
    def _present_blocks(seq: str) -> set[str]:
        """Names of blocks already started (completed or in progress) in ``seq``."""

        return {chunk.split()[0] for chunk in seq.split(" STOP ") if chunk.split()}

    def complete(
        self,
        text: list[str],
        forward: int = 1,
        T: float = 0,
        order: list[str] | None = None,
        batch_size: int = 128,
        n_jobs: int = 0,
        progress: bool = False,
        _on_finished: Callable[[list[str]], None] | None = None,
    ) -> list[str]:
        """Autoregressively continue one or more partial Genoa sequences.

        ``order`` must only list blocks that still need to be generated: any
        block already completed or in progress in ``text`` (i.e. any token
        that starts a " STOP "-delimited chunk) must not appear in ``order``,
        or a ``ValueError`` is raised.

        When ``progress``, a live progress bar tracks how many sequences have
        finished out of the total requested — useful since large batches can
        take a while and would otherwise show no feedback until done.
        """

        order = list(order or [])
        if order:
            order_set = set(order)
            for seq in text:
                overlap = order_set & self._present_blocks(seq)
                if overlap:
                    raise ValueError(
                        f"order contains block(s) {sorted(overlap)} already present "
                        f"in condition {seq!r}; remove completed/in-progress blocks "
                        "from order before calling complete()/generate()."
                    )

        last_token_idx = [len(seq.split()) for seq in text]
        # The model's positional embedding is a fixed-size buffer sized to
        # config["max_len"]; feeding it a longer sequence errors out with a
        # shape-mismatch deep inside the decoder. Clamp forward so no
        # sequence can grow past that cap, regardless of what was requested.
        max_len = self.config["max_len"]
        longest_input = max(last_token_idx, default=0)
        forward = max(0, min(forward, max_len - longest_input))
        state = [str(seq) for seq in text]
        order.reverse()
        order = [order.copy() for _ in state]

        last_tokens = [seq.split()[-1] if seq.split() else -1 for seq in state]
        current_block = []
        for seq in state:
            tokens = seq.split()
            if tokens and tokens[-1] != "STOP":
                chunks = [chunk.split() for chunk in seq.split(" STOP ") if chunk.split()]
                current_block.append(chunks[-1][0] if chunks else -1)
            else:
                current_block.append(-1)
        c_id = self.vocab.get("C*")
        spg_ids = [self.vocab.get(f"S{i}") for i in range(1, 231)]
        self.decoder.eval()
        final_state = []
        total = len(text)

        pbar = tqdm(total=total) if progress else None
        try:
            for step_id in range(forward):
                if not state:
                    break

                logits, values = self._predict_tokens(
                    state=state,
                    batch_size=batch_size,
                    n_jobs=n_jobs,
                )
                next_tokens = []
                finished_seqs = []
                not_finished_seqs = []

                for index in range(logits.shape[0]):
                    if last_tokens[index] == "STOP" and order[index]:
                        next_tokens.append(order[index].pop())
                    else:
                        sample_idx = last_token_idx[index] - 1 + step_id
                        if T > 0.1 and current_block[index] not in [
                            "WYCKOFF_COORDS",
                            "LATTICE",
                        ]:
                            probs = np.exp((1 / T) * logits[index, sample_idx, :])
                            probs = probs / np.sum(probs)
                            predicted_id = np.random.choice(
                                np.arange(0, len(probs)), p=probs
                            )
                        else:
                            predicted_id = np.argmax(logits[index, sample_idx, :])

                        if predicted_id == c_id:
                            next_tokens.append(f"C*{float(values[index, sample_idx]):.4f}")
                        else:
                            if predicted_id in spg_ids and np.random.rand() < 0.10:
                                predicted_id = np.random.choice(spg_ids)
                            next_tokens.append(self.vocab.get_by_idx(predicted_id))

                    if next_tokens[-1] == "GLOBALSTOP":
                        finished_seqs.append(index)
                    else:
                        not_finished_seqs.append(index)
                    if last_tokens[index] == "STOP":
                        current_block[index] = next_tokens[index]

                last_tokens = next_tokens
                state = [seq + " " + token for seq, token in zip(state, next_tokens)]
                newly_finished = [state[j] for j in finished_seqs]
                final_state.extend(newly_finished)
                if _on_finished is not None and newly_finished:
                    _on_finished(newly_finished)
                state = [state[j] for j in not_finished_seqs]
                last_token_idx = [last_token_idx[j] for j in not_finished_seqs]
                last_tokens = [last_tokens[j] for j in not_finished_seqs]

                if pbar is not None:
                    pbar.update(len(finished_seqs))

            # Sequences that never hit GLOBALSTOP within the forward budget
            # are still returned as-is — route them through the same hook
            # and progress accounting as sequences that finished normally.
            final_state.extend(state)
            if _on_finished is not None and state:
                _on_finished(state)
            if pbar is not None:
                pbar.update(len(state))
        finally:
            if pbar is not None:
                pbar.close()

        return final_state

    def generate(
        self,
        n: int = 1,
        forward: int = 150,
        T: float = 0,
        batch_size: int = 128,
        condition: str | None = None,
        order: list[str] | None = None,
        n_jobs: int = 0,
        progress: bool = False,
        _on_finished: Callable[[list[str]], None] | None = None,
    ) -> list[str]:
        """Generate complete sequences from a short conditioning prompt.

        If ``order`` is not given, it defaults to the canonical block order
        with any block already present in ``condition`` removed, so a caller
        can pass a partial ``condition`` without also curating ``order``. To
        instead let the model choose block order and content freely, pass
        ``order=[]`` explicitly.

        See :meth:`complete` for what ``progress`` shows.
        """

        if condition is None:
            condition = "EHULL_DISC EH0"
        if order is None:
            default_order = [
                "SPACEGROUP",
                "AMT",
                "ELMS",
                "STOICH",
                "WYCKOFF",
                "WYCKOFF_ELEM",
                "WYCKOFF_COORDS",
                "LATTICE",
                "EHULL",
            ]
            present = self._present_blocks(condition)
            order = [block for block in default_order if block not in present]

        state = [condition or "AMT" for _ in range(n)]
        return self.complete(
            state,
            forward=forward,
            T=T,
            batch_size=batch_size,
            order=order,
            n_jobs=n_jobs,
            progress=progress,
            _on_finished=_on_finished,
        )

    def decode(
        self,
        sequences: list[str],
        n_jobs: int = 0,
        only_valid: bool = True,
        verbose: bool = False,
        progress: bool = False,
    ) -> list[Structure] | list[DecodedStructure]:
        """Reconstruct Genoa sequence strings into pymatgen ``Structure`` objects.

        Works on the output of :meth:`complete`/:meth:`generate`, or any other
        list of Genoa sequence strings. Reconstruction is CPU-bound; pass
        ``n_jobs > 1`` to parallelize it across worker processes.

        If ``only_valid`` (default), returns only the successfully and fully
        consistently reconstructed structures as a plain list. Otherwise
        returns one :class:`DecodedStructure` per input sequence, in order,
        including failed reconstructions (``structure=None``).

        When ``progress``, a live progress bar tracks running success rates
        (parseable / bond-consistent / symmetry-consistent / fully
        consistent) as sequences are decoded, useful to gauge yield early on
        large batches, plus a one-line summary once decoding finishes.
        """

        worker = partial(_decode_one, verbose=verbose)

        if n_jobs <= 1:
            iterator = (worker(seq) for seq in sequences)
            executor = None
        else:
            spawn_ctx = multiprocessing.get_context("spawn")
            executor = ProcessPoolExecutor(max_workers=n_jobs, mp_context=spawn_ctx)
            iterator = executor.map(worker, sequences)

        decoded: list[DecodedStructure] = []
        stats = dict.fromkeys(_DECODE_STAGES, 0)
        pbar = tqdm(total=len(sequences)) if progress else None
        try:
            for result in iterator:
                decoded.append(result)
                _decode_stats_update(stats, result)
                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix(_decode_stats_postfix(stats, len(decoded)))
        finally:
            if executor is not None:
                executor.shutdown()
            if pbar is not None:
                pbar.close()

        if progress:
            print(_decode_stats_summary(stats, len(decoded)))

        if only_valid:
            return [d.structure for d in decoded if d.is_fully_consistent]
        return decoded

    def generate_structures(
        self,
        n: int = 1,
        forward: int = 150,
        T: float = 0,
        batch_size: int = 128,
        condition: str | None = None,
        order: list[str] | None = None,
        n_jobs: int = 0,
        decode_jobs: int = 0,
        only_valid: bool = True,
        verbose: bool = False,
        progress: bool = False,
    ) -> list[Structure] | list[DecodedStructure]:
        """Generate sequences and reconstruct them into pymatgen ``Structure`` objects.

        ``n_jobs`` controls dataloading during generation (see :meth:`generate`).

        With ``decode_jobs=0`` (default), this is a simple two-phase wrapper
        around :meth:`generate` followed by :meth:`decode` — lowest overhead,
        best for small batches.

        With ``decode_jobs >= 1``, decoding is pipelined with generation:
        each sequence is reconstructed on a background CPU worker as soon as
        it finishes generating, instead of waiting for the whole batch, so
        generation (which can run on a GPU) and decoding (always CPU-bound)
        overlap. ``progress`` then shows one combined bar — how many of the
        ``n`` requested structures are done, with live valid / bond-consistent
        / symm-consistent / spg-consistent rates — rather than two separate
        bars for generation and decoding. Result order then reflects decode
        completion order rather than generation order.
        """

        if decode_jobs < 1:
            sequences = self.generate(
                n=n,
                forward=forward,
                T=T,
                batch_size=batch_size,
                condition=condition,
                order=order,
                n_jobs=n_jobs,
                progress=progress,
            )
            return self.decode(
                sequences,
                n_jobs=decode_jobs,
                only_valid=only_valid,
                verbose=verbose,
                progress=progress,
            )

        worker = partial(_decode_one, verbose=verbose)
        decoded: list[DecodedStructure] = []
        stats = dict.fromkeys(_DECODE_STAGES, 0)
        pbar = tqdm(total=n) if progress else None
        pending: set = set()

        def collect(futures) -> None:
            for future in futures:
                result = future.result()
                decoded.append(result)
                _decode_stats_update(stats, result)
                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix(_decode_stats_postfix(stats, len(decoded)))

        spawn_ctx = multiprocessing.get_context("spawn")
        try:
            with ProcessPoolExecutor(max_workers=decode_jobs, mp_context=spawn_ctx) as executor:

                def on_finished(seqs: list[str]) -> None:
                    nonlocal pending
                    for seq in seqs:
                        pending.add(executor.submit(worker, seq))
                    done, pending = wait(pending, timeout=0)
                    collect(done)

                self.generate(
                    n=n,
                    forward=forward,
                    T=T,
                    batch_size=batch_size,
                    condition=condition,
                    order=order,
                    n_jobs=n_jobs,
                    _on_finished=on_finished,
                )
                done, pending = wait(pending)
                collect(done)
        finally:
            if pbar is not None:
                pbar.close()

        if progress:
            print(_decode_stats_summary(stats, len(decoded)))

        if only_valid:
            return [d.structure for d in decoded if d.is_fully_consistent]
        return decoded
