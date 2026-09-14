from matra_genoa import DEFAULT_MODEL_NAME, MatraGenoa, Vocab
from matra_genoa.model import DecodedStructure

INVALID_SEQUENCES = ["AMT 2 STOP ELMS Li O STOP", "AMT 3 STOP ELMS Fe O STOP"]


def test_complete_returns_requested_number_of_sequences():
    model = MatraGenoa(pretrained=False, vocab=Vocab())
    outputs = model.complete(["AMT 2 STOP ELMS"], forward=2)
    assert len(outputs) == 1
    assert len(outputs[0].split()) >= 4


def test_complete_clamps_forward_to_model_max_len():
    model = MatraGenoa(pretrained=False, vocab=Vocab(), d_model=16, num_heads=2)
    long_seq = " ".join(["AMT"] * (model.config["max_len"] - 1))
    outputs = model.complete([long_seq], forward=5, T=0)
    assert len(outputs[0].split()) == model.config["max_len"]


def test_generate_uses_condition_when_provided():
    model = MatraGenoa(pretrained=False, vocab=Vocab())
    outputs = model.generate(
        n=2,
        forward=5,
        condition="AMT 2 STOP",
        order=["ELMS", "STOICH", "WYCKOFF", "WYCKOFF_ELEM", "WYCKOFF_COORDS", "LATTICE"],
    )
    assert len(outputs) == 2
    assert all(sequence.startswith("AMT 2 STOP") for sequence in outputs)


def test_generate_without_order_strips_present_blocks():
    model = MatraGenoa(pretrained=False, vocab=Vocab())
    outputs = model.generate(n=1, forward=1, condition="AMT 2 STOP")
    assert len(outputs) == 1
    assert outputs[0].startswith("AMT 2 STOP")


def test_generate_rejects_explicit_order_overlapping_condition():
    model = MatraGenoa(pretrained=False, vocab=Vocab())
    try:
        model.generate(n=1, forward=1, condition="AMT 2 STOP", order=["AMT"])
        raise AssertionError("expected ValueError for order/condition overlap")
    except ValueError as exc:
        assert "AMT" in str(exc)


def test_export_and_load_checkpoint_roundtrip(tmp_path):
    model = MatraGenoa(pretrained=False, vocab=Vocab(), d_model=16, num_heads=2)
    checkpoint_path = tmp_path / "model.ckpt"
    model.export_checkpoint(checkpoint_path)

    loaded = MatraGenoa.load_from_checkpoint(checkpoint_path)

    assert isinstance(loaded, MatraGenoa)
    assert loaded.vocab.get("AMT") == model.vocab.get("AMT")
    assert loaded.config["d_model"] == model.config["d_model"]


def test_default_model_name_constant():
    assert DEFAULT_MODEL_NAME == "Matra-Genoa-MPAS"


def test_decode_only_valid_false_returns_one_result_per_sequence():
    model = MatraGenoa(pretrained=False, vocab=Vocab())
    decoded = model.decode(INVALID_SEQUENCES, only_valid=False)
    assert len(decoded) == len(INVALID_SEQUENCES)
    assert all(isinstance(d, DecodedStructure) for d in decoded)
    assert all(d.structure is None and not d.valid for d in decoded)


def test_decode_only_valid_filters_out_invalid_sequences():
    model = MatraGenoa(pretrained=False, vocab=Vocab())
    decoded = model.decode(INVALID_SEQUENCES, only_valid=True)
    assert decoded == []


def test_decode_progress_prints_summary_with_stage_counts(capsys):
    model = MatraGenoa(pretrained=False, vocab=Vocab())
    model.decode(INVALID_SEQUENCES, only_valid=False, progress=True)
    summary_line = capsys.readouterr().out.strip().splitlines()[-1]
    assert summary_line == (
        "Decoded 2 sequences: valid=0 (0.0%) bond_consistent=0 (0.0%) "
        "symm_consistent=0 (0.0%) fully_consistent=0 (0.0%)"
    )


def test_decode_parallel_matches_serial():
    model = MatraGenoa(pretrained=False, vocab=Vocab())
    serial = model.decode(INVALID_SEQUENCES, n_jobs=0, only_valid=False)
    parallel = model.decode(INVALID_SEQUENCES, n_jobs=2, only_valid=False)
    assert [d.valid for d in serial] == [d.valid for d in parallel]
    assert [d.sequence for d in serial] == [d.sequence for d in parallel]


def test_generate_structures_returns_one_result_per_sample_when_not_filtered():
    model = MatraGenoa(pretrained=False, vocab=Vocab())
    decoded = model.generate_structures(
        n=2,
        forward=3,
        condition="AMT 2 STOP",
        order=["ELMS", "STOICH", "WYCKOFF", "WYCKOFF_ELEM", "WYCKOFF_COORDS", "LATTICE"],
        only_valid=False,
    )
    assert len(decoded) == 2
    assert all(isinstance(d, DecodedStructure) for d in decoded)


def test_generate_structures_pipelined_runs_and_returns_one_result_per_sample():
    model = MatraGenoa(pretrained=False, vocab=Vocab())
    decoded = model.generate_structures(
        n=2,
        forward=3,
        condition="AMT 2 STOP",
        order=["ELMS", "STOICH", "WYCKOFF", "WYCKOFF_ELEM", "WYCKOFF_COORDS", "LATTICE"],
        decode_jobs=1,
        only_valid=False,
    )
    assert len(decoded) == 2
    assert all(isinstance(d, DecodedStructure) for d in decoded)


def test_generate_structures_pipelined_matches_sequential():
    # decode_jobs>=1 collects results as background futures complete, so
    # order isn't guaranteed to match the sequential path — compare as sets.
    model = MatraGenoa(pretrained=False, vocab=Vocab())
    kwargs = dict(
        n=2,
        forward=3,
        T=0,
        condition="AMT 2 STOP",
        order=["ELMS", "STOICH", "WYCKOFF", "WYCKOFF_ELEM", "WYCKOFF_COORDS", "LATTICE"],
        only_valid=False,
    )
    sequential = model.generate_structures(decode_jobs=0, **kwargs)
    pipelined = model.generate_structures(decode_jobs=1, **kwargs)
    assert {(d.sequence, d.valid) for d in sequential} == {
        (d.sequence, d.valid) for d in pipelined
    }
