"""Minimal script-based example for loading a Matra Genoa checkpoint."""

from pathlib import Path

from matra_genoa import MatraGenoa
from matra_genoa.utils import reconstruct


def main() -> None:
    model = MatraGenoa()
    sequences = model.generate(n=2, T=0.8)
    print(sequences[0])

    output_path = Path("generated_example.cif")
    structure = reconstruct(sequences[0], filename=output_path)
    print(structure)
    print(f"Saved CIF to {output_path}")


if __name__ == "__main__":
    main()
