"""Legacy utility helpers for Matra Genoa.

This module is kept for backward compatibility, but new code should prefer
smaller public modules such as ``matra.model``, ``matra.vocab``, and
``matra.checkpoints``.
"""

import itertools
import logging
import math
import re
import sys
from typing import Callable, Dict, List, Tuple, Union

import numpy as np
import pandas as pd
import sympy as sp
import torch
from pymatgen.core import Composition, Lattice, Structure
from pymatgen.core.operations import SymmOp
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.spatial import cKDTree

try:
    import h5py
except ImportError:  # pragma: no cover - optional dependency
    h5py = None

try:
    import smact
    from smact.screening import pauling_test
except ImportError:  # pragma: no cover - optional dependency
    smact = None
    pauling_test = None

from matra_genoa.constants import (
    CRYSTAL_SYSTEMS,
    ELEMENTS,
    LATTICE_SCALE,
    POSITIONS,
)

OPERATORS = {
    wid: list(map(SymmOp.from_xyz_str, xyz_strs)) for wid, xyz_strs in POSITIONS.items()
}

# Setting up Logger
LOG = logging.getLogger("MaTra")
LOG.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
if not LOG.handlers:
    LOG.addHandler(handler)


class HDF5StructureReader:
    def __init__(self, hdf5_path):
        """
        Initialize the HDF5StructureReader with the path to the HDF5 file.

        Parameters:
        - hdf5_path (str): Path to the HDF5 file.
        """
        if h5py is None:
            raise ImportError("h5py is required to use HDF5StructureReader.")
        self.hdf5_path = hdf5_path

    def get_length(self):
        """
        Get the number of structures stored in the HDF5 file.

        Returns:
        - int: Number of structures stored in the HDF5 file.
        """
        with h5py.File(self.hdf5_path, "r") as hdf:
            index_dset = hdf["index"]
            num_structures = len(index_dset) - 1
        return num_structures

    def get(self, idx):
        """
        Given an index 'idx', reads the HDF5 dataset and returns the pymatgen structure at that index.

        Parameters:
        - idx (int): Index of the structure to read.

        Returns:
        - pymatgen.core.Structure: Reconstructed structure from the dataset.
        """
        with h5py.File(self.hdf5_path, "r") as hdf:
            coords_dset = hdf["coords"]
            lattices_dset = hdf["lattices"]
            species_dset = hdf["species"]
            index_dset = hdf["index"]

            start_idx = index_dset[idx]
            end_idx = index_dset[idx + 1]

            lattice_params = lattices_dset[idx]
            lattice = Lattice.from_parameters(*lattice_params)

            coords = coords_dset[start_idx:end_idx]
            species = species_dset[start_idx:end_idx]

            structure = Structure(lattice, species, coords)

        return structure

    def get_e_form(self, idx):
        """
        Given an index 'idx', reads the HDF5 dataset and returns the e_form at that index.

        Parameters:
        - idx (int): Index of the structure to read.

        Returns:
        - float: e_form from the dataset.
        """
        with h5py.File(self.hdf5_path, "r") as hdf:
            e_form = hdf["e_form"][idx]

        return e_form

    def get_ehull(self, idx):
        """
        Given an index 'idx', reads the HDF5 dataset and returns the ehull at that index.

        Parameters:
        - idx (int): Index of the structure to read.

        Returns:
        - float: ehull from the dataset.
        """
        with h5py.File(self.hdf5_path, "r") as hdf:
            e_form = hdf["ehull"][idx]

        return e_form

    def get_band_gap_dir(self, idx):
        """
        Given an index 'idx', reads the HDF5 dataset and returns the band_gap_dir at that index.

        Parameters:
        - idx (int): Index of the structure to read.

        Returns:
        - float: band_gap_dir from the dataset.
        """
        with h5py.File(self.hdf5_path, "r") as hdf:
            band_gap_dir = hdf["band_gap_dir"][idx]

        return band_gap_dir

    def get_band_gap_ind(self, idx):
        """
        Given an index 'idx', reads the HDF5 dataset and returns the band_gap_ind at that index.

        Parameters:
        - idx (int): Index of the structure to read.

        Returns:
        - float: band_gap_ind from the dataset.
        """
        with h5py.File(self.hdf5_path, "r") as hdf:
            band_gap_ind = hdf["band_gap_ind"][idx]

        return band_gap_ind

    def get_dos_ef(self, idx):
        """
        Given an index 'idx', reads the HDF5 dataset and returns the dos_ef at that index.

        Parameters:
        - idx (int): Index of the structure to read.

        Returns:
        - float: dos_ef from the dataset.
        """
        with h5py.File(self.hdf5_path, "r") as hdf:
            dos_ef = hdf["dos_ef"][idx]

        return dos_ef

    def get_prop(self, property, idx):
        """
        Given an index 'idx', reads the HDF5 dataset and returns the property at that index.

        Parameters:
        - idx (int): Index of the structure to read.

        Returns:
        - float: ehull from the dataset.
        """
        if property == "ehull_disc":
            prop = int(self.get_prop("ehull", idx) > 0.075)
        else:
            with h5py.File(self.hdf5_path, "r") as hdf:
                prop = hdf[property][idx]

        return prop


def preprocess_symbolic(expression):
    expression = expression.replace("-2x", "1-2x")
    expression = re.sub(r"(\d)([a-zA-Z])", r"\1*\2", expression)
    return expression


def infer_variables_from_position(symbolic_pos, target_coord):
    """
    Infer the values of variables (e.g., x, y, z) by solving equations derived from a single symbolic position and a target coordinate.
    """
    symbolic_pos = preprocess_symbolic(symbolic_pos)
    # Dynamically determine which variables are present
    parsed_pos = list(sp.sympify(symbolic_pos))
    # Construct equations for the present variables
    variables = {}
    for i in range(3):
        parsed_elem = parsed_pos[i]
        if len(parsed_elem.free_symbols) > 0:
            solution = sp.solve(sp.Eq(parsed_elem, target_coord[i]), dict=True)[0]
            variables.update(solution)
            for k, v in variables.items():
                variables[k] = sp.sympify(variables[k]).subs(solution)
            for j in range(i + 1, 3):
                parsed_pos[j] = parsed_pos[j].subs(solution)
    return variables


def is_compatible(symbolic_pos, target_coord):
    symbolic_pos = preprocess_symbolic(symbolic_pos)
    potential_solution = infer_variables_from_position(symbolic_pos, target_coord)
    parsed_pos = sp.sympify(symbolic_pos)
    numeric_pos = []
    for parsed_elem in parsed_pos:
        v = float(parsed_elem.subs(potential_solution))
        if v > 1:
            v = v - 1
        elif v < 0:
            v = v + 1
        numeric_pos.append(v)

    compatible = True
    for v1, v2 in zip(numeric_pos, target_coord):
        compatible = compatible and math.isclose(v1, v2, abs_tol=5e-2)

    return compatible


def generate_coordinates(positions, coord):
    inferred_values = infer_variables_from_position(positions[0], coord)
    numeric_positions = []
    # Evaluate positions using inferred values or directly
    for pos in positions:
        pos = preprocess_symbolic(pos)
        parsed_pos = sp.sympify(pos)
        numeric_pos = []
        for parsed_elem in parsed_pos:
            v = float(parsed_elem.subs(inferred_values))
            if v > 1:
                v = v - 1
            elif v < 0:
                v = v + 1
            numeric_pos.append(v)
        numeric_positions.append(tuple(numeric_pos))

    return numeric_positions


def lattice_constraints(a, b, c, alpha, beta, gamma, crystal_system):
    """
    Adjusts the lattice parameters to fit the constraints of the given crystal system.

    Parameters:
    - a, b, c: lengths of the lattice vectors
    - alpha, beta, gamma: angles (in degrees) between the lattice vectors
    - crystal_system: string specifying the crystal system

    Returns:
    - Cleaned lattice parameters: (a, b, c, alpha, beta, gamma)
    """
    if crystal_system == "cubic":
        av_len = np.mean([a, b, c])
        a = b = c = av_len
        alpha = beta = gamma = 90

    elif crystal_system == "tetragonal":
        # By convention, a = b != c
        avg_len = np.mean([a, b])
        a = b = avg_len
        # c remains distinct
        alpha = beta = gamma = 90

    elif crystal_system == "orthorhombic":
        alpha = beta = gamma = 90

    elif crystal_system == "hexagonal" or crystal_system == "trigonal":
        av_len = np.mean([a, b])
        a = b = av_len
        alpha = beta = 90
        gamma = 120

    elif crystal_system == "monoclinic":
        alpha = gamma = 90

    elif crystal_system == "triclinic":
        pass  # No adjustment to lengths

    else:
        raise ValueError(f"Unknown crystal system: {crystal_system}")

    return a, b, c, alpha, beta, gamma


def in_cell(xyz):
    xyz_in_cell = xyz.copy() % 1
    for i_dir in range(3):
        if abs(xyz[i_dir]) < 1e-6 or abs(xyz[i_dir] - 1) < 1e-6:
            xyz_in_cell[i_dir] = 0.0
    return xyz_in_cell


def get_structure(lattice: Lattice, wyckoff_sites):
    species = []
    coords = []
    for element, wid, position in wyckoff_sites:
        for symmop in OPERATORS[wid]:
            species.append(element)
            coords.append(symmop.operate(position))

    structure = Structure(lattice=lattice, species=species, coords=coords)
    return structure


def parse_seq(seq_str, debug=False):
    """
    parses a sequence to reconstruct to a structure. Also checks if data is valid. Otherwise None is returned.
    """
    try:
        found_spacegroup = False
        found_wyckoff_ids = False
        found_wyckoff_elems = False
        found_coords = False
        found_lattice = False
        elements_correct = False
        spg_correct = False
        num_wyckoff_ids = 0
        num_coords = 0
        props = seq_str.split(" STOP ")
        for p in props[:-1]:
            p = p.strip()
            if not found_spacegroup and "SPACEGROUP" in p:
                match = re.search(r"S(\d+)", p)
                spg_number = int(match.group(1))
                spg_correct = (spg_number > 1) and (spg_number <= 230)
                if spg_correct:
                    found_spacegroup = True
            elif not found_wyckoff_ids and "WYCKOFF " in p:
                wyckoff_ids = p.split(" ")[1:]
                num_wyckoff_ids = len(wyckoff_ids)
                wyckoff_ids = [int(w.strip("W")) for w in wyckoff_ids]
                found_wyckoff_ids = True
            elif not found_wyckoff_elems and "WYCKOFF_ELEM" in p:
                wyckoff_elems = p.split(" ")[1:]
                elements_correct = True
                for el in wyckoff_elems:
                    elements_correct = elements_correct and (el in ELEMENTS.values())
                if elements_correct:
                    found_wyckoff_elems = True
            elif not found_coords and "WYCKOFF_COORDS" in p:
                coords = p.split(" ")[1:]
                num_coords = len(coords)
                coords = [float(c.strip("C*")) for c in coords]
                coords = [
                    [coords[i], coords[i + 1], coords[i + 2]]
                    for i in range(0, len(coords), 3)
                ]
                found_coords = True
            elif not found_lattice and "LATTICE" in p:
                lattice = p.split(" ")[1:]
                lattice = np.array([float(l.strip("C*")) for l in lattice])
                lattice = lattice * np.array(LATTICE_SCALE)
                found_lattice = True
            else:
                continue
        # Check for consistency and completeness
        reasons = []
        if len(lattice) != 6:
            reasons.append(f"Lattice must have 6 parameters, found {len(lattice)}")

        num_ids = len(wyckoff_ids)
        num_elms = len(wyckoff_elems)
        num_c = len(coords)

        if num_ids != num_elms:
            reasons.append(f"Mismatch: {num_ids} Wyckoff IDs but {num_elms} elements")
        if num_c != num_ids:
            reasons.append(
                f"Mismatch: {num_c} coordinate triplets but {num_ids} Wyckoff sites"
            )

        if not found_coords:
            reasons.append("WYCKOFF_COORDS block missing or invalid")
        if not found_lattice:
            reasons.append("LATTICE block missing or invalid")
        if not found_spacegroup:
            reasons.append("SPACEGROUP block missing or invalid")
        if not found_wyckoff_elems:
            reasons.append("WYCKOFF_ELEM block missing or invalid")
        if not found_wyckoff_ids:
            reasons.append("WYCKOFF block missing or invalid")

        if not elements_correct:
            invalid_elms = [el for el in wyckoff_elems if el not in ELEMENTS.values()]
            reasons.append(f"Invalid elements: {invalid_elms}")

        if not spg_correct:
            reasons.append(
                f"Spacegroup number {spg_number if 'spg_number' in locals() else 'None'} out of range (1-230)"
            )

        if not reasons:
            success = True
        else:
            success = False
            if debug:
                print("--- parse_seq failure details ---")
                print(f"Sequence: {seq_str}")
                print("Failure reasons: " + "; ".join(reasons))
                print("---------------------------------")

    except Exception as e:
        success = False
        if debug:
            print("--- parse_seq exception ---")
            print(f"Sequence: {seq_str}")
            print(f"Error: {e}")
            print(
                f"Partial state: num_wyckoff_ids={num_wyckoff_ids}, num_coords={num_coords}"
            )
            print("---------------------------")
    if success:
        return spg_number, wyckoff_ids, wyckoff_elems, coords, lattice
    else:
        return None


def hash_seq(seq_str):
    spg_number, wyckoff_ids, wyckoff_elems, coords, lattice = parse_seq(
        seq_str, debug=True
    )
    wpos = [str(elem) + str(wid) for elem, wid in zip(wyckoff_elems, wyckoff_ids)]
    wpos = sorted(wpos)
    return "".join(wpos)


def corrupt_seq(seq_str):
    tokens = seq_str.split(" ")
    corrupted_tokens = []
    elements = list(ELEMENTS.values())
    PROB = 0.05
    for token in tokens:
        if "C*" in token:
            if np.random.rand() < PROB:
                value = float(token.strip("C*"))
                value = value + np.random.normal(loc=0.0, scale=0.15)
                new_token = "C*" + str(value)
            else:
                new_token = token

        elif re.search(r"S\d", token):
            if np.random.rand() < PROB:
                new_token = "S" + str(np.random.randint(1, 230))
            else:
                new_token = token

        elif re.search(r"W\d", token):
            if np.random.rand() < PROB:
                new_token = "W" + str(np.random.randint(1, 990))
            else:
                new_token = token

        elif re.search(r"\d", token):
            if np.random.rand() < PROB:
                new_token = str(np.random.randint(1, 20))
            else:
                new_token = token

        elif token in elements:
            if np.random.rand() < PROB:
                new_token = np.random.choice(elements)
            else:
                new_token = token

        else:
            new_token = token
        corrupted_tokens.append(new_token)

    return " ".join(corrupted_tokens)


def noise_seq(
    seq_str,
    sqrt_alpha_bar_t,
    sqrt_one_minus_alpha_bar_t,
    vocab_list: list,
    low_prob=0.05,
    high_prob=0.5,
):
    tokens = seq_str.split(" ")
    corrupted_tokens = []
    noise = []
    scale = np.random.random()
    for token in tokens:
        if "C*" in token:
            value = float(token.strip("C*"))
            noise_value = np.random.normal() * scale
            # new_value = value + sqrt_one_minus_alpha_bar_t * noise_value
            # noise.append(sqrt_one_minus_alpha_bar_t * noise_value)
            new_value = value * (1 + noise_value * 0.5) + noise_value
            # new_value = 0.0
            new_token = "C*" + str(new_value)
        elif token == "EH0" and np.random.rand() < high_prob:
            new_token = "EH1"
            noise.append(float("inf"))
        elif token == "EH1" and np.random.rand() < high_prob:
            new_token = "EH0"
            noise.append(float("inf"))
        elif np.random.rand() < low_prob:
            new_token = np.random.choice(vocab_list)
            noise.append(float("inf"))
        else:
            new_token = token
            noise.append(float("inf"))
        corrupted_tokens.append(new_token)

    return " ".join(corrupted_tokens), torch.tensor(noise)


def trim_seq(seq_str):
    spg_number, wyckoff_ids, wyckoff_elems, coords, lattice = parse_seq(seq_str)
    lattice = lattice / np.array(LATTICE_SCALE)
    spg_number_block = ["SPACEGROUP"] + ["S" + str(int(spg_number))] + ["STOP"]
    wyckoff_id_block = ["WYCKOFF"] + ["W" + str(wid) for wid in wyckoff_ids] + ["STOP"]
    wyckoff_elems_block = ["WYCKOFF_ELEM"] + wyckoff_elems + ["STOP"]
    wyckoff_coords_block = (
        ["WYCKOFF_COORDS"]
        + [f"C*{c:8f}" for triplet in coords for c in triplet]
        + ["STOP"]
    )
    lattice_block = ["LATTICE"] + [f"C*{l:8f}" for l in lattice] + ["STOP"]

    all_tokens = (
        spg_number_block
        + wyckoff_elems_block
        + wyckoff_id_block
        + wyckoff_coords_block
        + lattice_block
    )

    return " ".join(all_tokens)


def has_pairwise_distance_below_threshold(coords, threshold=0.7):
    # Create a KD-tree from the coordinates
    tree = cKDTree(coords)

    # Query the nearest neighbors within the threshold (excluding the point itself)
    # Query returns distances and indices of the nearest neighbors
    distances, _ = tree.query(
        coords, k=2
    )  # k=2 to exclude the point itself (distance to itself is zero)

    # Check if any pairwise distance is below the threshold
    return np.any(distances[:, 1] < threshold)


def reconstruct(seq_str, filename=None, get_consistent=False, verbose=True):
    parsed_data = parse_seq(seq_str, debug=verbose)
    valid_seq = True
    bond_consistent = True
    symm_consistent = True
    spg_consistent = True
    if parsed_data is None:
        structure = None
        valid_seq = False
        if verbose:
            print("Reconstruction failed: Sequence could not be parsed.")
    else:
        spg_number, wyckoff_ids, wyckoff_elems, coords, lattice = parsed_data
        wyckoff_sites = zip(wyckoff_elems, wyckoff_ids, coords)
        a, b, c, alpha, beta, gamma = lattice
        a, b, c, alpha, beta, gamma = lattice_constraints(
            a=a,
            b=b,
            c=c,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            crystal_system=CRYSTAL_SYSTEMS[spg_number],
        )
        lattice = Lattice.from_parameters(
            a=a, b=b, c=c, alpha=alpha, beta=beta, gamma=gamma
        )
        structure = get_structure(lattice=lattice, wyckoff_sites=wyckoff_sites)
        try:
            supercell = structure.make_supercell(2)
            is_short = has_pairwise_distance_below_threshold(
                supercell.cart_coords, threshold=0.5
            )
        except:
            is_short = True
        if is_short:
            structure = None
            bond_consistent = False
            if verbose:
                print(
                    "Reconstruction failed: Overlapping atoms detected (minimum pairwise distance threshold not met)."
                )
        else:
            try:
                spg_analyzer = SpacegroupAnalyzer(structure, symprec=0.01)
                refined_structure = spg_analyzer.get_refined_structure()
                spg_analyzer = SpacegroupAnalyzer(refined_structure, symprec=0.01)
                symm_struct = spg_analyzer.get_symmetrized_structure()
                parsed_spacegroup_number = symm_struct.spacegroup.int_number
                if parsed_spacegroup_number != spg_number:
                    if verbose:
                        print(
                            f"Reconstruction failed: Spacegroup inconsistent (found {parsed_spacegroup_number}, expected {spg_number})"
                        )
                    spg_consistent = False
                structure = symm_struct
            except Exception as e:
                symm_consistent = False
                if verbose:
                    print(f"Reconstruction failed: Symmetry analysis error: {e}")

        if structure is not None and symm_consistent and filename is not None:
            CifWriter(struct=structure, symprec=0.01, refine_struct=True).write_file(
                filename
            )

    if get_consistent:
        return structure, (
            valid_seq,
            bond_consistent,
            symm_consistent,
            spg_consistent,
            True,
        )
    else:
        return structure


def smact_validity(
    input_composition: Union[Composition, Dict],
    use_pauling_test: bool = True,
    include_alloys: bool = True,
) -> bool:
    """
    Validates if the given Composition is Chemically Stable based on SMACT, Pauling's Test, and basic electronegativity
    Checks and asserts charge neutrality for any possible permutation of oxidation states.
    It takes the input of a Composition Dictionary where for the compound we have the elemental stoichiometric breakdown
    NOTE: It assumes that the input composition has correctly written symbols

    When Pauling Test is True, it asserts that the anion must be more electronegative than the cation of the system

    When Alloys is True, it allows for a Blanket True if all elements in the compositions are Metals

    :param input_composition: A Dictionary representing the elemental-wise ratio's in the compound {Element:Ratio}
    :param use_pauling_test: Boolean to enforce Pauling's Rule on the Composition provided
    :param include_alloys: Boolean to relax constraints, allowing for electronic configurations of Transition Metals
    :return: Boolean representing if the composition of the material is Electrochemically correct
    """

    if smact is None or pauling_test is None:
        raise ImportError("smact is required to use smact_validity.")

    if isinstance(input_composition, Composition):
        input_composition = input_composition.as_dict()

    # Processing Composition into Elements, Electronegativities, and Oxidation States in SMACT
    elements_present = tuple(input_composition.keys())
    elements_present_ratios = [int(ratio) for ratio in input_composition.values()]
    elements_search_space = smact.element_dictionary(elements_present)
    smact_formatted_elements = [
        current_element[1] for current_element in elements_search_space.items()
    ]
    elemental_electronegativities = [
        current_element.pauling_eneg for current_element in smact_formatted_elements
    ]
    all_possible_oxidation_states = [
        current_element.oxidation_states for current_element in smact_formatted_elements
    ]

    # Base Case: if only Single element, then Composition is SMACT True
    if len(elements_present) == 1:
        return True

    # Base Case: if Composition contains only metals then it is always Electrochemically Stable
    if include_alloys:
        all_metals = all(
            [current_element in smact.metals for current_element in elements_present]
        )
        if all_metals:
            return True

    # Checking possible Oxidation States for any potentially stable chemical configuration
    upper_bound_ratio = np.max(elements_present_ratios)
    possible_compositions = []

    for oxidation_states in itertools.product(*all_possible_oxidation_states):
        potential_stoichiometric_ratios = [
            [
                ratio,
            ]
            for ratio in elements_present_ratios
        ]

        # Checks first for overall neutral elemental_electronegativities compound
        composition_exists, possible_composition_ratio = smact.neutral_ratios(
            oxidations=oxidation_states,
            stoichs=potential_stoichiometric_ratios,
            threshold=upper_bound_ratio,
        )

        if composition_exists:
            # Checks for pauling Test to Hold True for any stable composition
            if use_pauling_test:
                try:
                    stable_composition = pauling_test(
                        oxidation_states=oxidation_states,
                        electronegativities=elemental_electronegativities,
                    )
                except TypeError:
                    stable_composition = True  # In case of no electronegativity data found, assume Stable Composition
            else:
                stable_composition = True

            if stable_composition:
                for current_ratio in possible_composition_ratio:
                    possible_compositions.append(
                        tuple([elements_present, oxidation_states, current_ratio])
                    )

    possible_compositions = [
        (element_symbols, ratio) for element_symbols, _, ratio in possible_compositions
    ]
    possible_compositions = list(set(possible_compositions))

    # Returns Boolean if any possible stable compounds for given composition of elements
    if len(possible_compositions) > 0:
        return True
    else:
        return False


def embed_values(
    tokens: torch.Tensor,
    values: torch.Tensor,
    minimum_values: float = 0,
    maximum_values: float = 100,
    d_model: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Given a Tensor(2D) of Tokens , and a Tensor(2D) of Values, it encodes both tensors into 3D Tensors based on
    a Positional encoding as specified by article:
    Attention is All You Need. Retrieved from https://arxiv.org/abs/1706.03762

    :param tokens: A 2D Tensor representing the Tokens that are fed into the model at each input
    :param values:A 2D Tensor representing the Corresponding values of Tokens that are fed into the model at each input
    :param minimum_values: The lowest possible scalar value in the Tensor
    :param maximum_values: The highest possible Scalar value in the Tensor
    :param d_model: The Dimensions of the Encoded Tensor

    :return x_tokens : The Keywords from the input text converted to tokens by Vocab, then converted to a tensor with
    the last value redacted for the Transformer model
    :return x_embedding :The encoder Embedding from the input x_token tensor
    :return y_tokens : The Keywords from the input text converted to tokens by Vocab, then converted to a tensor with
    the first value redacted for the Transformer model
    :return y_values : The values from the input text converted to floats, then converted to a tensor with
    the first value redacted for the Transformer model

    """
    # frac embedding
    sigma = torch.tensor(0.1)
    frac_embedding_range = torch.arange(d_model // 2 - 2, dtype=torch.float32) / (
        d_model // 2 - 2
    )
    frac_embedding = torch.exp(
        -1
        * (
            torch.square(frac_embedding_range - torch.abs(values.unsqueeze(-1)))
            / (2 * torch.square(sigma))
        )
    )

    # linear embedding
    sigma = torch.tensor((maximum_values - minimum_values) / 10)
    linear_embedding_range = torch.arange(d_model // 4, dtype=torch.float32) / (
        d_model // 4
    )
    linear_embedding_range = (
        linear_embedding_range * (maximum_values - minimum_values)
    ) + minimum_values
    linear_embedding = torch.exp(
        -1
        * (
            torch.square(linear_embedding_range - values.unsqueeze(-1))
            / (2 * torch.square(sigma))
        )
    )

    # log embedding
    sigma = torch.tensor(1)
    log_embedding_range = (
        torch.arange(d_model // 4, dtype=torch.float32) / (d_model // 4)
    ) * 10
    log_values = torch.log(torch.abs(values.unsqueeze(-1)) + 1e-20)
    log_sign = torch.sign(log_values)
    log_values = torch.abs(log_values)
    log_embedding = torch.exp(
        -1
        * (torch.square(log_embedding_range - log_values))
        / (2 * torch.square(sigma))
    )

    # Preparing X and Y Tensors
    x_embeddings = torch.cat(
        [
            frac_embedding,
            torch.sign(values).unsqueeze(-1),
            log_sign,
            linear_embedding,
            log_embedding,
        ],
        dim=-1,
    )
    x_tokens = tokens
    y_tokens = tokens
    y_values = values

    return x_tokens, x_embeddings, y_tokens, y_values


def preprocess_data(
    model_input_text: str,
    tokenizer: Callable[[str], int],
    d_model: int = 128,
    minimum_value: float = 0.0,
    maximum_value: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Given a Single Line of Text input, it extracts the values tensor and Tokenizes the text. It extracts the
    tokens (all non-Whitespace characters) and values(all substrings beginning with 'C*') from the input.
    After Extraction, it utilizes the tokenizer to look up the matching tokens for each key in the pre-existing Vocab.
    It should be noted that the length of each string's Token and  Value Tensors are equivalent, but the Values tensor
    contains float('inf') values for substrings not beginning with 'C*'

    :param model_input_text: String from which values have to be extracted, and the remaining string has to be Tokenized
    :param tokenizer: a Tokenizer_class with a .get function to lookup key-value pairings for substring inputs.
    The tokenizer converts single "Keys" to indexes
    :param d_model: the dimensions of the embedding Tensor
    :param maximum_value: The maximum value for scaling the range of the value Encoded Tensor
    :param minimum_value: The minimum value for scaling the range of the value Encoded Tensor

    :return x_tokens : The Keywords from the input text converted to tokens by Vocab, then converted to a tensor with
    the last value redacted for the Transformer model
    :return x_embedding :The encoder Embedding from the input x_token tensor
    :return y_tokens : The Keywords from the input text converted to tokens by Vocab, then converted to a tensor with
    the first value redacted for the Transformer model
    :return y_values : The values from the input text converted to floats, then converted to a tensor with
    the first value redacted for the Transformer model
    """

    # Splitting the text into individual sub_strings delimited by whitespaces
    input_text_substrings = model_input_text.split()
    # Determine if each word represents a value
    is_value = [
        bool(re.match(r"C\*.*", substring)) for substring in input_text_substrings
    ]
    value_pairings = zip(is_value, input_text_substrings)

    # Extract and process values of properties
    extracted_values = [
        re.sub(r"C\*", "", substring) if value_bool else "inf"
        for value_bool, substring in value_pairings
    ]
    converted_values = [
        float(value)
        if value != "inf" and not math.isnan(float(value))
        else float("inf")
        for value in extracted_values
    ]

    # Modify words based on regex pattern
    pre_lookup_tokens = [
        re.sub(r"C\*\S+", "C*", word) for word in input_text_substrings
    ]

    # Tokenize words using the provided tokenizer
    tokenized_substrings = list(map(tokenizer, pre_lookup_tokens))

    # Convert lists to PyTorch tensors
    tokens_tensor = torch.tensor(tokenized_substrings)
    values_tensor = torch.tensor(converted_values)

    # converting data into tokens, embeddings and values
    x_tokens, x_embeddings, y_tokens, y_values = embed_values(
        tokens=tokens_tensor,
        values=values_tensor,
        minimum_values=minimum_value,
        maximum_values=maximum_value,
        d_model=d_model,
    )

    return x_tokens, x_embeddings, y_tokens, y_values


def valid(model_input_text: str, frac: bool = True) -> bool:
    """
    Given a Single Model input, it validates if that input matches the style requirements for the input to be correctly
    processed and fed into the model. It also takes in an optional fraction boolean if the elements listed are described
    by their weight fraction. If false, it uses the stoichiometric ratios. It also runs Sanity Checks on the input text.
    :param model_input_text: A single line string input of what a single model input would be
    :param frac: Boolean indicating weather the input text command specifies weight fractions or not
    :return: Boolean indicating if the text is valid and written correctly for the model to process
    """
    # Initializing Keywords
    mandatory_key_words = ["AMT", "STOP"]

    # Extending Keywords
    elemental_key_words = ["ELMS", "STOP"]
    frac_key_words = ["FRAC", "STOP"]
    stoichiometry_key_words = ["STOICH", "STOP"]

    # Adjusts Keywords if Frac is True
    if frac:
        mandatory_key_words.extend(frac_key_words)
    else:
        mandatory_key_words.extend(stoichiometry_key_words)
    mandatory_key_words.extend(elemental_key_words)
    mandatory_key_words = list(set(mandatory_key_words))

    # Base Case: If any of the mandatory keywords are not present in the input, returns False
    for keyword in mandatory_key_words:
        if keyword not in model_input_text:
            return False

    # Collecting Elements and Compositional Ratios in input
    elements_in_input = between(
        model_input_text, elemental_key_words[0], elemental_key_words[1]
    )
    if frac:
        composition_in_input = between(
            model_input_text, frac_key_words[0], frac_key_words[1]
        )
    else:
        composition_in_input = between(
            model_input_text, stoichiometry_key_words[0], stoichiometry_key_words[1]
        )

    # Base Case: Checking for null values of Elements and Composition Ratios
    if not any(elements_in_input) or not any(composition_in_input):
        return False
    elif len(elements_in_input) != len(composition_in_input):
        return False

    # Base Case: Checking for Valid Element Symbol by Comparing it to Global Variable
    for current_element in elements_in_input:
        if current_element not in ELEMENTS.values():
            return False

    # Base Case: Checking for Valid Composition Formatting via the presence of C* and a decimal point in ratios.
    for current_composition in composition_in_input:
        is_valid_composition = current_composition.replace("C*", "", 1)
        is_valid_composition = is_valid_composition.replace(".", "", 1).isdigit()
        if not is_valid_composition:
            return False

    return True


def filter_valid(full_model_input: List[str], frac: bool = True) -> List[str]:
    """
    Applies the valid function to the complete model input. This filters out invalid inputs and returns only valid
    strings for the model to process.
    :param full_model_input: A list of Strings where each string corresponds to the input command to the model
    :param frac: Boolean indicating weather the input text command specifies weight fractions or not
    :return: A list of strings corresponding to valid inputs for the model to process
    """
    filtered_model_input_lines = []

    # Evaluating Each line/String for Validity
    for current_line in full_model_input:
        if valid(model_input_text=current_line, frac=frac):
            filtered_model_input_lines.append(current_line)
    return filtered_model_input_lines


def between(
    full_length_string: str, start: str, stop: str, number: bool = False
) -> Union[List[str], List[float]]:
    """
    Given a full length string, it uses the keywords in start and stop to capture a list of all substrings between that
    are separated by whitespaces. If a number is present, it converts the strings to int's as well.
    :param full_length_string: The full length string that is slices and features extracted from
    :param start: The starting phrase. Note that the search excludes this word and captures data after it
    :param stop: The ending phrase. Note that the search excludes this word and captures data before it
    :param number: Boolean indicator for converting strings to integers if present, else returns 'np.nan'
    :return: a list of substrings in between start and stop
    """

    # Defining a Helper Function for Inner Matching for Numbers in the input
    def extract_number(inner_match: str) -> Union[str, float]:
        """
        Given the inner Matched String containng numbers seperated by whitespace, and starting with 'C*'
        This function returns that complete number
        :param inner_match: the list of strings with numbers seperated by white space, starting with 'C*'
        :return: np. nan if no numbers found, else the string version of the number/float
        """
        if "C*" not in inner_match:
            return np.nan
        else:
            return inner_match.strip("C*")

    # Base Case : Checks for start and Stop present in the string
    if start not in full_length_string:
        return [np.nan] if number else [""]
    elif stop not in full_length_string:
        return [np.nan] if number else [""]

    # Finds the Matching substrings and converts then to floats if needed
    else:
        matched_substrings = (
            full_length_string.split(start)[1].split(stop)[0].strip().split(" ")
        )
        if number:
            matched_substrings = list(map(extract_number, matched_substrings))
        return matched_substrings


def convert_to_formula(full_model_input: List[str], frac: bool = False) -> List[str]:
    """
    Given a Full length model input it extracts the chemical formula based on the substrings between the keywords.
    :param full_model_input: A list of Strings where each string corresponds to the input command to the model
    :param frac: Boolean indicating weather the input text command specifies weight fractions or not
    :return: A List of Chemical formulas extracted from the model's input text
    """
    extracted_chemical_formulas = []

    # Initializing Keywords
    elemental_key_words = ["ELMS", "STOP"]
    frac_key_words = ["FRAC", "STOP"]
    stoichiometry_key_words = ["STOICH", "STOP"]

    # Extracting Element and Compositional information
    for current_line in full_model_input:
        elements_in_input = between(
            current_line, start=elemental_key_words[0], stop=elemental_key_words[1]
        )

        # Checking if Weight Fraction Ratios Given or Stoichiometric Ratios
        if frac:
            composition_in_input = between(
                current_line,
                start=frac_key_words[0],
                stop=frac_key_words[1],
                number=True,
            )
        else:
            composition_in_input = between(
                current_line,
                start=stoichiometry_key_words[0],
                stop=stoichiometry_key_words[1],
            )

        #  Creating String Chemical Formula
        chemical_formula_string = ""
        for current_element, current_composition in zip(
            elements_in_input, composition_in_input
        ):
            formatted_composition = (
                "{:.2f}".format(float(current_composition)).rstrip("0").rstrip(".")
            )
            chemical_formula_string += current_element + formatted_composition

        # Appends Formula to Return List
        extracted_chemical_formulas.append(chemical_formula_string)
    return extracted_chemical_formulas


def convert_to_dict(full_model_input: List[str], frac: bool = False) -> List[Dict]:
    """
    Given a Full length model input it extracts the chemical formula based on the substrings between the keywords.
    :param full_model_input: A list of Strings where each string corresponds to the input command to the model
    :param frac: Boolean indicating weather the input text command specifies weight fractions or not
    :return: A Dictionary of Chemical Composition extracted from the model's input text in the format {Element: Ratio}
    """
    extracted_chemical_formulas = []

    # Initializing Keywords
    elemental_key_words = ["ELMS", "STOP"]
    frac_key_words = ["FRAC", "STOP"]
    stoichiometry_key_words = ["STOICH", "STOP"]

    # Extracting Element and Compositional information
    for current_line in full_model_input:
        elements_in_input = between(
            current_line, start=elemental_key_words[0], stop=elemental_key_words[1]
        )

        # Checking if Weight Fraction Ratios Given or Stoichiometric Ratios
        if frac:
            composition_in_input = between(
                current_line,
                start=frac_key_words[0],
                stop=frac_key_words[1],
                number=True,
            )
        else:
            composition_in_input = between(
                current_line,
                start=stoichiometry_key_words[0],
                stop=stoichiometry_key_words[1],
            )

        #  Creating Dictionary of Chemical Composition
        chemical_formula_dictionary = {}
        for current_element, current_composition in zip(
            elements_in_input, composition_in_input
        ):
            chemical_formula_dictionary[current_element] = float(current_composition)

        # Appends Formula to Return List
        extracted_chemical_formulas.append(chemical_formula_dictionary)
    return extracted_chemical_formulas


def map_formula(chemical_formula: Union[Dict, str]) -> Dict:
    """
    Given a String or Dictionary Version of the Chemical Formula, it passes it through PyMatGen's Composition Builder
    and retrieves a Dictionary item of the chemical composition
    :param chemical_formula:
    :return: the chemical Formula as a Dictionary of {Element: Ratio}
    """
    if chemical_formula:
        return Composition(chemical_formula).reduced_composition.as_dict()


def text_to_df(
    full_model_input: List[str],
    frac: bool = False,
    props: List[str] = None,
    return_seqs: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, List[str]]]:
    """
    Given a list of String inputs to the model, it converts all the given data into a Pandas DataFrame object with
    columns of Formula, Composition, and properties. If props provided, it lists only the specified properties, else
    it finds and writes all available properties provided (each property must begin with  and end with a
    keyword).
    :param full_model_input: A list of input strings to the model. The Keywords and formatting must
    match the given  and  format, else it might be excluded
    :param frac: Boolean indicator if the weight fraction is provided in the input
    :param props: An optional list of properties that can be extracted from each input
    :param return_seqs: Boolean indicator for returning the input text alongside the pd.DataFrame
    :return:
    """

    # Filtering through all valid inputs
    validated_model_input = filter_valid(full_model_input=full_model_input, frac=frac)
    LOG.info(
        f"Found {len(validated_model_input)}/{len(full_model_input)} valid compounds."
    )

    # Finding all Formulas and Composition Dictionaries
    chemical_formulas_in_input = convert_to_formula(
        full_model_input=validated_model_input, frac=frac
    )
    compositions_in_input = convert_to_dict(
        full_model_input=validated_model_input, frac=frac
    )

    # Creating Pandas DF of Formulas and Compositions
    material_dataframe = pd.DataFrame(
        {"formula": chemical_formulas_in_input, "composition": compositions_in_input}
    )

    # Finding Properties mentioned in model input
    if props:
        props = [current_property.upper() for current_property in props]
    else:
        props = [
            current_property
            for current_property in re.findall(
                "([A-Z_]+) C\*\d+(?:\.\d+)?", validated_model_input[0]
            )
        ]

    # Populating DF with all properties found
    for current_property in props:
        property_keyword = current_property
        property_end_keyword = "STOP"
        property_values = []
        for current_line in validated_model_input:
            value_str = between(
                full_length_string=current_line,
                start=property_keyword,
                stop=property_end_keyword,
                number=True,
            )
            value_float = list(map(float, value_str))
            if len(value_float) == 1:
                property_values.append(value_float[0])
            else:
                property_values.append(value_float)

        material_dataframe[current_property] = property_values

    # Returning populated DF and/or Input Model Text
    if return_seqs:
        return material_dataframe, full_model_input
    else:
        return material_dataframe


def permute_seq(seq_str):
    props = seq_str.split(" STOP ")
    spacegroup_block = []
    stoich_block = []
    wyckoff_ids_block = []
    wyckoff_elems_block = []
    wyckoff_coords_block = []
    elms_block = []
    amt_block = []
    disc_block = []
    others = []
    lattice = []
    for p in props[:-1]:
        p = p.strip()
        if "WYCKOFF_COORDS" in p:
            coords = p.split(" ")
            coords = (
                [["WYCKOFF_COORDS"]]
                + [
                    [coords[i], coords[i + 1], coords[i + 2]]
                    for i in range(1, len(coords), 3)
                ]
                + [["STOP"]]
            )
            wyckoff_coords_block.append(coords)
        elif "WYCKOFF " in p:
            wyckoff_ids_block.append(p.split(" ") + ["STOP"])
        elif "WYCKOFF_ELEM" in p:
            wyckoff_elems_block.append(p.split(" ") + ["STOP"])
        elif "AMT" in p:
            amt_block.append(p.split(" ") + ["STOP"])
        elif "ELMS" in p:
            elms_block.append(p.split(" ") + ["STOP"])
        elif "STOICH" in p:
            stoich_block.append(p.split(" ") + ["STOP"])
        elif "LATTICE" in p:
            lattice.append(p.split(" ") + ["STOP"])
        elif "SPACEGROUP" in p:
            spacegroup_block.append(p.split(" ") + ["STOP"])
        elif "_DISC" in p:
            disc_block.append(p.split(" ") + ["STOP"])
        else:
            others.append(p.split(" ") + ["STOP"])

    if np.random.rand() < 0.2:
        order = np.arange(0, len(elms_block[0]))
        order[1:-1] = np.random.permutation(range(1, len(elms_block[0]) - 1))
        elms_block[0] = [elms_block[0][idx] for idx in order]
        stoich_block[0] = [stoich_block[0][idx] for idx in order]

    if np.random.rand() < 0.2:
        order = np.arange(0, len(wyckoff_ids_block[0]))
        order[1:-1] = np.random.permutation(range(1, len(wyckoff_ids_block[0]) - 1))
        wyckoff_ids_block[0] = [wyckoff_ids_block[0][idx] for idx in order]
        wyckoff_coords_block[0] = [wyckoff_coords_block[0][idx] for idx in order]
        wyckoff_elems_block[0] = [wyckoff_elems_block[0][idx] for idx in order]

    wyckoff_coords_block[0] = [t for inner in wyckoff_coords_block[0] for t in inner]

    all_blocks = (
        disc_block
        + spacegroup_block
        + amt_block
        + elms_block
        + stoich_block
        + wyckoff_ids_block
        + wyckoff_elems_block
        + wyckoff_coords_block
        + lattice
        + others
    )
    if np.random.rand() < 0.2:
        order = np.random.permutation(range(len(all_blocks)))
        for i in range(len(all_blocks)):
            all_blocks = [all_blocks[idx] for idx in order]

    all_tokens = [t for block in all_blocks for t in block]
    return " ".join(all_tokens) + " GLOBALSTOP"
