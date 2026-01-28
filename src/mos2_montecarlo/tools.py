from os import PathLike
from typing import Union
from numpy.typing import NDArray
import numpy as np


def write_xyz(
    filename: Union[str, PathLike],
    positions_list: list[NDArray[np.float64]],
    labels: Union[None, list[str]] = None,
):
    """
    Write atomic positions to an XYZ file, assuming all atoms are sulfur.
    Saving all the frames in the RAM before writing them to a file all at once
    is not a good idea for long simulation. Use `write_frame_to_xyz` instead to
    append one frame to an existing XYZ file instead of saving it in the RAM.

    Parameters:
        filename (str): Output file name.
        positions_list (list of np.ndarray): Each array has shape (N, 3), one per frame.
        labels: List of strings with length N containing the elemental symbol of each atom. If not supplied all atoms are assumed to be S atoms.
    """
    if labels == None:
        labels = ["S"] * len(positions_list[0])
    with open(filename, "w") as f:
        for frame in positions_list:
            num_atoms = frame.shape[0]
            f.write(f"{num_atoms}\n")
            f.write("frame from Monte-Carlo simulation\n")
            for pos, label in zip(frame, labels):
                f.write(f"{label} {pos[0]:.8f} {pos[1]:.8f} {pos[2]:.8f}\n")


def write_frame_to_xyz(
    filename: Union[str, PathLike],
    atom_positions: NDArray[np.float64],
    vacancy_positions,
    comment_string="frame from Monte-Carlo simulation\n",
):
    """
    Write atomic positions to an XYZ file, assuming all atoms are sulfur. This
    appends the given frame to the end of the file. If the file does not exist
    yet, it is created.

    Parameters:
        filename (str): Output file name.
        frame (np.ndarray): Positions in an array with shape (N, 3).
    """
    with open(filename, "a") as f:
        num_atoms = len(atom_positions) + len(vacancy_positions)
        f.write(f"{num_atoms}\n")
        f.write(comment_string)
        for pos in atom_positions:
            f.write(f"S {pos[0]:.8f} {pos[1]:.8f} {pos[2]:.8f}\n")
        for pos in vacancy_positions:
            f.write(f"V {pos[0]:.8f} {pos[1]:.8f} {pos[2]:.8f}\n")


def initialize_random_vacancies(
    nx: int, ny: int, num_vacancies: int
) -> np.typing.NDArray[np.int32]:
    assert num_vacancies <= nx * ny

    # Generate all possible (x, y) pairs
    all_indices = np.array([(x, y) for x in range(nx) for y in range(ny)])

    # Randomly choose without replacement (-> unique vacancy positions)
    chosen_indices = all_indices[
        np.random.choice(all_indices.shape[0], num_vacancies, replace=False)
    ]

    return np.ascontiguousarray(chosen_indices, dtype=np.int32)


def select_sites_in_triangle(N, n, seed=None):
    """
    Randomly select n lattice sites inside the triangular region
    with corners (0,0), (N,0), (0,N).

    Returns
    -------
    sites : np.ndarray, shape (n, 2)
        Each row is a lattice coordinate (i, j).
    """
    # All lattice sites in the triangle
    sites = np.array(
        [(i, j) for i in range(N + 1) for j in range(N + 1 - i)], dtype=int
    )

    if n > len(sites):
        raise ValueError(f"n={n} exceeds number of sites ({len(sites)}) in triangle")

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(sites), size=n, replace=False)

    return sites[indices]


print(select_sites_in_triangle(7, 2))
