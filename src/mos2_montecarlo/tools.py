from os import PathLike
from typing import Union
import numpy.typing as npt
import numpy as np


def write_xyz(
    filename: Union[str, PathLike], positions_list: list[npt.NDArray[np.float64]]
):
    """
    Write atomic positions to an XYZ file, assuming all atoms are sulfur.
    Saving all the frames in the RAM before writing them to a file all at once
    is not a good idea for long simulation. Use `write_frame_to_xyz` instead to
    append one frame to an existing XYZ file instead of saving it in the RAM.

    Parameters:
        filename (str): Output file name.
        positions_list (list of np.ndarray): Each array has shape (N, 3), one per frame.
    """
    with open(filename, "w") as f:
        for frame in positions_list:
            num_atoms = frame.shape[0]
            f.write(f"{num_atoms}\n")
            f.write("frame from Monte-Carlo simulation\n")
            for pos in frame:
                f.write(f"S {pos[0]:.8f} {pos[1]:.8f} {pos[2]:.8f}\n")


def write_frame_to_xyz(
    filename: Union[str, PathLike],
    atom_positions: npt.NDArray[np.float64],
    vacancy_positions,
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
        f.write("frame from Monte-Carlo simulation\n")
        for pos in atom_positions:
            f.write(f"S {pos[0]:.8f} {pos[1]:.8f} {pos[2]:.8f}\n")
        for pos in vacancy_positions:
            f.write(f"V {pos[0]:.8f} {pos[1]:.8f} {pos[2]:.8f}\n")
