from os import PathLike
from typing import Union
import numpy.typing as npt
import numpy as np


def write_xyz(
    filename: Union[str, PathLike], positions_list: list[npt.NDArray[np.float64]]
):
    """
    Write atomic positions to an XYZ file, assuming all atoms are sulfur.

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
