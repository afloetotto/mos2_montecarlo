import numpy as np
import numpy.typing as npt

# import matplotlib.pyplot as plt

# from numba import jit


class MoS2MC:
    def __init__(
        self,
        nx: int,
        ny: int,
        initial_vacancies: list[tuple[int, int]],
        unit_vectors: np.ndarray,
    ) -> None:
        """
        Initialize the MOnte-Carlo model

        Args:
            nx (int): Lattice dimension in x direction

            ny (int): Lattice dimension in y direction

            initial_vacancies (list[tuple[int, int]]): List of vacant sites.
            Each vacant site is specified with a tuple of the x index and the y
            index. The periodic boundary conditions will be applied
            automatically. The vacant sites (in the first unit cell) will be
            stored in the property vacancies.

            unit_vectors (np.ndarray): 2d unit vectors specific as a 2d numpy
            array of shape (2, 2). Each vector is one row of the array. This is
            used to construct the cartesian atomic positions and e.g. save them
            in a xyz file.
        """
        # save parameters as class properties
        self.nx = nx
        self.ny = ny
        self.unit_vectors = unit_vectors
        # apply pbc to the vacancies
        # make sure that this list always only contains values in the first unit cell
        self.vacancies = [self.apply_pbc(site) for site in initial_vacancies]
        if len(self.vacancies) != len(set(self.vacancies)):
            raise ValueError(
                "There are duplicate vacancies after applying"
                "periodic boundary conditions to the list of initial vacancies"
            )
        # initialze further class attributes
        self.njumps = 0  # number of jumps

        # cartesian positions of lattice sites
        self.cartesian_lattice = self.init_cartesian_lattice()

        # lookup table for finding the nearest neighbors of a site
        # the 6 nn are divided in 3 groups
        # for a vacancy to jump into an occupied site, the other site in the group has to be vacant
        self.nearest_neighbor_offsets = [
            # "top right" hexagon
            [(0, 1), (1, 0)],
            # "bottom" hexagon
            [(1, -1), (0, -1)],
            # "top left" hexagon
            [(-1, 0), (-1, 1)],
        ]

    def init_cartesian_lattice(self) -> npt.NDArray[np.float64]:
        """
        Construct an array with shape (<number of sites>, 3). Each row stores
        the cartesian positions of one lattice site. This also includes the
        vacant sites; use cartesian_positions() for the atomic positions at the
        current state of the simulation. The order of sites is as follows:
        First, the nx sites with y_idx=0 with increasing x_idx, then the nx
        sites with y_idx=1 and so on.
        """
        positions = np.zeros((self.nx * self.ny, 3))
        i = 0
        for y_idx in range(self.ny):
            for x_idx in range(self.nx):
                positions[i, :2] = (
                    x_idx * self.unit_vectors[:, 0] + y_idx * self.unit_vectors[:, 1]
                )
                i += 1
        return positions

    def site_idx2cartesian_idx(self, site: tuple[int, int]) -> int:
        """
        Convert the 2d index of sites into a 1d index used to access the
        cartesian lattice positions (self.cartesian_lattice).
        """
        return self.nx * site[1] + site[0] - 1

    def get_cartesian_atom_positions(self) -> npt.NDArray[np.float64]:
        """
        Return the cartesian positions of all atoms at the current state of the
        simulation as a numpy array of shape (<number of atoms>, 3).
        """
        inds = [self.site_idx2cartesian_idx(site) for site in self.vacancies]
        return np.delete(self.cartesian_lattice, inds, axis=0)

    def apply_pbc(self, site: tuple[int, int]) -> tuple[int, int]:
        """
        Apply periodic boundary conditions to the indices of a site.

        Args:
            site (tuple[int, int]): Site indices of form (x_index, y_index)

        Returns:
            tuple[int, int]: Site indices with pbc applied
        """
        return (site[0] % self.nx, site[1] % self.ny)

    def is_vacant(self, site: tuple[int, int]) -> bool:
        """
        Check if a specific site is vacant

        Args:
            site (tuple[int, int]): Site indices of form (x_index, y_index)

        Returns:
            bool: True if the site is vacant, else False
        """
        return self.apply_pbc(site) in self.vacancies

    def mc_step(self):
        """
        Perform a single Monte-Carlo step.
        The vacancy to potentially jump is selected randomly.
        The direction of the jump according is selected randomly from
        self.nearest_neighbor_offsets.
        A jump is only performed, if the assisting site is vacant.
        """
        # randomly select a vacancy to jump (maybe)
        vac_idx = np.random.randint(len(self.vacancies))
        this_site = self.vacancies[vac_idx]
        # randomly select the direction of the jump
        dir_idx = np.random.randint(len(self.nearest_neighbor_offsets))
        # save the nearest neaghbor sites in that direction
        # making sure to apply the periodic boundary conditions
        nn_sites = [
            self.apply_pbc(tuple(np.add(this_site, offset)))
            for offset in self.nearest_neighbor_offsets[dir_idx]
        ]
        # check if these nearest neighbor sites are vacant
        vacant_check = [self.is_vacant(site) for site in nn_sites]
        # check if a jump is possible
        if vacant_check[0] and not vacant_check[1]:
            # vacancy jumps from site0 to nn[1]
            self.vacancies[vac_idx] = nn_sites[1]
            self.njumps += 1
        elif vacant_check[1] and not vacant_check[0]:
            # vacancy jumps from site0 to nn[0]
            self.vacancies[vac_idx] = nn_sites[0]
            self.njumps += 1
