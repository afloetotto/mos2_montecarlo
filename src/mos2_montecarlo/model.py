from typing import Tuple
import numpy as np
from numpy.typing import NDArray


def find_row_index(arr: NDArray, row: NDArray) -> np.int32:
    """
    Find the index of a given row in an array.
    """
    matches = np.all(arr == row, axis=1)
    index = np.where(matches)[0][0]
    return np.int32(index)


class MoS2MC:
    """
    Main class to run Monte-Carlo simulations.
    After initialization, a single Monte-Carlo step can be performed by calling
    the `mc_step()` method.
    The methods `get_cartesian_atom_positions` and
    `get_cartesian_vacancy_positions()` return the current positions for atoms
    and vacancies in the unwrapped convention (i.e. not wrapped back to the
    first unit cell to easily analyse the actual trajectory of an atom/a
    vacancy, necessary for MSD calculation).
    The attribute njumps stores the number of jumps during the simulation.
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        initial_vacancies: NDArray[np.int32],
        unit_vectors: NDArray[np.float64],
        dissociation_probabilty: float = 1.0,
    ) -> None:
        """
        Initialize the Monte-Carlo model

        Args:
            nx (int): Lattice dimension in x direction

            ny (int): Lattice dimension in y direction

            initial_vacancies (NDArray[np.int32]): 2d array of vacant sites
            with shape (n_vacancies, 2). Each vacant site (each row) is
            specified with a x index (first column) and a y index (second
            column). The periodic boundary conditions will be applied
            automatically. The vacant sites (in the first unit cell) will be
            stored in the property vacancies.

            unit_vectors (np.ndarray): 2d unit vectors specified as a 2d numpy
            array of shape (2, 2). Each vector is one row of the array. This is
            used to construct the cartesian atomic positions and e.g. save them
            in a xyz file.

            dissociation_probabilty (float): The propability for a vacancy
            inside (not at the edge) of a vacancy line to move when selected
            during a MC step. If dissociation_probability=0, vacancy lines
            will only be ably to rotate and form kinks but can't split up into
            seperate lines.
        """
        # save parameters as class properties
        self.nx = np.int32(nx)
        self.ny = np.int32(ny)
        self.unit_vectors = np.ascontiguousarray(unit_vectors, dtype=np.float64)
        self.dissociation_probability = np.float64(dissociation_probabilty)
        # apply pbc to the vacancies
        # make sure that this list always only contains values in the first unit cell
        self.vacancies = np.ascontiguousarray(
            [self.apply_pbc(site) for site in initial_vacancies], dtype=np.int32
        )
        if len(self.vacancies) != len(np.unique(self.vacancies, axis=0)):
            raise ValueError(
                "There are duplicate vacancies after applying "
                "periodic boundary conditions to the list of initial vacancies"
            )
        # save the unwrapped vacancy indices for nearest neighbor search
        self.vacancies_wrapped = self.vacancies.copy()

        # initialize a list of atoms positions in 2d indices
        lattice = np.indices((nx, ny)).reshape(2, -1).T
        mask = ~np.any(
            np.all(lattice[:, None] == self.vacancies[None, :], axis=2), axis=1
        )
        self.atoms = np.ascontiguousarray(lattice[mask], dtype=np.int32)

        # initialize a 2d look up table containing the atom/vacancy of site ix, iy
        # Vacancy indices are negative; the absolute values of the indices range from 0 to n_sites
        self.index_lookup = self.init_site_lookup_table()

        # lookup table for finding the nearest neighbors of a site
        # the 6 nn are divided in 3 groups
        # for a vacancy to jump into an occupied site, the other site in the group has to be vacant
        self.nearest_neighbor_offsets = np.ascontiguousarray(
            [
                # "top right" hexagon
                [[0, 1], [1, 0]],
                # "bottom" hexagon
                [[1, -1], [0, -1]],
                # "top left" hexagon
                [[-1, 0], [-1, 1]],
            ],
            dtype=np.int32,
        )
        # THIS HAS TO BE IN THE CORRECT ORDER (either clockwise or anti-clockwise)
        self.nearest_neighbor_offsets_flat = self.nearest_neighbor_offsets.reshape(
            -1, 2
        )

        # initialze further class attributes
        self.njumps = np.int32(0)  # number of jumps

    def init_site_lookup_table(self) -> NDArray[np.int32]:
        """
        Initialize a 2d array with shape (nx, ny). The element (ix, iy)
        contaings the index of the atom/vacancy at that site.
        """
        lattice = np.empty((self.nx, self.ny), dtype=np.int32)
        for i, site in enumerate(self.atoms):
            lattice[tuple(site)] = i
        for i, site in enumerate(self.vacancies):
            lattice[tuple(site)] = -i
        return lattice

    def get_cartesian_vacancy_positions_wrapped(self) -> NDArray[np.float64]:
        """
        Return the cartesian positions of all vacancies at the current state of the
        simulation as a numpy array of shape (<number of vacancies>, 3).
        """
        positions = np.zeros((len(self.vacancies_wrapped), 3), dtype=np.float64)
        i = 0
        for x_idx, y_idx in self.vacancies_wrapped:
            positions[i, :2] = (
                x_idx * self.unit_vectors[0, :] + y_idx * self.unit_vectors[1, :]
            )
            i += 1
        return positions

    def get_cartesian_atom_positions(self) -> NDArray[np.float64]:
        """
        Return the cartesian positions of all atoms at the current state of the
        simulation as a numpy array of shape (<number of atoms>, 3).
        """
        positions = np.zeros((len(self.atoms), 3), dtype=np.float64)
        i = 0
        for x_idx, y_idx in self.atoms:
            positions[i, :2] = (
                x_idx * self.unit_vectors[0, :] + y_idx * self.unit_vectors[1, :]
            )
            i += 1
        return positions

    def get_cartesian_atom_positions_wrapped(self) -> NDArray[np.float64]:
        """
        Return the cartesian positions of all atoms at the current state of the
        simulation as a numpy array of shape (<number of atoms>, 3).
        """
        positions = np.zeros((len(self.atoms), 3), dtype=np.float64)
        i = 0
        atoms_wrapped = [self.apply_pbc(site) for site in self.atoms]
        for x_idx, y_idx in atoms_wrapped:
            positions[i, :2] = (
                x_idx * self.unit_vectors[0, :] + y_idx * self.unit_vectors[1, :]
            )
            i += 1
        return positions

    def get_additional_layers_positions(
        self,
        bottom_S_basis_vector: NDArray[np.float64],
        Mo_basis_vector: NDArray[np.float64],
    ) -> Tuple[NDArray[np.float64], list[str]]:
        """
        Get the positions of the Mo and the second S layer. These positions can
        be saved to a xyz file using mos2_montecarlo.tools.write_xyz().
        Software such as vmd can be used to overlay the resulting file
        with the file saved by mos2_montecarlo.tools.write_frame_to_xyz()
        containing the S layer of interest to show the whole MoS2 structure.
        """
        bottom_S_positions = np.zeros((self.nx * self.ny, 3), dtype=np.float64)
        Mo_positions = np.zeros((self.nx * self.ny, 3), dtype=np.float64)
        i = 0
        for ix in range(self.nx):
            for iy in range(self.ny):
                top_S_positions = np.zeros(3)
                top_S_positions[:2] = (
                    ix * self.unit_vectors[0, :] + iy * self.unit_vectors[1, :]
                )
                bottom_S_positions[i] = top_S_positions + bottom_S_basis_vector
                Mo_positions[i] = top_S_positions + Mo_basis_vector
                i += 1
        labels = ["S"] * len(bottom_S_positions) + ["Mo"] * len(Mo_positions)
        return np.vstack((bottom_S_positions, Mo_positions)), labels

    def get_cartesian_vacancy_positions(self) -> NDArray[np.float64]:
        """
        Return the cartesian positions of all vacancies at the current state of the
        simulation as a numpy array of shape (<number of vacancies>, 3).
        """
        positions = np.zeros((len(self.vacancies), 3), dtype=np.float64)
        i = 0
        for x_idx, y_idx in self.vacancies:
            positions[i, :2] = (
                x_idx * self.unit_vectors[0, :] + y_idx * self.unit_vectors[1, :]
            )
            i += 1
        return positions

    def apply_pbc(self, site: NDArray[np.int32]) -> NDArray[np.int32]:
        """
        Apply periodic boundary conditions to the indices of a site.

        Args:
            site (NDArray[np.int32]): Site indices of form [x_index, y_index]

        Returns:
            NDArray[np.int32]: Site indices with pbc applied
        """
        return np.ascontiguousarray(
            [site[0] % self.nx, site[1] % self.ny], dtype=np.int32
        )

    def is_vacant(self, site: NDArray[np.int32]) -> bool:
        """
        Check if a specific site is vacant

        Args:
            site (NDArray[np.int32]): Site indices of form [x_index, y_index]

        Returns:
            bool: True if the site is vacant, else False
        """
        return bool(np.any(np.all(site == self.vacancies_wrapped, axis=1)))

    def check_line_association(
        self,
        this_site: NDArray[np.int32],
        assisting_site_direction: NDArray[np.int32],
        destination_direction: NDArray[np.int32],
    ) -> bool:
        """
        Check wether the selected jump would connect to vacancy clusters.

        Args:
            this_site (NDArray[np.int32]): Index of the jumping vacancy
            assisting_site_direction (NDArray[np.int32]): Direction from the
            jumping vacancy towards the assisting vacancy
            destination_direction (NDArray[np.int32]): Direction in which the
            vacancy would jump (the difference between the destination site and this_site).
        Returns:
            bool: Wether to perform the jump (True: jump / False: do not jump)
        """
        # check if there is another vacancy "opposite" the assisting or
        # destination site
        directions = [-assisting_site_direction, -destination_direction]
        vacant_check = []
        for direction in directions:
            site = self.apply_pbc(this_site + direction)
            vacant_check.append(self.is_vacant(site))
        return np.any(vacant_check)

    def check_line_dissociation(
        self,
        this_site: NDArray[np.int32],
        assisting_site_direction: NDArray[np.int32],
        destination_direction: NDArray[np.int32],
    ) -> bool:
        """
        Check wether the selected jump would dissociate/break a vacancy cluster.

        Args:
            this_site (NDArray[np.int32]): Index of the jumping vacancy
            assisting_site_direction (NDArray[np.int32]): Direction from the
            jumping vacancy towards the assisting vacancy
            destination_direction (NDArray[np.int32]): Direction in which the
            vacancy would jump (the difference between the destination site and this_site).
        Returns:
            bool: Wether to perform the jump (True: jump / False: do not jump)
        """
        # find the index of the assisting_site_direction in the lookup table
        dir_ind = find_row_index(
            arr=self.nearest_neighbor_offsets_flat, row=assisting_site_direction
        )
        # find the 3 sites at the hexagon corners opposite the assisting site
        # and check if they are vacant
        check = np.empty(3, dtype=np.bool_)
        for i, j in enumerate(range(dir_ind - 4, dir_ind - 1)):
            opposite_site_direction = self.nearest_neighbor_offsets_flat[j]
            opposite_site = this_site + opposite_site_direction
            opposite_site_wrapped = self.apply_pbc(opposite_site)
            vacancy_check = self.is_vacant(opposite_site_wrapped)
            offset = destination_direction - opposite_site_direction
            adjacency_check = np.any(
                np.all(self.nearest_neighbor_offsets == offset, axis=-1)
            )
            check[i] = vacancy_check and not adjacency_check
        # check wether the jumping vacancy is part of a vacancy line
        if np.any(check):
            # the jumping vacancy is part of a line
            # perform the jump with the specified propability
            return bool(np.random.rand() < self.dissociation_probability)
        # the jumping vacancy is not part of a line
        # always perform the jump
        return True

    def mc_step(self):
        """
        Perform a single Monte-Carlo step.
        The vacancy to jump (potentially) is selected randomly.
        The direction of the jump according is selected randomly from
        self.nearest_neighbor_offsets.
        A jump is only performed, if the assisting site is vacant.
        """
        # randomly select a vacancy to jump (maybe)
        vac_idx = np.random.randint(len(self.vacancies))
        this_site = self.vacancies[vac_idx].copy()
        # randomly select the direction of the jump
        dir_idx = np.random.randint(len(self.nearest_neighbor_offsets))
        # save the nearest neaghbor sites in that direction
        # making sure to apply the periodic boundary conditions
        # check if these nearest neighbor sites are vacant
        nn_directions = self.nearest_neighbor_offsets[dir_idx]
        nn_sites = np.empty((2, 2), dtype=np.int32)
        nn_sites_wrapped = np.empty((2, 2), dtype=np.int32)
        vacant_check = np.empty(2, dtype=np.bool_)
        for i, d in enumerate(nn_directions):
            nn_sites[i] = this_site + d
            nn_sites_wrapped[i] = self.apply_pbc(this_site + d)
            vacant_check[i] = self.is_vacant(nn_sites_wrapped[i])
        # check if a jump is possible
        do_jump = False
        if vacant_check[0] and not vacant_check[1]:
            # vacancy jumps from this_site to nn[1]
            assisting_direction = nn_directions[0]
            destination_direction = nn_directions[1]
            if self.dissociation_probability != 1:
                do_jump = self.check_line_dissociation(
                    this_site=this_site,
                    assisting_site_direction=assisting_direction,
                    destination_direction=destination_direction,
                )
            else:
                do_jump = True
        elif vacant_check[1] and not vacant_check[0]:
            # vacancy jumps from this_site to nn[0]
            assisting_direction = nn_directions[1]
            destination_direction = nn_directions[0]
            if self.dissociation_probability != 1:
                do_jump = self.check_line_dissociation(
                    this_site=this_site,
                    assisting_site_direction=assisting_direction,
                    destination_direction=destination_direction,
                )
            else:
                do_jump = True
        if do_jump:
            self.njumps += 1
            # calculate new sites for vacancy atom
            new_vacancy_pos = self.vacancies[vac_idx] + destination_direction
            new_vacancy_pos_wrapped = self.apply_pbc(new_vacancy_pos)
            atom_idx = self.index_lookup[tuple(new_vacancy_pos_wrapped)].copy()
            new_atom_pos = self.atoms[atom_idx] - destination_direction
            new_atom_pos_wrapped = self.apply_pbc(new_atom_pos)
            # update everything
            self.vacancies[vac_idx] = new_vacancy_pos
            self.vacancies_wrapped[vac_idx] = new_vacancy_pos_wrapped
            self.atoms[atom_idx] = new_atom_pos
            self.index_lookup[tuple(new_vacancy_pos_wrapped)] = self.index_lookup[
                tuple(new_atom_pos_wrapped)
            ].copy()
            self.index_lookup[tuple(new_atom_pos_wrapped)] = atom_idx
