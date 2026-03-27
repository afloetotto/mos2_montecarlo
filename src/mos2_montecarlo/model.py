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
        default_rate: float,
        association_rate: float,
        normilization_rate: float,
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

            default_rate (float):
            Rate for jumps that that satisfy the 1-vacancy assisted rule in
            MoS2 and DO NOT associate two previously unconnected vacancy
            clusters.

            association_rate (float):
            Rate for jumps that that satisfy the 1-vacancy assisted rule in
            MoS2 and DO associate two previously unconnected vacancy clusters.

            normilization_rate (float):
            Used to normalize the local rates of all cooperative jumps the
            selected vacancy can perform.
            The sum of the resulting rates should be between 0 and 1.
            A null-event/rejection occurs, if a the uniformly drawn random
            numbers is larger than this sum.
            A typical choice for the normilization_rate is therefore the
            maximal possible total jump rate of one vacancy.
            The average time step associated with one Monte-Carlo step is 1 /
            (#vacancies * normilization_rate).
        """
        # save parameters as class properties
        self.nx = np.int32(nx)
        self.ny = np.int32(ny)
        self.unit_vectors = np.ascontiguousarray(unit_vectors, dtype=np.float64)
        self.association_rate = association_rate
        self.default_rate = default_rate
        self.normilization_rate = normilization_rate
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
            vacancy would jump (the difference between the destination site and
            this_site).
        Returns:
            bool: True: The jump would associate two vacancy clusters; False:
            else
        """
        # check if there is another vacancy "opposite" the assisting or
        # destination site (looking from the destination site)
        directions = [
            2 * destination_direction - assisting_site_direction,
            2 * destination_direction,
        ]
        for direction in directions:
            site = self.apply_pbc(this_site + direction)
            if self.is_vacant(site):
                return True
        return False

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
            vacancy would jump (the difference between the destination site and
            this_site).
        Returns:
            bool: True: The jump would dissociate a vacancy cluster; False: else
        """
        # find the index of the assisting_site_direction in the lookup table
        dir_ind = find_row_index(
            arr=self.nearest_neighbor_offsets_flat, row=assisting_site_direction
        )
        # find the 3 sites at the hexagon corners opposite the assisting site
        # and check if they are vacant
        check = np.empty(3, dtype=np.bool_)
        for i, j in enumerate(range(dir_ind - 4, dir_ind - 1)):
            # check if the assisting vacancy, jumping vacancy form a connected
            # cluster with this opposite site
            opposite_site_direction = self.nearest_neighbor_offsets_flat[j]
            opposite_site = this_site + opposite_site_direction
            opposite_site_wrapped = self.apply_pbc(opposite_site)
            vacancy_check = self.is_vacant(opposite_site_wrapped)
            # check if the cluster stays connected after the jump
            offset = destination_direction - opposite_site_direction
            adjacency_check = np.any(
                np.all(self.nearest_neighbor_offsets == offset, axis=-1)
            )
            check[i] = vacancy_check and not adjacency_check
        return np.any(check)

    def get_jump_rate(
        self,
        this_site: NDArray[np.int32],
        assisting_site_direction: NDArray[np.int32],
        destination_direction: NDArray[np.int32],
    ):
        """
        Check if the proposed jump would associate two clusters without
        simultaneously dissociating a cluster.
        If yes, return the association rate. If no, return the  default rate.
        The returned rate is normalized using the maximum rate
        (normilization_rate) in any case.
        """
        cluster_association = self.check_line_association(
            this_site=this_site,
            assisting_site_direction=assisting_site_direction,
            destination_direction=destination_direction,
        )
        if cluster_association:
            cluster_dissociation = self.check_line_dissociation(
                this_site=this_site,
                assisting_site_direction=assisting_site_direction,
                destination_direction=destination_direction,
            )
            if not cluster_dissociation:
                return self.association_rate / self.normilization_rate

        return self.default_rate / self.normilization_rate

    def mc_step(self):
        """
        Attempt one Monte-Carlo step (might be a rejection).
        The vacancy to jump (potentially) is selected randomly.
        A rejection kMC algorithm is used:
            1. Randomly select a vacancy to jump
            2. List normalized rates of all possible jumps
            3. Choose a jump or null event by sorting a random number into a
            partial sum list of the normalized rates
        """
        # randomly select a vacancy to jump (maybe, rejection is possible)
        vac_idx = np.random.randint(len(self.vacancies))
        this_site = self.vacancies[vac_idx].copy()

        # compute transition rates for each jump direction
        transition_rates = []
        destination_directions = []
        for dir_idx, nn_directions in enumerate(self.nearest_neighbor_offsets):
            # save the nearest neaghbor sites in this direction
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
            if np.all(vacant_check):
                # no jump because both neighboring sites are vacant
                continue
            if not np.any(vacant_check):
                # no jump because neither neighboring site is vacant
                continue
            if vacant_check[0] and not vacant_check[1]:
                # vacancy jumps from this_site to nn[1]
                assisting_direction = nn_directions[0]
                destination_direction = nn_directions[1]
            else:
                # same as elif vacant_check[1] and not vacant_check[0]:
                # vacancy jumps from this_site to nn[0]
                assisting_direction = nn_directions[1]
                destination_direction = nn_directions[0]

            # compute the jump rate
            jump_probability = self.get_jump_rate(
                this_site=this_site,
                assisting_site_direction=assisting_direction,
                destination_direction=destination_direction,
            )
            transition_rates.append(jump_probability)
            destination_directions.append(destination_direction)

        # determine which transition to perform
        if len(transition_rates) == 0:
            # no jump is possible -> rejection (null-event)
            return
        cumulative_transition_rates = np.cumsum(transition_rates)
        if cumulative_transition_rates[-1] > self.normilization_rate:
            raise ValueError(
                f"Current sum of local rates of {cumulative_transition_rates[-1]} is higher than the normilization_rate"
            )
        u = np.random.rand()
        if u >= cumulative_transition_rates[-1]:
            # rejection (null-event)
            return
        # otherwise, search in list of partial sums
        idx = np.searchsorted(cumulative_transition_rates, u)
        destination_direction = destination_directions[idx]

        # accept the jump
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
