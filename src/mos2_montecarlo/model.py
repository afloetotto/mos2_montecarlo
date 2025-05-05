import numpy as np
import matplotlib.pyplot as plt
# from numba import jit
# import ipdb


class MoS2MC:
    def __init__(self, NX, NY, nVac, mode) -> None:
        # handle parameters
        self.NX = NX
        self.NY = NY
        self.nTot = NX * NY
        self.nVac = nVac
        self.mode = mode  # how the vacancies are initialized

        # lattice increments
        self.dX = np.sqrt(3) / 2.0
        self.dY = 3 / 2.0

        # Define jumping neighbors
        print("odd und evn tauschen? (pyodd, pyevn)")
        self.oddXY = [[(0, 1), (-1, 1)], [(1, 0), (0, -1)], [(-1, 0), (-1, -1)]]
        self.evnXY = [[(1, 1), (0, 1)], [(1, 0), (1, -1)], [(-1, 0), (0, -1)]]
        self.dStep = [[(1, 1), (-1, 1)], [(2, 0), (1, -1)], [(-2, 0), (-1, -1)]]

        # initialize vacancy and atom positions
        self.doInit()

    # define hexagonal lattice coordinates
    print("Ist das richtig 0-indiziert?")

    def hXY(self, n):
        return (1 + (n - 1) % self.NX, 1 + ((n - 1) % self.nTot) // self.NX)

    def hN(self, xy):
        return self.NX * (xy[1] - 1) + xy[0]

    def hNpbc(self, xy):
        return self.NX * ((xy[1] - 1) % self.NY) + ((xy[0] - 1) % self.NX) + 1

    # initialize the vacancy positions
    def place_vacancies(self):
        if self.mode == "random":
            # Place vacancies at random sites
            jVac = 0
            while jVac < self.nVac:
                vac_index = np.random.randint(0, self.nTot)
                if not self.siteVac[vac_index]:
                    self.siteVac[vac_index] = True
                    self.vIdx[jVac] = vac_index
                    jVac += 1
        elif self.mode == "line":
            # Place 6 vacancies in a horizontal line in the second row from the bottom
            y_row = self.NY - 1  # bottom row (0-indexed)
            for jVac in range(self.nVac):
                x = jVac + 1
                vac_index = self.hN((x, y_row))
                self.siteVac[vac_index] = True
                self.vIdx[jVac] = vac_index
        else:
            raise ValueError("unknown mode for vacancy creation")

    def doInit(self):
        self.vIdx = np.zeros(self.nVac, dtype=int)  # sites of vacancies
        self.siteVac = np.zeros(self.nTot, dtype=bool)  # True if vacancy, False if atom
        self.labels = np.full(self.nTot, fill_value=-1, dtype=int)
        self.xyAtoms = np.zeros((self.nTot - self.nVac, 2))
        print("wo ist die init für xyAtoms gelandet?")

        self.place_vacancies()

        # fill self.labels and self.xyAtoms
        # labels: -1 if site is vacant, atom index otherwise
        jAtom = 0
        for i in range(self.nTot):
            if not self.siteVac[i]:
                self.labels[i] = jAtom
                self.xyAtoms[jAtom, :] = self.hXY(i)
                jAtom += 1

    def MCstep(self):
        idx = np.random.randint(self.nVac)
        thisSite = self.vIdx[idx]
        xy = self.hXY(thisSite)
        iNN = np.random.randint(3)

        if xy[1] % 2 == 1:
            nnA = self.hNpbc(
                (xy[0] + self.oddXY[iNN][0][0], xy[1] + self.oddXY[iNN][0][1])
            )
            nnB = self.hNpbc(
                (xy[0] + self.oddXY[iNN][1][0], xy[1] + self.oddXY[iNN][1][1])
            )
        else:
            nnA = self.hNpbc(
                (xy[0] + self.evnXY[iNN][0][0], xy[1] + self.evnXY[iNN][0][1])
            )
            nnB = self.hNpbc(
                (xy[0] + self.evnXY[iNN][1][0], xy[1] + self.evnXY[iNN][1][1])
            )

        if self.siteVac[nnA] and not self.siteVac[nnB]:
            thisNN = nnB
            jJump = 1
        elif not self.siteVac[nnA] and self.siteVac[nnB]:
            thisNN = nnA
            jJump = 0
        else:
            # no jump
            return

        # process the jump
        self.vIdx[idx] = thisNN
        self.siteVac[thisSite] = False
        self.siteVac[thisNN] = True
        self.labels[thisSite] = self.labels[thisNN]
        self.labels[thisNN] = -1
        print("ist das jJump als index für self.dStep richtig?")
        self.xyAtoms[self.labels[thisSite]] -= np.array(self.dStep[iNN][jJump])
