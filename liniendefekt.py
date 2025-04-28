import numpy as np
import matplotlib.pyplot as plt

# Parameters
NX, NY = 10, 10  # Lattice size
nTot = NX * NY
nVac = 6  # 6 vacancies in a row

dX = np.sqrt(3) / 2.0
dY = 3 / 2.0


# Generate hexagonal lattice coordinates
def hXY(n):
    return (1 + (n - 1) % NX, 1 + ((n - 1) % nTot) // NX)


def hN(xy):
    return NX * (xy[1] - 1) + xy[0]


def hNpbc(xy):
    return NX * ((xy[1] - 1) % NY) + ((xy[0] - 1) % NX) + 1


# Define jumping neighbors
oddXY = [[(0, 1), (-1, 1)], [(1, 0), (0, -1)], [(-1, 0), (-1, -1)]]
evnXY = [[(1, 1), (0, 1)], [(1, 0), (1, -1)], [(-1, 0), (0, -1)]]

dStep = [[(1, 1), (-1, 1)], [(2, 0), (1, -1)], [(-2, 0), (-1, -1)]]


def xyCoord(iX, iY):
    return [(iX - 1 + (iY - 1) % 2 / 2) * 2 * dX, (iY - 1) * dY]


def doInit(nV):
    global siteVac, labels, vIdx, xyAtoms
    vIdx = np.zeros(nV, dtype=int)
    siteVac = np.zeros(nTot, dtype=bool)
    labels = np.zeros(nTot, dtype=int)
    xyAtoms = np.zeros((nTot - nV, 2))

    # Place 6 vacancies in a horizontal line in the second row from the bottom
    y_row = NY - 1  # second row from the bottom (0-indexed)
    for jVac in range(nV):
        x = jVac + 1
        vac_index = hN((x, y_row))
        siteVac[vac_index - 1] = True
        vIdx[jVac] = vac_index

    ctr = 1
    for jj in range(1, nTot + 1):
        if not siteVac[jj - 1]:
            labels[jj - 1] = ctr
            ctr += 1


def doMC(nV, nInner):
    global vIdx, siteVac, labels, xyAtoms
    for _ in range(nInner):
        idx = np.random.randint(nV)
        thisSite = vIdx[idx]
        xy = hXY(thisSite)
        iNN = np.random.randint(3)

        if xy[1] % 2 == 1:
            nnA = hNpbc((xy[0] + oddXY[iNN][0][0], xy[1] + oddXY[iNN][0][1]))
            nnB = hNpbc((xy[0] + oddXY[iNN][1][0], xy[1] + oddXY[iNN][1][1]))
        else:
            nnA = hNpbc((xy[0] + evnXY[iNN][0][0], xy[1] + evnXY[iNN][0][1]))
            nnB = hNpbc((xy[0] + evnXY[iNN][1][0], xy[1] + evnXY[iNN][1][1]))

        jJump = 0
        if siteVac[nnA - 1] and not siteVac[nnB - 1]:
            thisNN = nnB
            jJump = 2
        elif not siteVac[nnA - 1] and siteVac[nnB - 1]:
            thisNN = nnA
            jJump = 1

        if jJump > 0:
            vIdx[idx] = thisNN
            siteVac[thisSite - 1] = False
            siteVac[thisNN - 1] = True
            labels[thisSite - 1], labels[thisNN - 1] = labels[thisNN - 1], 0
            xyAtoms[labels[thisSite - 1] - 1] -= np.array(dStep[iNN][jJump - 1])
        plot_lattice_and_vacancies()


def runMC(nVac):
    nRepeat = 1
    nLoopInner = 20 * nVac
    nLoopOuter = 10

    rSqr = np.zeros(nLoopOuter)

    for _ in range(nRepeat):
        doInit(nVac)

        for jLoopOuter in range(nLoopOuter):
            doMC(nVac, nLoopInner)

            aux = xyAtoms @ np.array([[dX, 0], [0, dY]])
            rSqr[jLoopOuter] += np.mean(aux[:, 0] ** 2 + aux[:, 1] ** 2)

    rSqr /= nRepeat
    time = np.array([jj * nLoopInner / nVac for jj in range(nLoopOuter)])

    return np.column_stack((time, rSqr))


def plot_hexagon(x, y, color="k", edgecolor="k"):
    hexagon = plt.Polygon(
        [
            [x + dX * np.cos(np.pi / 3 * i), y + dX * np.sin(np.pi / 3 * i)]
            for i in range(6)
        ],
        closed=True,
        facecolor=color,
        edgecolor=edgecolor,
    )
    plt.gca().add_patch(hexagon)


def plot_lattice_and_vacancies():
    fig, ax = plt.subplots(figsize=(8, 8))
    #    for n in range(1, nTot + 1):
    #        x, y = xyCoord(*hXY(n))
    #        if siteVac[n-1]:
    #            plot_hexagon(x, y, color='red', edgecolor='black')
    #        else:
    #            plot_hexagon(x, y, color='white', edgecolor='black')
    for n in range(1, nTot + 1):
        x, y = xyCoord(*hXY(n))

        if siteVac[n - 1]:
            ax.plot(
                x,
                y,
                "ro",
                markersize=10,
                label="Vacancy"
                if "Vacancy" not in ax.get_legend_handles_labels()[1]
                else "",
            )
        else:
            ax.plot(
                x,
                y,
                "ko",
                markersize=5,
                label="Atom" if "Atom" not in ax.get_legend_handles_labels()[1] else "",
            )

    # Draw connection lines (mimicking the PDF visualization)
    for n in range(1, nTot + 1):
        x, y = xyCoord(*hXY(n))
        for dx, dy in [(dX, dY / 3), (-dX, dY / 3), (0, -2 * dY / 3)]:
            x2, y2 = x + dx, y + dy
            plt.plot([x, x2], [y, y2], color="black", linewidth=1)

    ax.set_aspect("equal")
    ax.set_title("Hexagonal Lattice with Vacancies and Bonds")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    plt.xlim(-1, (NX + 1) * 2 * dX)
    plt.ylim(-1, (NY + 1) * dY)
    plt.axis("off")
    plt.show()


# Initialize and plot lattice
doInit(nVac)
plot_lattice_and_vacancies()

# Running the simulation
results = runMC(nVac)

plot_lattice_and_vacancies()
# Plotting
plt.plot(results[:, 0], results[:, 1], label="Mean Squared Displacement")
plt.xlabel("Time")
plt.ylabel("<r²>")
plt.title("Monte Carlo Simulation of Vacancy Hopping")
plt.legend()
plt.show()
