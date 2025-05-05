from mos2_montecarlo.model import MoS2MC

MCModel = MoS2MC(NX=10, NY=10, nVac=3, mode="line")
n_inner = 100
n_iterations = int(n_inner * 10)
for i in range(n_iterations):
    # perform a Monte-Carlo step
    MCModel.MCstep()
    if i % n_inner == 0:
        # look at the data, store it ...
        print("vacant sites:", MCModel.vIdx)
