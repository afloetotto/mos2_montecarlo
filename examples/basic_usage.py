from mos2_montecarlo.model import MoS2MC

MCmodel = MoS2MC(nx=6, ny=6, initial_vacancies=[(0, 0), (1, 0)])
for i in range(1000):
    MCmodel.mc_step()
    print("vacant sites:", MCmodel.vacancies)

print("number of jumps", MCmodel.njumps)
