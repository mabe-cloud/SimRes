##############
#### MAIN ####
##############
import numpy as np
import pandas as pd

import EDH
from EDH import Analytical
from EDH import Numerical
import PostProcess as p

# Dados do problema
p0 = 300 #kgf/cm^2
pe = p0 #kgf/cm^2
pw = p0
pn = p0
ps = p0
B = 1.2 # m^3 / m^3 std
Lx = 7000 #m
Ly = 7000 #m
h = 30 # m
phi = 0.18
mu = 50 #cP
ct = 150e-6 #(kgf/cm^2)^-1
NX = 40
NY = 40

#####################################
######### Solucao Analitica #########
#####################################

k_grid_x = np.array(pd.read_csv('mapa_permeabilidade_x.csv', sep=',', header=None))
k_grid_y = np.array(pd.read_csv('mapa_permeabilidade_y.csv', sep=',', header=None))
t_list = [240]
NT = 60
pw = 100
pe = 300

soluca_analitica = Analytical(dimension=2, coordinates='Linear', ci=p0, cc=[['Neumann', 'Neumann','Neumann', 'Neumann'],[0, 0, 0, 0]], grid=[NX, NY],system_units='BR')
soluca_analitica.model_parameters(eta=None, k=[k_grid_x,k_grid_y], phi=phi, mu=mu, ct=ct, lengths=[Lx, Ly, h],area=None, final_time=t_list[-1], nt=NT, pocos=None)
soluca_analitica.run()

t_list_to_plot = [0, 24*2, 24*4, 24*6, 24*8, 24*10] # 0, 2, 4, 6, 8 e 10 dias

p2_implicita_validacao.postprocess(title='Solução Numérica 2D',times_to_plot=t_list_to_plot, units='BR', cmap='plasma')

####################################
######### Solucao Numerica #########
####################################

############################################## Teste analíticas

import numpy as np
import matplotlib.pyplot as plt
from EDH import Analytical, Numerical


phi = 0.20
k  = 1e-13 # m²
mu_w = 1e-3 # Pa.s
mu_o = 5e-3 # Pa.s
swi  = 0.20
sor  = 0.20
L = 700 # m (comprimento 1D)
A = 0.01 * 0.01 # m² (1 cm × 1 cm)
qw = 1e-7 # m³/s
u_T = qw / A # m/s
p0 = 1e5 # Pa (pressão de referência)


# Plot Analítica Pistão
ana1 = Analytical(dimension=1, coordinates='linear', ci=p0, cc=[['neumann', 'dirichlet'], [qw, p0]], grid=[200], system_units='SI')

ana1.model_parameters(eta=None, k=k, phi=phi, mu=mu_o, ct=1e-9, lengths=[L, 0.01, 0.01], area=A, time_list=[10, 60, 120], final_time=120, nt=120)
ana1.biphase_parameters(swi=swi, sor=sor, sw_inj=1 - sor, krw0=1.0, kro0=1.0, nw=1.0, no=1.0, mu_w=mu_w, mu_o=mu_o, u_T=u_T)

x = ana1.L_list
fig, ax = plt.subplots(figsize=(7, 4))
for t in [3600, 3600*2, 3600*4, 3600*8, 3600*12, 3600*15, 3600*20]:
    Sw, xf, _, _ = ana1.piston_displacement(x, t)
    ax.plot(x / L, Sw, label=f"t={t}s  xf/L={xf/L:.2f}")
ax.set_xlabel('x / L')
ax.set_ylabel(r'S_w')
ax.set_title('Caso 1 — Deslocamento Pistão')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# Plot Analítica Buckley-Leverett

ana2 = Analytical(dimension=1, coordinates='linear', ci=p0, cc=[['neumann', 'dirichlet'], [qw, p0]], grid=[400], system_units='SI')
ana2.model_parameters(eta=None, k=k, phi=phi, mu=mu_o, ct=1e-9, lengths=[L, 0.01, 0.01], area=A, time_list=[60, 180, 360], final_time=360, nt=360)
ana2.biphase_parameters(swi=swi, sor=sor, sw_inj=1 - sor, krw0=1.0, kro0=1.0, nw=2.0, no=2.0, mu_w=mu_w, mu_o=mu_o, u_T=u_T)


x = ana2.L_list
ana2.buckley_leverett(x=x, t=3)
fig, ax = plt.subplots(figsize=(7, 4))
for t in [3600, 3600*2, 3600*4, 3600*8, 3600*12, 3600*15, 3600*20]:
    Sw, xf, _ = ana2.buckley_leverett(x, t)
    ax.plot(x / L, Sw, label=f"t={t}s  xf/L={xf/L:.2f}")
ax.set_xlabel('x / L'); ax.set_ylabel(r'S_w')
ax.set_title('Caso 2 — Buckley-Leverett')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

