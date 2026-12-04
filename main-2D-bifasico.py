##############
#### MAIN ####
##############
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from EDH import Analytical
from EDH import Numerical


##########################
######### Pistao #########
##########################

NX = 30
NY = 30
k_grid = np.ones((NX+2)*(NY+2)).reshape(NY+2,NX+2)*100
t_list = [100]
NT = 200

sw0 = 0.3
Sor = 0.14
swi = 0.3
krw_max = 1
kro_max = 1
nw = 2
no = 3

# Dados do problema
p0 = 300 #kgf/cm^2
pe = p0 #kgf/cm^2
pw = p0
pn = p0
ps = p0
B = 1.2 # m^3 / m^3 std
Lx = 700 #m
Ly = 700 #m
h = 30 # m
phi = 0.18
mu_o = 10 #cP
mu_w= 30 #cP
ct = 150e-6 #(kgf/cm^2)^-1
NX = 30
NY = 30
q_t = 400
sw_inj = 1 - Sor

# Analitica
ana1 = Analytical(dimension=1, coordinates='linear', ci=p0, cc=[['neumann', 'dirichlet'], [0, 0]], grid=[200], system_units='SI')
ana1.model_parameters(eta=None, k=None, phi=phi, mu=None, ct=ct, lengths=[Lx, Ly, h], area=Ly*h, time_list=t_list, final_time=t_list[0], nt=NT)
ana1.biphase_parameters(swi=swi, sor=Sor, sw_inj=sw_inj, krw0=1.0, kro0=1.0, nw=nw, no=no, mu_w=mu_w, mu_o=mu_o, q_T=q_t, area=Ly*h)

x = ana1.L_list
fig, ax = plt.subplots(figsize=(7, 4))
for t in np.array([0, 0.1, 0.3, 0.5, 0.7, 1]):
    Sw, xf, _, _ = ana1.piston_displacement(x, t*3600)
    ax.plot(x / Lx, Sw, label=f"t={t}h  xf/L={xf/Lx:.2f}")
ax.set_xlabel('x / L')
ax.set_ylabel(r'S_w')
ax.set_title('Caso 1 — Deslocamento Pistão')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Numerica
bifasico = Numerical(dimension=2, coordinates='Linear', ci=p0, cc=[['Neumann', 'Dirichlet','Neumann', 'Neumann'],[[q_t,sw_inj], [100,0.3], [0,0], [0,0]]], grid=[NX, NY],theta=1, method='bifasico', system_units='SI')
bifasico.model_parameters(eta=None, k=k_grid, phi=phi, mu=[mu_o, mu_w], ct=None, lengths=[Lx, Ly, h], area=None, final_time=t_list[0], nt=NT, pocos=None)
bifasico.biphase_parameters(sw0=sw0, swi=swi, sor=Sor, krw0=krw_max, kro0=kro_max, nw=nw, no=no)
bifasico.plot_permeabilidade_relativa(mostrar_fw=True)
bifasico.run()
t_list_to_plot = [0, 2, 5, 10, 20, 40, 60, 80, 100] # horas
bifasico.postprocess(title='Solução Numérica Bifásica',times_to_plot=t_list_to_plot, units='BR', cmap='RdYlBu')


####################################
######### Buckley-Leverett #########
####################################
NX = 30
NY = 30
k_grid = np.ones((NX+2)*(NY+2)).reshape(NY+2,NX+2)*100
t_list = [100]
NT = 50

sw0 = 0.1
Sor = 0.1
swi = 0.1
krw_max = 0.8
kro_max = 0.3
nw = 1
no = 5

# Dados do problema
p0 = 300 #kgf/cm^2
pe = p0 #kgf/cm^2
pw = p0
pn = p0
ps = p0
B = 1.2 # m^3 / m^3 std
Lx = 700 #m
Ly = 700 #m
h = 30 # m
phi = 0.18
mu_o = 10 #cP
mu_w= 30 #cP
ct = 150e-6 #(kgf/cm^2)^-1
NX = 30
NY = 30
q_t = 400
sw_inj = 1 - Sor
p_prod = 100

# Plot Analítica Buckley-Leverett

ana2 = Analytical(dimension=1, coordinates='linear', ci=p0, cc=[['neumann', 'dirichlet'], [q_t, p_prod]], grid=[400], system_units='SI')
ana2.model_parameters(eta=None, k=None, phi=phi, mu=mu_o, ct=None, lengths=[Lx, Lx, h], area=None, time_list=t_list, final_time=t_list[-1], nt=360)
ana2.biphase_parameters(swi=swi, sor=Sor, sw_inj=sw_inj, krw0=krw_max, kro0=kro_max, nw=nw, no=no, mu_w=mu_w, mu_o=mu_o, q_T=q_t, area=Ly*h)

# t_list_to_plot = [0, 10, 50, 100, 200, 500, 700, 850, 1000]
t_list_to_plot = [0, 10, 20, 40, 50, 60, 80, 90, 100]
x = ana2.L_list
fig, ax = plt.subplots(figsize=(7, 4))
for t in [0, 0.1, 0.3, 0.5, 0.7, 1]:
    Sw, xf, _ = ana2.buckley_leverett(x, t*3600)
    ax.plot(x / Ly, Sw, label=f"t={t}h  xf/L={xf/Ly:.2f}")
ax.set_xlabel('x / L'); ax.set_ylabel(r'S_w')
ax.set_title('Caso 2 — Buckley-Leverett')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

bifasico = Numerical(dimension=2, coordinates='Linear', ci=p0, cc=[['Neumann', 'Dirichlet','Neumann', 'Neumann'],[[q_t,sw_inj], [100,0.3], [0,0], [0,0]]], grid=[NX, NY],theta=1, method='bifasico', system_units='SI')
idx_prod = NX+2
idx_inj = NX*(NY-1)-2

bifasico.model_parameters(eta=None, k=k_grid, phi=phi, mu=[10, 30], ct=None, lengths=[Lx, Ly, h], area=None, final_time=t_list[-1], nt=NT, pocos=None, time_interesse=t_list_to_plot)
bifasico.biphase_parameters(sw0=sw0, swi=swi, sor=Sor, krw0=krw_max, kro0=kro_max, nw=nw, no=no)
bifasico.plot_permeabilidade_relativa(mostrar_fw=True)
bifasico.run()
bifasico.postprocess(title='Solução Numérica Bifásica',times_to_plot=t_list_to_plot, units='BR', cmap='RdYlBu')

##########################
######### 5 Spot #########
##########################
k_grid = np.ones((NX+2)*(NY+2)).reshape(NY+2,NX+2)*100
t_list = [2000]
NT = 1000
pw = p0
pe = p0

sw0 = 0.4
Sor = 0.14
swi = 0.3
krw_max = 0.2
kro_max = 0.8
nw = 2
no = 3
# https://petroleumoffice.com/doc/scal-corey-let
bifasico = Numerical(dimension=2, coordinates='Linear', ci=p0, cc=[['Neumann', 'Neumann','Neumann', 'Neumann'],[[0,0.3], [0,0.3], [0,0], [0,0]]], grid=[NX, NY],theta=1, method='bifasico', system_units='SI')
idx_prod = NX+2
idx_inj = NX*(NY-1)-2
t_list_to_plot = [0, 10, 50, 150, 400, 900, 1250, 1700, 2000]
pocos = [{'tipo': 'produtor', 'pw': 100, 'rw': 0.08,'indice': idx_prod, 'sw': 0.3}, {'tipo': 'injetor', 'qw': 700, 'rw': 0.08,'indice': idx_inj, 'fw': 1},] # produtor no meio do modelo
bifasico.model_parameters(eta=None, k=k_grid, phi=phi, mu=[10, 30], ct=None, lengths=[Lx, Ly, h], area=None, final_time=t_list[-1], nt=NT, pocos=pocos, time_interesse=t_list_to_plot)
bifasico.biphase_parameters(sw0=sw0, swi=swi, sor=Sor, krw0=krw_max, kro0=kro_max, nw=nw, no=no)
bifasico.plot_permeabilidade_relativa(mostrar_fw=True)
bifasico.run()
bifasico.postprocess(title='Solução Numérica Bifásica',times_to_plot=t_list_to_plot, units='BR', cmap='RdYlBu')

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
ana1.biphase_parameters(swi=swi, sor=sor, sw_inj=1 - sor, krw0=1.0, kro0=1.0, nw=1.0, no=1.0, mu_w=mu_w, mu_o=mu_o, q_T=_T, area=A)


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



