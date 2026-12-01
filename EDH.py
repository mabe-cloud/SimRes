from __future__ import annotations

import numpy as np
from scipy.special import erfc
from scipy.special import expi
from Solvers import Solve
import matplotlib.pyplot as plt
from scipy.stats import qmc, lognorm
import pandas as pd
import os
import tqdm
import copy
import time

class Analytical:
    """
    Classe contendo as soluções analíticas.
    Suporta problemas 1D e 2D (bifásico)

    dimension : int
        Define a quantidade de dimensões espaciais do modelo.

    coordinates : 'Linear' ou 'Radial'
        Configura o tipo de modelagem a ser utilizada.

    ci : Pressão inicial
        Define a condição inicial do problema. É, estritamente, a pressão inicial no domínio do problema.


    cc : [[tipo da CC, tipo da CC],[lado esquerdo, lado direito]]
        São as condições de contorno do problema. Podem ser do tipo Dirichlet (pressão) ou Neumann (vazão).
        Considera-se que o poço está localizado no lado esquerdo e a fronteira do reservatório no lado direito.

    grid : [nx,ny,nz]
        Define o tamanho da malha do problema.

    system_units : 'SI', 'BR', 'USA' ou 'D'
        Informa o sistema de unidades a ser utilizado na modelagem, em que 'D' se refere a sem dimensão.

    """

    def __init__(self, dimension : int, coordinates : str, ci : float, cc : [list, list], grid : list, system_units = 'SI'):
        self.dimension, self.ci, self.cc, self.grid, self.system_units = dimension, ci, cc, grid, system_units
        self.coordinates = coordinates
        if any([None == var for var in self.__dict__.values()]):
            [print(f'A entrada {var} é nula!') for var in self.__dict__.values() if var is None]
            raise ValueError('Há entradas faltando para execução da classe!')

        if len(grid) != dimension:
            raise ValueError('Há discrepância entre a definição da malha e a dimensão adotada para modelagem!')

        #if self.dimension != 1:
        #    raise NotImplementedError('Não está implementada a modelagem de problemas com dimensão diferente de 1! ')

        self.coordinates = self.coordinates.lower()

    def model_parameters(self, eta : float, k : float | list, phi : float, mu : float, ct : float, lengths : list, area : float, time_list : list = None, final_time : float = None, nt: int = None, rw = None,  pocos: list[dict] = None, S : list = None):
        """
        Define os parâmetros de entrada do modelo.

        eta : float
            É o coeficiente difusivo.
        k : float
            É a permeabilidade.
        phi : float
            É a porosidade.
        mu : float
            É a viscosidade do fluido.
        ct : float
            É a compressibilidade total.
        lengths : [Lx, Ly, Lz] ou [R, h, theta]
            São os comprimentos/tamanhos do modelo. O primeiro comprimento tem preferência sobre os demais.
            Assim, por exemplo, num problema 1D o comprimento Lx será utilizado e Ly e Lz tomados como a área
        well_size : float
            Tamanho do poço. Pode ser um comprimento linear ou radial.
        area : float
            A área pode ser fornecida diretamente, caso não se defina todos os comprimentos necessários.
        time_list : tempos a serem modelados
            Define os tempos em que será feita a modelagem.
        """
        if self.system_units == 'BR':
            if k is not None and phi is not None and mu is not None and ct is not None:
                k = k * 9.86923e-16  # m2
                if isinstance(self.mu, list):
                    mu = [mu[0] * 1e-3, mu[1] * 1e-3]
                else:
                    mu = mu * 1e-3  # Pa.s
                if isinstance(ct, list):
                    ct = [ct[0] * (98066.52) ** -1, ct[1] * (98066.52) ** -1]
                else:
                    ct = ct * (98066.52) ** -1  # Pa.s

                self.ci = self.ci * 98066.52  # Pa
                final_time = final_time * 3600  # s
                i = 0
                for cc, value in zip(*self.cc):
                    if 'dirichlet' == cc.lower():
                        self.cc[1][i] = value * 98066.52
                    elif 'neumann' == cc.lower():
                        self.cc[1][i] = value / 86400  # m3/s
                    i += 1
                if pocos is not None:
                    for well in pocos:
                        if well['tipo'] == 'produtor':
                            well['pw'] = well['pw'] * 98066.52  # Pa
                        elif well['tipo'] == 'injetor':
                            well['qw'] = well['qw'] / 86400  # m3/s

        if eta is None and k is float:
            self.eta = k / (phi * mu * ct)
        else: self.eta = eta
        self.k, self.phi = k, phi
        if isinstance(mu, list):
            self.mu_o = mu[0]
            self.mu_w = mu[1]
        else:
            self.mu = mu

        if isinstance(ct, list):
            self.c_o = ct[0]
            self.c_w = ct[1]
        else:
            self.ct = ct
        self.time_list = time_list
        self.rw = rw
        self.p0 = self.ci
        self.final_time, self.nt, self.pocos, self.S = final_time, nt, pocos, S # todo talvez n precise de nt...
        self.lengths = lengths
        if self.dimension == 1:
            pos = 0
            for cc_type, value in zip(*self.cc):
                if pos == 0:
                    if 'dirichlet' == cc_type.lower():
                        self.pw = value
                    if 'neumann' == cc_type.lower():
                        self.qw = value
                elif pos == 1:
                    if 'dirichlet' == cc_type.lower():
                        self.pe = value
                    if 'neumann' == cc_type.lower():
                        self.qe = value

                else:
                    raise IndexError(
                        'Há discrepância entre os índices dos valores das condições de contorno e seus tipos')
                pos += 1
            if self.coordinates == 'linear':
                self.L = lengths[0]
                if self.rw is None:
                    self.L_list = np.linspace(0.1, lengths[0], self.grid[0])
                else:
                    self.L_list = np.linspace(self.rw, lengths[0], self.grid[0])
                if area is None: self.area = lengths[1] * lengths[2]
                else: self.area = area

            if self.coordinates == 'radial':
                    self.Re = lengths[0]
                    self.h = lengths[1]
                    if self.rw is None:
                        self.R_list = np.linspace(0.1, lengths[0], self.grid[0])
                    else:
                        self.R_list = np.linspace(self.rw, lengths[0], self.grid[0])
        elif self.dimension == 2:
            pass
        else:
            raise NotImplementedError('Não há solução analítica para problemas 3D')

    def run(self):
        if self.coordinates == 'linear':
            if self.dimension == 1:
                if all(['dirichlet' == cond.lower() for cond in self.cc[0]]):
                    self.model = 'p_linear_1D_finito'
                    pressures = []
                    for t in self.time_list:

                        pressures.append(p_linear_1D_finito(self.L_list, t, self.pe, self.pw, self.L, self.k, self.phi, self.mu, self.ct))
            if 'neumann' == self.cc[0][0].lower() and 'dirichlet' == self.cc[0][1].lower():
                self.model = 'p_linear_1D_realimentacao'
                pressures = []
                for t in self.time_list:
                    pressures.append(
                        p_linear_1D_realimentacao(self.L_list, t, self.p0, self.qw, self.mu, self.L, self.k, self.area, self.phi, self.ct))
            if all(['neumann' == cond.lower() for cond in self.cc[0]]):
                self.model = 'p_linear_1D_selado'
                pressures = []
                for t in self.time_list:
                    pressures.append(
                        p_linear_1D_realimentacao(x=self.L_list, t=t, p0=self.p0, qw=self.qw, mu=self.mu, L=self.L, k=self.k, A=self.area, phi=self.phi, ct=self.ct))
            
        if self.coordinates == 'radial':
            if 'neumann' == self.cc[0][0].lower() and 'dirichlet' == self.cc[0][1].lower():
                self.model = 'p_transiente_1D_radial'
                pressures = []
                for t in self.time_list:
                    pressures.append(
                        p_transiente_1D_radial(self.R_list, t, self.p0, self.qw, self.mu, self.h, self.k, self.phi, self.ct))

            if 'dirichlet' == self.cc[0][0].lower() and 'neumann' == self.cc[0][1].lower():
                self.model = 'p_pseudopermanente_1D_radial'
                pressures = []
                for t in self.time_list:
                    pressures.append(
                        p_pseudopermanente_1D_radial(self.R_list, self.Re, self.rw, t, self.p0, self.qe, self.mu, self.h, self.k, self.phi, self.ct))

        self.pressures = pressures

    def postprocess(self, title: str = None, xlim: list = None, times_to_plot: list = None,
                        pos_to_plot: list = None, units: str = 'SI'):
        from PostProcess import plot_p_curves
        from PostProcess import plot_p
        try:
            plot_p_curves(self.L_list, self.pressures, self.time_list, title, xlim, times_to_plot,units)
            plot_p(self.L_list, self.pressures, self.time_list, title, xlim, times_to_plot, pos_to_plot, units)
        except:
            plot_p_curves(self.R_list, self.pressures, self.time_list, title, xlim, times_to_plot,units)
            plot_p(self.R_list, self.pressures, self.time_list, title, xlim, times_to_plot, pos_to_plot, units)
    
    
    # MÉTODOS BIFÁSICOS ANALÍTICOS (Pistão e Buckley-Leverett)

    def biphase_parameters(self, swi, sor, sw_inj=None, krw0=1.0, kro0=1.0,
                        nw=2.0, no=2.0, mu_w=1e-3, mu_o=1e-3,
                        u_T=None, q_T=None, area=None):
        """
        Define os parâmetros para as soluções analíticas bifásicas.

        swi, sor : float
            Saturações irredutível de água e residual de óleo.
        sw_inj : float, optional
            Saturação de água injetada. Default: 1 - sor.
        krw0, kro0 : float
            Permeabilidades relativas máximas (endpoints).
        nw, no : float
            Expoentes de Corey.
        mu_w, mu_o : float
            Viscosidades da água e do óleo [Pa.s].
        u_T : float, optional
            Velocidade total (q_T / A) [m/s].
        q_T : float, optional
            Vazão total [m³/s]. Requer 'area'.
        area : float, optional
            Área transversal [m²].
        """
        self.swi = float(swi)
        self.sor = float(sor)
        self.sw_inj = float(sw_inj) if sw_inj is not None else 1.0 - sor
        self.krw0 = float(krw0)
        self.kro0 = float(kro0)
        self.nw = float(nw)
        self.no = float(no)
        self.mu_w = float(mu_w)
        self.mu_o = float(mu_o)
        self.M = self.mu_w / self.mu_o

        if u_T is not None:
            self.u_T = float(u_T)
        elif q_T is not None and area is not None:
            self.u_T = float(q_T) / float(area)
        else:
            raise ValueError("Forneça u_T ou q_T e area.")


    def Sw_corey(self, Sw):
        return np.clip((Sw - self.swi) / (1.0 - self.sor - self.swi), 0.0, 1.0)

    def krw_corey(self, Sw):
        return self.krw0 * self.Sw_corey(Sw) ** self.nw

    def kro_corey(self, Sw):
        return self.kro0 * (1.0 - self.Sw_corey(Sw)) ** self.no

    def Fw_corey(self, Sw):
        krw = self.krw_corey(Sw)
        kro = self.kro_corey(Sw)
        denominador = krw + self.M * kro
        return np.where(denominador > 1e-30, krw / denominador, 1.0)

    def dFw_dSw_corey(self, Sw, h=1e-7):
        return (self.Fw_corey(Sw + h) - self.Fw_corey(Sw - h)) / (2.0 * h)


    def piston_displacement(self, x, t):

        Sw_min = self.swi
        Sw_max = 1 - self.sor

        x = np.asarray(x, dtype=float)
        x_f= self.u_T * t /(self.phi * (Sw_max - Sw_min))

        # Permeabilidades
        krw = np.where(x < x_f, 1, 0) # em x < x_frente o Sw maximo
        kro = np.where(x < x_f, 0, 1)

        # Degrau de saturacoes
        Sw = np.where(x < x_f, Sw_max, Sw_min)
        
        return Sw, x_f, krw, kro


    def g_BL(self, Sw):
        dFw = self.dFw_dSw_corey(Sw)
        sec = (self.Fw_corey(Sw) - self.Fw_corey(self.swi)) / (Sw - self.swi)
        return dFw - sec

    def dg_BL(self, Sw, h=1e-6):
        return (self.g_BL(Sw + h) - self.g_BL(Sw - h)) / (2.0 * h)

    def find_Swf(self, tol=1e-6, max_iter=100):
        solver = Solve(max_iter=max_iter)

        a = self.swi + 1e-4
        b = 1.0 - self.sor - 1e-4

        try:
            x0 = a + 0.4 * (b - a)  
            Swf, _ = solver.Newton_Raphson(xo=x0, f=self.g_BL, df=self.dg_BL, tol=tol, max_iter=max_iter)
            if not (a <= Swf <= b):
                raise RuntimeError(
                    f"Newton saiu do intervalo físico: Swf = {Swf:.4f}")
            
        except (RuntimeError, ZeroDivisionError) as e:

            print(f"[find_Swf] Newton falhou ({e}); usando bisseção.")
            Swf, _ = solver.bisseccao(f=self.g_BL, a=a, b=b, tol=1e-10, max_iter=200)

        return float(Swf)

    def _h_BL(self, S):
        return self.dFw_dSw_corey(S) - self.x_phi_ut_t

    def _dh_BL(self, S, hs=1e-6):
        return (self._h_BL(S + hs) - self._h_BL(S - hs)) / (2.0 * hs)

    def buckley_leverett(self, x, t, tol=1e-6, max_iter=100):
        solver = Solve(max_iter=max_iter)
        x = np.asarray(x, dtype=float)

        Swf = self.find_Swf()
        dFw_front = self.dFw_dSw_corey(Swf)
        xf = self.u_T * t / self.phi * dFw_front

        dFw_inj = self.dFw_dSw_corey(self.sw_inj)
        x_inj = self.u_T * t / self.phi * dFw_inj

        Sw = np.zeros_like(x)

        for i, xi in enumerate(x):
            if xi < x_inj:
                Sw[i] = self.sw_inj

            elif xi < xf:
                self.x_phi_ut_t = self.phi * xi / (self.u_T * t)
                chute = Swf + (self.sw_inj - Swf) * (xi - x_inj) / max(xf - x_inj, 1e-30)

                try:
                    S_sol, _ = solver.Newton_Raphson(xo=chute, f=self._h_BL, df=self._dh_BL, tol=tol, max_iter=max_iter)
                    if not (Swf - 1e-8 <= S_sol <= self.sw_inj + 1e-8):
                        raise RuntimeError(f"Erro Newton-Raphson")
                except (RuntimeError, ZeroDivisionError):
                    S_sol, _ = solver.bisseccao(f=self._h_BL, a=Swf, b=self.sw_inj, tol=1e-10, max_iter=200)
                Sw[i] = float(S_sol)
            else:
                Sw[i] = self.swi

        return Sw, xf, Swf

def p_linear_1D_finito(x, t, pe, pw, L, k, phi, mu, ct, N=100):
    eta = k / (phi * mu * ct)
    soma = np.zeros_like(x, dtype=float)
    
    for n in range(1, N + 1):
        a = (n * np.pi) / L
        termo = (np.exp(-(a**2)*eta*t)/n)*np.sin(a*x)
        soma += termo

    p = (pe - pw)*((x/L) + (2/np.pi)*soma) + pw
    
    return p

def p_linear_1D_realimentacao(x, t, p0, qw, mu, L, k, A, phi, ct):
    # INFINITO
    eta = k / (phi * mu * ct)
    a = (qw * mu * L)/(k*A)
    b = 4*eta*t

    p = p0 - a*(np.sqrt(b/(np.pi*L**2))*np.exp(-(x**2)/b) - ((x/L)*erfc(x/np.sqrt(b))))
    
    return p

def p_linear_1D_realimentacao_finito(x, t, p0, qw, mu, L, k, A, phi, ct, N=100):
    # FINITO
    eta = k / (phi * mu * ct)
    soma = np.zeros_like(x, dtype=float)
    for n in range(N):
        lambda_n = (2 * n + 1) * np.pi / (2 * L)
        # Termo da série
        fator_espacial = np.sin(lambda_n * (L - x)) / ((2 * n + 1) ** 2)
        fator_temporal = np.exp(-(lambda_n ** 2) * eta * t)
        soma += fator_espacial * fator_temporal
    termo_estacionario = (qw * mu / (k * A)) * (L - x)
    termo_transitorio = (8 * qw * mu * L) / (k * A * (np.pi ** 2)) * soma
    p = p0 - termo_estacionario + termo_transitorio
    return p

def p_linear_1D_selado(x, t, p0, qw, mu, L, k, A, phi, ct):
    a = (mu*qw)/(k*L*A)
    b = (mu*qw)/(k*A)
    c = qw/(L*A*phi*ct)
    return a*(x**2)/2 - b*x + c*t + p0


def p_transiente_1D_radial(r, t, p0, qw, mu, h, k, phi, ct):
    a = (qw * mu) / (4 * np.pi * k * h)
    b = (phi * mu * ct * r ** 2) / (4 * k * t)
    return p0 + a * expi(-b)


def p_pseudopermanente_1D_radial(r, re, rw, t, p0, qw, mu, h, k, phi, ct):
    a = (qw * mu) / (2 * np.pi * k * h)
    b = 2 * k * t / (phi * mu * ct * re ** 2)
    return p0 - a * (b - np.log(r / rw) + 1 / 2 * (r / re) ** 2 + np.log(re / rw) - 3 / 4)

class Numerical:
    """
    Classe contendo as soluções numéricas.
    Suporta somente problemas 1D

    dimension : int
        Define a quantidade de dimensões espaciais do modelo.

    coordinates : 'Linear' ou 'Radial'
        Configura o tipo de modelagem a ser utilizada.

    ci : Pressão inicial
        Define a condição inicial do problema. É, estritamente, a pressão inicial no domínio do problema.


    cc : [[tipo da CC, tipo da CC],[lado esquerdo, lado direito]]
        São as condições de contorno do problema. Podem ser do tipo Dirichlet (pressão) ou Neumann (vazão).
        Considera-se que o poço está localizado no lado esquerdo e a fronteira do reservatório no lado direito.

    grid : [nx,ny,nz]
        Define o tamanho da malha do problema.

    system_units : 'SI', 'BR', 'USA' ou 'D'
        Informa o sistema de unidades a ser utilizado na modelagem, em que 'D' se refere a sem dimensão.

    """

    def __init__(self, dimension: int, coordinates: str, ci: float, cc: [list, list], grid: list, theta: float,
                 system_units='SI', method : str = 'mdf'):
        self.dimension, self.ci, self.cc, self.grid, self.system_units = dimension, ci, cc, grid, system_units
        self.coordinates = coordinates
        self.theta = theta
        self.method = method
        if any([None == var for var in self.__dict__.values()]):
            [print(f'A entrada {var} é nula!') for var in self.__dict__.values() if var is None]
            raise ValueError('Há entradas faltando para execução da classe!')

        if len(grid) != dimension:
            raise ValueError('Há discrepância entre a definição da malha e a dimensão adotada para modelagem!')

        if self.dimension != 1 and self.dimension != 2:
            raise NotImplementedError('Não está implementada a modelagem de problemas com dimensão diferente de 1 e 2! ')

        self.coordinates = self.coordinates.lower()

    def biphase_parameters(self, sw0, swi, sor, krw0, kro0, nw, no, pistao=False):
        """
        Define os parâmetros de entrada do modelo bifásico.
        """
        self.Sw0 = sw0
        self.Swi = swi
        self.Sor = sor
        self.krw_max = krw0
        self.kro_max = kro0
        self.nw = nw
        self.no = no


        def model_parameters(self, eta: float, k: float | list, phi: float, mu: float | list, ct: float, lengths: list, area: float,
                         final_time: float, nt: int, rw=None, pocos : list[dict] = None, time_interesse : list = None):
        """
        Define os parâmetros de entrada do modelo.

        eta : float
            É o coeficiente difusivo.
        k : float
            É a permeabilidade.
        phi : float
            É a porosidade.
        mu : float
            É a viscosidade do fluido.
        ct : float
            É a compressibilidade total.
        lengths : [Lx, Ly, Lz] ou [R, h, theta]
            São os comprimentos/tamanhos do modelo. O primeiro comprimento tem preferência sobre os demais.
            Assim, por exemplo, num problema 1D o comprimento Lx será utilizado e Ly e Lz tomados como a área
        well_size : float
            Tamanho do poço. Pode ser um comprimento linear ou radial.
        area : float
            A área pode ser fornecida diretamente, caso não se defina todos os comprimentos necessários.
        final_time : tempo final que a modelagem vai atingir
            Define o tempo em que será feita a modelagem.
        nt : float
            Informa a quantidade de passos de tempo a serem empregados na simulação.
        rw : float
            Configura o raio do poço. Utilizado na simulação 1D para, por exemplo, ajustar os limites de plotagem dos gráficos
        pocos : list[dict]
            Lista de dicionários que contém as configurações dos poços a serem inseridos no modelo.
            Os atributos do dicionário são:
                {'tipo': 'injetor' ou 'produtor', 'rw': float, 'qw' ou 'pw': float, 'indice': int}
            Em que o índice define o bloco onde será inserido o poço, conforme o esquema de malha do programa (de cima para baixo, da esquerda para a direita).
            Embora não seja necessário informar o raio do poço injetor para que ele seja modela, o raio é utilizado no cálculo das pressões do poço injetor.
            Poços com pressão prescrita são tratados como produtores e poços com vazão prescrita são tratados como injetores.
        """
        if self.system_units == 'BR':
            if k is not None and  phi is not None and mu is not None and ct is not None:
                k = k*9.86923e-16 # m2
                if isinstance(self.mu, list):
                    mu = [mu[0]*1e-3,mu[1]*1e-3]
                else:
                    mu = mu*1e-3 # Pa.s
                if isinstance(ct, list):
                    ct = [ct[0] * (98066.52)**-1 , ct[1] * (98066.52)**-1]
                else:
                    ct = ct * (98066.52)**-1  # Pa.s
                self.ci = self.ci*98066.52# Pa
                final_time = final_time*3600 # s
                i = 0
                for cc, value in zip(*self.cc):
                    if 'dirichlet' == cc.lower():
                        self.cc[1][i] = value * 98066.52
                    elif 'neumann' == cc.lower():
                        self.cc[1][i] = value / 86400 # m3/s
                    i+=1
                if pocos is not None:
                    for well in pocos:
                        if well['tipo'] == 'produtor':
                            well['pw'] = well['pw'] * 98066.52 # Pa
                        elif well['tipo'] == 'injetor':
                            well['qw'] = well['qw'] / 86400 # m3/s

        if eta is None and k is float:
            self.eta = k / (phi * mu * ct)
        else:
            self.eta = eta
        self.k, self.phi= k, phi
        if isinstance(mu, list):
            self.mu_o = mu[0]
            self.mu_w = mu[1]
        else:
            self.mu = mu

        if isinstance(ct, list):
            self.c_o = ct[0]
            self.c_w = ct[1]
        else:
            self.ct = ct
        self.final_time = final_time
        self.time_interesse = time_interesse
        self.p0 = self.ci
        self.nt = nt
        self.dt = self.final_time/self.nt
        self.lengths = lengths
        self.pocos = pocos
        if self.pocos is not None:
            for well in self.pocos:
                if well['tipo'] == 'produtor':
                    well['q_list'] = []
                    well['prod_acul'] = []
                    well['prod_acul_o'] = []
                    well['prod_acul_w'] = []
                elif well['tipo'] == 'injetor':
                    well['p_list'] = []
                    well['inj_acul'] = []

        if len(self.grid) == 1:
            self.dx = lengths[0]/self.grid[0]
            self.h = lengths[1]

        if self.dimension == 1:
            self.beta = (self.eta * self.dt) / (self.dx ** 2)

            if self.theta == 0:
                if self.beta > 1 / 2:
                    raise ValueError(
                        'Os valores escolhidos para eta, dx e dt não passaram no critério de convergência!')
            if (0 <= self.theta <= 1) is False:
                raise ValueError(f'O valor de theta {self.theta} não pode ser usado!\nEscolha entre 0 e 1!')
            self.rw = rw
            pos = 0
            for cc_type, value in zip(*self.cc):
                if pos == 0:
                    if 'dirichlet' == cc_type.lower():
                        self.pw = value
                    if 'neumann' == cc_type.lower():
                        self.qw = value
                elif pos == 1:
                    if 'dirichlet' == cc_type.lower():
                        self.pe = value
                    if 'neumann' == cc_type.lower():
                        self.qe = value

                else:
                    raise IndexError(
                        'Há discrepância entre os índices dos valores das condições de contorno e seus tipos')
                pos += 1
            if self.coordinates == 'linear':


                if len(self.grid) == 1:
                    self.L = self.lengths[0]
                    self.nx = self.grid[0]
                    if self.rw is None:
                        self.dx = self.L / self.nx
                    else:
                        self.dx = (self.L-self.rw) / self.nx

                # talvez apagar isso
                if self.rw is None:
                    self.L_list = np.linspace(self.dx / 2, self.L - self.dx / 2, self.nx)
                else:
                    self.L_list = np.linspace(self.rw + self.dx / 2, self.L - self.dx / 2, self.nx)
                if area is None:
                    self.area = lengths[1] * lengths[2]
                else:
                    self.area = area

            if self.coordinates == 'radial':
                self.Re = lengths[0]
                self.h = lengths[1]
                if self.rw is None:
                    self.R_list = np.linspace(0.1, lengths[0], self.grid[0])
                else:
                    self.R_list = np.linspace(self.rw, lengths[0], self.grid[0])

            self.Gamma = -self.mu / (self.k * self.area)
        if self.dimension == 2:
            if 'bifasico' != self.method.lower():
                self.beta = 1/(self.phi * self.mu * self.ct)
            if self.theta != 1:
                raise ValueError(f'O valor de theta {self.theta} não pode ser usado!\nEscolha 1!')

            pos = 0
            for cc_type, value in zip(*self.cc):
                if pos == 0:
                    if 'dirichlet' == cc_type.lower():
                        self.pw = value
                    if 'neumann' == cc_type.lower():
                        self.qw = value
                elif pos == 1:
                    if 'dirichlet' == cc_type.lower():
                        self.pe = value
                    if 'neumann' == cc_type.lower():
                        self.qe = value
                elif pos == 2:
                    if 'dirichlet' == cc_type.lower():
                        self.pn = value
                    if 'neumann' == cc_type.lower():
                        self.qn = value
                elif pos == 3:
                    if 'dirichlet' == cc_type.lower():
                        self.ps = value
                    if 'neumann' == cc_type.lower():
                        self.qs = value
                else:
                    raise IndexError(
                        'Há discrepância entre os índices dos valores das condições de contorno e seus tipos')
                pos += 1

            if self.coordinates == 'linear':
                if len(self.grid) == 2:
                    if 'mdf' == self.method.lower() or 'mvf' == self.method.lower() or 'bifasico' == self.method.lower():
                        self.h = self.lengths[2]
                        self.Lx = self.lengths[0]
                        self.Ly = self.lengths[1]
                        self.nx = self.grid[0]
                        self.ny = self.grid[1]
                        self.dx = self.Lx / (self.nx - 1)
                        self.dy = self.Ly / (self.ny - 1)
                        self.rx = self.dt / self.dx ** 2
                        self.ry = self.dt / self.dy ** 2
                        self.L_list = [np.linspace(self.dx / 2, self.Lx - self.dx / 2, self.nx),np.linspace(self.dy / 2, self.Ly - self.dy / 2, self.ny)]
                    else:
                        raise ValueError('O método deve ser "mdf" (método das diferenças finitas) ou "mvf" (método dos volumes finitos) ou bifásico (MVF)!')
        self.time_list = np.linspace(0, self.final_time, self.nt + 1)

    def run(self):
        if self.coordinates == 'linear':
            if self.dimension == 1:
                if self.theta == 0:
                    self.explicita_1D()
                if self.theta != 0:
                    self.implicita_1D()
            if self.dimension == 2:
                if 'bifasico' != self.method.lower():
                    if self.theta != 1:
                        if 'mdf' == self.method.lower():
                            self.implicita_2D()
                        else:
                            raise NotImplementedError('Esquema implicito não suportado para MVF!')
                    elif self.theta == 1:
                        if 'mdf' == self.method.lower():
                            self.implicita_2D()
                        elif 'mvf' == self.method.lower():
                            self.implicita_2D_MVF()
                    else:
                        raise NotImplementedError('Está somente implementado ou testado a discretização usando o esquema totalmente implícito!')
                else:
                    self.bifasico_2D_MVF()
        if self.system_units == 'BR':
            self.pressures = [P/98066.52 for P in self.pressures] # kgf/cm2
            self.time_list = self.time_list / 3600 # horas
            self.dt = self.dt/3600 # horas
            if self.pocos is not None:
                for well in self.pocos:
                    if well['tipo'] == 'produtor':
                        well['pw'] = well['pw'] / 98066.52  # kgf/cm2
                        well['q_list'] = [q * 3600 for q in well['q_list']]  # m3/h
                    elif well['tipo'] == 'injetor':
                        well['qw'] = well['qw'] * 3600  # m3/h
                        well['p_list'] = [p / 98066.52 for p in well['p_list']]  # kgf/cm2

    def explicita_1D(self):
        self.pressures = np.zeros((self.nt + 1, self.nx))
        for i in range(self.nx):
            self.pressures[0, i] = self.p0

        for n in range(self.nt):
            for i in range(self.nx):
                if i == 0:
                    # Fronteira esquerda
                    if 'dirichlet' == self.cc[0][0].lower():
                        self.pressures[n+1,i] = 4/3 * self.beta *(self.pressures[n,i+1]-3*self.pressures[n,i]+2*self.pw) + self.pressures[n,i]
                    elif 'neumann' == self.cc[0][0].lower():
                        self.pressures[n+1,i] = self.beta * self.pressures[n,i+1] - self.beta * self.pressures[n,i] + self.pressures[n,i] + (self.eta*self.dt*self.Gamma/self.dx) * self.qw
                elif i == self.nx - 1:
                    # Fronteira direita
                    if 'dirichlet' == self.cc[0][1].lower():
                        self.pressures[n+1, i] = 4/3 * self.beta * (self.pressures[n,i-1]-3*self.pressures[n,i]+2*self.pe) + self.pressures[n,i]
                    elif 'neumann' == self.cc[0][1].lower():
                        self.pressures[n+1,i] = self.beta * self.pressures[n,i-1] - self.beta * self.pressures[n,i] + self.pressures[n,i] + (self.eta*self.dt*self.Gamma/self.dx) * self.qe
                else:
                    # Central
                    self.pressures[n + 1, i] = self.beta * self.pressures[n, i + 1] + (1 - 2 * self.beta) * self.pressures[n, i] + self.beta * self.pressures[n, i - 1]

    def implicita_1D(self):
        t = 0
        Nx = 0

        P_matriz_old = np.ones(self.nx)*self.p0 # Pressão inicial do reservatório
        P_matriz = np.zeros((self.nt+1, self.nx))
        P_matriz[Nx,:] = self.p0
        b_matriz = np.zeros(self.nx)

        for n in range(self.nt):
            if n%5 == 0:
                print(f'Progresso: {n/self.nt*100}%')
            Nx = Nx + 1
            A_matriz = np.zeros((self.nx, self.nx))

            for i in range(self.nx):
                # Condições de Contorno:
                if i == 0:  # Fronteira esquerda
                    if 'dirichlet' == self.cc[0][0].lower():
                        A_matriz[i, i] = 1 + 4 * self.beta * self.theta
                        A_matriz[i, i + 1] = - 4 / 3 * self.beta * self.theta
                        b_matriz[i] = (1-4*self.beta*(1-self.theta))*P_matriz_old[i] + 4/3*self.beta*(1-self.theta)*P_matriz_old[i+1]+8/3*self.beta*self.pw

                    elif 'neumann' == self.cc[0][0].lower():
                        A_matriz[i, i] = 1 + self.beta * self.theta
                        A_matriz[i, i + 1] = -self.beta * self.theta
                        b_matriz[i] = (1-self.beta*(1-self.theta))*P_matriz_old[i] + self.beta*(1-self.theta)*P_matriz_old[i+1] + (self.eta*self.dt*self.Gamma/self.dx) * self.qw

                elif i == self.nx - 1:  # Fronteira direita
                    if 'dirichlet' == self.cc[0][1].lower():
                        A_matriz[i, i - 1] = - 4 / 3 * self.beta * self.theta
                        A_matriz[i, i] =1 + 4 * self.beta * self.theta
                        b_matriz[i] = (1-4*self.beta*(1-self.theta))*P_matriz_old[i] + 4/3*self.beta*(1-self.theta)*P_matriz_old[i-1]+8/3*self.beta*self.pe

                    elif 'neumann' == self.cc[0][1].lower():
                        A_matriz[i, i - 1] = -self.beta * self.theta
                        A_matriz[i, i] = 1 + self.beta * self.theta
                        b_matriz[i] = self.beta * (1-self.theta)*P_matriz_old[i-1] + (1-self.beta*(1-self.theta))*P_matriz_old[i] + (self.eta*self.dt*self.Gamma/self.dx) * self.qe

                else:  # Central
                    A_matriz[i, i - 1] = -self.beta*self.theta
                    A_matriz[i, i] = 2*self.beta*self.theta + 1
                    A_matriz[i, i + 1] = -self.beta*self.theta
                    b_matriz[i] = self.beta*(1-self.theta)*P_matriz_old[i+1] +(-2*self.beta*(1-self.theta)+1)*P_matriz_old[i] + self.beta*(1-self.theta)*P_matriz_old[i-1]

            # Qual método vai usar...

            x0 = P_matriz_old # chute inicial
            P_matriz_new = Solve.TDMA(A_matriz, b_matriz)
            P_matriz_old = P_matriz_new.copy()
            P_matriz[n + 1, :] = P_matriz_new
        self.pressures = P_matriz

    def implicita_2D(self):
        t = 0
        P_grid = []
        P_matriz_old = np.ones(self.nx*self.ny)*self.p0 # Pressão inicial do reservatório
        P_matriz = np.zeros((self.nt+1, self.nx*self.ny))
        P_matriz[0,:] = self.p0
        P_grid.append(P_matriz[0].reshape((self.ny, self.nx)))
        b_matriz = np.zeros(self.nx*self.ny)
        well_valid_index = []
        Vx_grid = []
        Vy_grid = []
        Vx, Vy = self.velocity_map(P_grid[0])
        Vx_grid.append(Vx)
        Vy_grid.append(Vy)
        for i in range(1, self.ny - 1):
            for j in range(i * self.nx + 1, (i + 1) * self.nx - 1):
                well_valid_index.append(j)
        if self.pocos is not None:
            for well in self.pocos:
                if well['tipo'] == 'produtor':
                    if well['indice'] in well_valid_index:
                        j = well['indice']
                    else:
                        raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')
                elif well['tipo'] == 'injetor':
                    if well['indice'] in well_valid_index:
                        j = well['indice']
                    else:
                        raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')
                else:
                    raise ValueError('Poço deve ser produtor ou injetor! Verifique a definição do poço.')
                k_row = j // self.nx + 1
                k_col = j % self.nx + 1
                lamb = self.k[k_row, k_col] / self.mu
                req = 0.140365 * np.sqrt(self.dx ** 2 + self.dy ** 2)
                WI = 2 * np.pi * self.h / (np.log(req / well['rw']))
                if well['tipo'] == 'produtor':
                    well['q_list'].append(lamb * WI * (well['pw'] - P_matriz_old[well['indice']]))
                    # for q in well['q_list']:
                    #     well['prod_acul'].append(q * self.dt)
                elif well['tipo'] == 'injetor':
                    well['p_list'].append(well['qw'] / (lamb * WI) + P_matriz_old[well['indice']])
                    # for _ in well['p_list']:
                    #     well['inj_acul'].append(well['qw'] * self.dt)

        # for n in range(self.nt):
        from tqdm import tqdm
        for n in tqdm(range(self.nt), 'Progresso'):
            # if n%5 == 0:
            #     print(f'Progresso: {n/self.nt*100}%')
            A_matriz = np.zeros((self.nx*self.ny, self.nx*self.ny))

            # Central
            for i in range(1, self.ny - 1):
                for j in range(i * self.nx + 1, (i + 1) * self.nx - 1):
                    k_row = j // self.nx +1
                    k_col = j % self.nx +1
                    k_east = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col + 1])
                    k_west = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col - 1])
                    k_north = 2/(1/self.k[k_row - 1, k_col] + 1/self.k[k_row, k_col])
                    k_south = 2/(1/self.k[k_row + 1, k_col] + 1/self.k[k_row, k_col])
                    A_matriz[j, j] = self.theta*(self.beta*self.rx*(k_east+k_west)+
                                                 self.beta*self.ry*(k_south+k_north)) + 1  # Ap
                    A_matriz[j, j - 1] = -self.theta*self.beta*self.rx*k_west  # Aw
                    A_matriz[j, j + 1] = -self.theta*self.beta*self.rx*k_east  # Ae
                    A_matriz[j, j - self.nx] = -self.theta*self.beta*self.ry*k_north  # An
                    A_matriz[j, j + self.nx] = -self.theta*self.beta*self.ry*k_south  # As
                    b_matriz[j] = ((1-self.theta)*self.beta*(self.rx*(k_east*P_matriz_old[j+1]+k_west*P_matriz_old[j-1])
                                    +self.ry*(k_south*P_matriz_old[j+self.nx]+k_north*P_matriz_old[j-self.nx]))+
                                   ((1-self.theta)*(self.beta*(self.rx*(-k_east-k_west)+self.ry*(-k_south-k_north)))+1)*P_matriz_old[j])  # Fonte

            # Fronteira Norte
            for i in range(1, self.nx - 1):
                k_row = 1
                k_col = i+1
                k_east = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col + 1])
                k_west = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col - 1])
                k_north = 2/(1/self.k[k_row - 1, k_col] + 1/self.k[k_row, k_col])
                k_south = 2/(1/self.k[k_row + 1, k_col] + 1/self.k[k_row, k_col])
                if 'dirichlet' == self.cc[0][2].lower():
                    A_matriz[i, i] = self.theta*self.beta*(self.rx*(k_east+k_west)+self.ry*(3*k_north+k_south)) + 1  # Ap
                    A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*k_west  # Aw
                    A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*k_east  # Ae
                    A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*(1/3*k_north+k_south) # As
                    b_matriz[i] = (1-self.theta)*(self.beta*(self.rx*(k_east*P_matriz_old[i+1]+k_west*P_matriz_old[i-1])+ self.ry*(1/3*k_north+k_south)*P_matriz_old[self.nx+i]
                                                  +(self.rx*(-k_east-k_west)+self.ry*(-3*k_north-k_south))*P_matriz_old[i]))+P_matriz_old[i]+8/3*self.beta*self.ry*k_north*self.cc[1][2]  # Fonte

                elif 'neumann' == self.cc[0][2].lower():
                    A_matriz[i, i] = self.theta*self.beta*(self.rx*(k_west+k_east)+self.ry*(k_south))+1  # Ap
                    A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*k_west  # Aw
                    A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*k_east  # Ae
                    A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*k_south  # As
                    b_matriz[i] = (1-self.theta)*(self.beta*(self.rx*(k_east*P_matriz_old[i+1]+k_west*P_matriz_old[i-1])+self.ry*(k_south*P_matriz_old[self.nx+i])
                                                  +(self.rx*(-k_east-k_west)+self.ry*(-k_south)))*P_matriz_old[i])+P_matriz_old[i]  # Fonte

            # Fronteira Sul
            for i in range((self.ny - 1) * self.nx + 1, self.ny * self.nx - 1):
                k_row = i // self.nx + 1
                k_col = i % self.nx + 1
                k_east = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col + 1])
                k_west = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col - 1])
                k_north = 2/(1/self.k[k_row - 1, k_col] + 1/self.k[k_row, k_col])
                k_south = 2/(1/self.k[k_row + 1, k_col] + 1/self.k[k_row, k_col])
                if 'dirichlet' == self.cc[0][3].lower():
                    A_matriz[i, i] = self.theta*self.beta*(self.rx*(k_east + k_west)+self.ry*(k_north + 3*k_south)) + 1  # Ap
                    A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*k_west  # Aw
                    A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*k_east  # Ae
                    A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*(k_north + k_south/3)  # An
                    b_matriz[i] = P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*(k_east*P_matriz_old[i+1]+ k_west*P_matriz_old[i-1]-(k_east+k_west)*P_matriz_old[i])+
                                    self.ry*((k_north+k_south/3)*P_matriz_old[i-self.nx]-(k_north+3*k_south)*P_matriz_old[i]))+8/3*self.beta*self.ry*k_south*self.cc[1][3]  # Fonte
                elif 'neumann' == self.cc[0][3].lower():
                    A_matriz[i, i] = self.theta*self.beta*(self.rx*(k_west+k_east)+self.ry*k_north) + 1  # Ap
                    A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*k_west  # Aw
                    A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*k_east  # Ae
                    A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*k_north  # An
                    b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*(k_east*P_matriz_old[i+1]+k_west*P_matriz_old[i-1]
                                    -(k_east+k_west)*P_matriz_old[i])+self.ry*k_north*(P_matriz_old[i-self.nx]-P_matriz_old[i])))  # Fonte

            # Fronteira Leste
            for i in range(2 * self.nx - 1, (self.ny - 1) * self.nx, self.nx):
                k_row = i // self.nx +1
                k_col = i % self.nx +1
                k_east = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col + 1])
                k_west = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col - 1])
                k_north = 2/(1/self.k[k_row - 1, k_col] + 1/self.k[k_row, k_col])
                k_south = 2/(1/self.k[k_row + 1, k_col] + 1/self.k[k_row, k_col])
                if 'dirichlet' == self.cc[0][1].lower():
                    A_matriz[i, i] = self.theta*self.beta*(self.rx*(k_west+3*k_east)+self.ry*(k_north+k_south)) + 1  # Ap
                    A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*(k_west+k_east/3)  # Aw
                    A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*k_north  # An
                    A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*k_south  # As
                    b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*((k_west+k_east/3)*P_matriz_old[i-1]-(k_west+3*k_east)*P_matriz_old[i])
                                    +self.ry*(k_north*P_matriz_old[i-self.nx]+k_south*P_matriz_old[i+self.nx]-(k_north+k_south)*P_matriz_old[i]))+ 8/3*self.beta*self.rx*k_east*self.cc[1][1])  # Fonte
                elif 'neumann' == self.cc[0][1].lower():
                    A_matriz[i, i] = self.theta*self.beta*(self.rx*k_west+self.ry*(k_north+k_south)) + 1  # Ap
                    A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*k_west  # Aw
                    A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*k_north  # An
                    A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*k_south  # As
                    b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*k_west*(P_matriz_old[i-1]-P_matriz_old[i])+ self.ry*(k_north*P_matriz_old[i-self.nx]
                            +k_south*P_matriz_old[i+self.nx]-(k_north+k_south)*P_matriz_old[i])))  # Fonte

            # Fronteira Oeste
            for i in range(self.nx, (self.ny - 2) * self.nx + 1, self.nx):
                k_row = i // self.nx + 1
                k_col = i % self.nx + 1
                k_east = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col + 1])
                k_west = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col - 1])
                k_north = 2 / (1 / self.k[k_row - 1, k_col] + 1 / self.k[k_row, k_col])
                k_south = 2 / (1 / self.k[k_row + 1, k_col] + 1 / self.k[k_row, k_col])
                if 'dirichlet' == self.cc[0][0].lower():
                    A_matriz[i, i] = self.theta*self.beta*(self.rx*(k_east+3*k_west)+ self.ry*(k_north+k_south)) + 1  # Ap
                    A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*(k_east+k_west/3)  # Ae
                    A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*k_north  # An
                    A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*k_south  # As
                    b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*((k_east+k_west/3)*P_matriz_old[i+1]-(k_east+3*k_west)*P_matriz_old[i])
                        +self.ry*(k_north*P_matriz_old[i-self.nx]+k_south*P_matriz_old[i+self.nx]-(k_north+k_south)*P_matriz_old[i]))+ 8/3*self.beta*self.rx*k_west*self.cc[1][0])  # Fonte
                elif 'neumann' == self.cc[0][0].lower():
                    A_matriz[i, i] = self.theta*self.beta*(self.rx*k_east+self.ry*(k_north+k_south))+1  # Ap
                    A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*k_east  # Ae
                    A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*k_north  # An
                    A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*k_south  # As
                    b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*k_east*(P_matriz_old[i+1]-P_matriz_old[i])
                        + self.ry*(k_north*P_matriz_old[i-self.nx]+k_south*P_matriz_old[i+self.nx]-(k_north+k_south)*P_matriz_old[i])))  # Fonte

            # Canto Superior Direito
            i = self.nx - 1
            k_row = i // self.nx + 1
            k_col = i % self.nx + 1
            k_east = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col + 1])
            k_west = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col - 1])
            k_north = 2 / (1 / self.k[k_row - 1, k_col] + 1 / self.k[k_row, k_col])
            k_south = 2 / (1 / self.k[k_row + 1, k_col] + 1 / self.k[k_row, k_col])
            if 'dirichlet' == self.cc[0][1].lower() and 'dirichlet' == self.cc[0][2].lower():
                # Dirichlet em east e dirichlet em north
                A_matriz[i, i] = self.theta*self.beta*(self.rx*(3*k_east+k_west)+ self.ry*(3*k_north+k_south)) + 1  # Ap
                A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*(k_west+k_east/3)  # Aw
                A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*(k_south+k_north/3)  # As
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*((k_west+k_east/3)*P_matriz_old[i-1]-(3*k_east+k_west)*P_matriz_old[i])
                    +self.ry*((k_south+k_north/3)*P_matriz_old[i+self.nx]-(3*k_north+k_south)*P_matriz_old[i]))+8/3*self.beta*(self.rx*k_east*self.cc[1][1]+self.ry*k_north*self.cc[1][2]))  # Fonte
            elif 'neumann' == self.cc[0][1].lower() and 'dirichlet' == self.cc[0][2].lower():
                # Neumann em east e dirichlet em north
                A_matriz[i, i] = self.theta*self.beta*(self.rx*k_west+ self.ry*(3*k_north+k_south)) + 1  # Ap
                A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*k_west  # Aw
                A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*(k_south+k_north/3)  # As
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*k_west*(P_matriz_old[i-1]-P_matriz_old[i])+self.ry*((k_south+k_north/3)*P_matriz_old[i+self.nx]
                        -(3*k_north+k_south)*P_matriz_old[i]))+8/3*self.beta*self.ry*k_north*self.cc[1][2])  # Fonte
            elif 'dirichlet' == self.cc[0][1].lower() and 'neumann' == self.cc[0][2].lower():
                # Dirichlet em east e neumann em north
                A_matriz[i, i] = self.theta*self.beta*(self.rx*(3*k_east+k_west)+self.ry*k_south) + 1  # Ap
                A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*(k_west+k_east/3)  # Aw
                A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*k_south  # As
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*((k_west+k_east/3)*P_matriz_old[i-1]
                        -(3*k_east+k_west)*P_matriz_old[i])+self.ry*k_south*(P_matriz_old[i+self.nx]-P_matriz_old[i]))+ 8/3*self.beta*self.rx*k_east*self.cc[1][1])  # Fonte
            elif 'neumann' == self.cc[0][1].lower() and 'neumann' == self.cc[0][2].lower():
                # Neumann em east e neumann em north
                A_matriz[i, i] = self.theta*self.beta*(
                    self.rx*k_west + self.ry*k_south
                ) + 1  # Ap
                A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*k_west  # Aw
                A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*k_south  # As
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*k_west*(P_matriz_old[i-1]-P_matriz_old[i])
                    +self.ry*k_south*(P_matriz_old[i+self.nx]-P_matriz_old[i])))  # Fonte

            # Canto Superior Esquerdo
            i = 0
            k_row = i // self.nx + 1
            k_col = i % self.nx + 1
            k_east = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col + 1])
            k_west = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col - 1])
            k_north = 2 / (1 / self.k[k_row - 1, k_col] + 1 / self.k[k_row, k_col])
            k_south = 2 / (1 / self.k[k_row + 1, k_col] + 1 / self.k[k_row, k_col])
            if 'dirichlet' == self.cc[0][0].lower() and 'dirichlet' == self.cc[0][2].lower():
                # Dirichlet em west e dirichlet em north
                A_matriz[i, i] = self.theta*self.beta*(self.rx*(k_east+3*k_west)+self.ry*(3*k_north+k_south)) + 1  # Ap
                A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*(k_east+k_west/3)  # Ae
                A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*(k_south+k_north/3)  # As
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*((k_east+k_west/3)*P_matriz_old[i+1]-(k_east+3*k_west)*P_matriz_old[i])
                    +self.ry*((k_south+k_north/3)*P_matriz_old[i+self.nx]-(3*k_north+k_south)*P_matriz_old[i]))+ 8/3*self.beta*(self.rx*k_west*self.cc[1][0]+ self.ry*k_north*self.cc[1][2]))  # Fonte
            elif 'neumann' == self.cc[0][0].lower() and 'dirichlet' == self.cc[0][2].lower():
                # Neumann em west e dirichlet em north
                A_matriz[i, i] = self.theta*self.beta*(self.rx*k_east+self.ry*(3*k_north+k_south)) + 1 # Ap
                A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*k_east  # Ae
                A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*(k_south+k_north/3)  # As
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*k_east*(P_matriz_old[i+1]-P_matriz_old[i])+self.ry*(
                        (k_south+k_north/3)*P_matriz_old[i+self.nx]-(3*k_north+k_south)*P_matriz_old[i]))+8/3*self.beta*self.ry*k_north*self.cc[1][2])  # Fonte
            elif 'dirichlet' == self.cc[0][0].lower() and 'neumann' == self.cc[0][2].lower():
                # Dirichlet em west e neumann em north
                A_matriz[i, i] = self.theta*self.beta*(self.rx*(k_east+3*k_west)+ self.ry*k_south) + 1  # Ap
                A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*(k_east+k_west/3)  # Ae
                A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*k_south  # As
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*((k_east+k_west/3)*P_matriz_old[i+1]-(k_east+3*k_west)*P_matriz_old[i])
                    +self.ry*k_south*(P_matriz_old[i+self.nx]-P_matriz_old[i]))+8/3*self.beta*self.rx*k_west*self.cc[1][0])  # Fonte
            elif 'neumann' == self.cc[0][0].lower() and 'neumann' == self.cc[0][2].lower():
                # Neumann em west e neumann em north
                A_matriz[i, i] = self.theta*self.beta*(self.rx*k_east + self.ry*k_south) + 1  # Ap
                A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*k_east  # Ae
                A_matriz[i, i + self.nx] = -self.theta*self.beta*self.ry*k_south  # As
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*k_east*(P_matriz_old[i+1]-P_matriz_old[i])
                    +self.ry*k_south*(P_matriz_old[i+self.nx]-P_matriz_old[i])))  # Fonte

            # Canto Inferior Direito
            i = self.ny * self.nx - 1
            k_row = i // self.nx + 1
            k_col = i % self.nx + 1
            k_east = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col + 1])
            k_west = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col - 1])
            k_north = 2 / (1 / self.k[k_row - 1, k_col] + 1 / self.k[k_row, k_col])
            k_south = 2 / (1 / self.k[k_row + 1, k_col] + 1 / self.k[k_row, k_col])
            if 'dirichlet' == self.cc[0][1].lower() and 'dirichlet' == self.cc[0][3].lower():
                # Dirichlet em east e dirichlet em south
                A_matriz[i, i] = self.theta*self.beta*(self.rx*(k_west+3*k_east)+self.ry*(k_north+3*k_south)) + 1  # Ap
                A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*(k_west+k_east/3)  # Aw
                A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*(k_north+k_south/3)  # An
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*((k_west+k_east/3)*P_matriz_old[i-1]-(k_west+3*k_east)*P_matriz_old[i])
                    +self.ry*((k_north+k_south/3)*P_matriz_old[i-self.nx]-(k_north+3*k_south)*P_matriz_old[i]))+ 8/3*self.beta*(self.rx*k_east*self.cc[1][1]+self.ry*k_south*self.cc[1][3]))  # Fonte
            elif 'neumann' == self.cc[0][1].lower() and 'dirichlet' == self.cc[0][3].lower():
                # Neumann em east e dirichlet em south
                A_matriz[i, i] = self.theta*self.beta*(self.rx*k_west+self.ry*(k_north+3*k_south)) + 1  # Ap
                A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*k_west  # Aw
                A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*(k_north+k_south/3)  # An
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*k_west*(P_matriz_old[i-1]-P_matriz_old[i])
                    + self.ry*((k_north+k_south/3)*P_matriz_old[i-self.nx]-(k_north+3*k_south)*P_matriz_old[i]))+8/3*self.beta*self.ry*k_south*self.cc[1][3])  # Fonte
            elif 'dirichlet' == self.cc[0][1].lower() and 'neumann' == self.cc[0][3].lower():
                # Dirichlet em east e neumann em south
                A_matriz[i, i] = self.theta*self.beta*(self.rx*(k_west+3*k_east)+self.ry*k_north) + 1  # Ap
                A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*(k_west+k_east/3)  # Aw
                A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*k_north  # An
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*((k_west+k_east/3)*P_matriz_old[i-1]-(k_west+3*k_east)*P_matriz_old[i])
                    + self.ry*k_north*(P_matriz_old[i-self.nx]-P_matriz_old[i]))+8/3*self.beta*self.rx*k_east*self.cc[1][1])  # Fonte
            elif 'neumann' == self.cc[0][1].lower() and 'neumann' == self.cc[0][3].lower():
                # Neumann em east e neumann em south
                A_matriz[i, i] = self.theta*self.beta*(self.rx*k_west+self.ry*k_north) + 1  # Ap
                A_matriz[i, i - 1] = -self.theta*self.beta*self.rx*k_west  # Aw
                A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*k_north  # An
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*k_west*(P_matriz_old[i-1]-P_matriz_old[i])
                    + self.ry*k_north*(P_matriz_old[i-self.nx]-P_matriz_old[i])))  # Fonte

            # Canto Inferior Esquerdo
            i = (self.ny - 1) * self.nx
            k_row = i // self.nx + 1
            k_col = i % self.nx + 1
            k_east = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col + 1])
            k_west = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col - 1])
            k_north = 2 / (1 / self.k[k_row - 1, k_col] + 1 / self.k[k_row, k_col])
            k_south = 2 / (1 / self.k[k_row + 1, k_col] + 1 / self.k[k_row, k_col])
            if 'dirichlet' == self.cc[0][0].lower() and 'dirichlet' == self.cc[0][3].lower():
                # Dirichlet em west e dirichlet em south
                A_matriz[i, i] = self.theta*self.beta*(self.rx*(k_east+3*k_west)+self.ry*(k_north+3*k_south)) + 1  # Ap
                A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*(k_east+k_west/3)  # Ae
                A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*(k_north+k_south/3)  # An
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*((k_east+k_west/3)*P_matriz_old[i+1]-(k_east+3*k_west)*P_matriz_old[i])
                    + self.ry*((k_north+k_south/3)*P_matriz_old[i-self.nx]-(k_north+3*k_south)*P_matriz_old[i]))+ 8/3*self.beta*(self.rx*k_west*self.cc[1][0]+ self.ry*k_south*self.cc[1][3]))  # Fonte
            if 'neumann' == self.cc[0][0].lower() and 'dirichlet' == self.cc[0][3].lower():
                # Neumann em west e dirichlet em south
                A_matriz[i, i] = self.theta*self.beta*(self.rx*k_east+self.ry*(k_north+3*k_south)) + 1  # Ap
                A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*k_east  # Ae
                A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*(k_north+k_south/3)  # An
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*k_east*(P_matriz_old[i+1]-P_matriz_old[i])
                    + self.ry*((k_north+k_south/3)*P_matriz_old[i-self.nx]-(k_north+3*k_south)*P_matriz_old[i]))+8/3*self.beta*self.ry*k_south*self.cc[1][3])  # Fonte
            if 'dirichlet' == self.cc[0][0].lower() and 'neumann' == self.cc[0][3].lower():
                # Dirichlet em west e neumann em south
                A_matriz[i, i] = self.theta*self.beta*(self.rx*(k_east+3*k_west)+ self.ry*k_north) + 1  # Ap
                A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*(k_east+k_west/3)  # Ae
                A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*k_north  # An
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*((k_east+k_west/3)*P_matriz_old[i+1]-(k_east+3*k_west)*P_matriz_old[i])
                    + self.ry*k_north*(P_matriz_old[i-self.nx]-P_matriz_old[i]))+8/3*self.beta*self.rx*k_west*self.cc[1][0])  # Fonte
            if 'neumann' == self.cc[0][0].lower() and 'neumann' == self.cc[0][3].lower():
                # Neumann em west e neumann em south
                A_matriz[i, i] = self.theta*self.beta*(self.rx*k_east + self.ry*k_north) + 1  # Ap
                A_matriz[i, i + 1] = -self.theta*self.beta*self.rx*k_east  # Ae
                A_matriz[i, i - self.nx] = -self.theta*self.beta*self.ry*k_north  # An
                b_matriz[i] = (P_matriz_old[i]+(1-self.theta)*self.beta*(self.rx*k_east*(P_matriz_old[i+1]-P_matriz_old[i])
                    + self.ry*k_north*(P_matriz_old[i-self.nx]-P_matriz_old[i])))  # Fonte

            # Poços
            if self.pocos is not None:
                for well in self.pocos:
                    if well['tipo'] == 'produtor':
                        if well['indice'] in well_valid_index:
                            j = well['indice']
                        else: raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')
                        k_row = j // self.nx + 1
                        k_col = j % self.nx + 1
                        lamb = self.k[k_row, k_col] / self.mu
                        req = 0.140365 * np.sqrt(self.dx ** 2 + self.dy ** 2)
                        WI = 2 * np.pi * self.h / (np.log(req / well['rw']))
                        A_matriz[j, j] +=  lamb*WI*self.dt/(self.dx*self.dy*self.h*self.phi*self.ct)  # Ap
                        b_matriz[j] += lamb*WI*self.dt/(self.dx*self.dy*self.h*self.phi*self.ct)*well['pw']  # Fonte
                    elif well['tipo'] == 'injetor':
                        if well['indice'] in well_valid_index:
                            j = well['indice']
                        else: raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')
                        b_matriz[j] += well['qw']*self.dt/(self.dx*self.dy*self.h*self.phi*self.ct)  # Fonte
                    else:
                        raise ValueError('Poço deve ser produtor ou injetor! Verifique a definição do poço.')

            x0 = P_matriz_old # chute inicial
            P_matriz_new, _, _,_ = Solve(n = 8).Gauss_Seidel(A=A_matriz, B=b_matriz, x0=x0)
            P_matriz_old = P_matriz_new.copy()
            if self.pocos is not None:
                for well in self.pocos:
                    if well['tipo'] == 'produtor':
                        j = well['indice']
                    elif well['tipo'] == 'injetor':
                        j = well['indice']
                    k_row = j // self.nx + 1
                    k_col = j % self.nx + 1
                    lamb = self.k[k_row, k_col] / self.mu
                    req = 0.140365 * np.sqrt(self.dx ** 2 + self.dy ** 2)
                    WI = 2 * np.pi * self.h / (np.log(req / well['rw']))
                    if well['tipo'] == 'produtor':
                        well['q_list'].append(lamb * WI * (well['pw'] - P_matriz_old[well['indice']]))
                    elif well['tipo'] == 'injetor':
                        well['p_list'].append(well['qw'] / (lamb * WI) + P_matriz_old[well['indice']])
            P_matriz[n + 1, :] = P_matriz_new
            Vx, Vy = self.velocity_map(P_matriz_old)
            Vx_grid.append(Vx)
            Vy_grid.append(Vy)
            P_grid.append(P_matriz[n + 1].reshape((self.ny, self.nx)))
        self.pressures = P_grid
        self.Vx = Vx_grid
        self.Vy = Vy_grid

    def implicita_2D_MVF(self):
        t = 0
        P_grid = []
        P_matriz_old = np.ones(self.nx*self.ny)*self.p0 # Pressão inicial do reservatório
        P_matriz = np.zeros((self.nt+1, self.nx*self.ny))
        P_matriz[0,:] = self.p0
        P_grid.append(P_matriz[0].reshape((self.ny, self.nx)))
        b_matriz = np.zeros(self.nx*self.ny)
        well_valid_index = []
        Vx_grid = []
        Vy_grid = []
        Vx, Vy = self.velocity_map(P_grid[0])
        Vx_grid.append(Vx)
        Vy_grid.append(Vy)
        for i in range(1, self.ny - 1):
            for j in range(i * self.nx + 1, (i + 1) * self.nx - 1):
                well_valid_index.append(j)
        if self.pocos is not None:
            for well in self.pocos:
                if well['tipo'] == 'produtor':
                    if well['indice'] in well_valid_index:
                        j = well['indice']
                    else:
                        raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')
                elif well['tipo'] == 'injetor':
                    if well['indice'] in well_valid_index:
                        j = well['indice']
                    else:
                        raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')
                else:
                    raise ValueError('Poço deve ser produtor ou injetor! Verifique a definição do poço.')
                k_row = j // self.nx + 1
                k_col = j % self.nx + 1
                lamb = self.k[k_row, k_col] / self.mu
                req = 0.140365 * np.sqrt(self.dx ** 2 + self.dy ** 2)
                WI = 2 * np.pi * self.h / (np.log(req / well['rw']))
                if well['tipo'] == 'produtor':
                    well['q_list'].append(lamb * WI * (well['pw'] - P_matriz_old[well['indice']]))
                    # for q in well['q_list']:
                    #     well['prod_acul'].append(q * self.dt)
                elif well['tipo'] == 'injetor':
                    well['p_list'].append(well['qw'] / (lamb * WI) + P_matriz_old[well['indice']])
                    # for _ in well['p_list']:
                    #     well['inj_acul'].append(well['qw'] * self.dt)

        # for n in range(self.nt):
        from tqdm import tqdm
        for n in tqdm(range(self.nt), 'Progresso'):
            A_matriz = np.zeros((self.nx*self.ny, self.nx*self.ny))

            # Central
            for i in range(1, self.ny - 1):
                for j in range(i * self.nx + 1, (i + 1) * self.nx - 1):
                    k_row = j // self.nx +1
                    k_col = j % self.nx +1
                    k_east = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col + 1])
                    k_west = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col - 1])
                    k_north = 2/(1/self.k[k_row - 1, k_col] + 1/self.k[k_row, k_col])
                    k_south = 2/(1/self.k[k_row + 1, k_col] + 1/self.k[k_row, k_col])
                    A_matriz[j, j] = self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + k_west/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2) + k_south/(self.mu*self.dy**2)  # Ap
                    A_matriz[j, j - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                    A_matriz[j, j + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                    A_matriz[j, j - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                    A_matriz[j, j + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                    b_matriz[j] = self.phi*self.ct/self.dt * P_matriz_old[j]  # Fonte

            # Fronteira Norte
            for i in range(1, self.nx - 1):
                k_row = 1
                k_col = i+1
                k_east = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col + 1])
                k_west = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col - 1])
                k_north = 2/(1/self.k[k_row - 1, k_col] + 1/self.k[k_row, k_col])
                k_south = 2/(1/self.k[k_row + 1, k_col] + 1/self.k[k_row, k_col])
                if 'dirichlet' == self.cc[0][2].lower():
                    A_matriz[i, i] =  self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + k_west/(self.mu*self.dx**2) + 2*k_north/(self.mu*self.dy**2) + k_south/(self.mu*self.dy**2)  # Ap
                    A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                    A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                    A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2) # As
                    b_matriz[i] = self.phi*self.ct/(self.dt)*P_matriz_old[i] + 2*k_north/(self.mu*self.dy**2)*self.cc[1][2]  # Fonte

                elif 'neumann' == self.cc[0][2].lower():
                    A_matriz[i, i] = self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + k_west/(self.mu*self.dx**2) + k_south/(self.mu*self.dy**2)  # Ap
                    A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                    A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                    A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                    b_matriz[i] = self.phi*self.ct/self.dt*P_matriz_old[i] + self.cc[1][2]/(self.h*self.dx*self.dy)  # Fonte

            # Fronteira Sul
            for i in range((self.ny - 1) * self.nx + 1, self.ny * self.nx - 1):
                k_row = i // self.nx + 1
                k_col = i % self.nx + 1
                k_east = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col + 1])
                k_west = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col - 1])
                k_north = 2/(1/self.k[k_row - 1, k_col] + 1/self.k[k_row, k_col])
                k_south = 2/(1/self.k[k_row + 1, k_col] + 1/self.k[k_row, k_col])
                if 'dirichlet' == self.cc[0][3].lower():
                    A_matriz[i, i] = self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + k_west/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2) + 2*k_south/(self.mu*self.dy**2)  # Ap
                    A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                    A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                    A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                    b_matriz[i] = self.phi*self.ct/(self.dt)*P_matriz_old[i] + 2*k_south/(self.mu*self.dy**2)*self.cc[1][3]  # Fonte
                elif 'neumann' == self.cc[0][3].lower():
                    A_matriz[i, i] = self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + k_west/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2)  # Ap
                    A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                    A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                    A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                    b_matriz[i] = self.phi*self.ct/self.dt*P_matriz_old[i] + self.cc[1][3]/(self.h*self.dx*self.dy)  # Fonte

            # Fronteira Leste
            for i in range(2 * self.nx - 1, (self.ny - 1) * self.nx, self.nx):
                k_row = i // self.nx +1
                k_col = i % self.nx +1
                k_east = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col + 1])
                k_west = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col - 1])
                k_north = 2/(1/self.k[k_row - 1, k_col] + 1/self.k[k_row, k_col])
                k_south = 2/(1/self.k[k_row + 1, k_col] + 1/self.k[k_row, k_col])
                if 'dirichlet' == self.cc[0][1].lower():
                    A_matriz[i, i] = self.phi*self.ct/self.dt + 2*k_east/(self.mu*self.dx**2) + k_west/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2) + k_south/(self.mu*self.dy**2)  # Ap
                    A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                    A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                    A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                    b_matriz[i] = self.phi*self.ct/(self.dt)*P_matriz_old[i] + 2*k_east/(self.mu*self.dx**2)*self.cc[1][1]  # Fonte
                elif 'neumann' == self.cc[0][1].lower():
                    A_matriz[i, i] = self.phi*self.ct/self.dt + k_west/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2) + k_south/(self.mu*self.dy**2)  # Ap
                    A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                    A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                    A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                    b_matriz[i] = self.phi*self.ct/self.dt*P_matriz_old[i] + self.cc[1][1]/(self.h*self.dx*self.dy)  # Fonte

            # Fronteira Oeste
            for i in range(self.nx, (self.ny - 2) * self.nx + 1, self.nx):
                k_row = i // self.nx + 1
                k_col = i % self.nx + 1
                k_east = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col + 1])
                k_west = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col - 1])
                k_north = 2 / (1 / self.k[k_row - 1, k_col] + 1 / self.k[k_row, k_col])
                k_south = 2 / (1 / self.k[k_row + 1, k_col] + 1 / self.k[k_row, k_col])
                if 'dirichlet' == self.cc[0][0].lower():
                    A_matriz[i, i] = self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + 2*k_west/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2) + k_south/(self.mu*self.dy**2) # Ap
                    A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                    A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                    A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2) # As
                    b_matriz[i] = self.phi*self.ct/self.dt*P_matriz_old[i] + 2*k_west/(self.mu*self.dx**2)*self.cc[1][0]  # Fonte
                elif 'neumann' == self.cc[0][0].lower():
                    A_matriz[i, i] = self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2) + k_south/(self.mu*self.dy**2)  # Ap
                    A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                    A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                    A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                    b_matriz[i] = self.phi*self.ct/self.dt*P_matriz_old[i] + self.cc[1][0]/(self.h*self.dx*self.dy)  # Fonte

            # Canto Superior Direito
            i = self.nx - 1
            k_row = i // self.nx + 1
            k_col = i % self.nx + 1
            k_east = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col + 1])
            k_west = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col - 1])
            k_north = 2 / (1 / self.k[k_row - 1, k_col] + 1 / self.k[k_row, k_col])
            k_south = 2 / (1 / self.k[k_row + 1, k_col] + 1 / self.k[k_row, k_col])
            if 'dirichlet' == self.cc[0][1].lower() and 'dirichlet' == self.cc[0][2].lower():
                # Dirichlet em east e dirichlet em north
                A_matriz[i, i] = self.phi*self.ct/self.dt + 2*k_east/(self.mu*self.dx**2) + k_west/(self.mu*self.dx**2) + 2*k_north/(self.mu*self.dy**2) + k_south/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                b_matriz[i] = self.phi*self.ct/(self.dt)*P_matriz_old[i] + 2*k_east/(self.mu*self.dx**2)*self.cc[1][1] + 2*k_north/(self.mu*self.dy**2)*self.cc[1][2]  # Fonte
            elif 'neumann' == self.cc[0][1].lower() and 'dirichlet' == self.cc[0][2].lower():
                # Neumann em east e dirichlet em north
                A_matriz[i, i] = self.phi*self.ct/self.dt + k_west/(self.mu*self.dx**2) + 2*k_north/(self.mu*self.dy**2) + k_south/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                b_matriz[i] = self.phi*self.ct/self.dt * P_matriz_old[i] + 2*k_north/(self.mu*self.dy**2)*self.cc[1][2] + self.cc[1][1]/(self.h*self.dx*self.dy) # Fonte
            elif 'dirichlet' == self.cc[0][1].lower() and 'neumann' == self.cc[0][2].lower():
                # Dirichlet em east e neumann em north
                A_matriz[i, i] = self.phi*self.ct/self.dt + 2*k_east/(self.mu*self.dx**2) + k_west/(self.mu*self.dx**2) + k_south/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                b_matriz[i] = self.phi*self.ct/self.dt * P_matriz_old[i] + 2*k_east/(self.mu*self.dx**2)*self.cc[1][1] + self.cc[1][2]/(self.h*self.dx*self.dy)  # Fonte
            elif 'neumann' == self.cc[0][1].lower() and 'neumann' == self.cc[0][2].lower():
                # Neumann em east e neumann em north
                A_matriz[i, i] = self.phi*self.ct/self.dt + k_west/(self.mu*self.dx**2) + k_south/(self.mu*self.dy**2) # Ap
                A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                b_matriz[i] = self.phi*self.ct/self.dt * P_matriz_old[i] + (self.cc[1][1]+self.cc[1][2])/(self.h*self.dx*self.dy)  # Fonte

            # Canto Superior Esquerdo
            i = 0
            k_row = i // self.nx + 1
            k_col = i % self.nx + 1
            k_east = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col + 1])
            k_west = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col - 1])
            k_north = 2 / (1 / self.k[k_row - 1, k_col] + 1 / self.k[k_row, k_col])
            k_south = 2 / (1 / self.k[k_row + 1, k_col] + 1 / self.k[k_row, k_col])
            if 'dirichlet' == self.cc[0][0].lower() and 'dirichlet' == self.cc[0][2].lower():
                # Dirichlet em west e dirichlet em north
                A_matriz[i, i] = self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + 2*k_west/(self.mu*self.dx**2) + 2*k_north/(self.mu*self.dy**2) + k_south/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                b_matriz[i] = self.phi*self.ct/self.dt * P_matriz_old[i] + 2*k_west/(self.mu*self.dx**2)*self.cc[1][0] + 2*k_north/(self.mu*self.dy**2)*self.cc[1][2]   # Fonte
            elif 'neumann' == self.cc[0][0].lower() and 'dirichlet' == self.cc[0][2].lower():
                # Neumann em west e dirichlet em north
                A_matriz[i, i] = self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + 2*k_north/(self.mu*self.dy**2) + k_south/(self.mu*self.dy**2) # Ap
                A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2) # Ae
                A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                b_matriz[i] = self.phi*self.ct/self.dt * P_matriz_old[i] + 2*k_north/(self.mu*self.dy**2)*self.cc[1][2] + self.cc[1][0]/(self.h*self.dx*self.dy) # Fonte
            elif 'dirichlet' == self.cc[0][0].lower() and 'neumann' == self.cc[0][2].lower():
                # Dirichlet em west e neumann em north
                A_matriz[i, i] = self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + 2*k_west/(self.mu*self.dx**2) + k_south/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                b_matriz[i] = self.phi*self.ct/self.dt * P_matriz_old[i] + 2*k_west/(self.mu*self.dx**2)*self.cc[1][0] + self.cc[1][2]/(self.h*self.dx*self.dy)  # Fonte
            elif 'neumann' == self.cc[0][0].lower() and 'neumann' == self.cc[0][2].lower():
                # Neumann em west e neumann em north
                A_matriz[i, i] =  self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + k_south/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                A_matriz[i, i + self.nx] = -k_south/(self.mu*self.dy**2)  # As
                b_matriz[i] =  self.phi*self.ct/self.dt * P_matriz_old[i] + (self.cc[1][0]+self.cc[1][2])/(self.h*self.dx*self.dy)  # Fonte

            # Canto Inferior Direito
            i = self.ny * self.nx - 1
            k_row = i // self.nx + 1
            k_col = i % self.nx + 1
            k_east = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col + 1])
            k_west = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col - 1])
            k_north = 2 / (1 / self.k[k_row - 1, k_col] + 1 / self.k[k_row, k_col])
            k_south = 2 / (1 / self.k[k_row + 1, k_col] + 1 / self.k[k_row, k_col])
            if 'dirichlet' == self.cc[0][1].lower() and 'dirichlet' == self.cc[0][3].lower():
                # Dirichlet em east e dirichlet em south
                A_matriz[i, i] = self.phi*self.ct/self.dt + 2*k_east/(self.mu*self.dx**2) + k_west/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2) + 2*k_south/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                b_matriz[i] = self.phi*self.ct/self.dt*P_matriz_old[i] + 2*k_east/(self.mu*self.dx**2)*self.cc[1][1] + 2*k_south/(self.mu*self.dy**2)*self.cc[1][3]   # Fonte
            elif 'neumann' == self.cc[0][1].lower() and 'dirichlet' == self.cc[0][3].lower():
                # Neumann em east e dirichlet em south
                A_matriz[i, i] =  self.phi*self.ct/self.dt + 2*k_south/(self.mu*self.dy**2) + k_west/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                b_matriz[i] = self.phi*self.ct/self.dt * P_matriz_old[i] + 2*k_south/(self.mu*self.dy**2)*self.cc[1][3] + self.cc[1][1]/(self.h*self.dx*self.dy)  # Fonte
            elif 'dirichlet' == self.cc[0][1].lower() and 'neumann' == self.cc[0][3].lower():
                # Dirichlet em east e neumann em south
                A_matriz[i, i] = self.phi*self.ct/self.dt + 2*k_east/(self.mu*self.dx**2) + k_west/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                b_matriz[i] = self.phi*self.ct/self.dt * P_matriz_old[i] + 2*k_east/(self.mu*self.dx**2)*self.cc[1][1] + self.cc[1][3]/(self.h*self.dx*self.dy)  # Fonte
            elif 'neumann' == self.cc[0][1].lower() and 'neumann' == self.cc[0][3].lower():
                # Neumann em east e neumann em south
                A_matriz[i, i] = self.phi*self.ct/self.dt + k_west/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i - 1] = -k_west/(self.mu*self.dx**2)  # Aw
                A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                b_matriz[i] = self.phi*self.ct/self.dt*P_matriz_old[i] + (self.cc[1][1]+self.cc[1][3])/(self.h*self.dx*self.dy)  # Fonte

            # Canto Inferior Esquerdo
            i = (self.ny - 1) * self.nx
            k_row = i // self.nx + 1
            k_col = i % self.nx + 1
            k_east = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col + 1])
            k_west = 2 / (1 / self.k[k_row, k_col] + 1 / self.k[k_row, k_col - 1])
            k_north = 2 / (1 / self.k[k_row - 1, k_col] + 1 / self.k[k_row, k_col])
            k_south = 2 / (1 / self.k[k_row + 1, k_col] + 1 / self.k[k_row, k_col])
            if 'dirichlet' == self.cc[0][0].lower() and 'dirichlet' == self.cc[0][3].lower():
                # Dirichlet em west e dirichlet em south
                A_matriz[i, i] = self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + 2*k_west/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2) + 2*k_south/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                b_matriz[i] = self.phi*self.ct/self.dt*P_matriz_old[i] + 2*k_west/(self.mu*self.dx**2)*self.cc[1][0] + 2*k_south/(self.mu*self.dy**2)*self.cc[1][3]  # Fonte
            if 'neumann' == self.cc[0][0].lower() and 'dirichlet' == self.cc[0][3].lower():
                # Neumann em west e dirichlet em south
                A_matriz[i, i] = self.phi*self.ct/self.dt + 2*k_south/(self.mu*self.dy**2) + k_east/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                b_matriz[i] = self.phi*self.ct/(self.dt) * P_matriz_old[i] + 2*k_south/(self.mu*self.dy**2) * self.cc[1][3] + self.cc[1][0]/(self.h*self.dx*self.dy)  # Fonte
            if 'dirichlet' == self.cc[0][0].lower() and 'neumann' == self.cc[0][3].lower():
                # Dirichlet em west e neumann em south
                A_matriz[i, i] = self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + 2*k_west/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                b_matriz[i] = self.phi*self.ct/(self.dt) * P_matriz_old[i] + 2*k_west/(self.mu*self.dx**2) * self.cc[1][0] + self.cc[1][3]/(self.h*self.dx*self.dy)  # Fonte
            if 'neumann' == self.cc[0][0].lower() and 'neumann' == self.cc[0][3].lower():
                # Neumann em west e neumann em south
                A_matriz[i, i] = self.phi*self.ct/self.dt + k_east/(self.mu*self.dx**2) + k_north/(self.mu*self.dy**2)  # Ap
                A_matriz[i, i + 1] = -k_east/(self.mu*self.dx**2)  # Ae
                A_matriz[i, i - self.nx] = -k_north/(self.mu*self.dy**2)  # An
                b_matriz[i] = self.phi*self.ct/self.dt*P_matriz_old[i] + (self.cc[1][0]+self.cc[1][3])/(self.h*self.dx*self.dy)  # Fonte

            # Poços
            if self.pocos is not None:
                for well in self.pocos:
                    if well['tipo'] == 'produtor':
                        if well['indice'] in well_valid_index:
                            j = well['indice']
                        else: raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')
                        k_row = j // self.nx + 1
                        k_col = j % self.nx + 1
                        lamb = self.k[k_row, k_col] / self.mu
                        req = 0.140365 * np.sqrt(self.dx ** 2 + self.dy ** 2)
                        WI = 2 * np.pi * self.h / (np.log(req / well['rw']))
                        A_matriz[j, j] +=  lamb*WI/(self.dx * self.dy * self.h)  # Ap
                        b_matriz[j] += lamb*WI/(self.dx * self.dy * self.h)*well['pw']  # Fonte
                    elif well['tipo'] == 'injetor':
                        if well['indice'] in well_valid_index:
                            j = well['indice']
                        else: raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')
                        b_matriz[j] += well['qw']/(self.dx * self.dy * self.h)  # Fonte
                    else:
                        raise ValueError('Poço deve ser produtor ou injetor! Verifique a definição do poço.')

            x0 = P_matriz_old # chute inicial
            P_matriz_new, _, _,_ = Solve(n = 8).Gauss_Seidel(A=A_matriz, B=b_matriz, x0=x0)
            P_matriz_old = P_matriz_new.copy()
            if self.pocos is not None:
                for well in self.pocos:
                    if well['tipo'] == 'produtor':
                        j = well['indice']
                    elif well['tipo'] == 'injetor':
                        j = well['indice']
                    k_row = j // self.nx + 1
                    k_col = j % self.nx + 1
                    lamb = self.k[k_row, k_col] / self.mu
                    req = 0.140365 * np.sqrt(self.dx ** 2 + self.dy ** 2)
                    WI = 2 * np.pi * self.h / (np.log(req / well['rw']))
                    if well['tipo'] == 'produtor':
                        well['q_list'].append(lamb * WI * (well['pw'] - P_matriz_old[well['indice']]))
                    elif well['tipo'] == 'injetor':
                        well['p_list'].append(well['qw'] / (lamb * WI) + P_matriz_old[well['indice']])
            P_matriz[n + 1, :] = P_matriz_new
            Vx, Vy = self.velocity_map(P_matriz_old)
            Vx_grid.append(Vx)
            Vy_grid.append(Vy)
            P_grid.append(P_matriz[n + 1].reshape((self.ny, self.nx)))
        self.pressures = P_grid
        self.Vx = Vx_grid
        self.Vy = Vy_grid

    def posprocesspocos(self, P_matriz_old,well_valid_index):
        if self.pocos is not None:
            for well in self.pocos:
                if well['tipo'] == 'produtor':
                    if well['indice'] in well_valid_index:
                        j = well['indice']
                    else:
                        raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')
                elif well['tipo'] == 'injetor':
                    if well['indice'] in well_valid_index:
                        j = well['indice']
                    else:
                        raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')
                else:
                    raise ValueError('Poço deve ser produtor ou injetor! Verifique a definição do poço.')
                k_row = j // self.nx + 1
                k_col = j % self.nx + 1
                i = k_row - 1
                col = k_col - 1
                lamb = self.k[k_row, k_col] * self.lambda_T[i, col]
                lamb_o = self.k[k_row, k_col] * self.lambda_o[i, col]
                lamb_w = self.k[k_row, k_col] * self.lambda_w[i, col]
                req = 0.140365 * np.sqrt(self.dx ** 2 + self.dy ** 2)
                WI = 2 * np.pi * self.h / (np.log(req / well['rw']))
                if well['tipo'] == 'produtor':
                    well['q_list'].append(lamb * WI * (well['pw'] - P_matriz_old[well['indice']])) # PRODUCAO TOTAL SAINDO
                    well['q_list_o'].append(lamb_o * WI * (well['pw'] - P_matriz_old[well['indice']]))
                    well['q_list_w'].append(lamb_w * WI * (well['pw'] - P_matriz_old[well['indice']]))

                elif well['tipo'] == 'injetor':
                    well['p_list'].append(well['qw'] / (lamb * WI) + P_matriz_old[well['indice']])

    def bifasico_2D_MVF(self):
        P_grid = []
        P_matriz_old = np.ones(self.nx * self.ny)*self.p0
        P_grid.append(P_matriz_old.reshape((self.ny, self.nx)))
        b_matriz_pressao = np.zeros(self.nx * self.ny)
        well_valid_index = []

        Sw_matriz_old = np.ones(self.nx * self.ny)*self.Sw0
        So_matriz_old = 1 - Sw_matriz_old
        Sw_grid = []
        So_grid = []
        Sw_grid.append(Sw_matriz_old.reshape((self.ny, self.nx)))
        So_grid.append(So_matriz_old.reshape((self.ny, self.nx)))
        self.calc_mobilidades(Sw_matriz_old)

        Vx_grid = []
        Vy_grid = []

        for i in range(1, self.ny - 1):
            for j in range(
                    i * self.nx + 1,
                    (i + 1) * self.nx - 1
            ):
                well_valid_index.append(j)
        if self.pocos is not None:
            for well in self.pocos:
                if well['tipo'] == 'produtor':
                    well['q_list'] = []
                    well['q_list_o'] = []
                    well['q_list_w'] = []
                elif well['tipo'] == 'injetor':
                    well['p_list'] = []

        #self.posprocesspocos(P_matriz_old,well_valid_index)
        final_time = float(self.final_time)
        dt_max = float(self.dt)
        simu_time = 0
        time_grid = [simu_time]
        dt_grid = []

        tol = 1e-10*max(1.0, abs(final_time))

        if self.time_interesse is None:
            tempos_interesse = np.array([])

        else:
            tempos_interesse = np.asarray(self.time_interesse)
            # certificando que o tempo de interesse nao inclui o tempo inicial ou esta alem do tempo final da simulacao...
            tempos_interesse = tempos_interesse[
                (tempos_interesse > tol)
                & (tempos_interesse < final_time - tol)]

        times_to_output = np.append(tempos_interesse,final_time)
        step = 0
        from tqdm import tqdm
        bar = tqdm(total=final_time,desc='Progresso')

        while simu_time < final_time - tol:
            Sw_matriz_temp = Sw_matriz_old.copy()

            # Saturacao inicial
            self.calc_mobilidades(Sw_matriz_temp)

            # Pressao
            A_matriz_pressao = np.zeros((self.nx * self.ny, self.nx * self.ny))
            A_matriz_pressao, b_matriz_pressao = self.p_matriz_coeff(A_matriz_pressao, b_matriz_pressao,
                                                 P_matriz_old, well_valid_index)
            x0 = P_matriz_old  # chute inicial
            P_matriz_new, _, _, _ = Solve(n=8).Gauss_Seidel(A=A_matriz_pressao, B=b_matriz_pressao, x0=x0)

            Vx, Vy = self.velocity_map(P_matriz_new)
            if self.pistao is False:
                dt_cfl = self.cfl(Sw_matriz_temp,Vx,Vy)
            else: dt_cfl = dt_max
            dt_pocos = self.cfl_poco(Sw_matriz_temp,P_matriz_new)

            if step < len(times_to_output) and times_to_output[step] <= simu_time + tol:
                step += 1

            if step < len(times_to_output):
                target = times_to_output[step]

            else:
                target = final_time

            restante = final_time - simu_time

            dt_ate_alvo = target - simu_time

            actual_dt = min(dt_cfl, dt_max, dt_pocos, dt_ate_alvo,restante)

            self.dt = actual_dt

            # Novas saturacoes
            Sw_matriz_new, So_matriz_new = self.calc_saturacoes(P_matriz_new, Sw_matriz_temp, well_valid_index)

            # Nova mobilidade
            self.calc_mobilidades(Sw_matriz_new)

            # pos-processo pocos
            self.posprocesspocos(P_matriz_new,well_valid_index)

            # Atualizacao das variaveis
            P_matriz_old = P_matriz_new.copy()

            Sw_matriz_old = Sw_matriz_new.copy()

            # Armazenando resultados...
            P_grid.append(P_matriz_new.reshape((self.ny, self.nx)))
            Sw_grid.append(Sw_matriz_new.reshape((self.ny, self.nx)))
            So_grid.append(So_matriz_new.reshape((self.ny, self.nx)))
            Vx_grid.append(Vx)
            Vy_grid.append(Vy)

            # Avanco no passo temporal e seu ajuste
            simu_time += actual_dt

            if abs(simu_time - target) <= tol:
                simu_time = target

            time_grid.append(simu_time)
            dt_grid.append(actual_dt)

            bar.update(actual_dt)
            bar.set_postfix(t=f"{simu_time:.5f}",dt=f"{actual_dt:.4f}",
                CFL=f"{dt_cfl:.4f}")

        self.pressures = P_grid
        self.saturations_w = Sw_grid
        self.saturations_o = So_grid
        self.Vx = Vx_grid
        self.Vy = Vy_grid

        self.time = np.asarray(time_grid)
        self.dt_history = np.asarray(dt_grid)

        self.dt = dt_max

    def cfl(self, Sw_matriz, Vx, Vy):
        Sw = np.asarray(Sw_matriz).reshape((self.ny, self.nx))
        Se = ((Sw - self.Swi) / (1 - self.Swi - self.Sor))
        V_p = self.h * self.dx * self.dy
        Q_Tp = np.sqrt((Vx*self.h*self.dy)**2 + (Vy*self.h*self.dx)**2)
        dFdSw = 1/(1-self.Swi-self.Sor)*1/((self.lambda_T)**2)*(self.lambda_o*(self.krw_max/self.mu_w*self.nw*Se**(self.nw-1))+self.lambda_w*(self.kro_max/self.mu_o*self.no*(1-Se)**(self.no-1)))
        dt = np.min(self.phi*V_p/(Q_Tp*dFdSw))
        if dt < 0 or np.isinf(dt):
            return self.dt
        return dt

    def cfl_poco(self, Sw_matriz, P_matriz_new):
        dt_limite = 1000000
        if self.pocos is None:
            return dt_limite
        else:
            Sw = np.asarray(Sw_matriz).reshape((self.ny, self.nx))
            Se = ((Sw - self.Swi) / (1 - self.Swi - self.Sor))
            V_p = self.h * self.dx * self.dy
            Sw_max = 1 - self.Sor
            Sw_min = self.Swi
            dFdSw = 1 / (1 - self.Swi - self.Sor) * 1 / ((self.lambda_T) ** 2) * (
                        self.lambda_o * (self.krw_max / self.mu_w * self.nw * Se ** (self.nw - 1)) + self.lambda_w * (
                            self.kro_max / self.mu_o * self.no * (1 - Se) ** (self.no - 1)))

            for well in self.pocos:
                j = well['indice']
                Sw_j = Sw_matriz[j]
                if well['tipo'] == 'injetor':
                    q_w = well['fw'] * well['qw']

                elif well['tipo'] == 'produtor':
                    k_row = j // self.nx + 1
                    k_col = j % self.nx + 1
                    i = k_row - 1
                    col = k_col - 1
                    lamb = self.k[k_row, k_col] * self.lambda_T[i, col]
                    req = 0.140365 * np.sqrt(self.dx ** 2 + self.dy ** 2)
                    WI = 2 * np.pi * self.h / (np.log(req / well['rw']))
                    q_T =lamb * WI * (well['pw'] - P_matriz_new[j])
                    fw =self.lambda_w[i, col]/self.lambda_T[i, col]
                    q_w = fw * q_T

                if q_w > 0:
                    if Sw_max - Sw_j <= 0:
                        raise ValueError(f"Bloco {j} injetou mais água do que o fisicamente possível!")
                    elif Sw_j - Sw_min <= 0:
                        raise ValueError(f"Bloco {j} deslocou mais água do que o fisicamente possível!")

                    dt_local = self.phi*V_p/(q_w*dFdSw[i, col])

                elif q_w < 0:
                    if Sw_max - Sw_j <= 0:
                        raise ValueError(f"Bloco {j} tem mais água do que o fisicamente possível!")
                    elif Sw_j - Sw_min <= 0:
                        raise ValueError(f"Bloco {j} tem menos mais água do que o fisicamente possível!")
                    dt_local = abs(self.phi*V_p/(q_w*dFdSw[i, col]))

                else:
                    dt_local = dt_limite

                dt_limite = min(dt_limite, dt_local)

            return dt_limite


    def calc_mobilidades(self, Sw_matriz):
        Sw = np.asarray(Sw_matriz).reshape((self.ny, self.nx))
        Se = ((Sw-self.Swi)/(1 - self.Swi - self.Sor))

        # Corey
        if self.pistao is False:
            self.krw = self.krw_max * Se ** self.nw
            self.kro = self.kro_max * (1 - Se) ** self.no
        else:
            self.krw = np.where(Sw > self.Swi, 1, 0)
            self.kro = np.where(Sw > self.Swi, 0, 1)

        # Mobilidades das fases
        self.lambda_w = self.krw / self.mu_w
        self.lambda_o = self.kro / self.mu_o

        # Mobilidade total
        self.lambda_T = self.lambda_w + self.lambda_o

    def plot_permeabilidade_relativa(self, mostrar_fw=False):
        # TODO talvez por no posprocesso
        Sw = np.linspace(self.Swi, 1.0 - self.Sor, 100)
        Se = (Sw - self.Swi) / (1.0 - self.Swi - self.Sor)
        krw = self.krw_max * Se ** self.nw
        kro = self.kro_max * (1 - Se) ** self.no

        fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
        ax.plot(Sw, krw, color='blue', linewidth=2.2, label=r'$k_{rw}$')
        ax.plot(Sw, kro, color='red', linewidth=2.2, label=r'$k_{ro}$')

        if mostrar_fw:
            lambda_w = krw / self.mu_w
            lambda_o = kro / self.mu_o
            fw = lambda_w / (lambda_w + lambda_o)
            ax.plot(Sw, fw, color='green', linestyle='--', label=r'$F_w$')

        ax.axvline(self.Swi, color='gray', linestyle=':', label=f'$S_{{wi}} = {self.Swi:.2f}$')
        ax.axvline(1 - self.Sor, color='black', linestyle=':', label=f'$1 - S_{{or}} = {1 - self.Sor:.2f}$')

        ax.set_title('Curvas de Permeabilidade Relativa -- Modelo de Corey', fontsize=13, pad=12)
        ax.set_xlabel(r'$S_w$', fontsize=11)
        ax.set_ylabel('$k_r$', fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, max(1, self.krw_max, self.kro_max))
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='best')
        plt.tight_layout()
        plt.show()

    
    def p_matriz_coeff(self, A_matriz, b_matriz, P_matriz_old, well_valid_index):
        def lambda_face(j, face, k_row, k_col, cc=False):
            faces = {
                'east': (0, 1, 1, 1),
                'west': (0, -1, -1, 0),
                'north': (-1, 0, -self.nx, 2),
                'south': (1, 0, self.nx, 3)
            }

            deltarow, deltacolumn, dj, cc_index = faces[face]
            k_row_bloco2 = k_row + deltarow
            k_col_bloco2 = k_col + deltacolumn
            j_bloco2 = j + dj
            i = k_row - 1
            col = k_col - 1
            i_bloco2 = k_row_bloco2 - 1
            col_bloco2 = k_col_bloco2 - 1

            contorno = (
                    (face == 'east' and k_col == self.nx) or
                    (face == 'west' and k_col == 1) or
                    (face == 'north' and k_row == 1) or
                    (face == 'south' and k_row == self.ny))

            if contorno:
                tipo = self.cc[0][cc_index].lower()
                if tipo == 'neumann':
                    return None
                elif tipo == 'dirichlet':
                    P_face = self.cc[1][cc_index][0] # todo colocar na descricao o que e isso

                    # Upwind
                    if P_face > P_matriz_old[j]:
                        Sw = self.cc[1][cc_index][1]
                        Se = ((Sw - self.Swi) / (1 - self.Swi - self.Sor))
                        krw = self.krw_max * Se ** self.nw
                        kro = self.kro_max * (1 - Se) ** self.no
                        lambda_w_cc = krw / self.mu_w
                        lambda_o_cc = kro / self.mu_o
                        return lambda_w_cc + lambda_o_cc
                    else:
                        return self.lambda_T[i, col]

                else:
                    raise ValueError('Condição de contorno inválida!')

            else:

                # upwind = bloco 1
                if P_matriz_old[j_bloco2] < P_matriz_old[j]:
                    return self.lambda_T[i, col]
                # upwind = bloco 2
                else:
                    return self.lambda_T[i_bloco2, col_bloco2]

        # Montagem dos coeficientes
        def monta_linha(j):
            k_row = j // self.nx + 1
            k_col = j % self.nx + 1
            k_east = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col + 1])
            k_west = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col - 1])
            k_north = 2/(1/self.k[k_row - 1, k_col] + 1/self.k[k_row, k_col])
            k_south = 2/(1/self.k[k_row + 1, k_col] + 1/self.k[k_row, k_col])

            lambda_te = lambda_face(j, 'east', k_row, k_col)
            lambda_tw = lambda_face(j, 'west', k_row, k_col)
            lambda_tn = lambda_face(j, 'north', k_row, k_col)
            lambda_ts = lambda_face(j, 'south', k_row, k_col)

            A_matriz[j, :] = 0
            b_matriz[j] = 0
            ap = 0
            S = 0

            # leste
            if k_col < self.nx:
                ae = -k_east * lambda_te / self.dx ** 2
                ap += k_east * lambda_te / self.dx ** 2
                A_matriz[j, j + 1] = ae

            elif self.cc[0][1].lower() == 'dirichlet':
                ap += 2 * k_east * lambda_te / self.dx ** 2
                S += (2 * k_east * lambda_te /
                      self.dx ** 2) * self.cc[1][1][0]
            elif self.cc[0][1].lower() == 'neumann':
                S += self.cc[1][1][0] / V_P

            # oeste
            if k_col > 1:
                aw = -k_west * lambda_tw / self.dx ** 2
                ap += k_west * lambda_tw / self.dx ** 2
                A_matriz[j, j - 1] = aw

            elif self.cc[0][0].lower() == 'dirichlet':
                ap += 2 * k_west * lambda_tw / self.dx ** 2
                S += (2 * k_west * lambda_tw /
                      self.dx ** 2) * self.cc[1][0][0]

            elif self.cc[0][0].lower() == 'neumann':
                S += self.cc[1][0][0] / V_P

            # norte
            if k_row > 1:
                an = -k_north * lambda_tn / self.dy ** 2
                ap += k_north * lambda_tn / self.dy ** 2
                A_matriz[j, j - self.nx] = an

            elif self.cc[0][2].lower() == 'dirichlet':
                ap += 2 * k_north * lambda_tn / self.dy ** 2
                S += (2 * k_north * lambda_tn /
                      self.dy ** 2) * self.cc[1][2][0]

            elif self.cc[0][2].lower() == 'neumann':
                S += self.cc[1][2][0] / V_P

            # sul
            if k_row < self.ny:
                a_s = -k_south * lambda_ts / self.dy ** 2
                ap += k_south * lambda_ts / self.dy ** 2
                A_matriz[j, j + self.nx] = a_s

            elif self.cc[0][3].lower() == 'dirichlet':
                ap += 2 * k_south * lambda_ts / self.dy ** 2
                S += (2 * k_south * lambda_ts /
                      self.dy ** 2) * self.cc[1][3][0]

            elif self.cc[0][3].lower() == 'neumann':
                S += self.cc[1][3][0] / V_P

            A_matriz[j, j] = ap
            b_matriz[j] = S

        V_P = self.h * self.dx * self.dy

        # Central
        for i in range(1, self.ny - 1):
            for j in range(i * self.nx + 1, (i + 1) * self.nx - 1):
                monta_linha(j)

        # Fronteira Norte
        for i in range(1, self.nx - 1):
            monta_linha(i)

        # Fronteira Sul
        for i in range((self.ny - 1) * self.nx + 1,self.ny * self.nx - 1):
            monta_linha(i)

        # Fronteira Leste
        for i in range(2 * self.nx - 1,(self.ny - 1) * self.nx,self.nx):
            monta_linha(i)

        # Fronteira Oeste
        for i in range(self.nx,(self.ny - 2) * self.nx + 1,self.nx):
            monta_linha(i)

        # Canto Superior Direito
        i = self.nx - 1
        monta_linha(i)

        # Canto Superior Esquerdo
        i = 0
        monta_linha(i)

        # Canto Inferior Direito
        i = self.ny * self.nx - 1
        monta_linha(i)

        # Canto Inferior Esquerdo
        i = (self.ny - 1) * self.nx
        monta_linha(i)

        # Poços
        if self.pocos is not None:
            for well in self.pocos:
                if well['tipo'] == 'produtor':
                    if well['indice'] in well_valid_index:
                        j = well['indice']
                    else:
                        raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')

                    k_row = j // self.nx + 1
                    k_col = j % self.nx + 1
                    i = k_row - 1
                    col = k_col - 1
                    lamb = self.k[k_row, k_col] * self.lambda_T[i, col]
                    req = 0.140365 * np.sqrt(self.dx ** 2 + self.dy ** 2)
                    WI = 2 * np.pi * self.h / np.log(req / well['rw'])

                    A_matriz[j, j] += lamb * WI / V_P
                    b_matriz[j] += (lamb * WI / V_P * well['pw'])

                elif well['tipo'] == 'injetor':
                    if well['indice'] in well_valid_index:
                        j = well['indice']
                    else:
                        raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')
                    # well['qw'] é vazão total...
                    b_matriz[j] += well['qw'] / V_P

                else:
                    raise ValueError('Poço deve ser produtor ou injetor! Verifique a definição do poço.')
        return A_matriz, b_matriz

    def calc_saturacoes(self, P_matriz_new, SW_matriz_old, well_valid_index):
        V_P = self.h * self.dx * self.dy
        lambda_w = self.lambda_w
        lambda_T = self.lambda_T
        Sw_matriz = np.zeros_like(SW_matriz_old)

        def lambda_face(j, face, k_row, k_col):
            faces = {
                'east': (0, 1, 1, 1),
                'west': (0, -1, -1, 0),
                'north': (-1, 0, -self.nx, 2),
                'south': (1, 0, self.nx, 3)
            }

            deltarow, deltacolumn, dj, cc_index = faces[face]

            k_row_bloco2 = k_row + deltarow
            k_col_bloco2 = k_col + deltacolumn
            j_bloco2 = j + dj
            i = k_row - 1
            col = k_col - 1

            contorno = (
                    (face == 'east' and k_col == self.nx) or
                    (face == 'west' and k_col == 1) or
                    (face == 'north' and k_row == 1) or
                    (face == 'south' and k_row == self.ny))

            if contorno:
                tipo = self.cc[0][cc_index].lower()
                if tipo == 'neumann':
                    return None
                elif tipo == 'dirichlet':
                    P_face = self.cc[1][cc_index][0]

                    # Upwind
                    if P_face > P_matriz_new[j]:
                        Sw = self.cc[1][cc_index][1]
                        Se = ((Sw - self.Swi) / (1 - self.Swi - self.Sor))
                        krw = self.krw_max * Se ** self.nw
                        kro = self.kro_max * (1 - Se) ** self.no
                        lambda_w_cc = krw / self.mu_w
                        return lambda_w_cc
                    else:
                        return lambda_w[i, col]

                else:
                    raise ValueError('Condição de contorno inválida!')

            else:
                # upwind = bloco 1
                if P_matriz_new[j_bloco2] < P_matriz_new[j]:
                    return lambda_w[i, col]
                # upwind = bloco 2
                else:
                    return lambda_w[k_row_bloco2 - 1,
                                k_col_bloco2 - 1]

        # Montagem dos coeficientes
        def calcular(j):
            k_row = j // self.nx + 1
            k_col = j % self.nx + 1
            k_east = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col + 1])
            k_west = 2/(1/self.k[k_row, k_col] + 1/self.k[k_row, k_col - 1])
            k_north = 2/(1/self.k[k_row - 1, k_col] + 1/self.k[k_row, k_col])
            k_south = 2/(1/self.k[k_row + 1, k_col] + 1/self.k[k_row, k_col])

            lambda_we = lambda_face(j, 'east', k_row, k_col)
            lambda_ww = lambda_face(j, 'west', k_row, k_col)
            lambda_wn = lambda_face(j, 'north', k_row, k_col)
            lambda_ws = lambda_face(j, 'south', k_row, k_col)

            i = k_row - 1
            col = k_col - 1

            ap = 0
            ae = 0
            aw = 0
            an = 0
            a_s = 0
            S = 0

            # leste
            if k_col < self.nx:
                ae = self.dt/(self.phi*self.dx**2) * k_east * lambda_we*P_matriz_new[j+1]
                ap -= self.dt/(self.phi*self.dx**2) * k_east * lambda_we*P_matriz_new[j]

            elif self.cc[0][1].lower() == 'dirichlet':
                ap -= 2*self.dt/(self.phi*self.dx**2) * k_east * lambda_we*P_matriz_new[j]
                S += 2*self.dt/(self.phi*self.dx**2) * k_east * lambda_we*self.cc[1][1][0]
                ae = 0
            elif self.cc[0][1].lower() == 'neumann':
                if self.cc[1][1][0] < 0:  # fronteira "produz":
                    S += self.dt * self.cc[1][1][0] * (lambda_w[i, col] / lambda_T[i, col]) / (self.phi * V_P)
                else: # fronteira injeta - usando Fw = self.cc[1][3][1]
                    S += self.dt*self.cc[1][1][0]*self.cc[1][1][1]/(self.phi*V_P) # TODO self.cc[1][3][0]=qT | self.cc[1][3][1]=FW
                ae = 0

            # oeste
            if k_col > 1:
                aw = self.dt/(self.phi*self.dx**2) * k_west * lambda_ww*P_matriz_new[j-1]
                ap -= self.dt/(self.phi*self.dx**2) * k_west * lambda_ww*P_matriz_new[j]

            elif self.cc[0][0].lower() == 'dirichlet':
                ap -= 2*self.dt/(self.phi*self.dx**2) * k_west * lambda_ww*P_matriz_new[j]
                S += 2*self.dt/(self.phi*self.dx**2) * k_west * lambda_ww*self.cc[1][0][0]
                aw = 0

            elif self.cc[0][0].lower() == 'neumann':
                if self.cc[1][0][0] < 0:  # fronteira "produz":
                    S += self.dt * self.cc[1][0][0] * (lambda_w[i, col] / lambda_T[i, col]) / (self.phi * V_P)
                else: # fronteira injeta - usando Fw = self.cc[1][3][1]
                    S += self.dt*self.cc[1][0][0]*self.cc[1][0][1]/(self.phi*V_P)
                aw = 0

            # norte
            if k_row > 1:
                an = self.dt/(self.phi*self.dy**2) * k_north * lambda_wn*P_matriz_new[j-self.nx]
                ap -= self.dt/(self.phi*self.dy**2) * k_north * lambda_wn*P_matriz_new[j]

            elif self.cc[0][2].lower() == 'dirichlet':
                ap -= 2*self.dt/(self.phi*self.dy**2) * k_north * lambda_wn*P_matriz_new[j]
                S += 2*self.dt/(self.phi*self.dy**2) * k_north * lambda_wn*self.cc[1][2][0]
                an = 0

            elif self.cc[0][2].lower() == 'neumann':
                if self.cc[1][2][0] < 0:  # fronteira "produz"
                    S += self.dt * self.cc[1][2][0] * (lambda_w[i, col] / lambda_T[i, col]) / (self.phi * V_P)
                else: # fronteira injeta - usando Fw = self.cc[1][3][1]
                    S += self.dt*self.cc[1][2][0]*self.cc[1][2][1]/(self.phi*V_P)
                an = 0

            # sul
            if k_row < self.ny:
                a_s = self.dt/(self.phi*self.dy**2) * k_south * lambda_ws*P_matriz_new[j+self.nx]
                ap -= self.dt/(self.phi*self.dy**2) * k_south * lambda_ws*P_matriz_new[j]

            elif self.cc[0][3].lower() == 'dirichlet':
                ap -= 2*self.dt/(self.phi*self.dy**2) * k_south * lambda_ws*P_matriz_new[j]
                S += 2*self.dt/(self.phi*self.dy**2) * k_south * lambda_ws*self.cc[1][3][0]
                a_s = 0

            elif self.cc[0][3].lower() == 'neumann':
                if self.cc[1][3][0] < 0 : # fronteira "produz":
                    S += self.dt * self.cc[1][3][0] * (lambda_w[i, col] / lambda_T[i, col]) / (self.phi * V_P)
                else: # fronteira injeta - usando Fw = self.cc[1][3][1]
                    S +=  self.dt*self.cc[1][3][0]*self.cc[1][3][1]/(self.phi*V_P)
                a_s = 0
            Sw_matriz[j] = ap+ae+aw+an+a_s + S + SW_matriz_old[j]
            return Sw_matriz

        # Central
        for i in range(1, self.ny - 1):
            for j in range(i * self.nx + 1, (i + 1) * self.nx - 1):
                Sw_matriz = calcular(j)

        # Fronteira Norte
        for i in range(1, self.nx - 1):
            Sw_matriz = calcular(i)

        # Fronteira Sul
        for i in range((self.ny - 1) * self.nx + 1,self.ny * self.nx - 1):
            Sw_matriz = calcular(i)

        # Fronteira Leste
        for i in range(2 * self.nx - 1,(self.ny - 1) * self.nx,self.nx):
            Sw_matriz = calcular(i)

        # Fronteira Oeste
        for i in range(self.nx,(self.ny - 2) * self.nx + 1,self.nx):
            Sw_matriz = calcular(i)

        # Canto Superior Direito
        i = self.nx - 1
        Sw_matriz = calcular(i)

        # Canto Superior Esquerdo
        i = 0
        Sw_matriz = calcular(i)

        # Canto Inferior Direito
        i = self.ny * self.nx - 1
        Sw_matriz = calcular(i)

        # Canto Inferior Esquerdo
        i = (self.ny - 1) * self.nx
        Sw_matriz = calcular(i)

        if self.pocos is not None:
            for well in self.pocos:
                if well['tipo'] == 'produtor':
                    if well['indice'] in well_valid_index:
                        j = well['indice']
                    else:
                        raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')

                    k_row = j // self.nx + 1
                    k_col = j % self.nx + 1
                    i = k_row - 1
                    col = k_col - 1
                    req = 0.140365 * np.sqrt(self.dx ** 2 + self.dy ** 2)
                    WI = 2 * np.pi * self.h / np.log(req / well['rw'])
                    # Considera-se que a pressao do poco e menor que a pressao do bloco (esta produzindo!)
                    q_T_prod = self.k[k_row, k_col]*lambda_T[i, col] * WI*(well['pw'] - P_matriz_new[j])
                    q_w_prod = (lambda_w[i, col] / lambda_T[i, col]) * q_T_prod
                    Sw_matriz[j] += (self.dt / (self.phi * V_P)* q_w_prod)

                elif well['tipo'] == 'injetor':
                    if well['indice'] in well_valid_index:
                        j = well['indice']
                    else:
                        raise IndexError('O poço deve estar posicionado em um bloco da região central da malha!')
                    q_T_inj = well['qw']
                    fw_inj = well['fw']
                    q_w_inj = fw_inj * q_T_inj
                    Sw_matriz[j] += (self.dt / (self.phi * V_P)*q_w_inj)
                else:
                    raise ValueError('Poço deve ser produtor ou injetor! Verifique a definição do poço.')
        So_matriz = 1-Sw_matriz
        return Sw_matriz, So_matriz

    
    def compute_error(self, analytical, times_to_compute_err : list = None):
        if times_to_compute_err == None:
            an_pressures = analytical.pressures
            an_times = analytical.time_list
        else:
            all_an_pressures = analytical.pressures
            all_an_times = analytical.time_list
            an_idxs = []
            an_times = []
            for selected_time in times_to_compute_err:
                for idx, time in enumerate(all_an_times):
                    if time == selected_time:
                        an_idxs.append(idx)
                        an_times.append(time)
            an_pressures = np.array([pressure for pressure, time in zip(all_an_pressures, all_an_times) if time in times_to_compute_err])

        if len(self.pressures[0]) == len(an_pressures[0]) is False:
            raise IndexError('Há inconformidade entre os tamanhos da malha de pressão numérica e analítica!')
        # pegar indice certo da numerica e o grid analitico correspondente calcular erros dai
        numerical_idxs = []
        times_found = []
        for an_time in an_times:
            for idx, time in enumerate(self.time_list):
                if time == an_time:
                    numerical_idxs.append(idx)
                    times_found.append(time)
        if numerical_idxs == []:
            raise AttributeError('Não foi possível encontrar tempos correspondentes entre a malha temporal analítica e numérica!')
        new_an_pressures = np.array([pressure for pressure, time in zip(an_pressures, an_times) if time in times_found])
        new_num_pressures = np.array([self.pressures[i] for i in numerical_idxs])
        local_error_grids = new_an_pressures - new_num_pressures
        E_max_abs = []
        for err in local_error_grids:
            E_max_abs.append(np.max(abs(err)))
        soma = 0
        Err_relative = []
        for an, num in zip(new_an_pressures,new_num_pressures):
            for i in range(len(an)):
                soma += abs((an[i] - num[i]) / an[i])
            Err_relative.append(soma)
            soma = 0
        Err_RMSE = []
        for an, num in zip(new_an_pressures,new_num_pressures):
            for i in range(len(an)):
                soma += abs(an[i] - num[i])**2
            Err_RMSE.append((soma/len(an))**(1/2))
            soma = 0
        self.Err_relative = Err_relative
        self.Err_RMSE = Err_RMSE
        self.E_max_abs = E_max_abs
        self.local_error_grids = local_error_grids
        self.times_found = times_found
        
    def velocity_map(self, P_grid):
        def media_harmonica(k1, k2):
            return 2/(1/k1+1/k2)
        P_grid = P_grid.reshape((self.ny, self.nx))
        k_grid = self.k[1:-1, 1:-1]

        vx_face = np.zeros((self.ny, self.nx + 1))
        vy_face = np.zeros((self.ny + 1, self.nx))

        kx_face = media_harmonica(k_grid[:,:-1], k_grid[:,1:])
        ky_face = media_harmonica(k_grid[:-1,:], k_grid[1:,:])

        # Fronteiras
        # Usando a matriz expandida de permeabilidades para calcular k nas faces da fronteira
        k_w = media_harmonica(self.k[1:-1, 0], self.k[1:-1, 1])
        k_e = media_harmonica(self.k[1:-1, -2], self.k[1:-1, -1])
        k_n = media_harmonica(self.k[0, 1:-1], self.k[1, 1:-1])
        k_s = media_harmonica(self.k[-2, 1:-1], self.k[-1, 1:-1])

        if 'bifasico' != self.method.lower():
            vx_face[:,1:-1] = (-kx_face/self.mu*(P_grid[:,1:] - P_grid[:,:-1])/self.dx)
            vy_face[1:-1,:] = -(-ky_face/self.mu*(P_grid[:-1,:] - P_grid[1:,:])/self.dy)

            if 'mdf' == self.method.lower():
                if self.cc[0][0].lower() == 'dirichlet':
                    dPdx_w = (-8/3*self.cc[1][0]+ 3 * P_grid[:, 0]-1/3 * P_grid[:, 1])/self.dx
                    vx_face[:, 0] = -k_w/self.mu*dPdx_w
                else:
                    vx_face[:, 0] = 0
                if self.cc[0][1].lower() == 'dirichlet':
                    dPdx_e = (8/3*self.cc[1][1]-3*P_grid[:, -1]+ 1/3*P_grid[:, -2])/self.dx
                    vx_face[:, -1] = -k_e/self.mu*dPdx_e
                else:
                    vx_face[:, -1] = 0
                if self.cc[0][2].lower() == 'dirichlet':
                    dPdy_n = (8/3*self.cc[1][2]-3*P_grid[0, :]+ 1/3*P_grid[1, :])/self.dy
                    vy_face[0, :] =  k_n/self.mu * dPdy_n
                else:
                    vy_face[0, :] = 0
                if self.cc[0][3].lower() == 'dirichlet':
                    dPdy_s = (-8/3*self.cc[1][3]+3*P_grid[-1, :]-1/3*P_grid[-2, :])/self.dy
                    vy_face[-1, :] = k_s/self.mu*dPdy_s
                else:
                    vy_face[-1, :] = 0
            else:
                if self.cc[0][0].lower() == 'dirichlet':
                    vx_face[:, 0] = -2*k_w/(self.mu*self.dx)*(-self.cc[1][0]+P_grid[:, 0])
                else:
                    vx_face[:, 0] = 0
                if self.cc[0][1].lower() == 'dirichlet':
                    vx_face[:, -1] = -2*k_e/(self.mu*self.dx)*(-P_grid[:, -1]+self.cc[1][1])
                else:
                    vx_face[:, -1] = 0
                if self.cc[0][2].lower() == 'dirichlet':
                    vy_face[0, :] =  -2*k_n/(self.mu*self.dy)*(self.cc[1][2] - P_grid[0, :])
                else:
                    vy_face[0, :] = 0
                if self.cc[0][3].lower() == 'dirichlet':
                    vy_face[-1, :] = -2 * k_s / (self.mu * self.dy) * (P_grid[-1, :] - self.cc[1][3])
                else:
                    vy_face[-1, :] = 0
        else:
            def lambda_T_corey(Sw):
                Se = (Sw - self.Swi) / (1 - self.Swi - self.Sor)
                krw = self.krw_max * Se ** self.nw
                kro = self.kro_max * (1 - Se) ** self.no

                return krw / self.mu_w + kro / self.mu_o
            lambda_T = self.lambda_T
            lambda_T = np.asarray(lambda_T).reshape((self.ny, self.nx))

            # Verifica em tod0 o array a condicao e atribui o valor com upwind
            lambda_T_x = np.where(
                P_grid[:, :-1] >= P_grid[:, 1:],
                lambda_T[:, :-1],
                lambda_T[:, 1:]
            )
            lambda_T_y = np.where(
                P_grid[:-1, :] >= P_grid[1:, :],
                lambda_T[:-1, :],
                lambda_T[1:, :]
            )

            vx_face[:, 1:-1] = (-kx_face* lambda_T_x* (P_grid[:, 1:] - P_grid[:, :-1])/ self.dx)
            vy_face[1:-1, :] = -(-ky_face* lambda_T_y* (P_grid[:-1, :] - P_grid[1:, :])/ self.dy)
            # if self.cc[0][0].lower() == 'dirichlet':
            #     P_face = self.cc[1][0][0]
            #     if P_face > P_grid[:, 0]:
            #         Sw = self.cc[1][0][1] # TODO PARTINDO DO PRESSUPOSTO QUE EM self.cc[1][0][1] O USUÁRIO DEFINE O SW DA FACE COM DIRICHLET...
            #         Se = ((Sw - self.Swi) / (1 - self.Swi - self.Sor))
            #         krw = self.krw_max * Se ** self.nw
            #         kro = self.kro_max * (1 - Se) ** self.no
            #         lambda_w_face = krw / self.mu_w + kro / self.mu_o
            #         vx_face[:, 0] = (-2 * k_w * lambda_w_face/ self.dx* (-self.cc[1][0][0] + P_grid[:, 0]))
            #     else:
            #         vx_face[:, 0] = (-2 * k_w *  lambda_T[:, 0]/ self.dx* (-self.cc[1][0][0] + P_grid[:, 0]))
            # elif self.cc[0][0].lower() == 'neumann':
            #     vx_face[:, 0] = self.cc[1][0][0] / (self.h * self.dy) # TODO PARTINDO DO PRESSUPOSTO QUE EM self.cc[1][0][0] O USUÁRIO DEFINE a vazao total DA FACE COM newumann...

            if self.cc[0][0].lower() == 'dirichlet':
                P_face = self.cc[1][0][0]
                Sw_face = self.cc[1][0][1] # TODO PARTINDO DO PRESSUPOSTO QUE EM self.cc[1][0][1] O USUÁRIO DEFINE O SW DA FACE COM DIRICHLET...
                condicao = P_face > P_grid[:, 0]
                lambda_face = np.where(
                    condicao,
                    lambda_T_corey(Sw_face),
                    lambda_T[:, 0]
                )
                vx_face[:, 0] = (-2 * k_w * lambda_face / self.dx * (-P_face + P_grid[:, 0]))
            elif self.cc[0][0].lower() == 'neumann':
                    vx_face[:, 0] = self.cc[1][0][0] / (self.h * self.dy) # TODO PARTINDO DO PRESSUPOSTO QUE EM self.cc[1][0][0] O USUÁRIO DEFINE a vazao total DA FACE COM newumann...

            if self.cc[0][1].lower() == 'dirichlet':
                P_face = self.cc[1][1][0]
                Sw_face = self.cc[1][1][1]
                mascara = P_face > P_grid[:, -1]
                lambda_face = np.where(
                    mascara,
                    lambda_T_corey(Sw_face),
                    lambda_T[:, -1]
                )
                vx_face[:, -1] = (-2 * k_e * lambda_face / self.dx * (-P_grid[:, -1] + P_face))
            elif self.cc[0][1].lower() == 'neumann':
                    vx_face[:, -1] = self.cc[1][1][0] / (self.h * self.dy)

            if self.cc[0][2].lower() == 'dirichlet':
                P_face = self.cc[1][2][0]
                Sw_face = self.cc[1][2][1]
                mascara = P_face > P_grid[0, :]
                lambda_face = np.where(
                    mascara,
                    lambda_T_corey(Sw_face),
                    lambda_T[0, :]
                )
                vy_face[0,:] = -(-2 * k_n * lambda_face / self.dy * (-P_grid[0, :] + P_face))
            elif self.cc[0][2].lower() == 'neumann':
                    vy_face[0, :] = self.cc[1][2][0] / (self.h * self.dx)

            if self.cc[0][3].lower() == 'dirichlet':
                P_face = self.cc[1][3][0]
                Sw_face = self.cc[1][3][1]
                mascara = P_face > P_grid[-1, :]
                lambda_face = np.where(
                    mascara,
                    lambda_T_corey(Sw_face),
                    lambda_T[-1, :]
                )
                vy_face[-1,:] = -(-2 * k_s * lambda_face / self.dy * (P_grid[-1, :] - P_face))
            elif self.cc[0][3].lower() == 'neumann':
                    vy_face[-1, :] = self.cc[1][3][0] / (self.h * self.dx)

        Vx = (vx_face[:, :-1] + vx_face[:, 1:])/2
        Vy = (vy_face[:-1, :] + vy_face[1:, :])/2

        return Vx, Vy

    def postprocess(self, title: str = None, xlim: list = None, times_to_plot: list = None,
                pos_to_plot: list = None, units: str = 'SI', cmap=None):
        from PostProcess import plot_p_curves, plot_p
        from PostProcess import plot_p2d_map, plot_p2d_3Dsurface
        from PostProcess import maps_plot_2D, well_plots_2D, velocity_field, maps_sat_plot_2D

        if self.dimension == 1:
            try:
                plot_p_curves(self.L_list, self.pressures, self.time_list, title, xlim, times_to_plot, units)
                plot_p(self.L_list, self.pressures, self.time_list, title, xlim, times_to_plot, pos_to_plot, units)
            except:
                plot_p_curves(self.R_list, self.pressures, self.time_list, title, xlim, times_to_plot, units)
                plot_p(self.R_list, self.pressures, self.time_list, title, xlim, times_to_plot, pos_to_plot, units)

        elif self.dimension == 2:
            if 'bifasico' != self.method.lower():
                plot_p2d_map(self.L_list, self.pressures, self.time_list, title, times_to_plot, units, cmap=cmap)
                plot_p2d_3Dsurface(self.L_list, self.pressures, self.time_list, title, times_to_plot, units, cmap=cmap)
                maps_plot_2D(self.time_list, times_to_plot, self.L_list, self.pressures, units=units, cmap=cmap)
                velocity_field(self.time_list, times_to_plot, self.L_list, self.Vx, self.Vy, units=units, cmap=cmap)
            else:
                plot_p2d_map(self.L_list, self.pressures, self.time, title, times_to_plot, units, cmap=cmap)
                plot_p2d_3Dsurface(self.L_list, self.pressures, self.time, title, times_to_plot, units, cmap=cmap)
                maps_plot_2D(self.time, times_to_plot, self.L_list, self.pressures, units=units, cmap=cmap)
                velocity_field(self.time, times_to_plot, self.L_list, self.Vx, self.Vy, units=units, cmap=cmap)
            if 'bifasico' ==self.method.lower():
                pass
                maps_sat_plot_2D(self.time, times_to_plot, self.L_list, self.saturations_w, self.saturations_o, units=units, cmap=None)
            if self.pocos is not None:
                if 'bifasico' != self.method.lower():
                    for well in self.pocos:
                        if well['tipo'] == 'produtor':
                            prod_acul = [0]
                            for i in range(1, len(well['q_list'])):
                                delta_vol = 0.5 * (well['q_list'][i-1] + well['q_list'][i]) * self.dt
                                prod_acul.append(prod_acul[-1] + delta_vol)
                            well['prod_acul'] = prod_acul
                        elif well['tipo'] == 'injetor':
                            inj_acul = [0]
                            for i in range(1, len(well['p_list'])):
                                inj_acul.append(inj_acul[-1] + well['qw'] * self.dt)
                            well['inj_acul'] = inj_acul
                    well_plots_2D(self.time_list, self.pocos, units=units)
                else:
                    for well in self.pocos:
                        if well['tipo'] == 'produtor':
                            prod_acul = [0]
                            prod_acul_o = [0]
                            prod_acul_w = [0]
                            for i in range(1, len(well['q_list'])):
                                delta_vol = 0.5 * (well['q_list'][i - 1] + well['q_list'][i]) * self.dt_history[i]
                                prod_acul.append(prod_acul[-1] + delta_vol)
                                delta_vol_o = 0.5 * (well['q_list_o'][i - 1] + well['q_list_o'][i]) * self.dt_history[i]
                                prod_acul_o.append(prod_acul_o[-1] + delta_vol_o)
                                delta_vol_w = 0.5 * (well['q_list_w'][i - 1] + well['q_list_w'][i]) * self.dt_history[i]
                                prod_acul_w.append(prod_acul_w[-1] + delta_vol_w)
                            well['prod_acul'] = prod_acul
                            well['prod_acul_o'] = prod_acul_o
                            well['prod_acul_w'] = prod_acul_w
                        elif well['tipo'] == 'injetor':
                            inj_acul = [0]
                            for i in range(1, len(well['p_list'])):
                                inj_acul.append(inj_acul[-1] + well['qw'] * self.dt_history[i])
                            well['inj_acul'] = inj_acul
                    q_times = [self.dt_history[:i+1].sum() for i in range(len(self.dt_history))]
                    well_plots_2D(q_times, self.pocos, units=units)


########################################################################################
def mapa_permeabilidade(nx, ny, k_low, k_up, file_path='.', file_name='mapa_permeabilidade.csv', plot=True, seed=None):
    blocks = nx * ny
    sample = qmc.LatinHypercube(d=1, seed=seed)
    sample_permiability = sample.random(n=blocks)
    sample_permiability = qmc.scale(sample_permiability, [k_low], [k_up])

    k_grid = sample_permiability.reshape((ny, nx))

    os.makedirs(file_path, exist_ok=True)
    csv_path = os.path.join(file_path, file_name)

    df_permeabilidade = pd.DataFrame(k_grid)
    df_permeabilidade.to_csv(csv_path, index=False, header=False)

    k_fig = None

    if plot:
        k_fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(k_grid, cmap='jet', aspect='auto', origin='lower', extent=[0, nx, 0, ny])

        barra_cores = k_fig.colorbar(im, ax=ax)
        barra_cores.set_label('Permeabilidade (mD)')

        ax.set_title('Distribuição de Permeabilidades')
        ax.set_xlabel('Blocos X')
        ax.set_ylabel('Blocos Y')

        f_name, _ = os.path.splitext(file_name)
        fig_path = os.path.join(file_path, f"{f_name}.png")

        k_fig.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.show()

    return k_grid, k_fig

def run_both_methods(config, units='SI'):
    """
    Roda a mesma configuração com MDF e MVF, para comparação dos métodos.

    config : dict
        Contém os valores necessários para rodar a simulação.
    """
    results = {}
    for method in ('mdf', 'mvf'):
        sim = Numerical(
            dimension   = config['dimension'],
            coordinates = config['coordinates'],
            ci          = config['ci'],
            cc          = copy.deepcopy(config['cc']),
            grid        = copy.deepcopy(config['grid']),
            theta       = config['theta'],
            system_units= units,
            method      = method,
        )
        sim.model_parameters(
            eta        = config.get('eta'),
            k          = copy.deepcopy(config['k']),
            phi        = config['phi'],
            mu         = config['mu'],
            ct         = config['ct'],
            lengths    = copy.deepcopy(config['lengths']),
            area       = config.get('area'),
            final_time = config['final_time'],
            nt         = config['nt'],
            pocos      = copy.deepcopy(config.get('pocos')),
        )
        t0 = time.perf_counter()
        sim.run()
        results[method] = {'sim': sim, 'time': time.perf_counter() - t0}
    return results

def plot_methods_comparison(results, times_to_plot=None, units='BR', cmap='plasma'):
    """
    Gera gráficos comparativos entre resultados obtidos pelos métodos MDF e MVF.
    Emprega o uso do RMSE na avaliação do erro entre um esquema e outro.
    """
    if units == 'BR':
        t_unid = 'h'
        p_unid = 'kgf/cm²'
    elif units == 'SI':
        t_unid = 's'
        p_unid = 'Pa'
    mdf, mvf = results['mdf'], results['mvf']
    s_mdf, s_mvf = mdf['sim'], mvf['sim']
    p_mdf = np.array(s_mdf.pressures)
    p_mvf = np.array(s_mvf.pressures)
    delta = p_mdf - p_mvf
    tlist = s_mdf.time_list
    dmax = float(np.abs(delta).max())
    fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
    bars = ax.bar(['MDF', 'MVF'], [mdf['time'], mvf['time']],
                  color=['steelblue', 'indianred'])
    ax.bar_label(bars)
    ax.set_ylabel('Tempo (s)'); ax.set_title('Tempo: MDF × MVF')
    ax.grid(True, axis='y', alpha=0.5)
    plt.tight_layout()
    plt.show()

    if times_to_plot is None:
        times_to_plot = [tlist[0], tlist[len(tlist)//2], tlist[-1]]
        
    idxs = []
    times_found = []
    for selected_time in times_to_plot:
        for idx, time in enumerate(s_mdf.time_list):
            if time == selected_time:
                idxs.append(idx)
                times_found.append(time)
    n =len(idxs)
    vmin = min(p_mdf.min(), p_mvf.min())
    vmax = max(p_mdf.max(), p_mvf.max())

    fig, axes = plt.subplots(3, n, figsize=(15, 11), dpi=120,
                             sharex=True, sharey=True)

    for k, idx in enumerate(idxs):
        # MDF
        ax = axes[0, k]
        im1 = ax.imshow(p_mdf[idx], cmap=cmap, vmin=vmin, vmax=vmax, origin='upper')
        ax.set_title(f'MDF — t = {tlist[idx]:.1f}{t_unid}', size=10)
        fig.colorbar(im1, ax=ax, label=f'{p_unid}')

        # MVF
        ax = axes[1, k]
        im2 = ax.imshow(p_mvf[idx], cmap=cmap, vmin=vmin, vmax=vmax, origin='upper')
        ax.set_title(f'MVF — t = {tlist[idx]:.1f}{t_unid}', size=10)
        fig.colorbar(im2, ax=ax, label=f'{p_unid}')
        linthresh = max(dmax * 1e-3, 1e-12)

        # Delta P
        ax = axes[2, k]
        im3 = ax.imshow(delta[idx], cmap='coolwarm', vmin=-dmax, vmax=dmax,
                        origin='upper', aspect='equal')
        ax.set_title(f'MDF - MVF — t = {tlist[idx]:.1f}{t_unid}', size=10)
        fig.colorbar(im3, ax=ax, label=f'$\Delta$p ({p_unid})')

    fig.suptitle(f'Comparativo MDF versus MVF', size=12)
    plt.show()

    rmse_alltimes  = np.array([np.sqrt(np.mean((p_mdf[i]-p_mvf[i])**2)) for i in range(len(tlist))])
    abs_alltimes = np.array([np.max(np.abs(p_mdf[i]-p_mvf[i])) for i in range(len(tlist))])

    fig, ax = plt.subplots(figsize=(9, 5), dpi=120)
    ax.semilogy(tlist, rmse_alltimes, label='RMSE')
    ax.semilogy(tlist, abs_alltimes, label='max $\Delta$p', ls='--')
    ax.set_xlabel(f'Tempo ({t_unid})')
    ax.set_ylabel(f'$\Delta$p ({p_unid})')
    ax.set_title('Divergência dos métodos ao longo do tempo')
    ax.grid(True, which='both', alpha=0.7)
    ax.legend()
    plt.tight_layout()
    plt.show()
