from matplotlib import pyplot as plt
import numpy as np


def plot_p_curves(L :list,pressures:list, time_list:list, title :str = None,xlim : list = None, times_to_plot:list = None, units = 'SI'):
    if units == "SI":
        t_unidade = 's'
        p_unidade = 'Pa'
        m_unidade = 'm'
    elif units == 'BR':
        t_unidade = 'h'
        p_unidade = 'kgf/cm$^2$'
        m_unidade = 'm'
    else:
        t_unidade = 'h'
        p_unidade = 'psi'
        m_unidade = 'ft'

    plt.figure(figsize=(9, 6),dpi=120)
    # if isinstance(pressures, list):
    #     for p,t in zip(pressures,time_list):
    #         plt.plot(L, p, label=f"t = {t} {t_unidade}")
    # else:
    numerical_idxs = []
    times_found = []
    for time in times_to_plot:
        for idx, num_time in enumerate(time_list):
            if num_time == time:
                numerical_idxs.append(idx)
                times_found.append(time)
    new_num_pressures = np.array([pressures[i] for i in numerical_idxs])
    for pres, time in zip(new_num_pressures, times_found):
        plt.plot(L, pres, label=f"t = {time} {t_unidade}")
        # for i in range(len(pressures)):
        #     if times_to_plot is not None:
        #         if any(time_list[i] == time for time in times_to_plot):
        #             plt.plot(L, pressures[i], label=f"t = {time_list[i]} s")
        #     else:
        #         plt.plot(L, pressures[i], label=f"t = {time_list[i]} s")


    plt.xlabel(f'Posição ({m_unidade})', size=13)
    plt.ylabel(f"Pressão ({p_unidade})", size=13)
    plt.xlim(xlim)
    if title is not None:
        plt.title(title, size=16)
    plt.grid(True, alpha=1)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_p(L: list, Pressures: list, time_list: list, title : str = None, xlim : list = None, times_to_plot: list = None, pos_to_plot: list = None, units = 'SI'):
    """
    Plota gráficos com cortes de p em tempos e posições específicas.
    """
    if units == "SI":
        t_unidade = 's'
        p_unidade = 'Pa'
        m_unidade = 'm'
    elif units == 'BR':
        t_unidade = 'h'
        p_unidade = 'kgf/cm$^2$'
        m_unidade = 'm'
    else:
        t_unidade = 'h'
        p_unidade = 'psi'
        m_unidade = 'ft'

    fig, (ax1, ax2) = plt.subplots(1, 2, dpi=120)
    fig.suptitle(f'{title}',size=16)


    # if times_to_plot is None:
    #     for p,t in zip(Pressures, time_list):
    #         ax1.plot(L, p, label=f"t = {t}{t_unidade}")
    # elif isinstance(Pressures, list):
    #     for p,t in zip(Pressures,time_list):
    #         ax1.plot(L, p, label=f"t = {t}{t_unidade}")
    # else:
    time_numerical_idxs = []
    times_found = []
    for time in times_to_plot:
        for idx, num_time in enumerate(time_list):
            if num_time == time:
                time_numerical_idxs.append(idx)
                times_found.append(time)
    new_num_pressures = np.array([Pressures[i] for i in time_numerical_idxs])
    for pres, time in zip(new_num_pressures, times_found):
        ax1.plot(L, pres, label=f"t = {time} {t_unidade}")
        # for i in range(len(Pressures)):
        #     if any(time_list[i] == time for time in times_to_plot):
        #         ax1.plot(L, Pressures[i], label=f"t = {time_list[i]}{t_unidade}")
    ax1.legend()
    ax1.grid(visible=True, axis='both')
    ax1.set_title(f'Cortes temporais\ndo reservatório')
    ax1.set_xlabel(f'Posição ({m_unidade})', size=14)
    ax1.set_ylabel(f'Pressão ({p_unidade})', size=14)
    if pos_to_plot is None:
        for i,x in enumerate(L):
            p_to_plot = []
            for j in range(len(time_list)):
                p_to_plot.append(Pressures[j][i])
            ax2.plot(time_list, p_to_plot, label=f"pos = {int(x)}{m_unidade}")
    else:
        pos_numerical_idxs = []
        pos_found = []
        for pos in pos_to_plot:
            for idx, num_pos in enumerate(L):
                if num_pos == pos:
                    pos_numerical_idxs.append(idx)
                    pos_found.append(pos)
        new_num_pressures = []
        for idx in pos_numerical_idxs:
            temp_pressure = []
            for i in range(len(time_list)):
                temp_pressure.append(Pressures[i][idx])
            new_num_pressures.append(temp_pressure)

        for press, pos in zip(new_num_pressures, pos_found):
           ax2.plot(time_list, press, label=f"pos = {int(pos)}{m_unidade}")
        # for i,x in enumerate(L):
        #     if any(x == pos for pos in pos_to_plot):
        #         p_to_plot = []
        #         for j in range(len(time_list)):
        #             p_to_plot.append(Pressures[j][i])
        #         ax2.plot(time_list, p_to_plot, label=f"pos = {x}{m_unidade}")
    ax2.legend()
    ax2.set_title(f'Cortes espaciais\ndo reservatório')
    ax2.set_xlabel(f'Tempo ({t_unidade})', size=14)
    ax2.grid(visible=True, axis='both')
    plt.show()

def plot_p2d_map(L: list, Pressures: list, time_list: list, title : str = None, times_to_plot: list = None, units = 'SI', cmap=None):
    """
    Plota gráficos de pressão para domínio espacial 2D em um mapa de pressões.
    """
    if units == "SI":
        t_unidade = 's'
        p_unidade = 'Pa'
        m_unidade = 'm'
    elif units == 'BR':
        t_unidade = 'h'
        p_unidade = 'kgf/cm$^2$'
        m_unidade = 'm'
    else:
        t_unidade = 'h'
        p_unidade = 'psi'
        m_unidade = 'ft'

    mapa = cmap if cmap is not None else 'jet'

    vmin = min(np.min(p_grid) for p_grid in Pressures)
    vmax = max(np.max(p_grid) for p_grid in Pressures)

    idxs = []
    times_found = []
    for selected_time in times_to_plot:
        t_aprox = min(range(len(time_list)), key=lambda i: abs(time_list[i] - selected_time))
        times_found.append(time_list[t_aprox])
        #for idx, time in enumerate(time_list):
        #    if time == selected_time:
        #        idxs.append(idx)
        #        times_found.append(time)

    for pressure, time in zip(Pressures, time_list):
        if time in times_found:
            p_fig, ax = plt.subplots(figsize=(7, 5))
            im = ax.imshow(pressure, cmap=mapa, aspect='auto', origin='upper', extent=[0, L[0][-1], 0, L[1][-1]],
                           vmin=vmin, vmax=vmax)
            barra_cores = p_fig.colorbar(im, ax=ax)
            barra_cores.set_label(f'Pressão ({p_unidade})')
            ax.set_title(f'{title} — t = {time:g} {t_unidade}')
            ax.set_xlabel(f'Posição X ({m_unidade})')
            ax.set_ylabel(f'Posição Y ({m_unidade})')
            plt.show()

def plot_p2d_3Dsurface(L: list, Pressures: list, time_list: list, title : str = None, times_to_plot: list = None, units = 'SI', cmap=None, save_path='resultados/mapa_pressoes.gif'):
    """
    Plota gráficos de pressão para domínio espacial 2D em uma superfície 3D.
    """
    if units == "SI":
        t_unidade = 's'
        p_unidade = 'Pa'
        m_unidade = 'm'
    elif units == 'BR':
        t_unidade = 'h'
        p_unidade = 'kgf/cm$^2$'
        m_unidade = 'm'
    else:
        t_unidade = 'h'
        p_unidade = 'psi'
        m_unidade = 'ft'

    mapa = cmap if cmap is not None else 'jet'

    vmin = min(np.min(p_grid) for p_grid in Pressures)
    vmax = max(np.max(p_grid) for p_grid in Pressures)

    idxs = []
    times_found = []
    for selected_time in times_to_plot:
        t_aprox = min(range(len(time_list)), key=lambda i: abs(time_list[i] - selected_time))
        times_found.append(time_list[t_aprox])
        #for idx, time in enumerate(time_list):
        #    if time == selected_time:
        #        idxs.append(idx)
        #        times_found.append(time)
    X, Y = np.meshgrid(L[0], L[1])
    for pressure, time in zip(Pressures, time_list):
        if time in times_found:

            p_fig = plt.figure(figsize=(10, 10))
            ax = p_fig.add_subplot(111, projection='3d')
            surf = ax.plot_surface(X, Y, pressure, cmap=mapa, vmin=vmin, vmax=vmax)
            ax.set_xlabel(f'Posição X ({m_unidade})')
            ax.set_ylabel(f'Posição Y ({m_unidade})')
            ax.set_zlabel(f'Pressão ({p_unidade})')
            ax.set_zlim(top=vmax)
            ax.view_init(elev=30, azim=55)
            plt.title(f'{title} — t = {time:g} {t_unidade}')
            p_fig.colorbar(surf, shrink=0.5, aspect=10)
            ax.view_init(elev=30, azim=245)
            plt.show()

def maps_plot(time_list, t_selected, x_pos, p_an, p_an_times, p_explicit, p_implicit, cmap=None, units = 'SI'):
    """
    Plota mapas comparativos para tempos específicos.
    - Linhas: tempos selecionados (t_selected)
    - Colunas: Métodos (Analítico, Explícito, Implícito)
    - Eixo X: Coordenada espacial x
    """

    if units == "SI":
        t_unidade = 's'
        p_unidade = 'Pa'
        m_unidade = 'm'
    elif units == 'BR':
        t_unidade = 'h'
        p_unidade = 'kgf/cm$^2$'
        m_unidade = 'm'
    else:
        t_unidade = 'h'
        p_unidade = 'psi'
        m_unidade = 'ft'

    n_rows = len(t_selected)
    xgrid = x_pos
    if cmap is None:
        mapa = "YlGnBu"
    else:
        mapa = cmap
    fig, axes = plt.subplots(n_rows, 3, figsize=(14, 3 * n_rows), sharex=True, sharey=True)

    # methods = [p_an, p_explicit, p_implicit]
    nomes = ['Analítico', 'Explícito', 'Implícito']

    vmin = min(np.min(p_an), np.min(p_explicit), np.min(p_implicit))
    vmax = max(np.max(p_an), np.max(p_explicit), np.max(p_implicit))

    an_idxs = []
    an_times_found = []
    for selected_time in t_selected:
        for idx, time in enumerate(p_an_times):
            if time == selected_time:
                an_idxs.append(idx)
                an_times_found.append(time)
    an_pressures = np.array([pressure for pressure, time in zip(p_an, p_an_times) if time in t_selected])
    # Pegar numericas certas
    num_idxs = []
    num_times_found = []
    for selected_time in t_selected:
        for idx, time in enumerate(time_list):
            if time == selected_time:
                num_idxs.append(idx)
                num_times_found.append(time)
    imp_pressures = np.array([pressure for pressure, time in zip(p_implicit, time_list) if time in t_selected])
    exp_pressures = np.array([pressure for pressure, time in zip(p_explicit, time_list) if time in t_selected])
    if an_times_found == num_times_found:
        methods = [an_pressures, exp_pressures, imp_pressures]
        for j, method in enumerate(methods):

            for i, time in enumerate(an_times_found):
                ax = axes[i, j]
                cor = ax.imshow(np.array([method[i]]), aspect='auto', cmap=mapa,
                                vmin=vmin, vmax=vmax, extent=[xgrid.min(), xgrid.max(), 0, 1])
                if i == 0:
                    ax.set_title(nomes[j], fontsize=12)

                if j == 0:
                    ax.set_ylabel(f't = {time}{t_unidade}', fontsize=12)

                ax.set_yticks([])
                if i == len(t_selected) - 1:
                    ax.set_xlabel(f"Posição ({m_unidade})", size=12)
        fig.subplots_adjust(right=0.85)
        cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
        fig.colorbar(cor, cax=cbar_ax, label=f"Pressão ({p_unidade})")
        fig.suptitle('Mapa de pressões para diferentes métodos',size=16)
        plt.show()


    # for i, t_val in enumerate(t_selected):
    #     for j, method_data in enumerate(methods):
    #         ax = axes[i, j]
    #         if j == 0:
    #             row_data = method_data[i]
    #             data_2d = np.array([row_data])
    #             cor = ax.imshow(data_2d, aspect='auto', cmap=mapa,
    #                             vmin=vmin, vmax=vmax, extent=[xgrid.min(), xgrid.max(), 0, 1])
    #         else:
    #             for p in range(len(method_data)):
    #                 if any(time_list[p] == time for time in t_selected):
    #                     cor = ax.imshow(np.array([method_data[p]]), aspect='auto', cmap=mapa,
    #                                     vmin=vmin, vmax=vmax, extent=[xgrid.min(), xgrid.max(), 0, 1])
    #
    #
    #         if i == 0:
    #             ax.set_title(nomes[j], fontsize=12)
    #
    #         if j == 0:
    #             ax.set_ylabel(f't = {t_val}{t_unidade}', fontsize=11)
    #
    #         ax.set_yticks([])
    #         if i == len(t_selected) - 1:
    #             ax.set_xlabel(f"Posição ({m_unidade})")
    #
    # fig.subplots_adjust(right=0.85)
    # cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
    # fig.colorbar(cor, cax=cbar_ax, label=f"Pressão ({p_unidade})")
    #
    # plt.show()

def maps_plot_2D(time_list, t_selected, L_list, Pressures, units = 'SI', cmap=None):
    """
    Plota mapas comparativos para tempos específicos do mapa de pressões 2D.
    """

    if units == "SI":
        t_unidade = 's'
        p_unidade = 'Pa'
        m_unidade = 'm'
    elif units == 'BR':
        t_unidade = 'h'
        p_unidade = 'kgf/cm$^2$'
        m_unidade = 'm'
    else:
        t_unidade = 'h'
        p_unidade = 'psi'
        m_unidade = 'ft'


    vmin = min(np.min(p_grid) for p_grid in Pressures)
    vmax = max(np.max(p_grid) for p_grid in Pressures)
    if cmap is None:
        mapa = "YlGnBu"
    else:
        mapa = cmap

    idxs = []
    times_found = []
    for selected_time in t_selected:
        t_aprox = min(range(len(time_list)), key=lambda i: abs(time_list[i] - selected_time))
        times_found.append(time_list[t_aprox])
        #for idx, time in enumerate(time_list):
            #if time == selected_time:
            #    idxs.append(idx)
            #    times_found.append(time)

    n_plots = len(times_found)

    if n_plots == 0:
        raise Exception("Nenhum dos tempos selecionados foi encontrado.")

    n_cols = 2 if n_plots == 4 else min(3, n_plots)
    n_rows = (n_plots - 1) // n_cols + 1

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), sharex=True, sharey=True)
    if n_plots == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    idx_plot = 0
    for pressure, time in zip(Pressures, time_list):
        if time in times_found:
                i = idx_plot // n_cols
                j = idx_plot % n_cols
                ax = axes[i, j]
                cor = ax.imshow(pressure, cmap=mapa, aspect='auto', origin='upper',
                                extent=[0, L_list[0][-1], 0, L_list[1][-1]], vmin=vmin, vmax=vmax)
                ax.set_title(f'Tempo - t = {time}{t_unidade}', fontsize=12)
                ax.set_xlabel(f'Posição X ({m_unidade})', fontsize=12)
                ax.set_ylabel(f'Posição Y ({m_unidade})', fontsize=12)
                idx_plot += 1
    fig.subplots_adjust(right=0.85, top=0.915, bottom=0.08)
    cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
    fig.colorbar(cor, cax=cbar_ax, label=f"Pressão ({p_unidade})")
    fig.suptitle('Evolução temporal do campo de pressões 2D',size=16)
    plt.show()


def maps_sat_plot_2D(time_list, t_selected, L_list, Sw_grid, So_grid, units = 'SI', cmap=None):
    """
    Plota mapas comparativos para tempos específicos do mapa de saturacoes.
    """

    if units == "SI":
        t_unidade = 's'
        p_unidade = 'Pa'
        m_unidade = 'm'
    elif units == 'BR':
        t_unidade = 'h'
        p_unidade = 'kgf/cm$^2$'
        m_unidade = 'm'
    else:
        t_unidade = 'h'
        p_unidade = 'psi'
        m_unidade = 'ft'


    vmin = min(np.min(grid) for grid in Sw_grid)
    vmax = max(np.max(grid) for grid in Sw_grid)
    if cmap is None:
        mapa = "YlGnBu"
    else:
        mapa = cmap

    idxs = []
    times_found = []
    for selected_time in t_selected:
        t_aprox = min(range(len(time_list)), key=lambda i: abs(time_list[i] - selected_time))
        times_found.append(time_list[t_aprox])
        #for idx, time in enumerate(time_list):
        #    if time == selected_time:
        #        idxs.append(idx)
        #        times_found.append(time)

    n_plots = len(times_found)

    if n_plots == 0:
        raise Exception("Nenhum dos tempos selecionados foi encontrado.")

    n_cols = 2 if n_plots == 4 else min(3, n_plots)
    n_rows = (n_plots - 1) // n_cols + 1

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), sharex=True, sharey=True)
    if n_plots == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    idx_plot = 0
    for sw, time in zip(Sw_grid, time_list):
        if time in times_found:
                i = idx_plot // n_cols
                j = idx_plot % n_cols
                ax = axes[i, j]
                cor = ax.imshow(sw, cmap=mapa, aspect='auto', origin='upper',
                                extent=[0, L_list[0][-1], 0, L_list[1][-1]], vmin=vmin, vmax=vmax)
                ax.set_title(f'Tempo - t = {time}{t_unidade}', fontsize=12)
                ax.set_xlabel(f'Posição X ({m_unidade})', fontsize=12)
                ax.set_ylabel(f'Posição Y ({m_unidade})', fontsize=12)
                idx_plot += 1
    fig.subplots_adjust(right=0.85, top=0.915, bottom=0.08)
    cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
    fig.colorbar(cor, cax=cbar_ax, label=f"Saturação")
    fig.suptitle('Evolução temporal do campo de Saturação da água',size=16)
    plt.show()

def well_plots_2D(time_list, wells, units = 'SI'):
    """
    Plota as curvas de pressões e de vazões de poços injetores e produtores, respectivamente.
    """
    #todo gráfico de saturação ao longo do comprimento nos casos unidimensionais (comparando a solução analítica e numérica em diferentes níveis de tempo), vazão ao longo do tempo no poço e produção acumulada também no poço.
    if units == "SI":
        t_unidade = 's'
        p_unidade = 'Pa'
        m_unidade = 'm'
        q_unidade = 'm$^3$/s'
        v_unidade = 'm$^3$'
    elif units == 'BR':
        t_unidade = 'h'
        p_unidade = 'kgf/cm$^2$'
        m_unidade = 'm'
        q_unidade = 'm$^3$/h'
        v_unidade = 'm$^3$'
    else:
        t_unidade = 'h'
        p_unidade = 'psi'
        m_unidade = 'ft'
        q_unidade = 'bbl/h'
        v_unidade = 'bbl'
    fig_prod, ax_prod = plt.subplots(figsize=(9, 6), dpi=120)
    fig_inj, ax_inj = plt.subplots(figsize=(9, 6), dpi=120)
    fig_acu_prod, ax_acu_prod = plt.subplots(figsize=(9, 6), dpi=120)
    fig_acu_inj, ax_acu_inj = plt.subplots(figsize=(9, 6), dpi=120)
    for well in wells:
        if well['tipo'] =='produtor':
            ax_prod.plot(time_list,well['q_list'], label=f'Vazão total - Poço {well["indice"]}')
            try:
                if len(well['q_list_o']) != 0:
                    ax_prod.plot(time_list, well['q_list_o'], label=f'Vazão de óleo - Poço {well["indice"]}')
                if len(well['q_list_w']) != 0:
                    ax_prod.plot(time_list, well['q_list_w'], label=f'Vazão de água - Poço {well["indice"]}')
            except:
                continue
            ax_acu_prod.plot(time_list,well['prod_acul'], label=f'Produção total - Poço {well["indice"]}')
            try:
                if len(well['prod_acul_o']) != 0:
                    ax_acu_prod.plot(time_list, well['prod_acul_o'], label=f'Produção de óleo - Poço {well["indice"]}')
                if len(well['prod_acul_w']) != 0:
                    ax_acu_prod.plot(time_list, well['prod_acul_w'], label=f'Produção de água - Poço {well["indice"]}')
            except:
                continue
        elif well['tipo'] =='injetor':
            ax_inj.plot(time_list,well['p_list'], label=f'Poço com índice {well["indice"]}')
            ax_acu_inj.plot(time_list, well['inj_acul'], label=f'Poço com índice {well["indice"]}')
    ax_prod.set_xlabel(f'Tempos ({t_unidade})', size=12)
    ax_prod.set_ylabel(f"Vazão modelada ({q_unidade})", size=12)
    ax_prod.grid(True, alpha=0.8)
    ax_prod.invert_yaxis()
    ax_prod.set_title('Vazões nos poços produtores', size=13)
    ax_prod.legend()
    fig_prod.tight_layout()
    ax_inj.set_xlabel(f'Tempos ({t_unidade})', size=12)
    ax_inj.set_ylabel(f"Pressão modelada ({p_unidade})", size=12)
    ax_inj.grid(True, alpha=0.8)
    ax_inj.set_title('Pressão nos poços injetores', size=14)
    ax_inj.legend()
    fig_inj.tight_layout()
    ax_acu_prod.set_xlabel(f'Tempos ({t_unidade})', size=12)
    ax_acu_prod.set_ylabel(f"Produção ({v_unidade})", size=12)
    ax_acu_prod.grid(True, alpha=0.8)
    ax_acu_prod.invert_yaxis()
    ax_acu_prod.set_title('Produção acumulada dos poços produtores', size=14)
    ax_acu_prod.legend()
    fig_acu_prod.tight_layout()
    ax_acu_inj.set_xlabel(f'Tempos ({t_unidade})', size=12)
    ax_acu_inj.set_ylabel(f"Injeção ({v_unidade})", size=12)
    ax_acu_inj.grid(True, alpha=0.8)
    ax_acu_inj.set_title('Injeção acumulada dos poços injetores', size=14)
    ax_acu_inj.legend()
    fig_acu_inj.tight_layout()
    plt.show()

def velocity_field(time_list, t_selected, L_list, Vx, Vy, units = 'SI', cmap=None):
    # Por enquanto, não está sendo convertido de volta o campo de velocidades, calculado pelo código no SI!
    if units == "SI":
        t_unidade = 's'
        v_unidade = 'm/s'
        m_unidade = 'm'
    elif units == 'BR':
        t_unidade = 'h'
        v_unidade = 'm/h'
        m_unidade = 'm'
        Vx = [vx * 3600 for vx in Vx]  # m/h
        Vy = [vy * 3600 for vy in Vy]  # m/h
    else:
        t_unidade = 's'
        v_unidade = 'm/s'
        m_unidade = 'm'

    if cmap is None:
        mapa = "YlGnBu"
    else:
        mapa = cmap

    X, Y = np.meshgrid(L_list[0], L_list[1])
    idxs = []
    times_found = []
    for selected_time in t_selected:
        t_aprox = min(range(len(time_list)), key=lambda i: abs(time_list[i] - selected_time))
        times_found.append(time_list[t_aprox])
        #for idx, time in enumerate(time_list):
        #    if time == selected_time:
        #        idxs.append(idx)
        #        times_found.append(time)
    dx = L_list[0][1]-L_list[0][0]
    dy = L_list[1][1] - L_list[1][0]
    comprimento = min(dx, dy)
    for vx, vy, time in zip(Vx, Vy, time_list):
        if time in times_found:
            # Sem normalização das retas
            velocidades = np.hypot(vx, vy)
            fig, ax = plt.subplots(figsize=(9, 6), dpi=120)
            campo_vel = ax.quiver(X, Y, vx, vy, velocidades, cmap=mapa, angles='xy')
            fig.colorbar(campo_vel, ax=ax, label=f'Velocidade de Darcy ({v_unidade})')
            ax.set_xlabel(f'Posição X ({m_unidade})')
            ax.set_ylabel(f'Posição Y ({m_unidade})')
            ax.invert_yaxis()
            ax.set_title(f'Campo de velocidades — t = {time:g} {t_unidade}')
            plt.tight_layout()
            plt.show()
            # Com retas normalizadas
            vx_norm = np.divide(vx, velocidades)
            vy_norm = np.divide(vy, velocidades)
            vx = vx_norm * comprimento
            vy = vy_norm * comprimento
            fig, ax = plt.subplots(figsize=(9, 6), dpi=120)
            campo_vel = ax.quiver(X, Y, vx, vy, velocidades, cmap=mapa, angles='xy')
            fig.colorbar(campo_vel, ax=ax, label=f'Velocidade de Darcy ({v_unidade})')
            ax.set_xlabel(f'Posição X ({m_unidade})')
            ax.set_ylabel(f'Posição Y ({m_unidade})')
            ax.invert_yaxis()
            ax.set_title(f'Campo de velocidades — t = {time:g} {t_unidade}')
            plt.tight_layout()
            plt.show()

def error_plots(Erros, dx, dt, units='BR'):
    if units == "SI":
        t_unidade = 's'
        p_unidade = 'Pa'
        m_unidade = 'm'
    elif units == 'BR':
        t_unidade = 'h'
        p_unidade = 'kgf/cm$^2$'
        m_unidade = 'm'
    else:
        t_unidade = 'h'
        p_unidade = 'psi'
        m_unidade = 'ft'
    plt.figure()
    for key, time in zip(list(Erros.keys()), dt):
        plt.loglog(dx, Erros[key], marker='o', label=f"$\Delta t$ = {time} ({t_unidade})")

    plt.xlabel(f'Comprimento Característico - $\Delta x$ ({m_unidade})', size=13)
    plt.ylabel(f'Erro na Pressão ({p_unidade})', size=13)
    plt.grid(True, alpha=0.8,which="both", ls="-")
    plt.legend()
    plt.tight_layout()
    plt.title('Impacto do refinamento da malha espacial')
    plt.show()

    plt.figure()
    for i, h in enumerate(dx):
        erros_h = [Erros[t][i] for t in list(Erros.keys())]
        plt.loglog(dt, erros_h, marker='o', label=f"$h$ = {h} {m_unidade}")
    plt.xlabel(f'Passo de tempo - $\Delta t$ ({t_unidade})', size=13)
    plt.ylabel(f'Erro na Pressão ({p_unidade})', size=13)
    plt.grid(True, alpha=0.8, which="both", ls="-")
    plt.legend(title='Malha Espacial ($h$)',loc='upper center')
    plt.tight_layout()
    plt.title('Impacto do refinamento da malha temporal')
    plt.show()

def malha_erros(expli,impli,times = None, units='SI'):

    if units == "SI":
        t_unidade = 's'
        p_unidade = 'Pa'
        m_unidade = 'm'
    elif units == 'BR':
        t_unidade = 'h'
        p_unidade = 'kgf/cm$^2$'
        m_unidade = 'm'
    else:
        t_unidade = 'h'
        p_unidade = 'psi'
        m_unidade = 'ft'

    if times is None:
        times = expli.times_found

    cor = ['indianred', 'navy']
    plt.figure(dpi=120, figsize=(9, 12))
    plt.title('Erro Global', size=15)
    plt.xlabel(f'Tempo da simulação ({t_unidade})', size=13)
    plt.ylabel(f'Erro ({p_unidade})', size=13)
    plt.plot(times,expli.Err_RMSE, ls='-',label='RMSE - Método Explícito', color=cor[0])
    plt.plot(times, impli.Err_RMSE, ls='-', label='RMSE - Método Implícito', color=cor[1])
    # plt.plot(times,expli.Err_relative, ls='--',label='Relativo - Método Explícito', color=cor[0])
    # plt.plot(times, impli.Err_relative, ls='--', label='Relativo - Método Implícito', color=cor[1])
    plt.legend()
    plt.tight_layout()
    plt.grid(True, alpha=0.8)
    plt.show()
