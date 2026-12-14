"""
ME 8933 Georgia Tech Fall 2026 - MOLLET Antoine and Leluin Alexis

Computation time: about 45 minutes

Structure of the code:
1. MODEL - CIGS thin-film module (glass-glass) with PCM layer
2. METZ - validation and PCM integration (T_m sweep)
3. ATLANTA vs METZ - comparison of annual PCM gain
4. RESULTS SUMMARY
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pvlib
from scipy.linalg import solve_banded


"""
============================================================
MODEL - CIGS thin-film module (glass-glass) with PCM layer
============================================================
"""

#%% Global parameters

months_2025 = {'jan': '2025-01', 'feb': '2025-02', 'mar': '2025-03', 'apr': '2025-04',
               'may': '2025-05', 'jun': '2025-06', 'jul': '2025-07', 'aug': '2025-08',
               'sep': '2025-09', 'oct': '2025-10', 'nov': '2025-11', 'dec': '2025-12'}

sigma = 5.67e-8      # Stefan-Boltzmann constant [W/m^2/K^4]
S = 0.94             # Surface [m^2]
dt_weather = 10      # Sensor time step [s]
beta= 0.0027         # Power temperature coefficient [1/K]
ef_ref= 0.15         # Reference efficiency


# Linearised radiation coefficients
epsilon_front, epsilon_back = 0.84, 0.84     # Emissivities: front glass / back glass
T_ref = 300.0                                # Linearisation temperature [K]
h_rad_front = 4*epsilon_front*sigma*T_ref**3
h_rad_back  = 4*epsilon_back*sigma*T_ref**3

# Definition of the solar panel
# Layers_panel = {layer: [thickness [m], heat capacity [J/kg/K], density [kg/m^3], conductivity [W/m/K], absorption [%]]}

Layers_panel={}
Layers_panel['Glass']      =[3.87e-3, 500, 3000, 1.8, 4]
Layers_panel['EVA_front']  =[0.51e-3, 2090, 960, 0.35, 0]
Layers_panel['Cells']      =[2e-6,    294, 5770, 4.0, 85]
Layers_panel['Back_glass'] =[2.84e-3, 500, 3000, 1.8, 0]


#%% PCM characterisation

T_m = 303        # Melting point [K], overwritten by the T_m sweep
Delta_T = 2      # Melting range [K]
L = 200e3        # latent heat  [J/kg]
c_l =  2000      # liquid heat capacity [J/kg/K]
c_s =  2000      # solid heat capacity [J/kg/K]
percentage_particle = 0.015    # Nanoparticle fraction (1.5 %)
thickness= 0.04  # PCM thickness [m]

# Effective conductivity of the PCM with metal nanoparticles [W/m/K] 
def nano_particle_thermal_conductivity(percentage_particle):
    k_pcm_basis= 0.2         # Paraffin
    k_metal_particle= 400     # Metal particles
    k_nano_pcm = percentage_particle * k_metal_particle + (1-percentage_particle) * k_pcm_basis
    return k_nano_pcm

# Splits the PCM layer into n nodes and adds them to Layers_panel 
# Output: list of layer names, front to back
def decompose_pcm(n, percentage_particle):
    for key in [k for k in Layers_panel if k.startswith('PCM')]:
        del Layers_panel[key]
    if n != 0:
        e=thickness/n
    else:
        e=0
    conductivity= nano_particle_thermal_conductivity(percentage_particle)
    for k in range(n):
        Layers_panel['PCM'+str(k)]=[e, 0, 880, conductivity, 0]   # cp = 0 here, updated by th_capacity
    return list(Layers_panel.keys())


# Effective heat capacity of the PCM [J/kg/K] (apparent heat capacity method):
# the latent heat is spread over the melting range Delta_T. Input: T [K]
def c_eff(T):
    if T < T_m-Delta_T/2:
        return c_s
    elif abs(T-T_m) <= Delta_T/2:
        return (c_s+c_l)/2+L/Delta_T
    else:
        return c_l


#%% Heat capacity of the layers

# Input: {layer: T [K]}. Output: {layer: heat capacity [J/K]}, PCM nodes updated with c_eff
def th_capacity(Temp_layers):
    for k in range(n):
        T = Temp_layers['PCM'+str(k)]
        Layers_panel['PCM'+str(k)][1]=c_eff(T)
    C_layers={}
    for layer in names:
        e, cp, rho, lamda,_ = Layers_panel[layer]
        C_layers[layer] = rho*cp*e*S
    return C_layers


#%% Irradiance

# Input: G [W/m^2], T_cell [K]. Output: {layer: absorbed solar flux [W]}
# The electrical power produced (efficiency depending on T_cell) is removed from the cells
def Compute_Irradiance_flow(G,T_cell):
    Irradiance_flow={}
    ef =ef_ref*(1-beta*(T_cell-298))
    for layer in names:
        q= Layers_panel[layer][-1] * G * S / 100    # absorption given in %
        Irradiance_flow[layer]=q
    Irradiance_flow['Cells']+=-ef*G*S               # electricity is not converted into heat
    return Irradiance_flow


#%% Heat equation (implicit Euler)

# 1D transient heat equation through the layers, one node per layer, implicit Euler scheme
# Inputs: time series G [W/m^2], T_amb [K], T_sky [K], Wind [m/s], time step dt [s]
# Output: Temp_hist, array (time steps x layers) of temperatures [K]
def Heat_equation_Euler_Implicit(G, T_amb, T_sky, Wind, dt=dt_weather):
    # Convection h = 2.8 + a*V [W/m^2/K], wind coefficients calibrated on Metz data
    h_conv_front = 2.8 + 35*Wind
    h_conv_back  = 2.8 + 10*Wind
    Temp_layers = {layer: T_amb[0] for layer in names}          # initial state: module at ambient temperature
    N = nb_layers
    e   = np.array([Layers_panel[l][0] for l in names])
    lam = np.array([Layers_panel[l][3] for l in names])
    G_int = 1/(e[:-1]/(2*lam[:-1]*S) + e[1:]/(2*lam[1:]*S))     # conductances between layers [W/K]

    Temp_hist = np.empty((len(G), N))
    Temp_hist[0] = [Temp_layers[l] for l in names]

    for k in range(len(G)-1):
        T = Temp_hist[k]
        Temp_k = dict(zip(names, T))

        # non-linear terms (PCM c_eff, efficiency) evaluated at step k
        C_dict = th_capacity(Temp_k)
        C = np.array([C_dict[l] for l in names])
        Q_dict = Compute_Irradiance_flow(G[k], Temp_k['Cells'])
        Q = np.array([Q_dict[l] for l in names])

        # boundary conditions: front to air and sky, back to air
        hf = h_conv_front[k] + h_rad_front
        T_eq_f = (h_conv_front[k]*T_amb[k] + h_rad_front*T_sky[k]) / hf
        G_f = 1/(e[0]/(2*lam[0]*S) + 1/(hf*S))
        hb = h_conv_back[k] + h_rad_back
        T_eq_b = T_amb[k]
        G_b = 1/(e[-1]/(2*lam[-1]*S) + 1/(hb*S))

        # tridiagonal system: (C/dt + K) T_{k+1} = C/dt T_k + Q + boundary terms
        diag = C/dt
        diag[:-1] += G_int
        diag[1:]  += G_int
        diag[0]   += G_f
        diag[-1]  += G_b
        rhs = C/dt*T + Q
        rhs[0]  += G_f*T_eq_f
        rhs[-1] += G_b*T_eq_b

        ab = np.zeros((3, N))
        ab[0, 1:]  = -G_int
        ab[1]      = diag
        ab[2, :-1] = -G_int
        Temp_hist[k+1] = solve_banded((1, 1), ab, rhs)

    return Temp_hist


# Daily electrical energy [kWh]. Inputs: T_cells [°C], G [W/m^2], time index
def electrical_energy(T_cells, G, index):
    P = ef_ref*(1 - beta*(T_cells - 25))*np.clip(G, 0, None)*S
    return pd.Series(P*dt_h/1000, index=index).groupby(index.date).sum()


"""
============================================================
METZ - validation and PCM integration (T_m sweep)
============================================================
"""

# Loads one month of Metz measurements (10 s step)
# Output: data, G [W/m^2], T_amb [K], Wind [m/s], T_sky [K], mask of missing data
def load_weather(month):
    data = pd.read_csv(f'corrected_irr_{month}.csv', parse_dates=['date'], index_col='date')
    data = data.loc[months_2025[month]]
    data = data.resample('10s').mean()
    missing_data = data['GlobalIR'].resample('5min').mean().isna()
    data = data.interpolate().bfill().ffill()


    # Time series
    G  = data['GlobalIR'].to_numpy()
    T_amb = (data['temp_air'] + 273.15).to_numpy()
    Wind=data['WindSpeed'].to_numpy()


    # Sky model: from clear sky (T_amb - dT_sky) to overcast (T_amb), using the diffuse fraction
    dT_sky = 15
    kd = (data['DiffuseIR']/data['GlobalIR']).clip(0, 1).where(data['GlobalIR'] > 200)
    c  = ((kd - 0.2)/0.6).clip(0, 1).ffill().fillna(0.5).to_numpy()
    T_sky = T_amb - dT_sky*(1 - c)
    return data, G, T_amb, Wind, T_sky, missing_data


#%% Statistical validation
# Compares modelled and measured back-glass temperatures over daytime
# Output: monthly statistics. Also fills bad_days_all and series_all
def statistical_validation(month, data, T_table_pandas_degrees, missing_data):
    data2 = pd.read_csv(f'corrected_deg_{month}.csv', parse_dates=['date'], index_col='date')

    T_mod = T_table_pandas_degrees['Back_glass']
    T_meas = data2['Temp_Cigs'].loc[months_2025[month]]
    T_meas = (T_meas.reindex(T_meas.index.union(T_mod.index)).interpolate(method='time', limit_area='inside').reindex(T_mod.index))

    mask_day = data['GlobalIR'] >= 150                       # daytime points

    # Days removed: too many missing or aberrant points, or frozen sensor values
    G_max    = 1400
    frac_max = 0.2

    G_5   = data['GlobalIR'].resample('5min').mean()
    T_5   = data2['Temp_Cigs'].loc[months_2025[month]].resample('5min').mean().reindex(G_5.index)
    day_5 = G_5 >= 150

    frac_max_frozen = 0.05
    G_frozen = data['GlobalIR'].resample('30min').nunique() <= 1
    T_frozen = data2['Temp_Cigs'].loc[months_2025[month]].resample('30min').nunique() <= 1
    frozen = (G_frozen | T_frozen.reindex(G_frozen.index, fill_value=True)).reindex(G_5.index, method='ffill')

    problem = missing_data | (G_5 > G_max) | T_5.isna() | (T_5.abs() < 0.5)
    frac_problem   = problem[day_5].groupby(problem[day_5].index.date).mean()
    frac_frozen = frozen[day_5].groupby(frozen[day_5].index.date).mean()
    bad_days = frac_problem[(frac_problem > frac_max) | (frac_frozen > frac_max_frozen)].index

    mask_ok = ~np.isin(T_mod.index.date, bad_days)
    mask = mask_day & mask_ok
    residue =  (T_mod[mask] - T_meas[mask]).dropna()
    P90_day = residue.abs().groupby(residue.index.date).quantile(0.9)

    series = pd.DataFrame({'T_model': T_mod[mask_ok], 'T_sensor': T_meas[mask_ok],
                          'G': data['GlobalIR'][mask_ok], 'T_amb': data['temp_air'][mask_ok],
                          'Wind': data['WindSpeed'][mask_ok], 'day': mask_day[mask_ok]})
    series_all[month] = series.dropna(subset=['T_model', 'T_sensor'])

    bad_days_all[month] = bad_days

    return {'Mean P90[°C]': P90_day.mean(),
            'Residue mean[°C]': residue.mean(),
            'Days removed': len(bad_days),
            'Days analyzed': len(P90_day)}

#%% Simulations : without PCM + PCM for each melting temperature

results = {}
bad_days_all = {}
series_all = {}
Tc_ref_all = {}
n_pcm = 10
dt_h = dt_weather/3600

T_m_list = 273.15 + np.arange(14, 42, 2)
E_ref = {}
E_max = {}
E_pcm = {T: {} for T in T_m_list}

n_runs = len(months_2025)*(len(T_m_list) + 2)
run, t0 = 0, time.time()

for month in months_2025:
    data, G, T_amb, Wind, T_sky, missing_data = load_weather(month)
    E_max[month] = electrical_energy(T_amb - 273.15, G, data.index)      # theoretical maximum: T_cell = T_amb

    n = 0
    names = decompose_pcm(n, percentage_particle)
    nb_layers = len(names)
    Temp_hist = Heat_equation_Euler_Implicit(G, T_amb, T_sky, Wind)
    T_table_pandas_degrees = pd.DataFrame(Temp_hist - 273.15, index=data.index, columns=names)
    E_ref[month] = electrical_energy(T_table_pandas_degrees['Cells'].to_numpy(), G, data.index)
    Tc_ref_all[month] = T_table_pandas_degrees['Cells']
    results[month] = statistical_validation(month, data, T_table_pandas_degrees, missing_data)
    run += 1

    n = n_pcm
    names = decompose_pcm(n, percentage_particle)
    nb_layers = len(names)
    for T_m in T_m_list:
        Temp_hist = Heat_equation_Euler_Implicit(G, T_amb, T_sky, Wind)
        E_pcm[T_m][month] = electrical_energy(Temp_hist[:, names.index('Cells')] - 273.15, G, data.index)
        run += 1
        print(f'{100*run/n_runs:.0f} % - remaining ~{(time.time() - t0)/run*(n_runs - run)/60:.0f} min')


#%% Optimisation of the melting temperature

keep = lambda s, m: s[~s.index.isin(bad_days_all[m])].sum()
E_pcm = {T: {m: keep(E_pcm[T][m], m) for m in E_ref} for T in T_m_list}
E_ref = {m: keep(E_ref[m], m) for m in E_ref}

E_ref = pd.Series(E_ref)
E_pcm = pd.DataFrame(E_pcm)
E_pcm.columns = [f'{T - 273.15:.0f}' for T in T_m_list]
E_max = pd.Series({m: keep(E_max[m], m) for m in E_max})
metz_energy = {'E_ref': E_ref, 'E_pcm': E_pcm, 'E_max': E_max}

gain_year = 100*(E_pcm.sum() - E_ref.sum())/E_ref.sum()
gain_kWh = E_pcm.sum() - E_ref.sum()
P_peak = ef_ref*1000*S/1000

summary_Tm = pd.DataFrame({'T_m [°C]': np.round(T_m_list - 273.15).astype(int),
                           'E_ref [kWh]': E_ref.sum(),
                           'E_pcm [kWh]': E_pcm.sum().values,
                           'Gain [kWh]': gain_kWh.values,
                           'Gain [kWh/kWp]': gain_kWh.values/P_peak,
                           'Relative gain [%]': gain_year.values}).set_index('T_m [°C]')


T_C = T_m_list - 273.15
i_opt = int(np.argmax(gain_year.values))
T_opt = T_C[i_opt]
G_opt = gain_year.values[i_opt]

seasons = {'Winter': ['dec', 'jan', 'feb'],
           'Spring': ['mar', 'apr', 'may'],
           'Summer': ['jun', 'jul', 'aug'],
           'Autumn': ['sep', 'oct', 'nov']}

gain_season = pd.DataFrame({name: 100*(E_pcm.loc[months].sum() - E_ref[months].sum())/E_ref[months].sum()
                            for name, months in seasons.items()}).T
gain_season.columns = np.round(T_C).astype(int)


#%% PCM at the optimal melting temperature

T_m = T_opt + 273.15
n = n_pcm
names = decompose_pcm(n, percentage_particle)
nb_layers = len(names)
days_pcm = {}

for month in months_2025:
    data, G, T_amb, Wind, T_sky, missing_data = load_weather(month)
    Temp_hist = Heat_equation_Euler_Implicit(G, T_amb, T_sky, Wind)
    T_pcm = pd.DataFrame(Temp_hist - 273.15, index=data.index, columns=names)
    T_nodes = T_pcm[[c for c in names if c.startswith('PCM')]] + 273.15
    Gs = np.clip(G, 0, None)
    df = pd.DataFrame({'G': Gs, 'T_amb': T_amb - 273.15,
                       'Tc_ref': Tc_ref_all[month], 'Tc_pcm': T_pcm['Cells'],
                       'f_liq': ((T_nodes - (T_m - Delta_T/2))/Delta_T).clip(0, 1).mean(axis=1)}, index=data.index)
    df['P_ref'] = ef_ref*(1 - beta*(df['Tc_ref'] - 25))*df['G']*S
    df['P_pcm'] = ef_ref*(1 - beta*(df['Tc_pcm'] - 25))*df['G']*S
    days_pcm[month] = df[~np.isin(df.index.date, bad_days_all[month])]
    run += 1
    print(f'{100*run/n_runs:.0f} % - remaining ~{(time.time() - t0)/run*(n_runs - run)/60:.0f} min')


#%% Hottest summer days

n_hot = 15
summer = ['jun', 'jul', 'aug']

peak = pd.concat([days_pcm[m] for m in summer])
hot_days = peak['T_amb'].groupby(peak.index.date).max().nlargest(n_hot).index
d = peak[np.isin(peak.index.date, hot_days)]
d.index = d.index.tz_localize('UTC').tz_convert('Europe/Paris').tz_localize(None)
h = d.index.hour + d.index.minute/60 + d.index.second/3600
h_bin = np.floor(h*4)/4
G_prof = d['G'].groupby(h_bin).mean().rolling(5, center=True, min_periods=1).mean()
h_noon = G_prof.idxmax()
win = d[(h >= h_noon - 2) & (h <= h_noon + 2)]

gain_win = 100*(win['P_pcm'].sum() - win['P_ref'].sum())/win['P_ref'].sum()
gain_day = 100*(d['P_pcm'].sum() - d['P_ref'].sum())/d['P_ref'].sum()
dT_win = (win['Tc_ref'] - win['Tc_pcm']).mean()
prof = d[['P_ref', 'P_pcm', 'Tc_ref', 'Tc_pcm']].groupby(h_bin).mean()


#%% Figure : measured vs model + residual histogram

df = pd.concat([series_all[m] for m in months_2025])
df = df[df['day']]
r = df['T_model'] - df['T_sensor']

P90_g = r.abs().quantile(0.9)
RMSE_g = np.sqrt((r**2).mean())
lim = [np.floor(min(df['T_sensor'].min(), df['T_model'].min())), np.ceil(max(df['T_sensor'].max(), df['T_model'].max()))]

plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.labelsize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8})

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 6.4), gridspec_kw={'height_ratios': [1.3, 1]})

hb = ax1.hexbin(df['T_sensor'], df['T_model'], gridsize=60, bins='log', cmap='viridis', mincnt=1, linewidths=0)
ax1.plot(lim, lim, 'k--', lw=0.8, label='$y = x$')
ax1.set_xlim(lim)
ax1.set_ylim(lim)
ax1.set_aspect('equal')
ax1.set_xlabel('Measured $T_{back\\ glass}$ [°C]')
ax1.set_ylabel('Modelled $T_{back\\ glass}$ [°C]')
ax1.legend(loc='lower right', frameon=False)
ax1.text(0.03, 0.97, '(a)', transform=ax1.transAxes, va='top', fontweight='bold')
cb = fig.colorbar(hb, ax=ax1, location='top', pad=0.02, fraction=0.05, aspect=30)
cb.set_label('Number of points (log scale)')
cb.ax.tick_params(labelsize=7)

w = np.full(len(r), 1e-3)
ax2.axvspan(-P90_g, P90_g, color='C0', alpha=0.08, lw=0)
ax2.hist(r, bins=np.arange(-15, 20.5, 0.5), weights=w, color='C0', edgecolor='white', linewidth=0.3)
ax2.axvline(-P90_g, color='C3', linestyle='--', lw=0.9, label=f'$\\pm$P90 = {P90_g:.1f} °C')
ax2.axvline(P90_g, color='C3', linestyle='--', lw=0.9)
ax2.axvline(r.mean(), color='k', lw=0.9, label=f'MBE = {r.mean():+.2f} °C')
ax2.plot([], [], ' ', label=f'RMSE = {RMSE_g:.2f} °C')
ax2.set_xlim(-15, 20)
ax2.set_xlabel('$T_{model} - T_{sensor}$ [°C]')
ax2.set_ylabel(r'Number of points ($\times 10^3$)')
ax2.spines[['top', 'right']].set_visible(False)
ax2.grid(axis='y', alpha=0.3)
ax2.legend(loc='upper right', frameon=False)
ax2.text(0.03, 0.97, '(b)', transform=ax2.transAxes, va='top', fontweight='bold')

plt.tight_layout()
plt.savefig('validation_scatter_hist_cigs.png', dpi=600, bbox_inches='tight')
plt.savefig('validation_scatter_hist_cigs.pdf', bbox_inches='tight')
plt.show()


#%% Figures

plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.labelsize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5})


fig, ax = plt.subplots(figsize=(3.5, 3.2))
for c, (name, row) in zip(['C0', 'C2', 'C3', 'C1'], gain_season.iterrows()):
    ax.plot(T_C, row.values, 'o-', color=c, ms=3, lw=1, label=name)
ax.plot(T_C, gain_year.values, 's-', color='k', ms=4, lw=1.8, label='Annual')
ax.axvline(T_opt, color='k', linestyle='--', lw=0.8)
ax.annotate(f'{T_opt:.0f} °C, {G_opt:.2f} %', xy=(T_opt, G_opt), xytext=(5, 5),
            textcoords='offset points', fontsize=7.5)
ax.axhline(0, color='k', lw=0.6)
ax.set_xticks(T_C[::2])
ax.set_xlabel('PCM melting temperature $T_m$ [°C]')
ax.set_ylabel('Relative energy gain [%]')
ax.grid(alpha=0.3)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3)
plt.tight_layout()
plt.savefig('pcm_gain_vs_Tm_cigs.pdf', bbox_inches='tight')
plt.savefig('pcm_gain_vs_Tm_cigs.png', dpi=600, bbox_inches='tight')
plt.show()


"""
============================================================
ATLANTA vs METZ - comparison of annual PCM gain
============================================================
"""


#%% Loading Atlanta data

# Georgia Tech campus, Atlanta

latitude = 33.748547
longitude = -84.391502


# Loads one month of NASA POWER data for Atlanta, interpolated to dt_weather
# Output: index, G [W/m^2], T_amb [K], Wind [m/s], T_sky [K], empty list of removed days
def load_weather_atlanta(month):
    m = weather.loc[months_2025[month], ['ghi', 'dhi', 'temp_air', 'wind_speed']].resample(f'{dt_weather}s').interpolate()
    G  = m['ghi'].to_numpy()
    T_amb = (m['temp_air'] + 273.15).to_numpy()
    Wind = 0.35*m['wind_speed'].to_numpy()       # correction factor on database wind, validated at Metz

    # Same sky model as Metz
    dT_sky = 15
    kd = (m['dhi']/m['ghi']).clip(0, 1).where(m['ghi'] > 200)
    c  = ((kd - 0.2)/0.6).clip(0, 1).ffill().fillna(0.5).to_numpy()
    T_sky = T_amb - dT_sky*(1 - c)
    return m.index, G, T_amb, Wind, T_sky, []


#%% Simulations : annual energy gain vs melting temperature (Atlanta, Metz reused from part 2)

cache_file = 'results_atlanta_cigs.pkl'
n_pcm = 10
sites = {'Atlanta': (load_weather_atlanta, 60)}

# Results cached in a pickle file: delete it to rerun the simulations
if os.path.exists(cache_file):
    res = pd.read_pickle(cache_file)
else:
    # 2025 weather data for Atlanta (internet connection required)
    weather = pvlib.iotools.get_nasa_power(latitude, longitude, '2024-12-31', '2026-01-01',
                                         parameters=['ghi', 'dhi', 'temp_air', 'wind_speed'])[0]
    weather.index = pd.to_datetime(weather.index, utc=True).tz_convert("America/New_York")
    weather = weather.loc['2025']

    res = {}
    n_runs = len(sites)*len(months_2025)*(len(T_m_list) + 1)
    run, t0 = 0, time.time()

    for site, (load_weather, dt_weather) in sites.items():
        dt_h = dt_weather/3600
        E_ref, E_max = {}, {}
        E_pcm = {T: {} for T in T_m_list}

        for month in months_2025:
            index, G, T_amb, Wind, T_sky, bad_days = load_weather(month)
            keep = lambda s: s[~s.index.isin(bad_days)].sum()
            E_max[month] = keep(electrical_energy(T_amb - 273.15, G, index))      # theoretical maximum: T_cell = T_amb

            n = 0
            names = decompose_pcm(n, percentage_particle)
            nb_layers = len(names)
            Temp_hist = Heat_equation_Euler_Implicit(G, T_amb, T_sky, Wind, dt_weather)
            E_ref[month] = keep(electrical_energy(Temp_hist[:, names.index('Cells')] - 273.15, G, index))
            run += 1

            n = n_pcm
            names = decompose_pcm(n, percentage_particle)
            nb_layers = len(names)
            for T_m in T_m_list:
                Temp_hist = Heat_equation_Euler_Implicit(G, T_amb, T_sky, Wind, dt_weather)
                E_pcm[T_m][month] = keep(electrical_energy(Temp_hist[:, names.index('Cells')] - 273.15, G, index))
                run += 1
                print(f'{site} {month} - {100*run/n_runs:.0f} % - remaining ~{(time.time() - t0)/run*(n_runs - run)/60:.0f} min')

        res[site] = {'E_ref': pd.Series(E_ref), 'E_pcm': pd.DataFrame(E_pcm), 'E_max': pd.Series(E_max)}

    pd.to_pickle(res, cache_file)

res['Metz'] = metz_energy


#%% Results

T_C = np.round(T_m_list - 273.15).astype(int)
P_peak = ef_ref*1000*S/1000

gain_year = pd.DataFrame({site: (100*(r['E_pcm'].sum() - r['E_ref'].sum())/r['E_ref'].sum()).values
                          for site, r in res.items()}, index=T_C)
gain_year.index.name = 'T_m [°C]'
T_opt = gain_year.idxmax()

site_summary, gain_month, gain_max_month = {}, {}, {}
for site, r in res.items():
    E_opt = r['E_pcm'].iloc[:, list(T_C).index(T_opt[site])]
    gain_month[site] = 100*(E_opt - r['E_ref'])/r['E_ref']
    gain_max_month[site] = 100*(r['E_max'] - r['E_ref'])/r['E_ref']
    g = 100*(E_opt.sum() - r['E_ref'].sum())/r['E_ref'].sum()
    g_max = 100*(r['E_max'].sum() - r['E_ref'].sum())/r['E_ref'].sum()
    site_summary[site] = {'T_m opt [°C]': T_opt[site],
                      'E_ref [kWh]': r['E_ref'].sum(),
                      'Gain [%]': g,
                      'Gain [kWh]': E_opt.sum() - r['E_ref'].sum(),
                      'Gain [kWh/kWp]': (E_opt.sum() - r['E_ref'].sum())/P_peak,
                      'Theoretical max [%]': g_max,
                      'PCM / max [%]': 100*g/g_max}


#%% Figures

plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.labelsize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5})
colors = {'Metz': 'C1', 'Atlanta': 'C0'}


x = np.arange(len(months_2025))
w = 0.38
fig, ax = plt.subplots(figsize=(7.16, 2.6))
for i, site in enumerate(['Metz', 'Atlanta']):
    pos = x + (i - 0.5)*w
    ax.bar(pos, gain_max_month[site], width=w, fill=False, edgecolor=colors[site], hatch='///', lw=0.8, zorder=2,
           label=f'{site} - theoretical maximum ($T_{{cell}} = T_{{amb}}$)')
    ax.bar(pos, gain_month[site], width=w, color=colors[site], zorder=3,
           label=f'{site} - PCM gain ($T_m$ = {T_opt[site]} °C)')
ax.axhline(0, color='k', lw=0.8, zorder=4)
ax.set_xticks(x, [m.capitalize() for m in months_2025])
ax.set_ylabel('Relative energy gain [%]')
ax.grid(axis='y', alpha=0.3)
ax.set_axisbelow(True)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
plt.tight_layout()
plt.savefig('atlanta_metz_monthly_gain_cigs.pdf', bbox_inches='tight')
plt.savefig('atlanta_metz_monthly_gain_cigs.png', dpi=600, bbox_inches='tight')
plt.show()


"""
============================================================
RESULTS SUMMARY
============================================================
"""

res_metz = pd.DataFrame(results).T
T_opt_metz = summary_Tm['Relative gain [%]'].idxmax()

print('\n' + '='*60)
print('RESULTS SUMMARY')
print('='*60)

print('\n1. Model validation - Metz, CIGS without PCM (daytime, 2025)')
print(f"   RMSE = {RMSE_g:.2f} °C | MBE = {(df['T_model'] - df['T_sensor']).mean():+.2f} °C | P90 |error| = {P90_g:.2f} °C")
print(f"   Days analyzed: {int(res_metz['Days analyzed'].sum())} | days removed: {int(res_metz['Days removed'].sum())}")

print(f'\n2. PCM at Metz ({thickness*100:.0f} cm, {100*percentage_particle:.1f} % nanoparticles, '
      f'k = {nano_particle_thermal_conductivity(percentage_particle):.2f} W/m/K)')
print(f"   Optimal T_m = {T_opt_metz} °C -> annual gain = {summary_Tm.loc[T_opt_metz, 'Relative gain [%]']:.2f} % "
      f"({summary_Tm.loc[T_opt_metz, 'Gain [kWh/kWp]']:.1f} kWh/kWp)")

print(f'\n3. {n_hot} hottest summer days at Metz (T_m = {T_opt_metz} °C)')
print(f'   Peak sun hours ({h_noon - 2:.1f} h - {h_noon + 2:.1f} h): gain = {gain_win:.2f} %, mean cell cooling = {dT_win:.1f} °C')
print(f"   Whole days: gain = {gain_day:.2f} % | max cell cooling (mean profile) = {(prof['Tc_ref'] - prof['Tc_pcm']).max():.1f} °C")

print('\n4. Atlanta vs Metz (at the optimal T_m of each site)\n')
print(pd.DataFrame(site_summary).round(2).to_string())