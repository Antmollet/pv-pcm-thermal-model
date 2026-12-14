"""
ME 8933 Georgia Tech Fall 2026 - MOLLET Antoine and Leluin Alexis

Archived version v0 - first thermal model of the mono-Si module, one day of Metz data (20 June 2025)

Method: explicit Euler. The scheme is only stable with a very small time step,
so each 10 s weather step is split into sub-steps of 0.05 s (200 sub-steps).
The final model replaces it with an implicit Euler scheme (dt = 10 s, tridiagonal solver).

Assumptions: one node per layer, no contact resistance, clear-sky temperature (Swinbank),
wind-dependent convection h(V), no PCM (n = 0)
"""

import pandas as pd
import numpy as np


#%% Simulation parameters

sigma = 5.67e-8      # Stefan-Boltzmann constant [W/m^2/K^4]
S = 2.0              # Surface [m^2]
ef_ref= 0.2          # Reference efficiency
beta= 0.004          # Power temperature coefficient [1/K]

dt = 0.05            # Explicit Euler time step [s]
dt_meteo = 10        # Sensor time step [s]
n_sub = int(dt_meteo/dt)    # sub-steps per sensor step, for stability


#%% Weather data (Metz, one day)

data = pd.read_csv('corrected_irr_jun.csv', parse_dates=['date'], index_col='date')
day='2025-06-20'
data = data.loc[day]

time = data.index
G  = data['GlobalIR'].to_numpy()
T_amb = (data['temp_air'] + 273.15).to_numpy()
Wind=data['WindSpeed'].to_numpy()

T_sky= 0.055*T_amb**1.5     # Swinbank formula, clear sky


#%% Definition of the solar panel
# Layers_panel = {layer: [thickness [m], heat capacity [J/kg/K], density [kg/m^3], conductivity [W/m/K], absorption [%]]}

Layers_panel={}
Layers_panel['Glass']     =[3.2e-3,  500, 3000, 1.8, 4]
Layers_panel['EVA_front'] =[0.45e-3, 2090, 960, 0.35, 0]
Layers_panel['Cells']     =[0.2e-3,  677, 2330, 148, 80]
Layers_panel['EVA_back']  =[0.45e-3, 2090, 960, 0.35, 0]
Layers_panel['Backsheet'] =[0.3e-3,  1250, 1200, 0.2, 0]

# Convection h = 2.8 + a*V [W/m^2/K]
h_conv_front = 2.8+30*Wind
h_conv_back  = 2.8+30*Wind

# Linearised radiation coefficients
epsilon_front, epsilon_back = 0.84, 0.89     # Emissivities: glass / backsheet
T_ref = 300.0                                # Linearisation temperature [K]
h_rad_front = 4*epsilon_front*sigma*T_ref**3
h_rad_back  = 4*epsilon_back*sigma*T_ref**3


#%% PCM characterisation (not active in this version, n = 0)

T_m = 306        # Melting point [K]
Delta_T = 2      # Melting range [K]
L = 200e3        # latent heat [J/kg]
c_l =  2000      # liquid heat capacity [J/kg/K]
c_s =  2000      # solid heat capacity [J/kg/K]
n = 0            # number of PCM nodes
thickness= 0.1   # PCM thickness [m]

# Splits the PCM layer into n nodes. Output: list of layer names, front to back
def decompose_pcm(n):
    for k in range(n):
        e=thickness/n
        Layers_panel['PCM'+str(k)]=[e, 0, 1000, 10, 0]   # cp = 0 here, updated by th_capacity
    return list(Layers_panel.keys())


names = decompose_pcm(n)
nb_layers = len(names)
Temp_layers = {layer: T_amb[0] for layer in names}     # initial state: module at ambient temperature
Temp_hist = np.empty((len(time), nb_layers))

# Effective heat capacity of the PCM [J/kg/K] (apparent heat capacity method)
def c_eff(T):
    if T < T_m-Delta_T/2:
        return c_s
    elif abs(T-T_m) <= Delta_T/2:
        return (c_s+c_l)/2+L/Delta_T
    else:
        return c_l

# Heat capacity of each layer [J/K]
def th_capacity(Temp_layers):
    for k in range(n):
        T = Temp_layers['PCM'+str(k)]
        Layers_panel['PCM'+str(k)][1]=c_eff(T)
    C_layers={}
    for layer in names:
        e, cp, rho, lamda,_ = Layers_panel[layer]
        C_layers[layer] = rho*cp*e*S
    return C_layers


#%% Heat flows: conduction, convection, radiation

# Conduction between two adjacent layers (half-thicknesses, no contact resistance) [W]
def Conduction_Heat_flow (Temp_layers):
    heat_flow={}
    for i in range(len(names)-1):
        e_i, _, _, lamda_i,_ = Layers_panel[names[i]]
        e_j, _, _, lamda_j,_ = Layers_panel[names[i+1]]
        delta_T = Temp_layers[names[i]] - Temp_layers[names[i+1]]
        Req = e_i/(2*lamda_i*S) + e_j/(2*lamda_j*S)
        heat_flow[(names[i], names[i+1])] = delta_T/Req
    return heat_flow

# Flow from an outer layer to the environment (conduction + convection + radiation) [W]
def Boundaries_heat_flow(Temp_layers, layer, h_conv, h_rad, T_rad, T_amb):
    e, _, _, lamda,_ = Layers_panel[layer]
    T_eq = (h_conv*T_amb + h_rad*T_rad)/(h_conv + h_rad)
    Req = e/(2*lamda*S) + 1/((h_conv + h_rad)*S)
    return (Temp_layers[layer] - T_eq)/Req

# All heat flows: between layers, front to air and sky, back to air
def Compute_total_heat_flow(Temp_layers, T_sky, T_amb, h_conv_front, h_conv_back):
    Heat_flow=Conduction_Heat_flow(Temp_layers)
    Heat_flow[('Front', 'ext')] = Boundaries_heat_flow(Temp_layers, names[0],  h_conv_front, h_rad_front, T_sky, T_amb)
    Heat_flow[('Back',  'ext')] = Boundaries_heat_flow(Temp_layers, names[-1], h_conv_back,  h_rad_back,  T_amb, T_amb)
    return Heat_flow


#%% Irradiance

# Absorbed solar flux in each layer [W]; the electrical power produced is removed from the cells
def Compute_Irradiance_flow(G,T_cell):
    Irradiance_flow={}
    ef =ef_ref*(1-beta*(T_cell-298))
    for layer in names:
        q= Layers_panel[layer][-1] * G * S / 100    # absorption given in %
        Irradiance_flow[layer]=q
    Irradiance_flow['Cells']+=-ef*G*S
    return Irradiance_flow


#%% Net heat flow in each layer (right-hand side of the heat equation)

def net_heat_flow(Heat_flow, Irradiance_flow):
    Net_heat_flow={}
    for i in range(nb_layers):
        if i == 0:
            flow_in = -Heat_flow[('Front', 'ext')]
        else:
            flow_in = Heat_flow[(names[i-1], names[i])]

        if i == nb_layers-1:
            flow_out = Heat_flow[('Back', 'ext')]
        else:
            flow_out = Heat_flow[(names[i], names[i+1])]

        Net_heat_flow[names[i]] = flow_in - flow_out +Irradiance_flow[names[i]]
    return Net_heat_flow


#%% Heat equation (explicit Euler)

# Output: Temp_hist, array (time steps x layers) of temperatures [K]
def Heat_equation_Euler_Explicit(G, T_amb, T_sky):
    Temp_hist[0] = [Temp_layers[layer] for layer in names]

    for k in range(len(time)-1):
        Temp_k = dict(zip(names, Temp_hist[k]))

        for _ in range(n_sub):              # sub-steps, weather inputs constant
            Heat_flow=Compute_total_heat_flow(Temp_k, T_sky[k], T_amb[k], h_conv_front[k], h_conv_back[k])
            Irradiance_flow=Compute_Irradiance_flow(G[k],Temp_k['Cells'])
            Net_heat_flow=net_heat_flow(Heat_flow, Irradiance_flow)

            C_layers = th_capacity(Temp_k)
            for layer in names:
                Temp_k[layer] += dt / C_layers[layer] * Net_heat_flow[layer]

        Temp_hist[k+1] = [Temp_k[layer] for layer in names]

    return Temp_hist


#%% Simulation and electrical power

Temp_hist = Heat_equation_Euler_Explicit(G, T_amb, T_sky)
T_table_pandas_degrees = pd.DataFrame(Temp_hist - 273.15, index=time, columns=names)

T_cell = Temp_hist[:, names.index('Cells')]
P_pv = ef_ref*(1 - beta*(T_cell - 298))*G*S