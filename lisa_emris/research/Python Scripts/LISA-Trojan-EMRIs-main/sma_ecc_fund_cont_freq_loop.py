#%%
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 29 13:54:01 2022

@author: vmyhaver
"""

#imports
import numpy as np
import pickle as pkl
from matplotlib import pyplot as plt
from matplotlib import pyplot as plt
from matplotlib import ticker, cm

from pn_emri_ecc_sma_save import main_pn, get_sma_ecc_dot
# from pn_emri_octupole_loops import grav_waves, grav_components, grav_power

sma_ecc_mat = np.zeros((3,3,6))
M_sol = 1.989e33
M_scale = 20.0*M_sol
M1 = 1.0e5*M_sol
M2 = 0.5*M_scale
M3 = 0.5*M_scale

G = 6.67408e-8
C = 3e10
r_g = (G*(M1+M2+M3))/(C**2.0)
    
# Set the v0 and lambda0 values.
lambda_coeff = 0.0

v0_coeffs_by_sep = {30: 1.0785,
                    29: 1.0818,
                    28: 1.0853,
                    27: 1.0892,
                    26: 1.0934,
                    25: 1.0980,
                    24: 1.1031,
                    23: 1.1088,
                    22: 1.1152,
                    21: 1.1223,
                    20: 1.1304,
                    19: 1.1397,
                    18: 1.1504,
                    17: 1.1623,
                    16: 1.1779,
                    15: 1.1958,
                    14: 1.2180}

v_id = 0
seps = np.arange(30, 13, -1) #np.arange(30, 14, -1) # TODO: run for 14 sep, not included in loop currently
tfi = []
sep_freq_array = []
sep_amp_array = []
for r0 in seps:
    
    v0 = v0_coeffs_by_sep[r0]

    print("r0: ", r0, " v0: ", v0, " lambda_0: ", lambda_coeff)
    
    # time, sm_axis, sma_slope, rad_eccen, rad_slope, phi_eccen, phi_slope, position, vel, adjusted_time, Torb, h_total, h_quad, h_oct, h_curr = main_pn(r0, v0, M2, M3, lambda_coeff)

    # print("=====GW FREQ AMP CALC===========")

    # Create fft plots for fund (power vs freq) for each radius.
    # adjusted_n = len(adjusted_time)
    #calculate frequency
    # n = len(time)
    # f = np.array([0.0] * (adjusted_n))
    # df = 1/(time[-1])
    # for n_id in range(adjusted_n):
    #   f[n_id] = float(n_id) * df

    # # interpolate
    # equal_step_time = np.linspace(time[0], time[-1], adjusted_n) 

    # title = f"Trojan Gravitational Wave Amplitude sep={r0}*r_g"
    # # title, adjusted_time, adjusted_n, view_incl, f, equal_step_time, h_total, h_quad, h_oct, h_curr 
    # freq, amp_quad = grav_power(title, adjusted_time, adjusted_n, 0, f, equal_step_time, h_total, h_quad, h_oct, h_curr)

    # adjusted_n, freq, amp_quad = main_pn(r0, v0, M2, M3, lambda_coeff) # , sm_axis, sma_slope, rad_eccen, rad_slope, phi_eccen, phi_slope

    # sm_axis_list, eccen_list, phi_eccen_list = main_pn(r0, v0, M2, M3, lambda_coeff)

    with open(f'contour_data/{r0}_fund_troj_sma.pkl', 'rb') as f:
        sm_axis_list = pkl.load(f)
    
    # Convert sma to r_g values.
    sm_axis_list = [sma / r_g for sma in sm_axis_list]

    with open(f'contour_data/{r0}_fund_troj_ecc.pkl', 'rb') as f:
        eccen_list = pkl.load(f)

    with open(f'contour_data/{r0}_fund_troj_phi_ecc.pkl', 'rb') as f:
        phi_eccen_list = pkl.load(f)

    with open(f'contour_data/time_troj100_fund_{int(v0*10000)}_{r0}.pkl', 'rb') as f:
        time = pkl.load(f)[:len(sm_axis_list)]
    
    with open(f'contour_data/orbits_list_troj100_fund_{int(v0*10000)}_{r0}.pkl', 'rb') as f:
        orbits_list = pkl.load(f)[:len(sm_axis_list)]
    
    phases = orbits_list #[t/orbits_list[0] for t in time]
    # x_fit = np.linspace(min(phases), max(phases), 100)


    # with open(f'{r0}_fund_troj_phases.pkl', 'rb') as f:
    #     phases = pkl.load(f)

    # print(phases)

    # # Handle the initial parameter guesses for the get_sma_ecc_dot function and call.
    # # Updated to use params that work with the time array. Had to divide d by 500.
    # # confirm order of params going in are correct
    # # Time array is in seconds.
    # if r0 == 30:
    #     sma_p0 = [-4.12605729e-05,  3.00018771e+01, -1.13381944e-02,  2.41347291e-01/500, 1.92833544e-01] #[-4.00940575e-05, 2.99923823e+01, -6.92894210e-06, 2.47829801e-01, 2.36638153e-01] # [-5e-7, 4.42573222e+11, 0.0035/2, 4.8e-1, 1]
    #     ecc_p0 = [-9.48926677e-07, 1.26803612e-04, 2.62070424e-05, 4.82314096e-01/500, 1.97158132e+00]
    #     phi_ecc_p0 = [5.34056072e-08, 6.97021884e-04, -4.48864786e-04, 4.81797939e-01/500, 2.11358156e+00]

    #     # sma_p0 = [-4.12605729e-05,  3.00018771e+01, -1.13381944e-02,  2.41347291e-01, 1.92833544e-01] #[-4.00940575e-05, 2.99923823e+01, -6.92894210e-06, 2.47829801e-01, 2.36638153e-01] # [-5e-7, 4.42573222e+11, 0.0035/2, 4.8e-1, 1]
    #     # ecc_p0 = [-9.48926677e-07, 1.26803612e-04, 2.62070424e-05, 4.82314096e-01, 1.97158132e+00]
    #     # phi_ecc_p0 = [5.34056072e-08, 6.97021884e-04, -4.48864786e-04, 4.81797939e-01, 2.11358156e+00]
    # if r0 == 15:
    #     with open(f'contour_data/{int(r0)+1}_fund_troj_sma_params_test.pkl', 'rb') as f:
    #         sma_p0 = pkl.load(f)
    #         sma_p0[2] = sma_p0[2] * 2
    #         sma_p0[3] = sma_p0[3] * 4/3
    #         print("16 sep sma p0: ", sma_p0)
    #     with open(f'contour_data/{int(r0)+1}_fund_troj_ecc_params_test.pkl', 'rb') as f:
    #         ecc_p0 = pkl.load(f)
    #     with open(f'contour_data/{int(r0)+1}_fund_troj_phi_ecc_params_test.pkl', 'rb') as f:
    #         phi_ecc_p0 = pkl.load(f)
    # else:
    #     sma_p0 = sma_params
    #     ecc_p0 = ecc_params
    #     phi_ecc_p0 = phi_params

    # sma_params, sma_fit, ecc_params, rad_fit, phi_params, phi_fit = get_sma_ecc_dot(r0, time, sm_axis_list, eccen_list, phi_eccen_list, sma_p0, ecc_p0, phi_ecc_p0)
    
    with open(f'contour_data/{int(r0)}_fund_troj_sma_params_test.pkl', 'rb') as f:
        sma_params = pkl.load(f)
    with open(f'contour_data/{int(r0)}_fund_troj_sma_fit_test.pkl', 'rb') as f:
        sma_fit = pkl.load(f)

    print("true fit params: ", sma_params)

    with open(f'contour_data/{int(r0)}_fund_troj_ecc_params_test.pkl', 'rb') as f:
        ecc_params = pkl.load(f)
    with open(f'contour_data/{int(r0)}_fund_troj_ecc_fit_test.pkl', 'rb') as f:
        rad_fit = pkl.load(f)

    with open(f'contour_data/{int(r0)}_fund_troj_phi_ecc_params_test.pkl', 'rb') as f:
        phi_params = pkl.load(f)
    with open(f'contour_data/{int(r0)}_fund_troj_phi_ecc_fit_test.pkl', 'rb') as f:
        phi_fit = pkl.load(f)
    
    sm_axis = sma_params[1]
    sma_slope = sma_params[0]
    rad_eccen = ecc_params[1]
    rad_slope = ecc_params[0]
    phi_eccen = phi_params[1]
    phi_slope = phi_params[0]

    print("sep = ", r0, " sma/ecc/phi_ecc info: ", sm_axis, sma_slope, rad_eccen, rad_slope, phi_eccen, phi_slope)

    x_fit = np.linspace(min(time), max(time), 100)

    # plt.plot(time, sm_axis_list)
    # plt.plot(x_fit, sma_fit, label='fit')
    # plt.xlabel('Time (s)')
    # plt.ylabel('Semi-Major Axis')
    # plt.legend()
    # # plt.show()
    # plt.savefig(f'fit_params/test_{r0}_fund_troj_sma.png')
    # plt.close()

    # plt.plot(time, eccen_list)
    # plt.plot(x_fit, rad_fit, label='fit')
    # plt.xlabel('Time (s)')
    # plt.ylabel('Eccentricity')
    # plt.legend()
    # # plt.show()
    # plt.savefig(f'fit_params/test_{r0}_fund_troj_ecc.png')
    # plt.close()

    # plt.plot(time, phi_eccen_list)
    # plt.plot(x_fit, phi_fit, label='fit')
    # plt.xlabel('Time (s)')
    # plt.ylabel('Phi Eccentricity')
    # plt.legend()
    # # plt.show()
    # plt.savefig(f'fit_params/test_{r0}_fund_troj_phi.png')
    # plt.close()

    # Caclulate time from inspiral. Time to merger: subtract final value from all tfi array
    # This is the time from 30 -> 29, 29 -> 28, etc
    r0_step = -1
    if len(tfi) == 0:
        tfi.append(r0_step / sma_slope)
    else:
        tfi.append((r0_step / sma_slope) + tfi[-1])

    with open(f'contour_data/{int(r0)}_fund_troj_tfi.pkl', 'wb') as f:
        pkl.dump(tfi, f)

    # with open(f'contour_data/{int(r0)}_fund_troj_tfi.pkl', 'rb') as f:
    #     tfi = pkl.load(f)
    
    print(f'{int(r0)} tfi array: {tfi} \n')

    with open(f'contour_data/{r0}_fund_troj_adjusted_n.pkl', 'rb') as f:
        adjusted_n = pkl.load(f)

    with open(f'contour_data/{r0}_fund_troj_freq.pkl', 'rb') as f:
        freq = pkl.load(f)

    with open(f'contour_data/{r0}_fund_troj_amp_quad.pkl', 'rb') as f:
        amp_quad = pkl.load(f)

    # plt.figure(0)
    # #plot GW total libration frequency
    # # plt.plot(np.real(fft_total), amp_total)
    # plt.loglog(freq[:int(adjusted_n/2)], amp_quad[:int(adjusted_n/2)])
    # plt.title(f"Trojan Gravitational Wave Amplitude sep={r0}*r_g")
    # plt.xlim(10e-4, 10e-3)
    # plt.ylabel('Strain') #uAmplitude nits?
    # plt.xlabel('Frequency (Hz)')
    # # plt.show()
    # plt.savefig(f'contour_data/freq_amp_troj100_fund_{r0}_fig_full.png')

    # contour 2d array x = radius, y = freq
    sep_freq_array.append(freq)
    sep_amp_array.append(amp_quad)

max_amp_array = [max(amps) for amps in sep_amp_array]

# adjust lengths of arrays to match.
seps = np.array([np.array([sep] * 9000) for sep in seps])

# Update the tfi array. Changing the array to be time until merger.
tfi = tfi - tfi[-1]

tfi_array = np.array([np.array([abs(t / 3.154e7)] * 9000) for t in tfi]) # converted to years. 3.154e7
sep_freq_array = np.array([freq_array[:9000] for freq_array in sep_freq_array])
sep_amp_array = np.array([amp_array[:9000] for amp_array in sep_amp_array])

# with open(f'contour_data/{int(r0)}_fund_troj_seps.pkl', 'wb') as f:
#     pkl.dump(seps, f)
# with open(f'contour_data/{int(r0)}_fund_troj_tfi_array.pkl', 'wb') as f:
#     pkl.dump(tfi_array, f)
# with open(f'contour_data/{int(r0)}_fund_troj_sep_freq_array.pkl', 'wb') as f:
#     pkl.dump(sep_freq_array, f)
# with open(f'contour_data/{int(r0)}_fund_troj_sep_amp_array.pkl', 'wb') as f:
#     pkl.dump(sep_amp_array, f)

# print('tfi_arrays: ', tfi_array)
# with open(f'contour_data/{int(r0)}_fund_troj_seps.pkl', 'rb') as f:
#     seps = pkl.load(f)
# with open(f'contour_data/{int(r0)}_fund_troj_tfi_array.pkl', 'rb') as f:
#     tfi_array = pkl.load(f)
# with open(f'contour_data/{int(r0)}_fund_troj_sep_freq_array.pkl', 'rb') as f:
#     sep_freq_array = pkl.load(f)
# with open(f'contour_data/{int(r0)}_fund_troj_sep_amp_array.pkl', 'rb') as f:
#     sep_amp_array = pkl.load(f)

# print("shape sep: ", seps.shape)
# print("shape dt_da: ", tfi_array.shape)
# print("shape freq: ", sep_freq_array.shape)
# print("shape amp: ", sep_amp_array.shape)

# Create contour plot for sep_freq_array.
print('begin plotting')    
plt.contourf(seps, sep_freq_array, np.array(sep_amp_array), locator=ticker.LogLocator(), cmap=cm.PuBu_r)
cbar = plt.colorbar()
cbar.set_label('Amplitude (Au)')
plt.ylim([0,0.01])
plt.title('Gravitational Wave Amplitude')
plt.gca().invert_xaxis()
plt.ylabel('Frequency (Hz)') #units?
plt.xlabel('Separation (r_g)')
# plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
# plt.show()
plt.savefig('contour_data/fund_troj_sep_contour_full.png')
plt.close()


# Create contour plot for dt_da_array.
# Define contour levels: only from 1e-21 to 1e-17
levels = np.logspace(-21, -17, 10)
contour = plt.contourf(tfi_array, sep_freq_array, np.array(sep_amp_array), locator=ticker.LogLocator(), levels=levels, cmap=cm.PuBu_r)
cbar = plt.colorbar(contour, ticks=levels)
cbar.ax.set_yticklabels([f'{tick:.0e}' for tick in levels]) 
# cbar.update_normal(contour)
# cbar.set_ticks([1e-21, 1e-20, 1e-19, 1e-18, 1e-17])
# contour.set_clim(1e-21, 1e-17)
cbar.set_label('Amplitude (Au)')
plt.ylim([0,0.01])
# plt.title('Gravitational Wave Amplitude')
# plt.([1e-21, 1e-17])
plt.gca().invert_xaxis()
plt.ylabel('Frequency (Hz)') #units?
plt.xlabel('Time to Merger (yrs)')
# plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
# plt.show()
plt.savefig('contour_data/fund_troj_contour_final.png')
plt.close()

# # Create contour plot for dt_da_array.
# # Define contour levels: only from 1e-21 to 1e-17
# fig, ax = plt.subplots()

# levels = np.logspace(-21, -17, 10)
# contour = ax.contourf(tfi_array, sep_freq_array, np.array(sep_amp_array), locator=ticker.LogLocator(), levels=levels, cmap=cm.PuBu_r)
# cbar = fig.colorbar(contour, ticks=levels)
# cbar.ax.set_yticklabels([f'{tick:.0e}' for tick in levels]) 
# # cbar.update_normal(contour)
# # cbar.set_ticks([1e-21, 1e-20, 1e-19, 1e-18, 1e-17])
# # contour.set_clim(1e-21, 1e-17)
# cbar.set_label('Amplitude (Au)')
# ax.set_ylim([0,0.01])
# # ax.set_title('Gravitational Wave Amplitude')
# # plt.([1e-21, 1e-17])
# fig.gca().invert_xaxis()

# # Set the limits explicitly
# ax.set_xlim(tfi_array.max(), tfi_array.min())
# # Set tick marks including the exact limits
# ticks = np.linspace(tfi_array.max(), tfi_array.min(), num=6)  # or manually: [x.min(), ..., x.max()]
# ax.set_xticks(ticks)

# ax.set_ylabel('Frequency (Hz)') #units?
# ax.set_xlabel('Time to Merger (yrs)')
# # plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
# # plt.show()
# plt.savefig('contour_data/fund_troj_contour_final.png')
# plt.close()

# TODO: run all of this for ecc = 0.1
    # currently running ecc = 0.1 on vacc (100 orbits --> should I do 100 or 200?)
        # try both 100 and 200 orbits
    # need to set up long run w/ checks displayed throughout run

# replace seps array w/ time to merger array
# "seps" array will be repeated time to merger value at each seps (similar to current seps w/ repeated sep value)
# time it takes from 30 -> 29, etc.
    # know this because we have a_dot
    # dt_da = total_time / a_dot (200 / 0.1)--> 2000 orbital phases to get from 30 - 29, repeat process
    # add all the sep dt_da's up --> total time (x axis in plot will be t_total -> 0, time to merger)
# want how much time at each sep
# have a_dot
# delta_t = delta_a / a_dot
    # delta_a = total_time = 1*r_g
    # x-axis = time --> backwards (time to merger)
    # for each time, what is value of a0 at that time (r_g)
    # interp fft at each of these times

# TODO:
# (low priority): read waveform, take just 50 first orbits to run fft to get freq
# Peters & Mathews plots under old_plots --> 2 body, leaving out 1PN terms
    # replot using initial ecc = 0.9