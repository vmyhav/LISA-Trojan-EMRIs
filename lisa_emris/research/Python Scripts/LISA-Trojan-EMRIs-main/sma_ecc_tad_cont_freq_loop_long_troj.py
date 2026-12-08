#%%
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 29 13:54:01 2022

@author: vmyhaver
"""

#imports
import time
import numpy as np
import pickle as pkl
from matplotlib import pyplot as plt
from matplotlib import pyplot as plt
from matplotlib import ticker, cm
import math

from pn_emri_troj_state_save_long_troj import main_pn as state_main_pn, adaptiveRKF45
from pn_emri_ecc_sma_save_long_troj import main_pn as sma_main_pn
from pn_emri_ecc_sma_save import main_pn, get_sma_ecc_dot
# from pn_emri_octupole_loops import grav_waves, grav_components, grav_power

# sma_ecc_mat = np.zeros((3,3,6))
M_sol = 1.989e33
M_scale = 20.0*M_sol
M1 = 1.0e5*M_sol
M2 = 0.5*M_scale
M3 = 0.5*M_scale
MASS = np.array([M1, M2, M3])

G = 6.67408e-8
C = 3e10
r_g = (G*(M1+M2+M3))/(C**2.0)
    
# Set the v0 and lambda0 values.
l0 = 0.1
r0 = 30
v0 = 1.0785

#declare time variables
t_0 = 0
t_g = (G*(MASS[0]+MASS[1]+MASS[2]))/(C**3.0)
init_tfinal = 5e5
t_final = init_tfinal #5e5 #3e3 #5e5 #2.5e3 #5e5 #1.55e4 #1e5 #5 #3.75e4 #5.0*1e6 #5.0*1e5 #5.0*1e6 #2.0*1e2
timestep = 0.5*3.6e3 #0.25 #25.0*t_g
target_orbits = 200.1 #23.6 #600.0 #10.0 #750.0

#declare state variables
n = 10000*int((t_final - t_0) / timestep) #number of total steps #0000
t = np.zeros(n+1) #time array
y = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #position/momentum of all bodies
dy = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #deriv pos/momentum of all bodies

#calculate initial inner binary sm_axis, eccen, and radius
#r_g = (G*(MASS[0]+MASS[1]+MASS[2]))/(C**2.0)
#a0_in = 0.44*3.086*1e18 #160.0*r_g #100.0*r_g #85.0 and above: times surpass t_final (had to adjust integrate to use times[-1] as t_final)
#e0_in = 0.8
#r0_in = a0_in*(1.0+e0_in) #apocenter
r_g = (G*(M1+M2+M3))/(C**2.0) #r_g different than sw
a0 = r0*r_g #1.56e13 #50.0*r_g #a0_coeff*r_g #1.56e13 #a0_coeff*r_g #150 #1.56e13 #50

print(f'a0 = {r0} * r_g = {a0}')

P0 = math.sqrt((a0**3.0)*(4.0 * math.pi**2.0)/ (G * (M1 + M2 + M3))) # Kepler's law
v0 = v0*(2.0*math.pi*a0)/P0 #2.917e9 #1.055* #v0_coeff*

# #display initial radius in
# #print('r0_in', r0_in)

# #calculate initial outer orbit sm_axis, eccen, and radius
# #a0_out = 4.43*3.086*1e18
# #e0_out = 0.5
# #r0_out = a0_out*(1.0+e0_out)

# #display initial radius out
# #print('r0_out', r0_out)

# #3 body -- initial radii
# #r1_0 = (M2/(M1+M2))*r0_in
# #r2_0 = (M1/(M1+M2))*r0_in
# #r3_0 = ((M1+M2)/(M1+M2+M3))*r0_out

# #calculate radius of center of mass
# #r_cm_0 = M3/(M1+M2+M3)*r0_out

#set angles for M2 and M3
lambda20 = 0.0
lambda30 = (math.pi/3.0)

# # #horseshoe orbits
# lambda2 = 0.01 #normally 0
# lambda3 = (math.pi/3.0) - 0.01 #normally pi/3
#same mass breaks at 0.015
#2x mass breaks at 0.052
#3x mass breaks at 0.065
#5x M2 = breaks at 0.1

# a2_0 = a0 * 1.01
# a3_0 = a0 * 0.99

# #tadpole orbits
# #lambda2 = 0.1 #normally 0
# #lambda3 = (math.pi/3.0) - 0.1 #normally pi/3 
# #all M2 = breaks at 0.48 (max 0.47)

lambda2 = l0
lambda3 = (math.pi/3.0) - l0

a2_0 = a0
a3_0 = a0

# #circular orbit
# #lambda2 = 0
# #lambda3 = (math.pi/3.0)

# # 3 body -- initial positions
# #adjust initial positions to center of mass
# #x1_0 = np.array([r1_0-r_cm_0, 0, 0])
# #x2_0 = np.array([-r2_0-r_cm_0, 0, 0])
# #x3_0 = np.array([r3_0, 0, 0])
# x1_0 = np.array([0,1,0])
# x2_0 = np.array([np.sqrt(3.0)/2.0,0.5,0]) # np.array([(a2_0) * math.cos(lambda2), (a2_0) * math.sin(lambda2), 0]) #(cm) ###np.array([6.9e12,0,0]) #mercury initial position.
# x3_0 = np.array([0,0,0]) # np.array([(a3_0) * math.cos(lambda3), (a3_0) * math.sin(lambda3), 0]) ###np.array([8.19e13,0,0]) #jupiter initial position.
# x1_0 = -(x2_0*M2 + x3_0*M3)/M1

x1_0 = np.array([0,0,0])
x2_0 = np.array([(a2_0) * math.cos(lambda2), (a2_0) * math.sin(lambda2), 0]) #(cm) ###np.array([6.9e12,0,0]) #mercury initial position.
x3_0 = np.array([(a3_0) * math.cos(lambda3), (a3_0) * math.sin(lambda3), 0]) ###np.array([8.19e13,0,0]) #jupiter initial position.
x1_0 = -(x2_0*M2 + x3_0*M3)/M1

# #set new center mass adjusted positions as state variables
y[0][0] = x1_0
y[0][1] = x2_0
y[0][2] = x3_0

#calculate center of mass pos to confirm = 0
center_mass_pos = (MASS[0]*x1_0 + MASS[1]*x2_0 + MASS[2]*x3_0)/(MASS[0]+MASS[1]+MASS[2])
# print('center of mass pos (1): ', center_mass_pos)


# # 3 body -- initial velocity/momentum
# #v1_0 = 0.45*(M2/(M1+M2))*math.sqrt((G*(M1+M2))/(r0_in)) #multiply by some constant -- changing 1.0 #1.0004* for e0=0
# #v2_0 = (M1/M2)*(v1_0)
# #v3_0 = 0.709*((M1+M2)/(M1+M2+M3))*math.sqrt((G*(M1+M2+M3))/(r0_out)) #multiply by some constant -- changing 1.0

# ##calculate velocity of center of mass
# #v_cm_0 = (M3/(M1+M2))*v3_0

# #set initial inclination (80 degrees total, 40 each direc)
# #i0 = 40.0 *(math.pi/180.0)

# #adjust initial velocities to center of mass
# #vel1_0 = np.array([0, (v1_0 - v_cm_0)*math.cos(i0), (-v1_0 - v_cm_0)*math.sin(i0)]) ## introduce inclination y coord: *cos(80 degrees), z coord: *sin(80 degrees) -- do to all velocities??
# #vel2_0 = np.array([0, (-v2_0 - v_cm_0)*math.cos(i0), (v2_0 - v_cm_0)*math.sin(i0)]) 
# #vel3_0 = np.array([0, v3_0*math.cos(i0), v3_0*math.sin(i0)])

# #p1_0 = np.array([0, (v1_0 - v_cm_0), 0])
# #p2_0 = np.array([0, (-v2_0 - v_cm_0), 0])
# #p3_0 = np.array([0, v3_0, 0])


#use lambda 2 and 3 here as well

vel1_0 = np.array([0,0,0]) #np.array([0, -1.307e3, 0]) #cm/s #2.9979245800 (3e10)
vel2_0 = np.array([-(v0) * math.sin(lambda20), (v0) * math.cos(lambda20), 0])
vel3_0 = np.array([-(v0) * math.sin(lambda30), (v0) * math.cos(lambda30), 0])
#(v1_0*M1 + v2_0*M2 + v3_0*M3)/(M1+M2+M3) = cm_velocity (want = 0, set v1_0 = (-v2_0*M2 - v3_0*M3)/M1)
#same as position
vel1_0 = -(vel2_0*MASS[1] + vel3_0*MASS[2])/MASS[0]

#calculate center of mass vel to confirm = 0
center_mass_vel = (MASS[0]*vel1_0 + MASS[1]*vel2_0 + MASS[2]*vel3_0)/(MASS[0]+MASS[1]+MASS[2])
# print('center of mass vel (1): ', center_mass_vel)
#print('center of mass vel:', center_mass_vel)

#convert velocity to momentum
#set new adjusted momentum as state variables
y[0][3] = vel1_0*MASS[0]
y[0][4] = vel2_0*MASS[1]
y[0][5] = vel3_0*MASS[2]

seps = np.arange(30, 13, -1)

for r0 in seps:

    new_r0 = r0
    save_state = True

    while new_r0 > r0 - 1:

        # constants
        start_time = time.time()

        time_array, y, dy, stepsizes, n, total_orbits, orbits_list = adaptiveRKF45(t,t_final,y,dy,n,timestep,target_orbits) #state_main_pn(r0, v0, M2, M3, l0)

        if save_state:

            print(f"Saving data for r0 = {r0}. Current new_r0 = {new_r0}.")

            # save first 200 orbits of data to pickle files
            with open(f'time_troj200_tad01_{r0}.pkl', 'wb') as f:
                pkl.dump(time_array, f)

            with open(f'y_troj200_tad01_{r0}.pkl', 'wb') as f:
                pkl.dump(y, f)
                
            with open(f'dy_troj200_tad01_{r0}.pkl', 'wb') as f:
                pkl.dump(dy, f)
                
            with open(f'stepsizes_troj200_tad01_{r0}.pkl', 'wb') as f:
                pkl.dump(stepsizes, f)

            with open(f'n_troj200_tad01_{r0}.pkl', 'wb') as f:
                pkl.dump(n, f)

            with open(f'total_orbits_troj200_tad01_{r0}.pkl', 'wb') as f:
                pkl.dump(total_orbits, f)
                
            with open(f'orbits_list_troj200_tad01_{r0}.pkl', 'wb') as f:
                pkl.dump(orbits_list, f)

        # sm_axis_list, eccen_list, phi_eccen_list
        sm_axis_list, eccen_list = sma_main_pn(new_r0, time_array, y, dy, stepsizes, n, total_orbits, orbits_list)

        time_array = time_array[:len(sm_axis_list)]
        # phases = [t/orbits_list[0] for t in time_array]
        # x_fit = np.linspace(min(time_array), max(time_array), 100)
        # # print(phases)

        # # Handle the initial parameter guesses for the get_sma_ecc_dot function and call.
        # # Updated to use params that work with the time array. Had to divide d by 500.
        # # confirm order of params going in are correct
        # # Time array is in seconds.
        # if r0 == 30:
        #     sma_p0 = [-4.12605729e-05,  3.00018771e+01, -1.13381944e-02,  2.41347291e-01/500, 1.92833544e-01] #[-4.00940575e-05, 2.99923823e+01, -6.92894210e-06, 2.47829801e-01, 2.36638153e-01] # [-5e-7, 4.42573222e+11, 0.0035/2, 4.8e-1, 1]
        #     # ecc_p0 = [-9.48926677e-07, 1.26803612e-04, 2.62070424e-05, 4.82314096e-01/500, 1.97158132e+00]
        #     # phi_ecc_p0 = [5.34056072e-08, 6.97021884e-04, -4.48864786e-04, 4.81797939e-01/500, 2.11358156e+00]

        #     # sma_p0 = [-4.12605729e-05,  3.00018771e+01, -1.13381944e-02,  2.41347291e-01, 1.92833544e-01] #[-4.00940575e-05, 2.99923823e+01, -6.92894210e-06, 2.47829801e-01, 2.36638153e-01] # [-5e-7, 4.42573222e+11, 0.0035/2, 4.8e-1, 1]
        #     # ecc_p0 = [-9.48926677e-07, 1.26803612e-04, 2.62070424e-05, 4.82314096e-01, 1.97158132e+00]
        #     # phi_ecc_p0 = [5.34056072e-08, 6.97021884e-04, -4.48864786e-04, 4.81797939e-01, 2.11358156e+00]
        # else:
        #     sma_p0 = sma_params
        #     # ecc_p0 = ecc_params
        #     # phi_ecc_p0 = phi_params

        # # sma_params, sma_fit, ecc_params, rad_fit, phi_params, phi_fit
        # sma_params, sma_fit = get_sma_ecc_dot(r0, time_array, sm_axis_list, sma_p0) #, eccen_list, phi_eccen_list, sma_p0, ecc_p0, phi_ecc_p0)
        
        # with open(f'contour_data/{int(r0)}_tad01_troj_sma_params.pkl', 'wb') as f:
        #     # sma_params = pkl.load(f)
        #     pkl.dump(sma_params, f)
        # with open(f'contour_data/{int(r0)}_tad01_troj_sma_fit.pkl', 'wb') as f:
        #     # sma_fit = pkl.load(f)
        #     pkl.dump(sma_fit, f)
        
        # sma_slope = sma_params[0]
        # sm_axis = sma_params[1]

        # print("sep = ", r0, " sma, sma_slope, sma_slope/r_g: ", sm_axis) # , sma_slope, sma_slope / r_g) #, rad_eccen, rad_slope, phi_eccen, phi_slope)

        if save_state:
            
            with open(f'contour_data/{int(r0)}_tad01_troj_sma.pkl', 'wb') as f:
                pkl.dump(sm_axis_list, f)

            with open(f'contour_data/{int(r0)}_tad01_troj_ecc.pkl', 'wb') as f:
                pkl.dump(eccen_list, f)

            # with open(f'contour_data/{int(r0)}_tad01_troj_phi_ecc.pkl', 'wb') as f:
            #     pkl.dump(phi_eccen_list, f)
            
            save_state = False
        
            plt.plot(time_array, sm_axis_list)
            # plt.plot(x_fit, sma_fit, label='fit')
            plt.xlabel('Time (s)')
            plt.ylabel('Semi-Major Axis')
            plt.legend()
            # plt.show()
            plt.savefig(f'fit_params/{r0}_tad01_troj_sma.png')
            plt.close()


        end_time = time.time()

        elapsed_time = end_time - start_time
        print(f"pn emri troj 200 orbits took {elapsed_time:.2f} seconds from {sm_axis_list[0] / r_g} to {sm_axis_list[-1] / r_g}.") 

        # Get the new input params.
        new_r0 = sm_axis_list[-1] / r_g # (sma_slope / r_g)
        y0 = y[-1]
        dy0 = dy[-1]
        t0 = t[-1]
        t_final = t[-1] + init_tfinal

        a0 = new_r0*r_g #1.56e13 #50.0*r_g #a0_coeff*r_g #1.56e13 #a0_coeff*r_g #150 #1.56e13 #50
        print(f'a0 = {new_r0} * r_g = {a0}')

        # Declare state variables.
        n = 10000*int((t_final - t0) / timestep) #number of total steps #0000
        t = np.zeros(n+1) #time array
        y = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #position/momentum of all bodies
        dy = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #deriv pos/momentum of all bodies

        # Set the new init state params.
        y[0] = y0
        dy[0] = dy0
        t[0] = t0

        # TODO: add in radial ecc and go back to just doing what I was before
        # --> fine that it's jumping around since we're just picking back up where the curve left off












# v0_coeffs_by_sep = {30: 1.0785,
#                     29: 1.0818,
#                     28: 1.0853,
#                     27: 1.0892,
#                     26: 1.0934,
#                     25: 1.0980,
#                     24: 1.1031,
#                     23: 1.1088,
#                     22: 1.1152,
#                     21: 1.1223,
#                     20: 1.1304,
#                     19: 1.1397,
#                     18: 1.1504,
#                     17: 1.1623,
#                     16: 1.1779,
#                     15: 1.1958,
#                     14: 1.2180}

# v_id = 0
# seps = np.arange(30, 13, -1) # TODO: run for 14 sep, not included in loop currently
# vels = []
# lambdas = []
# tfi = []
# sep_freq_array = []
# sep_amp_array = []
# for r0 in seps:

#     # should be total of 7 runs --> r0 w/ ranges of v0 and l0
#     for v0 in range(0.1): #vels: check vel and then delta = 0.01 around that vel
#         for l0 in lambdas: # lambda guess and then delta = 0.01 around lambda
    
#     # v0 = v0_coeffs_by_sep[r0]

#             print("r0: ", r0, " v0: ", v0, " lambda_0: ", lambda_coeff)
    
#             # time, sm_axis, sma_slope, rad_eccen, rad_slope, phi_eccen, phi_slope, position, vel, adjusted_time, Torb, h_total, h_quad, h_oct, h_curr = main_pn(r0, v0, M2, M3, lambda_coeff)

#             # print("=====GW FREQ AMP CALC===========")

#             # # Create fft plots for fund (power vs freq) for each radius.
#             # adjusted_n = len(adjusted_time)
#             # # calculate frequency
#             # n = len(time)
#             # f = np.array([0.0] * (adjusted_n))
#             # df = 1/(time[-1])
#             # for n_id in range(adjusted_n):
#             #   f[n_id] = float(n_id) * df

#             # # interpolate
#             # equal_step_time = np.linspace(time[0], time[-1], adjusted_n) 

#             # title = f"Trojan Gravitational Wave Amplitude sep={r0}*r_g"
#             # # title, adjusted_time, adjusted_n, view_incl, f, equal_step_time, h_total, h_quad, h_oct, h_curr 
#             # freq, amp_quad = grav_power(title, adjusted_time, adjusted_n, 0, f, equal_step_time, h_total, h_quad, h_oct, h_curr)

#             adjusted_n, freq, amp_quad = main_pn(r0, v0, M2, M3, l0) # , sm_axis, sma_slope, rad_eccen, rad_slope, phi_eccen, phi_slope








#     # sm_axis_list, eccen_list, phi_eccen_list = main_pn(r0, v0, M2, M3, lambda_coeff)

#     with open(f'contour_data/{r0}_fund_troj_sma.pkl', 'rb') as f:
#         sm_axis_list = pkl.load(f)
    
#     # Convert sma to r_g values.
#     sm_axis_list = [sma / r_g for sma in sm_axis_list]

#     with open(f'contour_data/{r0}_fund_troj_ecc.pkl', 'rb') as f:
#         eccen_list = pkl.load(f)

#     with open(f'contour_data/{r0}_fund_troj_phi_ecc.pkl', 'rb') as f:
#         phi_eccen_list = pkl.load(f)

#     with open(f'contour_data/time_troj100_fund_{int(v0*10000)}_{r0}.pkl', 'rb') as f:
#         time = pkl.load(f)[:len(sm_axis_list)]
    
#     with open(f'contour_data/orbits_list_troj100_fund_{int(v0*10000)}_{r0}.pkl', 'rb') as f:
#         orbits_list = pkl.load(f)[:len(sm_axis_list)]
    
#     phases = orbits_list #[t/orbits_list[0] for t in time]
#     # x_fit = np.linspace(min(phases), max(phases), 100)
#     x_fit = np.linspace(min(time), max(time), 100)


#     # with open(f'{r0}_fund_troj_phases.pkl', 'rb') as f:
#     #     phases = pkl.load(f)

#     # print(phases)

#     # Handle the initial parameter guesses for the get_sma_ecc_dot function and call.
#     # Updated to use params that work with the time array. Had to divide d by 500.
#     # confirm order of params going in are correct
#     # Time array is in seconds.
#     if r0 == 30:
#         sma_p0 = [-4.12605729e-05,  3.00018771e+01, -1.13381944e-02,  2.41347291e-01/500, 1.92833544e-01] #[-4.00940575e-05, 2.99923823e+01, -6.92894210e-06, 2.47829801e-01, 2.36638153e-01] # [-5e-7, 4.42573222e+11, 0.0035/2, 4.8e-1, 1]
#         ecc_p0 = [-9.48926677e-07, 1.26803612e-04, 2.62070424e-05, 4.82314096e-01/500, 1.97158132e+00]
#         phi_ecc_p0 = [5.34056072e-08, 6.97021884e-04, -4.48864786e-04, 4.81797939e-01/500, 2.11358156e+00]

#         # sma_p0 = [-4.12605729e-05,  3.00018771e+01, -1.13381944e-02,  2.41347291e-01, 1.92833544e-01] #[-4.00940575e-05, 2.99923823e+01, -6.92894210e-06, 2.47829801e-01, 2.36638153e-01] # [-5e-7, 4.42573222e+11, 0.0035/2, 4.8e-1, 1]
#         # ecc_p0 = [-9.48926677e-07, 1.26803612e-04, 2.62070424e-05, 4.82314096e-01, 1.97158132e+00]
#         # phi_ecc_p0 = [5.34056072e-08, 6.97021884e-04, -4.48864786e-04, 4.81797939e-01, 2.11358156e+00]
#     else:
#         sma_p0 = sma_params
#         ecc_p0 = ecc_params
#         phi_ecc_p0 = phi_params

#     sma_params, sma_fit, ecc_params, rad_fit, phi_params, phi_fit = get_sma_ecc_dot(r0, time, sm_axis_list, eccen_list, phi_eccen_list, sma_p0, ecc_p0, phi_ecc_p0)
    
#     # with open(f'contour_data/{int(r0)}_fund_troj_sma_params.pkl', 'rb') as f:
#     #     sma_params = pkl.load(f)
#     # with open(f'contour_data/{int(r0)}_fund_troj_sma_fit.pkl', 'rb') as f:
#     #     sma_fit = pkl.load(f)

#     # print("true fit params: ", sma_params)

#     # with open(f'contour_data/{int(r0)}_fund_troj_ecc_params.pkl', 'rb') as f:
#     #     ecc_params = pkl.load(f)
#     # with open(f'contour_data/{int(r0)}_fund_troj_ecc_fit.pkl', 'rb') as f:
#     #     rad_fit = pkl.load(f)

#     # with open(f'contour_data/{int(r0)}_fund_troj_phi_ecc_params.pkl', 'rb') as f:
#     #     phi_params = pkl.load(f)
#     # with open(f'contour_data/{int(r0)}_fund_troj_phi_ecc_fit.pkl', 'rb') as f:
#     #     phi_fit = pkl.load(f)
    
#     sm_axis = sma_params[1]
#     sma_slope = sma_params[0]
#     rad_eccen = ecc_params[1]
#     rad_slope = ecc_params[0]
#     phi_eccen = phi_params[1]
#     phi_slope = phi_params[0]

#     print("sep = ", r0, " sma/ecc/phi_ecc info: ", sm_axis, sma_slope, rad_eccen, rad_slope, phi_eccen, phi_slope)

#     plt.plot(time, sm_axis_list)
#     plt.plot(x_fit, sma_fit, label='fit')
#     plt.xlabel('Time (s)')
#     plt.ylabel('Semi-Major Axis')
#     plt.legend()
#     # plt.show()
#     plt.savefig(f'fit_params/{r0}_fund_troj_sma.png')
#     plt.close()

#     plt.plot(time, eccen_list)
#     plt.plot(x_fit, rad_fit, label='fit')
#     plt.xlabel('Time (s)')
#     plt.ylabel('Eccentricity')
#     plt.legend()
#     # plt.show()
#     plt.savefig(f'fit_params/{r0}_fund_troj_ecc.png')
#     plt.close()

#     plt.plot(time, phi_eccen_list)
#     plt.plot(x_fit, phi_fit, label='fit')
#     plt.xlabel('Time (s)')
#     plt.ylabel('Phi Eccentricity')
#     plt.legend()
#     # plt.show()
#     plt.savefig(f'fit_params/{r0}_fund_troj_phi.png')
#     plt.close()

#     # Caclulate time from inspiral. Time to merger: subtract final value from all tfi array
#     # This is the time from 30 -> 29, 29 -> 28, etc
#     r0_step = -1
#     if len(tfi) == 0:
#         tfi.append(r0_step / sma_slope)
#     else:
#         tfi.append((r0_step / sma_slope) + tfi[-1])

#     with open(f'contour_data/{int(r0)}_fund_troj_tfi.pkl', 'wb') as f:
#         pkl.dump(tfi, f)

#     # with open(f'contour_data/{int(r0)}_fund_troj_tfi.pkl', 'rb') as f:
#     #     tfi = pkl.load(f)
    
#     print(f'{int(r0)} tfi array: {tfi} \n')

#     with open(f'contour_data/{r0}_fund_troj_adjusted_n.pkl', 'rb') as f:
#         adjusted_n = pkl.load(f)

#     with open(f'contour_data/{r0}_fund_troj_freq.pkl', 'rb') as f:
#         freq = pkl.load(f)

#     with open(f'contour_data/{r0}_fund_troj_amp_quad.pkl', 'rb') as f:
#         amp_quad = pkl.load(f)

#     # plt.figure(0)
#     # #plot GW total libration frequency
#     # # plt.plot(np.real(fft_total), amp_total)
#     # plt.loglog(freq[:int(adjusted_n/2)], amp_quad[:int(adjusted_n/2)])
#     # plt.title(f"Trojan Gravitational Wave Amplitude sep={r0}*r_g")
#     # plt.xlim(10e-4, 10e-3)
#     # plt.ylabel('Strain') #uAmplitude nits?
#     # plt.xlabel('Frequency (Hz)')
#     # # plt.show()
#     # plt.savefig(f'contour_data/freq_amp_troj100_fund_{r0}_fig.png')

#     # contour 2d array x = radius, y = freq
#     sep_freq_array.append(freq)
#     sep_amp_array.append(amp_quad)

# max_amp_array = [max(amps) for amps in sep_amp_array]

# # adjust lengths of arrays to match.
# seps = np.array([np.array([sep] * 9000) for sep in seps])

# # Update the tfi array. Changing the array to be time until merger.
# tfi = tfi - tfi[-1]

# tfi_array = np.array([np.array([abs(t / 3.154e7)] * 9000) for t in tfi]) # converted to years. 3.154e7
# sep_freq_array = np.array([freq_array[:9000] for freq_array in sep_freq_array])
# sep_amp_array = np.array([amp_array[:9000] for amp_array in sep_amp_array])

# # with open(f'contour_data/{int(r0)}_fund_troj_seps.pkl', 'wb') as f:
# #     pkl.dump(seps, f)
# # with open(f'contour_data/{int(r0)}_fund_troj_tfi_array.pkl', 'wb') as f:
# #     pkl.dump(tfi_array, f)
# # with open(f'contour_data/{int(r0)}_fund_troj_sep_freq_array.pkl', 'wb') as f:
# #     pkl.dump(sep_freq_array, f)
# # with open(f'contour_data/{int(r0)}_fund_troj_sep_amp_array.pkl', 'wb') as f:
# #     pkl.dump(sep_amp_array, f)

# # print('tfi_arrays: ', tfi_array)
# # with open(f'contour_data/{int(r0)}_fund_troj_seps.pkl', 'rb') as f:
# #     seps = pkl.load(f)
# # with open(f'contour_data/{int(r0)}_fund_troj_tfi_array.pkl', 'rb') as f:
# #     tfi_array = pkl.load(f)
# # with open(f'contour_data/{int(r0)}_fund_troj_sep_freq_array.pkl', 'rb') as f:
# #     sep_freq_array = pkl.load(f)
# # with open(f'contour_data/{int(r0)}_fund_troj_sep_amp_array.pkl', 'rb') as f:
# #     sep_amp_array = pkl.load(f)

# # print("shape sep: ", seps.shape)
# # print("shape dt_da: ", tfi_array.shape)
# # print("shape freq: ", sep_freq_array.shape)
# # print("shape amp: ", sep_amp_array.shape)

# # Create contour plot for sep_freq_array.
# print('begin plotting')    
# plt.contourf(seps, sep_freq_array, np.array(sep_amp_array), locator=ticker.LogLocator(), cmap=cm.PuBu_r)
# cbar = plt.colorbar()
# cbar.set_label('Amplitude (Au)')
# plt.ylim([0,0.01])
# plt.title('Gravitational Wave Amplitude')
# plt.gca().invert_xaxis()
# plt.ylabel('Frequency (Hz)') #units?
# plt.xlabel('Separation (r_g)')
# # plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
# # plt.show()
# plt.savefig('contour_data/fund_troj_sep_contour.png')
# plt.close()

# # Create contour plot for dt_da_array.
# # Define contour levels: only from 1e-21 to 1e-17
# levels = np.logspace(-21, -17, 10)
# contour = plt.contourf(tfi_array, sep_freq_array, np.array(sep_amp_array), locator=ticker.LogLocator(), levels=levels, cmap=cm.PuBu_r)
# cbar = plt.colorbar(contour, ticks=levels)
# cbar.ax.set_yticklabels([f'{tick:.0e}' for tick in levels]) 
# # cbar.update_normal(contour)
# # cbar.set_ticks([1e-21, 1e-20, 1e-19, 1e-18, 1e-17])
# # contour.set_clim(1e-21, 1e-17)
# cbar.set_label('Amplitude (Au)')
# plt.ylim([0,0.01])
# plt.title('Gravitational Wave Amplitude')
# # plt.([1e-21, 1e-17])
# plt.gca().invert_xaxis()
# plt.ylabel('Frequency (Hz)') #units?
# plt.xlabel('Time to Merger (yrs)')
# # plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
# # plt.show()
# plt.savefig('contour_data/fund_troj_time_contour.png')
# plt.close()

# # TODO: run all of this for ecc = 0.1
#     # currently running ecc = 0.1 on vacc (100 orbits --> should I do 100 or 200?)
#         # try both 100 and 200 orbits
#     # need to set up long run w/ checks displayed throughout run
#     # every 100 orbits --> setup checkpoint and save the state of the body (pos/vel)

# # replace seps array w/ time to merger array
# # "seps" array will be repeated time to merger value at each seps (similar to current seps w/ repeated sep value)
# # time it takes from 30 -> 29, etc.
#     # know this because we have a_dot
#     # dt_da = total_time / a_dot (200 / 0.1)--> 2000 orbital phases to get from 30 - 29, repeat process
#     # add all the sep dt_da's up --> total time (x axis in plot will be t_total -> 0, time to merger)
# # want how much time at each sep
# # have a_dot
# # delta_t = delta_a / a_dot
#     # delta_a = total_time = 1*r_g
#     # x-axis = time --> backwards (time to merger)
#     # for each time, what is value of a0 at that time (r_g)
#     # interp fft at each of these times

# # TODO:
# # (low priority): read waveform, take just 50 first orbits to run fft to get freq
# # Peters & Mathews plots under old_plots --> 2 body, leaving out 1PN terms
#     # replot using initial ecc = 0.9