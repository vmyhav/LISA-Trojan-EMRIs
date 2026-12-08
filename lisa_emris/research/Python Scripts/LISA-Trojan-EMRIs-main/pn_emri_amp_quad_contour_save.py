#%%
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 16 20:47:58 2024

@author: vmyhaver
"""


#imports
import numpy as np
from matplotlib import pyplot as plt
import math
# from scipy.integrate import solve_ivp
import pickle as pkl
from scipy.optimize import curve_fit
from pn_emri_octupole_loops import grav_waves, grav_components, grav_power

# constants

#declare constants
M_sol = 1.989e33
G = 6.67408e-8 #gravitational constant -- in cgs
C = 3e10 #speed of light
M_scale = 20.0*M_sol
M1 = 1.0e5*M_sol
M2 = 0.5*M_scale #, #[0.5*M_scale, M_scale-1.989e4] # 0.5*M_scale, (2.0/3.0)*M_scale, (3.0/4.0)*M_scale
M3 = 0.5*M_scale #, #[0.5*M_scale, 1.989e4] # 0.5*M_scale, (1.0/3.0)*M_scale, (1.0/4.0)*M_scale
MASS = np.array([M1, M2, M3])

#calculate kelarian coordinates
#@profile
def keplarian(time, n, pos, diff_pos12, diff_pos13, diff_pos23, diff_pos_out, diff_vel_in, diff_vel_out, corot1, corot2, corot3, max_orbit, orbits_list):
    #declare variables
    R_sq_12 = np.zeros(n+1)
    R_sq_13 = np.zeros(n+1)
    R_sq_23 = np.zeros(n+1)
    R_sq_out = np.zeros(n+1)
    V_sq = np.zeros(n+1)
    R_Rdot = np.zeros(n+1)
    h_vec = np.array([np.zeros(3)]*(n+1))
    h_vec_out = np.array([np.zeros(3)]*(n+1))
    #Rdot = np.zeros(n+1)
    h_sq = np.zeros(n+1)
    h_sq_out = np.zeros(n+1)
    
    sm_axis = np.zeros(n+1)
    eccentricity = np.zeros(n+1)
    circularity = np.zeros(n+1)
    inclination_in = np.zeros(n+1)
    inclination_out = np.zeros(n+1)
    rel_inclination = np.zeros(n+1)
    
    #sma_evol = np.zeros(n+1)
    #ecc_evol = np.zeros(n+1)
    
    R12 = np.zeros(n+1)
    R13 = np.zeros(n+1)
    R23 = np.zeros(n+1)
    R_out = np.zeros(n+1)
    #p1_r = np.zeros(n+1)
    #p2_r = np.zeros(n+1)
    
    delta_phi2 = np.arctan2(pos[:,1,1],pos[:,1,0])
    # delta_phi2 = np.arctan2(corot2[:,1],corot2[:,0]) #pos[:,1,1],pos[:,1,0])
    
    # plot delta_phi2
    # plt.figure(0)
    # plt.plot(time, delta_phi2)
    # plt.title("Delta Phi2")
    # plt.show()


    for i in range(len(delta_phi2)):
        
        if abs(delta_phi2[i] - delta_phi2[i-1]) > math.pi:
            delta_phi2[i:] += 2.0*math.pi 
        #     #if delta_phi2[i] < 0:
        #         new_start = i
        #         break
        #     else:
        #         new_start = len(adjusted_delta_phi2)
        #         ended = True
        # for j in range(new_start, len(adjusted_delta_phi2)):
        #     adjusted_delta_phi2[j] += 2*math.pi
        #adjusted_delta_phi2[new_start:] = [adjusted_delta_phi2[i] += 2*math.pi for i in range(new_start, len(adjusted_delta_phi2))]
    
    # plot adjusted_delta_phi2
    # plt.figure(0)
    # plt.plot(time, delta_phi2)
    # plt.title("New Delta Phi2")
    # plt.show()
  
    # delta_phi2 = np.arctan2(corot2[:,1],corot2[:,0]) #pos[:,1,1],pos[:,1,0])
    # delta_phi3 = np.arctan2(corot3[:,1],corot3[:,0])
    
    # add 2*pi every negative (plot delta phi2 to confirm)
    
  
    phi2_m, phi2_b = np.polyfit(time, delta_phi2, 1)
    # phi3_m, phi3_b = np.polyfit(time, delta_phi3, 1)
  
    phi2_lin_trend = phi2_m*time + phi2_b
    # phi3_lin_trend = phi3_m*time + phi3_b
  
    adjusted_delta_phi2 = [math.sin(a - b) for a, b in zip(delta_phi2, phi2_lin_trend)]
    # adjusted_delta_phi3 = [math.sin(a - b) for a, b in zip(delta_phi3, phi3_lin_trend)]
    
    # plot adjusted_delta_phi2
    # plt.figure(0)
    # plt.plot(time, adjusted_delta_phi2)
    # plt.title("Adjusted Delta Phi2")
    # plt.show()
    
    for i in range(n+1):
      #pg 52 eqns 2.126-2.130
      R_sq_12[i] = (diff_pos12[i][0])**2.0 + (diff_pos12[i][1])**2.0 + (diff_pos12[i][2])**2.0
      R_sq_13[i] = (diff_pos13[i][0])**2.0 + (diff_pos13[i][1])**2.0 + (diff_pos13[i][2])**2.0
      R_sq_23[i] = (diff_pos23[i][0])**2.0 + (diff_pos23[i][1])**2.0 + (diff_pos23[i][2])**2.0
      R_sq_out[i] = (diff_pos_out[i][0])**2.0 + (diff_pos_out[i][1])**2.0 + (diff_pos_out[i][2])**2.0
      V_sq[i] = (diff_vel_in[i][0])**2.0 + (diff_vel_in[i][1])**2.0 + (diff_vel_in[i][2])**2.0
      R_Rdot[i] = (diff_pos12[i][0] * diff_vel_in[i][0]) + (diff_pos12[i][1] * diff_vel_in[i][1]) + (diff_pos12[i][2] * diff_vel_in[i][2])
      
      h_vec[i][0] = (diff_pos12[i][1]*diff_vel_in[i][2]) - (diff_pos12[i][2]*diff_vel_in[i][1])
      h_vec[i][1] = (diff_pos12[i][2]*diff_vel_in[i][0]) - (diff_pos12[i][0]*diff_vel_in[i][2])
      h_vec[i][2] = (diff_pos12[i][0]*diff_vel_in[i][1]) - (diff_pos12[i][1]*diff_vel_in[i][0])
      h_sq[i] = np.dot(h_vec[i], h_vec[i])
    
      h_vec_out[i][0] = (diff_pos_out[i][1]*diff_vel_out[i][2]) - (diff_pos_out[i][2]*diff_vel_out[i][1])
      h_vec_out[i][1] = (diff_pos_out[i][2]*diff_vel_out[i][0]) - (diff_pos_out[i][0]*diff_vel_out[i][2])
      h_vec_out[i][2] = (diff_pos_out[i][0]*diff_vel_out[i][1]) - (diff_pos_out[i][1]*diff_vel_out[i][0])
      h_sq_out[i] = np.dot(h_vec_out[i], h_vec_out[i])
    
    for i in range(n+1):
      #pg 53 eqns 2.134-2.136 (kepler formula)
      sm_axis[i] = ((2.0/math.sqrt(R_sq_12[i])) - (V_sq[i]/(G*(MASS[0]+MASS[1]))))**(-1.0)
      eccentricity[i] = math.sqrt(abs(1 - (h_sq[i]/(G*(MASS[0]+MASS[1])*sm_axis[i]))))
      circularity[i] = 1.0 - eccentricity[i]
      inclination_in[i] = np.arccos(h_vec[i][2]/math.sqrt(h_sq[i]))
      inclination_out[i] = np.arccos(h_vec_out[i][2]/math.sqrt(h_sq_out[i]))
      rel_inclination[i] = np.arccos((np.dot(h_vec[i]/math.sqrt(h_sq[i]), h_vec_out[i]/math.sqrt(h_sq_out[i]))))
    
      #p1_r[i] = math.sqrt((p1[i][0])**2.0 + (p1[i][1])**2.0 + (p1[i][2])**2.0)
      #p2_r[i] = math.sqrt((p2[i][0])**2.0 + (p2[i][1])**2.0 + (p2[i][2])**2.0)
    
      R12[i] = math.sqrt(abs(R_sq_12[i]))
      R13[i] = math.sqrt(abs(R_sq_13[i]))
      R23[i] = math.sqrt(abs(R_sq_23[i]))
      R_out[i] = math.sqrt(abs(R_sq_out[i]))
      
      # r2_max_array = [] 
      # r2_min_array = []
      avg_rad2_ecc_array = []
      avg_rad2_sma_array = []
    
      # r3_max_array = [] 
      # r3_min_array = []
      # avg_rad3_ecc_array = []
      # avg_rad3_sma_array = []
    
      # phi_max_array = [] 
      # phi_min_array = []
      # avg_phi_ecc_array = []
      # avg_phi_sma_array = []
    
      # phi2_max_array = [] 
      # phi2_min_array = []
      avg_phi2_ecc_array = []
      # #avg_phi2_sma_array = []
    
      # phi3_max_array = [] 
      # phi3_min_array = []
      # avg_phi3_ecc_array = []
      # #avg_phi3_sma_array = []
    
      new_time = []
           
      #orbits_list = orbits_array.tolist()
      #orbits_int_list = [int(o) for o in orbits_list]
    
      # angle_M2_M3 = np.zeros(n+1) #[0] * (n+1)
      # total_angle_M2_M3 = 0
      # for i in range(n+1):
      #   dot_product = np.dot(pos[i][1], pos[i][2])
      #   cos_angle = dot_product / (np.linalg.norm(pos[i][1]) * np.linalg.norm(pos[i][2]))
      #   temp_angle = np.arccos(cos_angle)
      #   angle_M2_M3[i] = temp_angle
    
      # angle_M1_M2 = np.zeros(n+1) #[0] * (n+1)
      # total_angle_M1_M2 = 0
      # for i in range(n+1):
      #  dot_product = np.dot(pos[i][0], pos[i][1])
      #  cos_angle = dot_product / (np.linalg.norm(pos[i][0]) * np.linalg.norm(pos[i][1]))
      #  temp_angle = np.arccos(cos_angle)
      #  angle_M1_M2[i] = temp_angle
      
      # angle_M1_M3 = np.zeros(n+1) #[0] * (n+1)
      # total_angle_M1_M3 = 0
      # for i in range(n+1):
      #  dot_product = np.dot(pos[i][0], pos[i][2])
      #  cos_angle = dot_product / (np.linalg.norm(pos[i][0]) * np.linalg.norm(pos[i][2]))
      #  temp_angle = np.arccos(cos_angle)
      #  angle_M1_M3[i] = temp_angle
      
      # angle_M2 = np.zeros(n+1) #[0] * (n+1)
      # total_angle_M1_M2 = 0
      # for i in range(1,n+1):
      #    dot_product = np.dot(pos[i][1], pos[i-1][1])
      #    cos_angle = dot_product / (np.linalg.norm(pos[i][1]) * np.linalg.norm(pos[i-1][1]))
      #    temp_angle = np.arccos(cos_angle)
      #    angle_M2[i] = temp_angle
    
      # angle_M3 = np.zeros(n+1) #[0] * (n+1)
      # total_angle_M1_M3 = 0
      # for i in range(1,n+1):
      #    dot_product = np.dot(pos[i][2], pos[i-1][2])
      #    cos_angle = dot_product / (np.linalg.norm(pos[i][2]) * np.linalg.norm(pos[i-1][2]))
      #    temp_angle = np.arccos(cos_angle)
      #    angle_M3[i] = temp_angle
    
      # # Roll orbit window over 10 orbits.
      # o_span = 10
      r12_temp = []
      # orbit_phases = [o_span]
      # # r13_temp = []
      # # phi_temp = []
      phi2_temp = []
      # # phi3_temp = []
      
      # # Roll window until reach max number of orbits.
      # while o_span <= int(max_orbit):
      #    for o in orbits_list:
      #        if o_span - int(o) <= 5 and o_span - int(o) >= 0:
          
      # Each orbit is about 200 time steps.
      for o in range(len(orbits_list)):
         if o >= len(orbits_list) - 201:
             break
         r12_temp = R12[o:o+200]
         phi2_temp = adjusted_delta_phi2[o:o+200]
         # for i in range(o, o+200):
         #     r12_temp.append(R12[i]) #orbits_list.index(i)])
                 # r13_temp.append(R13[orbits_list.index(o)])
                 # phi_temp.append(angle_M2_M3[orbits_list.index(o)])
                 # phi2_temp.append(adjusted_delta_phi2[orbits_list.index(o)])
                 # phi3_temp.append(adjusted_delta_phi3[orbits_list.index(o)])
                 #final_orbit_index = orbits_list.index(o)
         # final_orbit_index = (R12.tolist()).index(r12_temp[-1])
         # #print(R12.tolist().index(r12_temp[0]), R12.tolist().index(r12_temp[-1]))
         # new_time.append(time[final_orbit_index])
         temp_r2_max = max(r12_temp)
         temp_r2_min = min(r12_temp)
         
         #
         #r12_temp = R12[i-200:i]
        
        
         # temp_r3_max = max(r13_temp)
         # temp_r3_min = min(r13_temp)
         # temp_phi_max = max(phi_temp)
         # temp_phi_min = min(phi_temp)
         temp_phi2_max = max(phi2_temp)
         temp_phi2_min = min(phi2_temp)
         # temp_phi3_max = max(phi3_temp)
         # temp_phi3_min = min(phi3_temp)
         # r2_max_array.append(temp_r2_max)
         # r2_min_array.append(temp_r2_min)
         # r3_max_array.append(temp_r3_max)
         # r3_min_array.append(temp_r3_min)
         # phi_max_array.append(temp_phi_max)
         # phi_min_array.append(temp_phi_min)
         # phi2_max_array.append(temp_phi2_max)
         # phi2_min_array.append(temp_phi2_min)
         # phi3_max_array.append(temp_phi3_max)
         # phi3_min_array.append(temp_phi3_min)
        
         avg_rad2_sma_array.append((temp_r2_max + temp_r2_min)/2.0)
         avg_rad2_ecc_array.append((temp_r2_max - temp_r2_min)/(temp_r2_max + temp_r2_min))
        
         # avg_rad3_sma_array.append((temp_r3_max + temp_r3_min)/2.0)
         # avg_rad3_ecc_array.append((temp_r3_max - temp_r3_min)/(temp_r3_max + temp_r3_min))
        
         # avg_phi_sma_array.append((temp_phi_max + temp_phi_min)/2.0)
         # avg_phi_ecc_array.append((temp_phi_max - temp_phi_min)/(temp_phi_max + temp_phi_min))
        
         avg_phi2_ecc_array.append((temp_phi2_max - temp_phi2_min)/(2.0*math.pi))
         # avg_phi3_ecc_array.append((temp_phi3_max - temp_phi3_min)/(2.0*math.pi))
         # avg_phi2_ecc_array.append((temp_phi2_max - temp_phi2_min)/(temp_phi2_max + temp_phi2_min))
         #avg_phi3_ecc_array.append((temp_phi3_max - temp_phi3_min)/(temp_phi3_max + temp_phi3_min))
        
         # # Move rolling window forward by 1 orbits every time.
         # o_span += 1
         # orbit_phases.append(o_span)
         r12_temp = []
         
         # r13_temp = []
         # phi_temp = []
         phi2_temp = []
         # phi3_temp = []
         #final_orbit_index = 0
    
    return avg_rad2_sma_array, avg_rad2_ecc_array, avg_phi2_ecc_array #sm_axis, eccentricity#, avg_rad2_sma_array, avg_rad2_ecc_array, avg_rad3_sma_array, avg_rad3_ecc_array, avg_phi_sma_array, avg_phi_ecc_array, avg_phi2_ecc_array, avg_phi3_ecc_array, avg_sm_axis, avg_eccen, avg_ecc_phi, avg_ecc_phi2, avg_ecc_phi3, circularity, inclination_in, inclination_out, rel_inclination, R12, R13, R23, r_min12, r_max12, new_time, angle_M1_M2, angle_M1_M3, angle_M2_M3, angle_M2, angle_M3 #, int_time, int_time2, sma_evol, ecc_evol, sma_evol2, ecc_evol2, R_sq, V_sq, R_Rdot, sqrt_R_sq, sqrt_R_sq_out

def get_sma_ecc_dot(a0_coeff, time, sm_axis, sma_p0): # , eccen, phi_eccen, sma_p0, ecc_p0, phi_ecc_p0):
    print("########## PARAM FITTING ###############")

    def fit_func(x, m, b, c, d, e):
        # lin trend + sine trend
        return m*x + b + c*np.sin(d*x + e)
    
    # Note: uses the time array rather than the phase array for fitting the params.

    x_fit = np.linspace(min(time), max(time), 100)

    sm_params, _ = curve_fit(fit_func, time, sm_axis, p0=sma_p0) #p0=[-5e-7, 30, 1, 0.25, 1]) #p0=[-2.00940575e-05, 2.99923823e+01, -6.92894210e-02, 2.47829801e-01, 2.36638153e-01]) #p0=[-4.13033560e-05, 3.00018721e+01, 1.13392025e-02, 2.41289697e-01, 3.38468690e+00]) #p0=[-2e-5, 30, 1, 0.2, 1]) #p0=[-2e-5, 30, 1, 0.25, 1]) #tad02 p0=[-2e-5, 30, 1, 0.2, 1]) #fund + tad01 p0=[-2e-5, 30, 1, 0.25, 1])
    print("fit params: ", sm_params)
    sm_fit = fit_func(x_fit, *sm_params)

    # ecc_params, _ = curve_fit(fit_func, time, eccen, p0=ecc_p0) #p0=[-6.75896171e-08, 1.25100978e-04, 9.77691427e-07, 2.43561911e-01, 3.40927035e+00]) #p0=[-2e-5, 0.1148, 1, 0.25, 1]) # fund p0=[-2e-5, 30, 1, 0.5, 1]) #tad02 p0=[-2e-5, 30, 1, 0.15, 1]) #tad01 p0=[-2e-5, 0.1148, 1, 0.25, 1])
    # print("fit params: ", ecc_params)
    # ecc_fit = fit_func(x_fit, *ecc_params)

    # phi_ecc_params, _ = curve_fit(fit_func, time, phi_eccen, p0=phi_ecc_p0) #p0=[-2e-5, 30, 1, 0.2, 1]) #fund + tad02 p0=[-2e-5, 30, 1, 0.2, 1]) #tad 01 p0=[-2e-5, 0.078, -0.01, 0.5, 1])
    # print("fit params: ", phi_ecc_params)
    # phi_ecc_fit = fit_func(x_fit, *phi_ecc_params)


    # print("writing fit params to files")
    # with open(f'contour_data/{int(a0_coeff)}_tad01_troj_sma_params_test.pkl', 'wb') as f:
    #     pkl.dump(sm_params, f)
    # with open(f'contour_data/{int(a0_coeff)}_tad01_troj_sma_fit_test.pkl', 'wb') as f:
    #     pkl.dump(sm_fit, f)

    # with open(f'contour_data/{int(a0_coeff)}_fund_troj_ecc_params_test.pkl', 'wb') as f:
    #     pkl.dump(ecc_params, f)
    # with open(f'contour_data/{int(a0_coeff)}_fund_troj_ecc_fit_test.pkl', 'wb') as f:
    #     pkl.dump(ecc_fit, f)

    # with open(f'contour_data/{int(a0_coeff)}_fund_troj_phi_ecc_params_test.pkl', 'wb') as f:
    #     pkl.dump(phi_ecc_params, f)
    # with open(f'contour_data/{int(a0_coeff)}_fund_troj_phi_ecc_fit_test.pkl', 'wb') as f:
    #     pkl.dump(phi_ecc_fit, f)


    return sm_params, sm_fit #, ecc_params, ecc_fit, phi_ecc_params, phi_ecc_fit
    # sm_params[0], sm_params[1], sm_fit, ecc_params[0], ecc_params[1], ecc_fit, phi_ecc_params[0], phi_ecc_params[1], phi_ecc_fit

def grav_calcs(time, n, total_orbits, orbits_list, position, vel):
    print("########## GRAV CALCS ###############")

    #call gravitational wave function to calculate gw waves
    n_theta = 21
    n_phi = 15
    
    gravWaves_old, gravity_waves, grav_quad, grav_oct, grav_curr = grav_waves(n, n_theta, n_phi, time, position, vel)

    adjusted_time, adjusted_n, Torb, h_TT, h_TT_quad, h_TT_oct, h_TT_curr, h_total, h_quad, h_oct, h_curr = grav_components( time, total_orbits, orbits_list, n, n_theta, n_phi, gravWaves_old, gravity_waves, grav_quad, grav_oct, grav_curr )

    return adjusted_time, Torb, h_total, h_quad, h_oct, h_curr

def main_pn(a0_coeff, m2_coeff, m3_coeff):
    #declare constants
    G = 6.67408e-8 #gravitational constant -- in cgs
    #M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
    #M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
    #M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
    M1 = 1.0e5*M_sol #0.996*M_val #1.989e38 #1e9*1.989e33 #1.989e38
    M2 = m2_coeff #0.002*M_val # m2_coeff #*1.989e34 #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
    M3 = m3_coeff #1.989e5 #0.001*M_val # 1.989e5 # m3_coeff #*1.989e34 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
    MASS = np.array([M1, M2, M3]) #array of the bodies masses
    C = 3e10 #speed of light
    
    # #declare time variables
    # t_0 = 0
    # t_g = (G*(MASS[0]+MASS[1]+MASS[2]))/(C**3.0)
    # t_final = 5e5 #5e5 #3e3 #5e5 #2.5e3 #5e5 #1.55e4 #1e5 #5 #3.75e4 #5.0*1e6 #5.0*1e5 #5.0*1e6 #2.0*1e2
    # timestep = 0.5*3.6e3 #0.25 #25.0*t_g
    # target_orbits = 200.1 #23.6 #600.0 #10.0 #750.0
    
    # #declare state variables
    # n = 10000*int((t_final - t_0) / timestep) #number of total steps #0000
    # t = np.zeros(n+1) #time array
    # y = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #position/momentum of all bodies
    # dy = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #deriv pos/momentum of all bodies
    
    # #calculate initial inner binary sm_axis, eccen, and radius
    # #r_g = (G*(MASS[0]+MASS[1]+MASS[2]))/(C**2.0)
    # #a0_in = 0.44*3.086*1e18 #160.0*r_g #100.0*r_g #85.0 and above: times surpass t_final (had to adjust integrate to use times[-1] as t_final)
    # #e0_in = 0.8
    # #r0_in = a0_in*(1.0+e0_in) #apocenter
    # r_g = (G*(M1+M2+M3))/(C**2.0) #r_g different than sw
    # a0 = a0_coeff*r_g #1.56e13 #50.0*r_g #a0_coeff*r_g #1.56e13 #a0_coeff*r_g #150 #1.56e13 #50
    
    # print('a0 = ', a0)
    
    # P0 = math.sqrt((a0**3.0)*(4.0 * math.pi**2.0)/ (G * (M1 + M2 + M3))) # Kepler's law
    # v0 = v0_coeff*(2.0*math.pi*a0)/P0 #2.917e9 #1.055* #v0_coeff*
    
    # # #display initial radius in
    # # #print('r0_in', r0_in)
    
    # # #calculate initial outer orbit sm_axis, eccen, and radius
    # # #a0_out = 4.43*3.086*1e18
    # # #e0_out = 0.5
    # # #r0_out = a0_out*(1.0+e0_out)
    
    # # #display initial radius out
    # # #print('r0_out', r0_out)
    
    # # #3 body -- initial radii
    # # #r1_0 = (M2/(M1+M2))*r0_in
    # # #r2_0 = (M1/(M1+M2))*r0_in
    # # #r3_0 = ((M1+M2)/(M1+M2+M3))*r0_out
    
    # # #calculate radius of center of mass
    # # #r_cm_0 = M3/(M1+M2+M3)*r0_out
    
    # #set angles for M2 and M3
    # lambda20 = 0.0
    # lambda30 = (math.pi/3.0)
    
    # # # #horseshoe orbits
    # # lambda2 = 0.01 #normally 0
    # # lambda3 = (math.pi/3.0) - 0.01 #normally pi/3
    # #same mass breaks at 0.015
    # #2x mass breaks at 0.052
    # #3x mass breaks at 0.065
    # #5x M2 = breaks at 0.1
    
    # # a2_0 = a0 * 1.01
    # # a3_0 = a0 * 0.99
    
    # # #tadpole orbits
    # # #lambda2 = 0.1 #normally 0
    # # #lambda3 = (math.pi/3.0) - 0.1 #normally pi/3 
    # # #all M2 = breaks at 0.48 (max 0.47)
    
    # lambda2 = lambda_coeff
    # lambda3 = (math.pi/3.0) - lambda_coeff
    
    # a2_0 = a0
    # a3_0 = a0
    
    # # #circular orbit
    # # #lambda2 = 0
    # # #lambda3 = (math.pi/3.0)
    
    
    # x1_0 = np.array([0,0,0])
    # x2_0 = np.array([(a2_0) * math.cos(lambda2), (a2_0) * math.sin(lambda2), 0]) #(cm) ###np.array([6.9e12,0,0]) #mercury initial position.
    # x3_0 = np.array([(a3_0) * math.cos(lambda3), (a3_0) * math.sin(lambda3), 0]) ###np.array([8.19e13,0,0]) #jupiter initial position.
    # x1_0 = -(x2_0*M2 + x3_0*M3)/M1
    
    # # #set new center mass adjusted positions as state variables
    # y[0][0] = x1_0
    # y[0][1] = x2_0
    # y[0][2] = x3_0
    
    # #calculate center of mass pos to confirm = 0
    # # center_mass_pos = (MASS[0]*x1_0 + MASS[1]*x2_0 + MASS[2]*x3_0)/(MASS[0]+MASS[1]+MASS[2])
    
    # #use lambda 2 and 3 here as well
    
    # vel1_0 = np.array([0,0,0]) #np.array([0, -1.307e3, 0]) #cm/s #2.9979245800 (3e10)
    # vel2_0 = np.array([-(v0) * math.sin(lambda20), (v0) * math.cos(lambda20), 0])
    # vel3_0 = np.array([-(v0) * math.sin(lambda30), (v0) * math.cos(lambda30), 0])
    # #(v1_0*M1 + v2_0*M2 + v3_0*M3)/(M1+M2+M3) = cm_velocity (want = 0, set v1_0 = (-v2_0*M2 - v3_0*M3)/M1)
    # #same as position
    # vel1_0 = -(vel2_0*MASS[1] + vel3_0*MASS[2])/MASS[0]
    
    # #calculate center of mass vel to confirm = 0
    # # center_mass_vel = (MASS[0]*vel1_0 + MASS[1]*vel2_0 + MASS[2]*vel3_0)/(MASS[0]+MASS[1]+MASS[2])
    
    # #convert velocity to momentum
    # #set new adjusted momentum as state variables
    # y[0][3] = vel1_0*MASS[0]
    # y[0][4] = vel2_0*MASS[1]
    # y[0][5] = vel3_0*MASS[2]
    
    # r0_str = str(int(a0_coeff))
    # v0_str = str(int(v0_coeff * 10000))
    
    # with open(f'contour_data/time_troj100_fund_{v0_str}_{r0_str}.pkl', 'rb') as f:
    #     time = pkl.load(f)

    # with open(f'contour_data/y_troj100_fund_{v0_str}_{r0_str}.pkl', 'rb') as f:
    #     y = pkl.load(f)
        
    # with open(f'contour_data/dy_troj100_fund_{v0_str}_{r0_str}.pkl', 'rb') as f:
    #     dy = pkl.load(f)
        
    # # with open(f'contour_data/stepsizes_troj100_fund_{v0_str}_{r0_str}.pkl', 'rb') as f:
    # #     stepsizes = pkl.load(f)
    
    # with open(f'contour_data/n_troj100_fund_{v0_str}_{r0_str}.pkl', 'rb') as f:
    #     n = pkl.load(f)

    # with open(f'contour_data/total_orbits_troj100_fund_{v0_str}_{r0_str}.pkl', 'rb') as f:
    #     total_orbits = pkl.load(f)
        
    # with open(f'contour_data/orbits_list_troj100_fund_{v0_str}_{r0_str}.pkl', 'rb') as f:
    #     orbits_list = pkl.load(f)

    with open(f'time_troj200_tad01_{int(a0_coeff)}.pkl', 'rb') as f:
        time = pkl.load(f)

    with open(f'y_troj200_tad01_{int(a0_coeff)}.pkl', 'rb') as f:
        y = pkl.load(f)
        
    with open(f'dy_troj200_tad01_{int(a0_coeff)}.pkl', 'rb') as f:
        dy = pkl.load(f)
        
    # with open(f'contour_data/stepsizes_troj100_fund_{v0_str}_{r0_str}.pkl', 'rb') as f:
    #     stepsizes = pkl.load(f)
    
    with open(f'n_troj200_tad01_{int(a0_coeff)}.pkl', 'rb') as f:
        n = pkl.load(f)

    with open(f'total_orbits_troj200_tad01_{int(a0_coeff)}.pkl', 'rb') as f:
        total_orbits = pkl.load(f)
        
    with open(f'orbits_list_troj200_tad01_{int(a0_coeff)}.pkl', 'rb') as f:
        orbits_list = pkl.load(f)
    
    print("read orbital phase files")
    
    # phases = [t/orbits_list[0] for t in time]
    
    #initialize state arrays
    position = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
    momentum = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
    xdot = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
    pdot = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
    
    #for loop after runge-kutta timesteps to declare resulting variables
    for it in range(n+1):
      #separate position and momentum arrays
      #note: index of each position and momentum 0,1,2 = x,y,z cartesian coordinates
      #position of body 1,2,3
      position[it] = np.array([y[it][0].transpose(), y[it][1].transpose(), y[it][2].transpose()])
      #momentum of body 1,2,3
      momentum[it] = np.array([y[it][3].transpose(), y[it][4].transpose(), y[it][5].transpose()])
      #position deriv of body 1,2,3
      xdot[it] = np.array([dy[it][0].transpose(), dy[it][1].transpose(), dy[it][2].transpose()])
      #momentum deriv of body 1,2,3
      pdot[it] = np.array([dy[it][3].transpose(), dy[it][4].transpose(), dy[it][5].transpose()])
    
    #initialize center of mass arrays  
    cm_pos_12 = np.array([np.zeros(3)]*(n+1))
    cm_vel_12 = np.array([np.zeros(3)]*(n+1))
    center_mass = np.array([np.zeros(3)]*(n+1))
    center_mass_velocity = np.array([np.zeros(3)]*(n+1))
    
    #initialize difference arrays
    diff_pos12 = np.array([np.zeros(3)]*(n+1))
    diff_pos13 = np.array([np.zeros(3)]*(n+1))
    diff_pos23 = np.array([np.zeros(3)]*(n+1))
    diff_pos_out = np.array([np.zeros(3)]*(n+1))
    diff_vel_in = np.array([np.zeros(3)]*(n+1))
    diff_vel_out = np.array([np.zeros(3)]*(n+1))
    
    #initialize velocity array for center mass and diff calculations
    vel = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
    
    for i in range(n+1):
      #calc velocities
      vel[i][0] = momentum[i][0]/MASS[0]
      vel[i][1] = momentum[i][1]/MASS[1]
      vel[i][2] = momentum[i][2]/MASS[2]
      #calc pos of center of mass between body 1 and 2
      cm_pos_12[i] = (MASS[0]*position[i][0] + MASS[1]*position[i][1])/(MASS[0]+MASS[1])
      #calc vel of center of mass between body 1 and 2
      cm_vel_12[i] = (momentum[i][0] + momentum[i][1])/(MASS[0]+MASS[1])
      #calc three body center of mass
      center_mass[i] = (position[i][0] * M1 + position[i][1] * M2 + position[i][2] * M3) / (M1 + M2 + M3)
      center_mass_velocity[i] = (momentum[i][0] + momentum[i][1] + momentum[i][2]) / (M1 + M2 + M3)
      
      if i == 0:
          for j in range(3):
              position[i][j] = position[i][j] - center_mass[i]
              momentum[i][j] = momentum[i][j] - center_mass_velocity[i]*MASS[j]
          
      #calc difference in body states
      diff_pos12[i] = (position[i][1] - position[i][0])
      diff_pos13[i] = (position[i][2] - position[i][0])
      diff_pos23[i] = (position[i][2] - position[i][1])
      diff_pos_out[i] = (position[i][2] - cm_pos_12[i])
      diff_vel_in[i] = vel[i][1] - vel[i][0]
      diff_vel_out[i] = vel[i][2] - cm_vel_12[i]
      
      center_mass[i] = (position[i][0] * M1 + position[i][1] * M2 + position[i][2] * M3) / (M1 + M2 + M3)
      center_mass_velocity[i] = (momentum[i][0] + momentum[i][1] + momentum[i][2]) / (M1 + M2 + M3)
    
    #define BH's distance from center of mass
    distance1 = [0] * (n+1)
    distance2 = [0] * (n+1)
    distance3 = [0] * (n+1)
    
    angle_phi2 = np.zeros(n+1)
    # angle_rho2 = np.zeros(n+1)
    #calculate omega
    total_angle = 0
    for i in range(1,n+1):
      dot_product = np.dot(position[i][1], position[i - 1][1])
      cos_angle = dot_product / (np.linalg.norm(position[i][1]) * np.linalg.norm(position[i - 1][1]))
      temp_angle = np.arccos(cos_angle)
      # angle_rho2[i] = angle_phi2[i] - (diff_pos2y*math.sin(time[i]))
      total_angle += temp_angle # angle_rho2[i]
      angle_phi2[i] = total_angle
    average_omega = ( total_angle / time[-1] ) 
    print("average omega:", average_omega) 
      
    #define co-rotating positions
    #M2_long = [0] * (n+1)
    theta = np.zeros(n+1) #[0] * (n+1)
    corot_pos1 = np.array([np.zeros(3)]*(n+1))
    corot_pos2 = np.array([np.zeros(3)]*(n+1))
    corot_pos3 = np.array([np.zeros(3)]*(n+1))
    rotation = np.zeros(3)
    

    for i in range(n+1): #n+1
      #### changed average_omega to omega ###
      theta[i] = -average_omega * time[i]
      
      #define rotational matrix
      rotation = np.array([[math.cos(theta[i]), -math.sin(theta[i]), 0], [math.sin(theta[i]), math.cos(theta[i]),0], [0,0,1]])
    
      #set corotating frame of reference
      corot_pos1[i] = rotation @ position[i][0]
      corot_pos2[i] = rotation @ position[i][1]
      corot_pos3[i] = rotation @ position[i][2]
    
      #each BH's distance from center of mass
      distance1[i] = np.linalg.norm(corot_pos1[i]-center_mass[i]) # center_mass[i] # center_mass_pos
      distance2[i] = np.linalg.norm(corot_pos2[i]-center_mass[i])
      distance3[i] = np.linalg.norm(corot_pos3[i]-center_mass[i])
    
    # print('begin kep eqns')
    # # call keplarian function to calculate semi-major axis and eccentricity
    # sm_axis_list, eccen_list, phi_eccen_list = keplarian(time, n, position, diff_pos12, diff_pos13, diff_pos23, diff_pos_out, diff_vel_in, diff_vel_out, corot_pos1, corot_pos2, corot_pos3, total_orbits, orbits_list)
    # #, integrate_time, integrate_time2, sma_evol, ecc_evol, sma_evol2, ecc_evol2, R_sq, V_sq, R_Rdot, R_in, R_out
    # print('kep eqns done')

    # # phases = [t/orbits_list[0] for t in time]
    
    # with open(f'final_contour_data/amp_test/{int(a0_coeff)}_fund_troj_sma.pkl', 'wb') as f:
    #     pkl.dump(sm_axis_list, f)

    # with open(f'final_contour_data/amp_test/{int(a0_coeff)}_fund_troj_ecc.pkl', 'wb') as f:
    #     pkl.dump(eccen_list, f)

    # with open(f'final_contour_data/amp_test/{int(a0_coeff)}_fund_troj_phi_ecc.pkl', 'wb') as f:
    #     pkl.dump(phi_eccen_list, f)

    # with open(f'contour_data/{int(a0_coeff)}_fund_troj_phases.pkl', 'wb') as f:
    #     pkl.dump(phases, f)
        
    # with open(f'contour_data/{int(a0_coeff)}_fund_troj_sma.pkl', 'rb') as f:
    #     sm_axis_list = pkl.load(f)

    # with open(f'contour_data/{int(a0_coeff)}_fund_troj_ecc.pkl', 'rb') as f:
    #     eccen_list = pkl.load(f)

    # with open(f'contour_data/{int(a0_coeff)}_fund_troj_phi_ecc.pkl', 'rb') as f:
    #     phi_eccen_list = pkl.load(f)

    # with open(f'contour_data/{int(a0_coeff)}_fund_troj_phases.pkl', 'rb') as f:
    #     phases = pkl.load(f)

    # return sm_axis_list, eccen_list, phi_eccen_list

    # sm_axis, sma_slope, rad_eccen, rad_slope, phi_eccen, phi_slope = get_sma_ecc_dot(phases, sm_axis_list, eccen_list, phi_eccen_list)

    adjusted_time, Torb, h_total, h_quad, h_oct, h_curr = grav_calcs(time, n, total_orbits, orbits_list, position, vel)

    # Create fft plots for fund (power vs freq) for each radius.
    adjusted_n = len(adjusted_time)
    #calculate frequency
    n = len(time)
    f = np.array([0.0] * (adjusted_n))
    df = 1/(time[-1])
    for n_id in range(adjusted_n):
      f[n_id] = float(n_id) * df

    # interpolate
    equal_step_time = np.linspace(time[0], time[-1], adjusted_n) 

    title = f"Trojan Gravitational Wave Amplitude sep={int(a0_coeff)}*r_g"
    # title, adjusted_time, adjusted_n, view_incl, f, equal_step_time, h_total, h_quad, h_oct, h_curr 
    freq, amp_quad = grav_power(title, adjusted_time, adjusted_n, 0, f, equal_step_time, h_total, h_quad, h_oct, h_curr)

    # Save/load freq and amp data
    with open(f'final_contour_data/amp_test/{int(a0_coeff)}_troj_adjusted_n.pkl', 'wb') as f:
        pkl.dump(adjusted_n, f)

    with open(f'final_contour_data/amp_test/{int(a0_coeff)}_troj_freq.pkl', 'wb') as f:
        pkl.dump(freq, f)

    with open(f'final_contour_data/amp_test/{int(a0_coeff)}_troj_amp_quad.pkl', 'wb') as f:
        pkl.dump(amp_quad, f)
        
    # # with open(f'contour_data/{int(a0_coeff)}_fund_troj_adjusted_n.pkl', 'rb') as f:
    # #     adjusted_n = pkl.load(f)

    # # with open(f'contour_data/{int(a0_coeff)}_fund_troj_freq.pkl', 'rb') as f:
    # #     freq = pkl.load(f)

    # # with open(f'contour_data/{int(a0_coeff)}_fund_troj_amp_quad.pkl', 'rb') as f:
    # #     amp_quad = pkl.load(f)

    # #sm_axis, eccentricity, phi_eccentricity
    # # return time, sm_axis, sma_slope, rad_eccen, rad_slope, phi_eccen, phi_slope, position, vel, adjusted_time, Torb, h_total, h_quad, h_oct, h_curr
    return adjusted_n, freq, amp_quad #, sm_axis, sma_slope, rad_eccen, rad_slope, phi_eccen, phi_slope

#declare constants
M_sol = 1.989e33
# M_val = 1.989e38
G = 6.67408e-8 #gravitational constant -- in cgs
#M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
#M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
#M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
# M1 = 0.997*M_val #3*1.989e34 #1.989e38 #1e9*1.989e33 #1.989e38
# M2 = 0.002*M_val #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
# M3 = 1.989e5 #0.001*M_val # M2 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
# MASS = np.array([M1, M2, M3]) #array of the bodies masses
C = 3e10 #speed of light

######## MASS RATIO PLOTS ############

M_scale = 20.0*M_sol
m2_coeff = 0.5*M_scale
m3_coeff = 0.5*M_scale

#imports
import time
import numpy as np
import pickle as pkl
from matplotlib import pyplot as plt
from matplotlib import pyplot as plt
from matplotlib import ticker, cm
import math

r0 = 30

adjusted_n, freq, amp_quad = main_pn(r0, m2_coeff, m3_coeff)

title = f"Trojan Gravitational Wave Amplitude sep={int(r0)}*r_g"

# with open(f'final_contour_data/amp_test/{int(r0)}_troj_adjusted_n.pkl', 'rb') as f:
#     adjusted_n = pkl.load(f)

# with open(f'final_contour_data/amp_test/{int(r0)}_troj_freq.pkl', 'rb') as f:
#     freq = pkl.load(f)

# with open(f'final_contour_data/amp_test/{int(r0)}_troj_amp_quad.pkl', 'rb') as f:
#     amp_quad = pkl.load(f)

plt.figure(0)
#plot GW total libration frequency
# plt.plot(np.real(fft_total), amp_total)
plt.loglog(freq[:int(adjusted_n/2)], amp_quad[:int(adjusted_n/2)])
plt.title(title)
plt.xlim(10e-4, 10e-3)
plt.ylabel('Strain') #uAmplitude nits?
plt.xlabel('Frequency (Hz)')
# plt.show()
plt.savefig(f'freq_amp_troj_{r0}_fig.png')