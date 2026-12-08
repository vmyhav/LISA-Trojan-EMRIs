#imports
from pn_emri import main_pn
import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import argrelextrema
import copy

# #declare constants
TOL = 1e-5

#send initial sep (a0) and eccentricity to match velocity
#a0 = 30
#vel_eccen0 = 1.0762
target_eccen = 0.1

#troj
vel_eccen0_dict = {30: 1.0762, 29: 1.0794, 28: 1.0829, 27: 1.0867, 26: 1.0909, 25: 1.0955, 24: 1.1006, 23: 1.1063, 22: 1.1126, 
                   21: 1.1197, 20: 1.1278, 19: 1.1369, 18: 1.1476, 17: 1.1601, 16: 1.1748, 15: 1.1927, 14: 1.2146} #, 13: 1.2302}
#single
#v_eccen0_dict = {30: 1.0771, 29: 1.0803, 28: 1.0838, 27: 1.0877, 26: 1.0919, 25: 1.0965, 24: 1.1016, 23: 1.1073, 22: 1.1136, 
#21: 1.1208, 20: 1.1289, 19: 1.1381, 18: 1.1488, 17: 1.1613, 16: 1.1762, 15: 1.1940, 14: 1.2101}

def eccen(a0, v0, lambda0):
    return main_pn(a0, v0, lambda0)[0]

#set initial inverval [a,b]
#b_vals = [0.5,1.5]
#for target_eccen in np.arange(0.1, 1.0, 0.1):
#    for b in b_vals:
    
rad_ecc_array = []
phi_ecc_array = []
eccen_dot_array = []
sma_dot_array = []
sep_array = []
time_array = []
#gw_array = []
vel_array = []
target_ecc_array = []

#target_ecc_array.append(target_eccen)


for a0 in np.arange(30, 20, -1):
    #for target_eccen in np.arange(0.1, 0.6, 0.1):
    #a0 = 30
    a = vel_eccen0_dict[a0]
    #a = vel_eccen0 #0 eccen
    b = 1.5
    mid = (a+b)/2
    avg_eccen = eccen(a0, mid, 0)
    last_eccen = 0
    while abs(avg_eccen - target_eccen) > TOL and (last_eccen != avg_eccen):
        if avg_eccen > target_eccen: #abs(avg_eccen - a_eccen) > abs(avg_eccen - b_eccen): #== np.sign(avg_eccen): # < 0: #a_eccen*avg_eccen #np.sign(a_eccen) == np.sign(avg_eccen)
        #if avg_eccen < target_eccen:
            #new interval [a, mid]
            #print('b')
            a = a
            b = mid
            #new_mid = (a+mid)/2
            #b = new_mid
        #elif np.sign(b_eccen) == np.sign(avg_eccen):    
        elif avg_eccen < target_eccen: #abs(avg_eccen - a_eccen) < abs(avg_eccen - b_eccen):
            #new interval [mid, b]
            #print('a')
            a = mid
            b = b
            #new_mid = (mid+b)/2
            #a = new_mid
        print('eccen, mid:', avg_eccen, mid)
        last_eccen = copy.copy(avg_eccen)#eccen(a0, mid)
        print('old eccen:', last_eccen)
        #last_eccen = avg_eccen
        #print('old mid:', mid)
        mid = (a+b)/2
        print('new mid:', mid)
        v0 = mid
        print('vels:', a, mid, b)
        avg_eccen, phi_eccen, time = main_pn(a0, v0, 0) #, sma_dot, eccen_dot
        print('rad eccen:', avg_eccen)
        print('phi eccen:', phi_eccen, '\n')
        #print('last eccen:', last_eccen)
    #time = (time/3600.0)/8760.0

    # #eccen slope (eccen_dot)
    # mins_ecc = argrelextrema(ecc, np.less)
    # mins1e_ind = mins_ecc[0][0]
    # mins2e_ind = mins_ecc[0][-1]
    # #print(mins1_ind, mins2_ind)
    # change_ecc = ecc[mins2e_ind] - ecc[mins1e_ind]
    # #print(change_ecc)
    # change_timee = time[mins2e_ind] - time[mins1e_ind]
    # #print(change_time)
    # eccen_dot = change_ecc / change_timee
    # #print(eccen_dot)
    
    # #sma slope (sma_dot)
    # mins_sma = argrelextrema(sma, np.less)
    # mins1s_ind = mins_sma[0][0]
    # mins2s_ind = mins_sma[0][-1]
    # #print(mins1_ind, mins2_ind)
    # change_sma = sma[mins2s_ind] - sma[mins1s_ind]
    # #print(change_ecc)
    # change_times = time[mins2s_ind] - time[mins1s_ind]
    # #print(change_time)
    # sma_dot = change_sma / change_times
    # print(sma_dot)
    
    
    # eccen_dot2, b1 = np.polyfit(time, ecc,1)
    # sma_dot2, b2 = np.polyfit(time, sma,1)
    
    # print(m)
    # avg_sma_dot = sum(sma_dot)/len(sma_dot)
    # avg_eccen_dot = sum(eccen_dot)/len(eccen_dot)
    
    delt_a = -1.0 #sep between each a0
    dt = delt_a/(sma_dot)
    target_eccen = (avg_eccen + eccen_dot*dt)

    print('target eccen:', target_eccen)
    #print('for a0 = ', a0)
    print('final vals (a0, v0, rad_eccen, phi_eccen):', a0, v0, avg_eccen, phi_eccen, '\n')
    rad_ecc_array.append(avg_eccen) #target_eccen)
    phi_ecc_array.append(phi_eccen)
    #eccen_dot_array.append(eccen_dot)
    #sma_dot_array.append(sma_dot)
    sep_array.append(a0)
    time_array.append(time)
    #gw_array.append(gw)
    vel_array.append(v0)
    #a0 = 
    #print('new target eccen:', target_eccen)
    #print('for a0 = ', a0-1)
    target_ecc_array.append(target_eccen)
    #print('vel coeff:', mid)
    #vel_array.append(mid)
    #mid = (a+b)/2
    #avg_eccen = eccen(mid)
        
    #print('v0, avg_eccen:', vel_array, rad_ecc_array)
    
plt.figure(1)
plt.plot(sep_array, rad_ecc_array)
plt.gca().invert_xaxis()
plt.xlabel('sep (r_g)')
plt.ylabel('eccentricity')
plt.show()

plt.plot(sep_array, phi_ecc_array)
plt.gca().invert_xaxis()
plt.xlabel('sep (r_g)')
plt.ylabel('eccentricity')
plt.show()

# plt.plot(sep_array, vel_array)
# plt.gca().invert_xaxis()
# plt.xlabel('sep (r_g)') 
# plt.ylabel('vel')
# plt.show()

# plt.plot(sep_array, sma_dot_array)
# plt.gca().invert_xaxis()
# plt.xlabel('sep (r_g)')
# plt.ylabel('sma_dot')
# plt.show()

# plt.plot(vel_array, ecc_array)
# plt.gca().invert_xaxis()
# plt.xlabel('vel')
# plt.ylabel('ecc')
# plt.show()