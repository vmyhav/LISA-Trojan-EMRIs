#imports
from pn_emri import main_pn
import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import argrelextrema

#imports
import logging
import warnings

logging.basicConfig(level=logging.INFO)

#argrelextrema(x, np.less) #argrelmin

# #declare constants
TOL = 1e-4

#send initial sep (a0) and eccentricity to match velocity
#a0 = 30
#eccen0_30 = 1.0785
target_eccen = 0.0

ecc_array = []
vel_array = []
# r_min_array = []
# r_max_array = []

temp_ecc_array = []
temp_vel_array = []
# temp_r_min_array = []
# temp_r_max_array = []

sep_array = []
v_mins_array = []
e_mins_array = []

vel_min_ecc = 1.2 #0.9 #1.07 #1.13 #1.2
v2 = 1.4  #1.09 #1.15 #1.23
step = 1
for a0 in range(12,9,-1):
    v1 = vel_min_ecc + 0.01
    for v in np.arange(v1,v2,TOL):
        avg_eccen = main_pn(a0, v, 0)
        print('v,e:', v, avg_eccen)
        temp_ecc_array.append(avg_eccen)
        temp_vel_array.append(v)
        # temp_r_min_array.append(r_min)
        # temp_r_max_array.append(r_max)
        
        if (len(temp_ecc_array) >= 2) and (avg_eccen > temp_ecc_array[-2]):
            break
        
    ecc_array.append(temp_ecc_array)
    vel_array.append(temp_vel_array)
    # r_min_array.append(temp_r_min_array)
    # r_max_array.append(temp_r_max_array)
    
        
    min_ecc_inds = argrelextrema(np.array(temp_ecc_array), np.less)
    print(min_ecc_inds)
    min_ecc_indx = min_ecc_inds[0][0]
    min_ecc = temp_ecc_array[min_ecc_indx]
    vel_min_ecc = temp_vel_array[min_ecc_indx]
    print('min vals (a0, v, e):', a0, vel_min_ecc, min_ecc)
    sep_array.append(a0)
    v_mins_array.append(vel_min_ecc)
    e_mins_array.append(min_ecc)
    
    temp_ecc_array = []
    temp_vel_array = []
    # temp_r_min_array = []
    # temp_r_max_array = []
    
    if step == 2:
        step = 1
        v1 += 0.01
        v2 += 0.01
    else:
        step += 1
    #v1 += 0.02 #0.01
    #v2 += 0.02 #0.01
    print('v range:', vel_min_ecc, v2)
    
    
    
# plt.figure(1)
# plt.plot(sep_array, v_mins_array)
# plt.gca().invert_xaxis()
# plt.xlabel('a0 coeff') #units?
# plt.ylabel('vel at 0 (min) eccen')
# plt.show()

#plt.figure(1)
# #plt.plot(vel_array, r0_array, label='r0')
# #plt.plot(vel_array, r_min_array, label='r_min')
# plt.plot(vel_array, r_min_array, label='r_min')
# plt.plot(vel_array, r_max_array, label='r_max')
# #plt.title("")
# #plt.gca().invert_xaxis()
# plt.legend()
# plt.xlabel('v0 coeff') #units?
# plt.ylabel('r vals')
# plt.show()

# plt.figure(1)
# plt.plot(vel_array, ecc_array)
# plt.xlabel('v0 coeff') #units?
# plt.ylabel('eccen')
# plt.show()