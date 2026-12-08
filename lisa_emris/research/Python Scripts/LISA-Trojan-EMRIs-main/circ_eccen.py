#imports
from pn_emri import main_pn
import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import argrelextrema

#argrelextrema(x, np.less) #argrelmin

#declare constants
G = 6.67408e-8 #gravitational constant -- in cgs
M1 = 1.989e38 #1e9*1.989e33 #1.989e38
M2 = 1.989e35
M3 = M2 #1.989e5
MASS = np.array([M1, M2, M3]) #array of the bodies masses
C = 3e10 #speed of light
TOL = 1e-4

#send initial sep (a0) and eccentricity to match velocity
a0 = 30
#eccen0_30 = 1.0785
target_eccen = 0.0

#P0 = math.sqrt((a0**3.0)*(4.0 * math.pi**2.0)/ (G * (M1 + M2 + M3)))
#v0 = (2.0*math.pi*a0)/P0

def r_vals(a0, v0):
    return main_pn(a0, v0, 0)

#print(vel)
#eccen_array = [0.0]
#vel_array = [eccen0_30]

#set initial inverval [a,b]
#b_vals = [0.5,1.5]
#for target_eccen in np.arange(0.1, 1.0, 0.1):
#    for b in b_vals:
    
ecc_array = []
#eccen_dot_array = []
#sma_dot_array = []
#sep_array = []
#time_array = []
#gw_array = []
vel_array = []
r0_array = []
r_min_array = []
r_max_array = []

#for v0 in np.arange(0.5, 1.5, -1):
a = 1.0 #0 eccen
b = 1.5
mid = (a+b)/2
r_0, r_min, r_max, avg_eccen = r_vals(a0, mid)
vel_array.append(mid)
r0_array.append(r_0)
r_min_array.append(r_min)
r_max_array.append(r_max)
ecc_array.append(avg_eccen)

#last_eccen = 0
while abs(r_min - r_max) > TOL:
    if abs(r_0 - r_max) > abs(r_0 - r_min): #and avg_eccen > target_eccen: #r_0 < r_max: #abs(avg_eccen - a_eccen) > abs(avg_eccen - b_eccen): #== np.sign(avg_eccen): # < 0: #a_eccen*avg_eccen #np.sign(a_eccen) == np.sign(avg_eccen)
    #if avg_eccen < target_eccen:
        #new interval [a, mid]
        #print('b')
        a = a
        b = mid
        #new_mid = (a+mid)/2
        #b = new_mid
    #elif np.sign(b_eccen) == np.sign(avg_eccen):    
    elif abs(r_0 - r_max) < abs(r_0 - r_min): #and avg_eccen < target_eccen: #r_0 > r_min: #abs(avg_eccen - a_eccen) < abs(avg_eccen - b_eccen):
        #new interval [mid, b]
        #print('a')
        a = mid
        b = b
        #new_mid = (mid+b)/2
        #a = new_mid
    #print(avg_eccen, mid)
    #last_eccen = eccen(a0, mid)
    #last_eccen = avg_eccen
    mid = (a+b)/2
    #a_eccen = eccen(a)
    r_0, r_min, r_max, avg_eccen = r_vals(a0, mid)
    
    vel_array.append(mid)
    r0_array.append(r_0)
    r_min_array.append(r_min)
    r_max_array.append(r_max)
    ecc_array.append(avg_eccen)
    print(mid)
    print('eccen:', avg_eccen)
    print('r_0:',r_0)
    print('r_min:',r_min)
    print('r_max:',r_max, '\n')
    

#v0 = mid
#r0, r_min, r_max = main_pn(a0, v0)
#time = (time/3600.0)/8760.0
#eccen_dot, b1 = np.polyfit(time, ecc,1)
#sma_dot, b2 = np.polyfit(time, ecc,1)

#print(m)
#avg_sma_dot = sum(sma_dot)/len(sma_dot)
#avg_eccen_dot = sum(eccen_dot)/len(eccen_dot)

#delt_a = -1.0 #sep between each a0
#dt = delt_a/(sma_dot)
#target_eccen = -(avg_ecc + eccen_dot*dt)


#ecc_array.append(target_eccen)
#eccen_dot_array.append(eccen_dot)
#sma_dot_array.append(sma_dot)
#sep_array.append(a0)
#time_array.append(time)
#gw_array.append(gw)
#vel_array.append(v0)
#a0 = 
#print('new target eccen:', target_eccen)
#print('for a0 = ', a0+1)
#eccen_array.append(target_eccen)
#print('vel coeff:', mid)
#vel_array.append(mid)
#mid = (a+b)/2
#avg_eccen = eccen(mid)
#need to change something about if/elif statements 
    
plt.figure(1)
#plt.plot(vel_array, r0_array, label='r0')
#plt.plot(vel_array, r_min_array, label='r_min')
plt.plot(vel_array, r_min_array, label='r_min')
plt.plot(vel_array, r_max_array, label='r_max')
#plt.title("")
#plt.gca().invert_xaxis()
plt.legend()
plt.xlabel('v0 coeff') #units?
plt.ylabel('r vals')
plt.show()

plt.figure(1)
plt.plot(vel_array, ecc_array)
plt.xlabel('v0 coeff') #units?
plt.ylabel('eccen')
plt.show()