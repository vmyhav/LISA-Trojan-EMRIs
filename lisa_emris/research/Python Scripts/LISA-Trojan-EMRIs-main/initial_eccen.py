#imports
from pn_emri import main_pn
import math
import numpy as np
from scipy import optimize
from matplotlib import pyplot as plt

#declare constants
G = 6.67408e-8 #gravitational constant -- in cgs
M1 = 1.989e38 #1e9*1.989e33 #1.989e38
M2 = 1.989e34
M3 = M2
MASS = np.array([M1, M2, M3]) #array of the bodies masses
C = 3e10 #speed of light
TOL = 1e-5

#send initial sep (a0) and eccentricity to match velocity
a0 = 30
eccen0_30 = 1.0785
#target_eccen = 0.1

#P0 = math.sqrt((a0**3.0)*(4.0 * math.pi**2.0)/ (G * (M1 + M2 + M3)))
#v0 = (2.0*math.pi*a0)/P0

def eccen(v0):
    return main_pn(a0, v0)
#eccen = main_pn(a0, v0)

#vel = optimize.bisect(eccen, 6e14, 7e14)
#665250236922618.4
#6.6525*1e14

#print(vel)
eccen_array = [0.0]
vel_array = [eccen0_30]

#set initial inverval [a,b]
b_vals = [0.5,1.5]
for target_eccen in np.arange(0.1, 1.0, 0.1):
    for b in b_vals:
        #b = 0.5
        a = eccen0_30 #0 eccen
        #b = 1.5
        mid = (a+b)/2
        avg_eccen = eccen(mid)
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
                #b = b
            print(avg_eccen, mid)
            last_eccen = eccen(mid)
            #last_eccen = avg_eccen
            mid = (a+b)/2
            #a_eccen = eccen(a)
            avg_eccen = eccen(mid)
            #b_eccen = eccen(b)
        print('target eccen:', target_eccen)
        eccen_array.append(target_eccen)
        print('vel coeff:', mid)
        vel_array.append(mid)
        #mid = (a+b)/2
        #avg_eccen = eccen(mid)
    #need to change something about if/elif statements 

plt.figure(1)
plt.plot(eccen_array, vel_array)
#plt.title("")
plt.ylabel('vel coeff') #units?
plt.xlabel('eccentricity')
#plt.show()