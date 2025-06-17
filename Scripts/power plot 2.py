#power plot 2
from pn_emri import main_pn
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import ticker, cm
import math
#import sys

#troj
vel_eccen0_dict = {30: 1.0762, 29: 1.0794, 28: 1.0829, 27: 1.0867, 26: 1.0909, 25: 1.0955, 24: 1.1006, 23: 1.1063, 22: 1.1126, 
                    21: 1.1197, 20: 1.1278, 19: 1.1369, 18: 1.1476, 17: 1.1601, 16: 1.1748, 15: 1.1927, 14: 1.2146} #, 13: 1.2302}
#single
#v_eccen0_dict = {30: 1.0771, 29: 1.0803, 28: 1.0838, 27: 1.0877, 26: 1.0919, 25: 1.0965, 24: 1.1016, 23: 1.1073, 22: 1.1136, 
#21: 1.1208, 20: 1.1289, 19: 1.1381, 18: 1.1488, 17: 1.1613, 16: 1.1762, 15: 1.1940, 14: 1.2101}

timet = []
#sm_axis = []
freqt = []
powert = []
#print(np.arange(19.1,30, 0.1))
a0_listt = np.arange(30.0, 13.9, -0.10)
#print(a0_list)
#print('b4 list')
for a0_coefft in a0_listt:
    #print('in loop')
    int_a0 = math.trunc(a0_coefft)
    tt, at, ft, pt = main_pn(a0_coefft, vel_eccen0_dict[int_a0], 0) #troj ecc=0 30 r_g
    timet.append(tt)
    #sm_axis.extend(a)
    freqt.append(ft)
    #p = np.array(p)
    pt = [x / (1.496*(10**13)) for x in pt]
    #pt = pt[:len(ft)]
    powert.append(pt)
    print('a0_coeff:', a0_coefft)
    
    
    
    #plt.figure(1)
    #plt.plot(ft, pt)
    #plt.legend()
    #plt.xlim([0.0001,0.0002])
    #plt.title("Gravitational Wave Amplitude")
    #plt.ylabel('Amplitude (AU)') #units?
    #plt.xlabel('Frequency (Hz)')
    #plt.show()
#power = np.array(power)
print('begin plotting')    
plt.contourf(a0_listt, ft, np.array(powert).T, locator=ticker.LogLocator(), cmap=cm.PuBu_r)
cbar = plt.colorbar()
cbar.set_label('Amplitude (Au)')
#plt.ylim([0,100])
plt.title('Gravitational Wave Amplitude')
plt.gca().invert_xaxis()
plt.ylabel('Frequency (Hz)') #units?
plt.xlabel('Separation (r_g)')
plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
plt.show()
        
#powerA = []
#for l in power:
#    powerA.append([x / (1.496*10^13) for x in l])