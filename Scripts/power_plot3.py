#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar 11 11:59:33 2022

@author: vmyhaver
"""

plt.contourf(a0_list2, f2[:150], np.array(power).T, locator=ticker.LogLocator(), cmap=cm.PuBu_r)
cbar = plt.colorbar()
cbar.set_label('Amplitude (AU)')
plt.ylim([0,0.0005])
plt.gca().invert_xaxis()
plt.xlim([30,10.1])
plt.title('Gravitational Wave Amplitude')
plt.ylabel('Frequency (Hz)') #units?
plt.xlabel('Separation (r_g)')
plt.show()

powerA = []
for l in power:
    powerA.append([x / (1.496*10^13) for x in l])
    
plt.contourf(a0_list2, f2[:150], np.array(power).T, locator=ticker.LogLocator(), cmap=cm.PuBu_r)
cbar = plt.colorbar()
cbar.set_label('Amplitude (cm)')
plt.ylim([0,0.0005])
plt.gca().invert_xaxis()
plt.xlim([30,10.1])
plt.title('Gravitational Wave Amplitude')
plt.ylabel('Frequency (Hz)') #units?
plt.xlabel('Separation (r_g)')
plt.show()

plt.contourf(a0_list6, f6, np.array(power606).T, locator=ticker.LogLocator(), cmap=cm.PuBu_r)
cbar = plt.colorbar()
cbar.set_label('Amplitude (cm)')
plt.ylim([0,0.0005])
plt.gca().invert_xaxis()
#plt.xlim([30,10.1])
plt.title('Gravitational Wave Amplitude')
plt.ylabel('Frequency (Hz)') #units?
plt.xlabel('Separation (r_g)')
plt.show()

plt.contourf(a0_list66, f66, np.array(power60).T, locator=ticker.LogLocator(), cmap=cm.PuBu_r)
cbar = plt.colorbar()
cbar.set_label('Amplitude (cm)')
plt.ylim([0,0.0005])
plt.gca().invert_xaxis()
plt.title('Gravitational Wave Amplitude')
plt.ylabel('Frequency (Hz)') #units?
plt.xlabel('Separation (r_g)')
plt.show()

ticks=range(vmin, vmax+5, 5)
format=ticker.FuncFormatter(fmt)
cbar.ax.locator_params(nbins=5)
ticks=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
view_limits


sing_amp_norm = []
temp_norm = []
for l in powerA:
    temp_norm = []
    for a in l:
        b = a/maxA
        temp_norm.append(b)
    sing_amp_norm.append(temp_norm)

sing_amp_norm = []
temp_norm = []
max_as = []
for l in powerA:
    temp_maxA = max(l)
    max_as.append(temp_maxA)
    for a in l:
        b = a/maxA
        temp_normt.append(b)
    
maxA = max(max_as)

powert3 = []
for f in powert2:
    f_new = f[:37324]
    powert3.append(f_new)
    
temp_normt = []
powert_norm = []
max_as = []
for l in powert3:
    temp_maxA = max(l)
    max_as.append(temp_maxA)
    for a in l:
        b = a/maxA
        temp_normt.append(b)
    powert_norm.append(temp_normt)