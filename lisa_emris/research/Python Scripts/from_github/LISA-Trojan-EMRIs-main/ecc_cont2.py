#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 29 13:54:01 2022

@author: vmyhaver
"""

#imports
import numpy as np
from matplotlib import pyplot as plt
from pn_emri import main_pn
from matplotlib import cm
from matplotlib.tri import Triangulation

v0_array = []
lambda_array = []
rad_ecc_array = []
phi_ecc_array = []
phi2_ecc_array = []
phi3_ecc_array = []

a0 = 30
v_coeff = 1.35

#for v_coeff in np.arange(1.3, 1.35, 0.05): #(0.9,1.35, 0.05): #(0.5, 1.55, 0.05):
for lambda_coeff in np.arange(-0.2,0.25,0.05): #(-0.8, 0.85, 0.05):
    try:
        avg_rad_ecc, avg_ecc_phi, avg_ecc_phi2, avg_ecc_phi3 = main_pn(a0, v_coeff, lambda_coeff)
        rad_ecc_array.append(avg_rad_ecc)
        phi_ecc_array.append(avg_ecc_phi)
        phi2_ecc_array.append(avg_ecc_phi2)
        phi3_ecc_array.append(avg_ecc_phi3)
        print(v_coeff, lambda_coeff)
    except:
        print('passed:', v_coeff, lambda_coeff)
        pass
    v0_array.append(v_coeff)
    lambda_array.append(lambda_coeff)
    
print('begin plotting')    
tri_rad = Triangulation(v0_array,lambda_array)
plt.tricontour(tri_rad, rad_ecc_array, cmap=cm.PuBu_r)
cbar = plt.colorbar()
cbar.set_label('Rad Ecc')
#plt.ylim([0,100])
#plt.gca().invert_xaxis()
plt.xlabel('v_coeff') #units?
plt.ylabel('lambda_coeff')
plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
plt.show()

plt.tricontour(tri_rad, phi_ecc_array, cmap=cm.PuBu_r)
cbar = plt.colorbar()
cbar.set_label('Phi Ecc')
#plt.ylim([0,100])
#plt.gca().invert_xaxis()
plt.xlabel('v_coeff') #units?
plt.ylabel('lambda_coeff')
plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
plt.show()

plt.tricontour(tri_rad, phi2_ecc_array, cmap=cm.PuBu_r)
cbar = plt.colorbar()
cbar.set_label('Phi2 Ecc')
#plt.ylim([0,100])
#plt.gca().invert_xaxis()
plt.xlabel('v_coeff') #units?
plt.ylabel('lambda_coeff')
plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
plt.show()

plt.tricontour(tri_rad, phi3_ecc_array, cmap=cm.PuBu_r)
cbar = plt.colorbar()
cbar.set_label('Phi3 Ecc')
#plt.ylim([0,100])
#plt.gca().invert_xaxis()
plt.xlabel('v_coeff') #units?
plt.ylabel('lambda_coeff')
plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
plt.show()