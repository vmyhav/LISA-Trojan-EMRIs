#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 29 13:54:01 2022

@author: vmyhaver
"""

#imports
import numpy as np
from pn_emri import main_pn

v0_array = []
lambda_array = []
rad_ecc_array = []
phi_ecc_array = []
phi2_ecc_array = []
phi3_ecc_array = []

#r0 = 30
#v_coeff = 1.0785

# Check range from +/- 0.1 from r0.
for r0 in np.arange(30.1,29.9,-0.1):#(30, 14, -0.1):
    # Check range from +/- 1% v_coeff.
    for v_coeff in np.arange(0.067715,1.089285,0.010785):
        #for lambda_coeff in np.arange(-0.1,0.1,0.01):#(-0.2,0.25,0.05): #(-0.8, 0.85, 0.05):
        lambda_coeff = 0.0
        try:
            rad_ecc, ecc_phi, ecc_phi2, ecc_phi3 = main_pn(r0, v_coeff, lambda_coeff)
            rad_ecc_array.append(rad_ecc)
            phi_ecc_array.append(ecc_phi)
            phi2_ecc_array.append(ecc_phi2)
            phi3_ecc_array.append(ecc_phi3)
            v0_array.append(v_coeff)
            lambda_array.append(lambda_coeff)
            print(v_coeff, lambda_coeff)
        except:
            print('passed:', v_coeff, lambda_coeff)
            pass
    print('write to file: a0 = {}'.format(r0))
    filename = '/Users/vmyhaver/Desktop/Research/txt_files/troj_ecc_contour_{}.txt'.format(r0)
    write_file = open(filename, 'w')
    write_file.write('v0_array = {} \n'.format(v0_array))
    write_file.write('lambda_array = {} \n'.format(lambda_array))
    write_file.write('rad_ecc_array = {} \n'.format(rad_ecc_array))
    write_file.write('phi_ecc_array = {} \n'.format(phi_ecc_array))
    write_file.write('phi2_ecc_array = {} \n'.format(phi2_ecc_array))
    write_file.write('phi3_ecc_array = {} \n'.format(phi3_ecc_array))
    write_file.close()