#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 29 13:54:01 2022

@author: vmyhaver
"""

#imports
import numpy as np
import pickle as pkl
from pn_emri_ecc_sma_save import main_pn

sma_ecc_mat = np.zeros((3,3,6))
M_sol = 1.989e33
M_scale = 20.0*M_sol
M1 = 1.0e5*M_sol
M2 = 0.5*M_scale
M3 = 0.5*M_scale
    
#r0 = 30
#v_coeff = 1.0785

r_id = 0
v_id = 0
# Check range from +/- 0.1 from r0.
for r0 in np.arange(30.1,29.9,-0.2):#(30, 14, -0.1):
    
    # NON MATRIX METHOD:
    # loop over each sep (30, 10, -1), use v0 w/ 0 eccen for each sep
    # then calculate sma, ecc, phi_ecc, and their derivatives
    # need dt to get from 30 to 29
    
    
    # Check range from +/- 1% v_coeff.
    # for v_coeff in np.arange(0.067715, 0.089285, 0.010785):
        #for lambda_coeff in np.arange(-0.1,0.1,0.01):#(-0.2,0.25,0.05): #(-0.8, 0.85, 0.05):
    
    # Set the v0 and lambda0 values.
    v_coeff = 0.10785
    lambda_coeff = 0.0
    
    # try:
    sm_axis, sma_slope, rad_eccen, rad_slope, phi_eccen, phi_slope = main_pn(r0, v_coeff, M2, M3, lambda_coeff)
    sma_ecc_mat[r_id][v_id] = np.array([sm_axis, sma_slope, rad_eccen, rad_slope, phi_eccen, phi_slope])
    
    print("r0: ", r0, " v0: ", v_coeff, " lambda_0: ", lambda_coeff)
    print(sm_axis, sma_slope, rad_eccen, rad_slope, phi_eccen, phi_slope)
    
    # v_id += 1
    
    # REPEAT FOR VO_COEFF AND LAMBDA_COEFF
    # VEL (?) AND LAMBDA WILL PROBABLY BE FIXED FOR FUND, BUT NOT TADPOLE 0.1 CASE
    
    # print('write to file: r0 = {}'.format(r0))
    with open('30_fund_troj_sma_ecc_mat.pkl', 'wb') as f:
        pkl.dump(sma_ecc_mat, f)
    
    r_id += 1

# FROM EMRI_notes.pdf:
# x, y, z = r0, v0, l0
# A, B, B = sma, rad_ecc, phi_ecc

# Calculate the gradient matrix.
delta_x = 0.2
grad_A_mat = [((sma_ecc_mat[2][0][0] - sma_ecc_mat[0][0][0])/delta_x),
              ((sma_ecc_mat[2][0][2] - sma_ecc_mat[0][0][2])/delta_x),
              ((sma_ecc_mat[2][0][4] - sma_ecc_mat[0][0][4])/delta_x)]
