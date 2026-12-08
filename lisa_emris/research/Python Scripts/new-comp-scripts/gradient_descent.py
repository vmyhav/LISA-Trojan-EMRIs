#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 17 16:26:27 2023

@author: myhaver
"""

from pn_emri_troj_cont import main_pn
import numpy as np

# gradient decent algorithm for non-lin functions
# func: rad_ecc, phi_ecc, sma = f( r0, v0, lam0 )

# initial guesses
r0 = 30.0
v0 = 1.0
lam0 = 0.0

# change in variable
eps_r = 0.01
eps_v = 0.01 #0.1 is too large
eps_l = 0.01

target_sma = 30.0
target_rad_ecc = 0.15 #0.0
target_phi_ecc = 0.05 #0.0

# num of steps
# n = 20
# TOL = 1e-2
    
# initialize matrix arrays
input_list = []
output_list = [[[0], [0], [0]]]
#delta_output_list = []

# add initial input to array
in0 = np.array([[r0], [v0], [lam0]])
input_list.append(in0)

#for i in range(n):
# for tol in [1e-1, 1e-2, 1e-3, 1e-4]:
#     print('tolerence:', tol)
#     # if tol == 1e-2:
#     #     eps_v = 1e-3
#     #     eps_l = 1e-3
#     # if tol == 1e-3:
#     #     eps_v = 1e-4
#     #     eps_l = 1e-4
#     print('eps_vals (r,v,l):', eps_r, eps_v, eps_l)
# while (abs(output_list[-1][0][0] - target_sma) > tol) or (abs(output_list[-1][1][0] - target_rad_ecc) > tol) or (abs(output_list[-1][2][0] - target_phi_ecc) > tol):
while (abs(output_list[-1][0][0] != target_sma)) or (abs(output_list[-1][1][0] != target_rad_ecc)) or (abs(output_list[-1][2][0] != target_phi_ecc)):
    # set input variables
    r = input_list[-1][0][0]
    v = input_list[-1][1][0]
    l = input_list[-1][2][0]
    
    print("input: ", input_list[-1])
    
    # calculate output -- call 1
    sma, rad_ecc, phi_ecc = main_pn(r, v, l)

    # add output to array
    f = np.array([[ sma ], [ rad_ecc ], [ phi_ecc ]])
    output_list.append(f)
    
    print("output: ", output_list[-1])

    # calculate output variables, making small changes to each initial parameter -- call 2-4
    sma_r, rad_ecc_r, phi_ecc_r = main_pn((r + eps_r), v, l)
    sma_v, rad_ecc_v, phi_ecc_v = main_pn(r, (v + eps_v), l)
    sma_l, rad_ecc_l, phi_ecc_l = main_pn(r, v, (l + eps_l))
    
    # what should I rename this or delta_output.. difference?
    # variables in 57-59 should make up delta_output --> make matrix and then print out
    #adjust col/row similar to delta_A (transpose)
    delta_output_mat = np.array([ [ sma_r, sma_v, sma_l ],
                                  [ rad_ecc_r, rad_ecc_v, rad_ecc_l ],
                                  [ phi_ecc_r, phi_ecc_v, phi_ecc_l ] ])
    
    print("delta_output_matrix: ", delta_output_mat)
    
    # calculate gradient matrix
    delta_A = np.array([[ (sma_r - sma)/eps_r, (sma_v - sma)/eps_v, (sma_l - sma)/eps_l ],
                       [ (rad_ecc_r - rad_ecc)/eps_r, (rad_ecc_v - rad_ecc)/eps_v, (rad_ecc_l - rad_ecc)/eps_l ],
                       [ (phi_ecc_r - phi_ecc)/eps_r, (phi_ecc_v - phi_ecc)/eps_v, (phi_ecc_l - phi_ecc)/eps_l ]] )
    
    print("delta_A: ", delta_A)
    
    # calculate f( r0 + eps_r, v0 + eps_v, lam0 + eps_l ) --> [sma, rad_ecc, phi_ecc]
    #delta_f = f + ( delta_A * np.array([ [eps_r], [eps_v], [eps_l] ]) )

    scalar_factor = 1.0
    # if tol == 1e-2:
    #     scale_factor = 0.75
    # elif tol == 1e-3:
    #     scale_factor = 0.5
    
    # (A,B,C) are target variables
    delta_output = np.array([ [target_sma - sma],
                              [target_rad_ecc - rad_ecc],
                              [target_phi_ecc - phi_ecc]])
    #delta_output_list.append(delta_output)
    
    delta_input = np.matmul(np.linalg.inv(delta_A),(scalar_factor * delta_output))
    
    next_input = np.array([ [input_list[-1][0][0] + delta_input[0][0]], # double check i or i-1
                            [input_list[-1][1][0] + delta_input[1][0]],
                            [input_list[-1][2][0] + delta_input[2][0]] ])
    input_list.append(next_input)
        
        # if output_list matches target, break
        # change this to arrays matching
        
        # if (output_list[i][0][0] == target_sma) and (output_list[i][0][1] == target_rad_ecc) and (output_list[i][0][2] == target_phi_ecc):
        #     break