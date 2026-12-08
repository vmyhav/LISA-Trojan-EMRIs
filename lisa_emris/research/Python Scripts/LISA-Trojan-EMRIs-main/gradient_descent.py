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
lam0 = 0.1

# change in variable
eps_r = 0.1
eps_v = 0.1
eps_l = 0.1

# step size
n = 2

# initialize matrix arrays
input_list = []
output_list = []
delta_output_list = []

# add initial input to array
in0 = np.array([[r0], [v0], [lam0]])
input_list.append(in0)

# # calculate initial output
# sma0, rad_ecc0, phi_ecc0 = main_pn(r0, v0, lam0)
# f0 = np.array([[ sma0 ], [ rad_ecc0 ], [ phi_ecc0 ]])
# output_list.append(f0)

for i in range(n):
    
    # set input variables
    r = input_list[i][0][0]
    v = input_list[i][1][0]
    l = input_list[i][2][0]
    
    # calculate output -- call 1
    sma, rad_ecc, phi_ecc = main_pn(r, v, l)

    # add output to array
    f = np.array([[ sma ], [ rad_ecc ], [ phi_ecc ]])
    output_list.append(f)

    # calculate output variables, making small changes to each initial parameter -- call 2-4
    sma_r, rad_ecc_r, phi_ecc_r = main_pn((r + eps_r), v, l)
    sma_v, rad_ecc_v, phi_ecc_v = main_pn(r, (v + eps_v), l)
    sma_l, rad_ecc_l, phi_ecc_l = main_pn(r, v, (l + eps_l))
    
    # calculate gradient matrix
    delta_A = np.array([[ (sma_r - sma)/eps_r, (rad_ecc_r - rad_ecc)/eps_r, (phi_ecc_r - phi_ecc)/eps_r ],
                       [ (sma_v - sma)/eps_v, (rad_ecc_v - rad_ecc)/eps_v, (phi_ecc_v - phi_ecc)/eps_v ],
                       [ (sma_l - sma)/eps_l, (rad_ecc_l - rad_ecc)/eps_l, (phi_ecc_l - phi_ecc)/eps_l ]] )
    
    # calculate f( r0 + eps_r, v0 + eps_v, lam0 + eps_l ) --> [sma, rad_ecc, phi_ecc]
    delta_f = f + ( delta_A * np.array([ [eps_r], [eps_v], [eps_l] ]) )
    delta_output_list.append(delta_f)
    
    scalar_factor = 0.5
    delta_output = np.array([ [delta_f[0][0] - sma],
                              [delta_f[1][0] - rad_ecc],
                              [delta_f[2][0] - phi_ecc]])
    delta_input = np.linalg.inv(delta_A) * (scalar_factor * delta_output)
    
    
    next_input = np.array([ [r0 + delta_input[0][0]],
                            [v0 + delta_input[1][0]],
                            [lam0 + delta_input[2][0]] ])
    input_list.append(next_input)

print(input_list)