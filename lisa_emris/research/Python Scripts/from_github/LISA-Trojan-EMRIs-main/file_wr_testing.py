#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  7 13:40:24 2021

@author: vmyhaver
"""

import numpy as np

time = np.loadtxt("fig_6_time3.txt")
# #read y data and reshape
loaded_y = np.loadtxt("fig_6_y3.txt")
# #read stepsize data
# #array shape.reshaping to get original shape.
y = np.reshape(loaded_y, (int(len(time)),6,3)) #loaded_y.reshape(
     #loaded_y.shape[0], loaded_y.shape[1] // y.shape[2], y.shape[2])
  #     #loaded_y.shape[0], loaded_y.shape[1] // y.shape[2], y.shape[2])
# #read dy data and reshape
loaded_dy = np.loadtxt("fig_6_dy3.txt")
# #array shape.reshaping to get original shape.
dy = np.reshape(loaded_dy, (int(len(time)),6,3)) #loaded_dy.reshape(
     #loaded_dy.shape[0], loaded_dy.shape[1] // dy.shape[2], dy.shape[2])
stepsizes = np.loadtxt("fig_6_stepsize3.txt")
     
print(time.shape)
print(stepsizes.shape)
print(y.shape)
print(dy.shape)

#time2 = np.loadtxt("fig_6_time2.txt")

#length = len(time2)

#y = y[:length,:,:]

#dy = dy[:length,:,:]

#stepsizes = stepsizes[:length]

#write to text file to store time and state data
#np.savetxt("fig_7_time.txt", time)

# reshaping the y np.array from 3D to 2D matrice.
#y_reshaped = y.reshape(y.shape[0], -1)
# # saving reshaped y np.array to txt file.
#np.savetxt("fig_6_y2.txt", y_reshaped)

# # reshaping the dy np.array from 3D to 2D matrice.
#dy_reshaped = dy.reshape(dy.shape[0], -1)
# # saving reshaped dy np.array to txt file.
#np.savetxt("fig_6_dy2.txt", dy_reshaped)

#np.savetxt("fig_6_stepsize2.txt", stepsizes)