#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  7 13:16:20 2021

@author: vmyhaver
"""
import numpy as np

filename = 'fig_6_y3.txt'

a_file = open(filename, "r")

lines = a_file.readlines()
a_file.close()

new_file = open('fig_6_y4.txt', "w")
line_num = 0
for line in lines:
    #line = float(line)
    if line_num == 9:
        #break
        #print(line)
        new_file.write(line)
        line_num = -1
    else:
        #line = str(line)
        #new_file.write(line)
        pass
    line_num += 1

new_file.close()


#time = np.loadtxt("fig_6_time2.txt")
# #read y data and reshape
#loaded_y = np.loadtxt("fig_6_y2.txt")
# #array shape.reshaping to get original shape.
#y = np.reshape(loaded_y, (int(len(time)),6,3)) #loaded_y.reshape(
     #loaded_y.shape[0], loaded_y.shape[1] // y.shape[2], y.shape[2])
  #     #loaded_y.shape[0], loaded_y.shape[1] // y.shape[2], y.shape[2])
# #read dy data and reshape
#loaded_dy = np.loadtxt("fig_6_dy2.txt")
# #array shape.reshaping to get original shape.
#dy = np.reshape(loaded_dy, (int(len(time)),6,3)) #loaded_dy.reshape(
     #loaded_dy.shape[0], loaded_dy.shape[1] // dy.shape[2], dy.shape[2])
# #read stepsize data
#stepsizes = np.loadtxt("fig_6_stepsize2.txt")