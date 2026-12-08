# -*- coding: utf-8 -*-
"""PN EMRI System"""

#imports
import numpy as np
from matplotlib import pyplot as plt
import math
from scipy.integrate import solve_ivp
import pickle as pkl
from scipy.optimize import curve_fit
# from scipy.integrate import trapezoid
# from scipy.integrate import simpson
# from scipy.signal import argrelextrema
# from matplotlib import animation
# from PIL import Image 
# import PIL
# import copy

#differential equation called in Runge-Kutta method
#pass state = position and momentum of each body at each timestep [pos1, pos2, pos3, moment1, moment2, moment3]
#@profile
def dydt(state):
  #flags determine which newtonian/PN terms are used in eqns of motion
  flag_N = 1
  flag_1PN = 1
  flag_25PN = 1

  #declare variables
  n_vec = np.zeros(shape=(3,3,3))
  r_vec = np.zeros(shape=(3,3,3))
  rdot = np.zeros(shape=(3,3))
  r_vecdot = np.zeros(shape=(3,3,3))
  xdot = np.zeros(shape=(3,3))
  pdot = np.zeros(shape=(3,3))
  chi_dot = np.zeros(shape=(3,3))

  #position of body 1,2,3
  pos = [state[0].transpose(), state[1].transpose(), state[2].transpose()]
  #momentum of body 1,2,3
  momentum = [state[3].transpose(), state[4].transpose(), state[5].transpose()]

  #distance of each body from another
  r12 = np.linalg.norm(pos[0] - pos[1])
  r13 = np.linalg.norm(pos[0] - pos[2])
  r23 = np.linalg.norm(pos[1] - pos[2])
  r = [[0,r12,r13],[r12,0,r23],[r13,r23,0]]  #r1(1,2,3),r2(1,2,3),r3(1,2,3)

  #calculate newtonian term to determine r_vecdot below
  #xdot is zeroed out when entering newtonian flag
  for alpha in range(3):
    xdot[alpha] += momentum[alpha]/MASS[alpha]

  #Bonetti eqn (7) -- includes all eqns in this block
  for alpha in range(3):
    for beta in range(3):
      if alpha != beta:
        r_vec[alpha][beta] = (pos[alpha] - pos[beta])
        n_vec[alpha][beta] = r_vec[alpha][beta] / np.linalg.norm(r_vec[alpha][beta]) #/r
        r_vecdot[alpha][beta] = xdot[alpha] - xdot[beta] 
        rdot[alpha][beta] = np.dot(r_vec[alpha][beta], r_vecdot[alpha][beta])/np.linalg.norm(r_vec[alpha][beta]) #/r
  
  #declare Kronecker delta variable
  delta = np.array([np.zeros(3)]*(3))

  #calculate Kronecker delta
  for i in range(3):
    for j in range(3):
      if i == j:
        delta[i][j] = 1
      else:
        delta[i][j] = 0

  ## update equations of motion ##
  #for following blocks: alpha, beta, gamma = massed bodies, i,j,k = coordinates of each body

  #calculate 0PN (Newtonian term)
  if flag_N == 1:
    #zero out xdot variable
    xdot = np.zeros(shape=(3,3))
    #equations from Bonetti (A1)
    for alpha in range(3):
      for beta in range(3):
        #calculate momentum (xdot)
        if beta == alpha:
          xdot[alpha] += momentum[beta]/MASS[beta]
        for gamma in range(3):
          #calculate deriv momentum (pdot)
          if beta != gamma:
            if beta == alpha:
              pdot[alpha] += (0.5 * G * MASS[beta]*MASS[gamma] * (-n_vec[beta][gamma]))/((r[beta][gamma]) ** 2.0)
            if gamma == alpha:
              pdot[alpha] += (0.5 * G * MASS[gamma]*MASS[beta] * (-n_vec[gamma][beta]))/((r[gamma][beta]) ** 2.0)

  
  #calculate 1PN term
  #equations from Bonetti (A2)
  if flag_1PN == 1:
    #calculate momentum (xdot)
    for alpha in range(3):
      term1 = np.zeros(3)
      term2_sum = np.zeros(3)
      for beta in range(3):
        if beta == alpha:
          term1 += (-1.0/(2.0*C**2.0*(MASS[beta]**3.0)))*(np.linalg.norm(momentum[beta])**(2.0))*momentum[beta]
        for gamma in range(3):
          if beta != gamma:
            if beta == alpha:
              term2_sum += (1.0/r[beta][gamma])*(12.0*(MASS[gamma]/MASS[beta])*momentum[beta])
              term2_sum += (1.0/r[beta][gamma])*(-7.0*momentum[gamma])
              term2_sum += (1.0/r[beta][gamma])*(-n_vec[beta][gamma]*(np.dot(n_vec[beta][gamma],momentum[gamma])))
            if gamma == alpha:
              term2_sum += (1.0/r[beta][gamma])*(-7.0*momentum[beta])
              term2_sum += (1.0/r[beta][gamma])*(-n_vec[beta][gamma]*(np.dot(n_vec[beta][gamma],momentum[beta])))
      term2 = (-G/(4.0*C**2.0))*term2_sum
      xdot[alpha] += term1 + term2
      


    #calculate deriv momentum (pdot)
    for alpha in range(3):
      term1_sum = np.zeros(3)
      term2_sum = np.zeros(3)
      for beta in range(3):
        for gamma in range(3):
          if beta != gamma:
            if beta == alpha:
              term1_sum += (n_vec[beta][gamma]/(r[beta][gamma])**2)*(6*(MASS[gamma]/MASS[beta])*np.linalg.norm(momentum[beta])**2) 
              term1_sum += (n_vec[beta][gamma]/(r[beta][gamma])**2)*((-7*(np.dot(momentum[beta], momentum[gamma]))))
              term1_sum += (n_vec[beta][gamma]/(r[beta][gamma])**2)*(-((np.dot(n_vec[beta][gamma],momentum[beta]))*(np.dot(n_vec[beta][gamma],momentum[gamma]))))
              term1_sum += -(1/r[beta][gamma])*(-(momentum[beta]/r[beta][gamma] - (((np.dot(n_vec[beta][gamma],momentum[beta]))/r[beta][gamma])*n_vec[beta][gamma]))*(np.dot(n_vec[beta][gamma],momentum[gamma])))
              term1_sum += -(1/r[beta][gamma])*(-(np.dot(n_vec[beta][gamma],momentum[beta]))*((momentum[gamma]/r[beta][gamma])-((np.dot(n_vec[beta][gamma],momentum[gamma])/r[beta][gamma])*(n_vec[beta][gamma]))))
            if gamma == alpha:
              term1_sum += (-n_vec[beta][gamma]/(r[beta][gamma])**2)*(6*(MASS[gamma]/MASS[beta])*np.linalg.norm(momentum[beta])**2)  ## -n[i][j] = n[j][i]
              term1_sum += (-n_vec[beta][gamma]/(r[beta][gamma])**2)*((-7*(np.dot(momentum[beta], momentum[gamma]))))
              term1_sum += (-n_vec[beta][gamma]/(r[beta][gamma])**2)*(-((np.dot(n_vec[beta][gamma],momentum[beta]))*(np.dot(n_vec[beta][gamma],momentum[gamma]))))
              term1_sum += (1/r[beta][gamma])*(-(momentum[beta]/r[beta][gamma] - (((np.dot(n_vec[beta][gamma],momentum[beta]))/r[beta][gamma])*n_vec[beta][gamma]))*(np.dot(n_vec[beta][gamma],momentum[gamma])))
              term1_sum += (1/r[beta][gamma])*(-(np.dot(n_vec[beta][gamma],momentum[beta]))*((momentum[gamma]/r[beta][gamma])-((np.dot(n_vec[beta][gamma],momentum[gamma])/r[beta][gamma])*(n_vec[beta][gamma]))))
          for kappa in range(3):
            if beta != gamma:
              if beta != kappa:
                if beta == alpha:
                  term2_sum += MASS[beta]*MASS[gamma]*MASS[kappa]*(n_vec[beta][gamma]/(r[beta][kappa]*(r[beta][gamma])**2.0))
                  term2_sum += MASS[beta]*MASS[gamma]*MASS[kappa]*(n_vec[beta][kappa]/(r[beta][gamma]*(r[beta][kappa])**2.0))
                if gamma == alpha:
                  term2_sum += MASS[beta]*MASS[gamma]*MASS[kappa]*(n_vec[gamma][beta]/(r[beta][kappa]*(r[beta][gamma])**2.0))
                if kappa == alpha:
                  term2_sum += MASS[beta]*MASS[gamma]*MASS[kappa]*(n_vec[kappa][beta]/(r[beta][gamma]*(r[beta][kappa])**2.0))
      term1 = (-G/(4.0*C**2.0))*term1_sum
      term2 = ((G**2.0)/(2.0*C**2.0))*term2_sum
      pdot[alpha] += term1 + term2

  #calculate 2.5PN term
  #eqns from Bonetti eqns (5)-(9)
  if flag_25PN == 1:
    #chi_dot term = eqn (6)
    for i in range(3):
      for j in range(3):
        chi_dot_term1 = 0
        chi_dot_term2 = 0
        for alpha in range(3):
          chi_dot_term1 += (2.0/MASS[alpha])*(2.0*np.dot(pdot[alpha],momentum[alpha])*delta[i][j])
          chi_dot_term1 += (2.0/MASS[alpha])*(-3.0*pdot[alpha][i]*momentum[alpha][j])
          chi_dot_term1 += (2.0/MASS[alpha])*(-3.0*momentum[alpha][i]*pdot[alpha][j])
          for beta in range(3):
            if alpha != beta:
              chi_dot_term2 += ((G*MASS[alpha]*MASS[beta])/(r[alpha][beta])**2.0)*(3.0*r_vecdot[alpha][beta][i]*n_vec[alpha][beta][j]) 
              chi_dot_term2 += ((G*MASS[alpha]*MASS[beta])/(r[alpha][beta])**2.0)*(3.0*n_vec[alpha][beta][i]*r_vecdot[alpha][beta][j]) 
              chi_dot_term2 += ((G*MASS[alpha]*MASS[beta])/(r[alpha][beta])**2.0)*rdot[alpha][beta]*delta[i][j]
              chi_dot_term2 += ((G*MASS[alpha]*MASS[beta])/(r[alpha][beta])**2.0)*rdot[alpha][beta]*(-9.0*n_vec[alpha][beta][i]*n_vec[alpha][beta][j])
        chi_dot[i][j] = chi_dot_term1 + chi_dot_term2

    #chi term = eqn (5)
    for alpha in range(3):
      partial_x_chi = np.zeros(shape=(3,3,3))
      partial_p_chi = np.zeros(shape=(3,3,3))
      for i in range(3):
        for j in range(3):
          for k in range(3):
            for beta in range(3):
              if alpha == beta:
                partial_p_chi[i][j][k] += (2.0/MASS[beta])*(2.0*momentum[beta][k]*delta[i][j])
                if i == k:
                  partial_p_chi[i][j][k] += (2.0/MASS[beta])*(-3.0*momentum[beta][j])
                if j == k:
                  partial_p_chi[i][j][k] += (2.0/MASS[beta])*(-3.0*momentum[beta][i])
              for gamma in range(3):
                if beta != gamma:
                  if alpha == beta:
                    if i == k:
                      partial_x_chi[i][j][k] += (G*MASS[beta]*MASS[gamma])*(-n_vec[beta][gamma][k])/((r[beta][gamma])**2.0)*(3.0*n_vec[beta][gamma][j])
                    if j == k:
                      partial_x_chi[i][j][k] += (G*MASS[beta]*MASS[gamma])*(-n_vec[beta][gamma][k])/((r[beta][gamma])**2.0)*(3.0*n_vec[beta][gamma][i])
                    partial_x_chi[i][j][k] += (G*MASS[beta]*MASS[gamma])*(-n_vec[beta][gamma][k])/((r[beta][gamma])**2.0)*(-delta[i][j])
                  if alpha == gamma:
                    if i == k:
                      partial_x_chi[i][j][k] += (G*MASS[beta]*MASS[gamma])*(-n_vec[beta][gamma][k])/((r[beta][gamma])**2.0)*(-3.0*n_vec[beta][gamma][j])
                    if j == k:
                      partial_x_chi[i][j][k] += (G*MASS[beta]*MASS[gamma])*(-n_vec[beta][gamma][k])/((r[beta][gamma])**2.0)*(-3.0*n_vec[beta][gamma][i])
                    partial_x_chi[i][j][k] += (G*MASS[beta]*MASS[gamma])*(-n_vec[beta][gamma][k])/((r[beta][gamma])**2.0)*(delta[i][j]) #negative delta #now I think it should be positive -JS

      for i in range(3):
        for j in range(3):
          # TODO: is this where were multiplying by 2?
          #calculate momentum (xdot) -- eqn (8)
          xdot[alpha] += 2.0*(G/(45.0*(C**5.0)))*chi_dot[i][j]*partial_p_chi[i][j]
          #calculate deriv momentum (pdot) -- eqn (9)
          pdot[alpha] += -2.0*(G/(45.0*(C**5.0)))*chi_dot[i][j]*partial_x_chi[i][j] #6/11/21, 45 right

  #fill and return state deriv array
  dydt = np.array([xdot[0].transpose(), xdot[1].transpose(), xdot[2].transpose(), pdot[0].transpose(), pdot[1].transpose(), pdot[2].transpose()])
  return dydt

#RKF45 adaptive step size method -- using numerical textbook
#@profile
def adaptiveRKF45(t,t_final,y,dy,n,h_init, target_orbits):
  # #read data from text files
  # #read time data
  #with open("fig_7_time.txt") as time_file:
      #lines = time_file.readlines()
      #float_lines = [float(item) for item in lines]
      #read_time = np.array(float_lines)
  #read_size = len(time_array) 
   
  # #read y data and reshape
  #y_list = []
  #with open("/Users/vanessa/Desktop/fig_6_y.txt") as y_file:
  #    lines = y_file.readlines()
  #    for line in lines:
  #        line_list = []
  #        for item in line.split():
  #            line_list.append(float(item))
  #        y_list.append(line_list)
  #    read_y = np.reshape(y_list, (int(read_size),6,3))  

  # #read dy data and reshape
  #dy_list = []
  #with open("/Users/vanessa/Desktop/fig_6_dy.txt") as dy_file:
  #    lines = dy_file.readlines()
  #    for line in lines:
  #        line_list = []
  #        for item in line.split():
  #            line_list.append(float(item))
  #        dy_list.append(line_list)
  #    read_dy = np.reshape(dy_list, (int(read_size),6,3)) 
     
  # #read stepsize data
  #with open("fig_7_stepsize.txt") as step_file:
     #lines = step_file.readlines()
     #float_lines = [float(item) for item in lines]
     #read_h = np.array(float_lines)
  
  #determine current array length and index location
  #array_size = read_size - 1
  #it = array_size + 1
  
  #set state arrays to current length of files
  #t[:read_size] = read_t
  #y[:read_size] = read_y
  #dy[:read_size] = read_dy
  #h = np.zeros(n+1)
  #h[:read_size] = read_h
  
  #define variables
  h = np.zeros(n+1) #stepsize
  h[0] = h_init #initial stepsize
  tol = 10.0**(-8.0) #tolerance
  dy4 = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #RKF4
  dy5 = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #RKF5
  diff45 = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #difference between RKF 4 and 5
  error_terms = np.array([np.zeros(6)]*(n+1)) #error array
  rel_error = np.zeros(n+1) #relative error
  num_orbits = [0]#np.zeros(n+1)
  #RKF constant matrix
  butcherConst = [[0,0,0,0,0],
           [(1.0/4.0),0,0,0,0],
           [(3.0/32.0),(9.0/32.0),0,0,0],
           [(1932.0/2197.0),(-7200.0/2197.0),(7296.0/2197.0),0,0],
           [(439.0/216.0),(-8.0),(3680.0/513.0),(-845.0/4104.0),0],
           [(-8.0/27.0),(2.0),(-3544.0/2565.0),(1859.0/4104.0),(-11.0/40.0)]]
  
  
  #for loop through RKF45 timesteps
#  write_disp = 0
  it = 1
  t_temp = 0
  #for it in range(1, n+1): #read_size (replaces 1 if reading in file first)
  orbits = 0
  while orbits < target_orbits:
  #while t_temp < t_final:
    orbits = 0
    k = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*6)
#    trunc_term = 0
    #update runge kutta fehlberg iterates
    for i in range(6):
      k_term = 0
      for j in range(i): #j in range 0 to i
        k_term += butcherConst[i][j]*k[j]
      k[i] = dydt(y[it-1] + h[it-1]*k_term)

    #update dy4, dy5, and errors (truncation and relative)
    #fourth order accuracy
    dy4[it] = h[it-1]*((25.0/216.0)*k[0] + (0.0)*k[1] + (1408.0/2565.0)*k[2] + (2197.0/4104.0)*k[3] + (-1.0/5.0)*k[4] + (0.0)*k[5])
    #fifth order accuracy
    dy5[it] = h[it-1]*((16.0/135.0)*k[0] + (0.0)*k[1] + (6656.0/12825.0)*k[2] + (28561.0/56430.0)*k[3] + (-9.0/50.0)*k[4] + (2.0/55.0)*k[5])

    #calculate error
    diff45[it] = dy5[it] - dy4[it]
    for i in range(6):
      error_terms[it][i] = np.linalg.norm(diff45[it][i])/np.linalg.norm(y[it-1][i])
    rel_error[it] = error_terms[it][0]+error_terms[it][1]+error_terms[it][2]+error_terms[it][3]+error_terms[it][4]+error_terms[it][5]

    #run relative error test
    while rel_error[it] >= tol:
      #set new timestep value and rerun current step
      h_new = 0.9*h[it-1]*(tol/rel_error[it])**(1.0/5.0)
      h[it-1] = h_new
      k = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*6)
      for i in range(6):
        k_term = 0
        for j in range(i):
          k_term += butcherConst[i][j]*k[j]
        k[i] = dydt(y[it-1] + h[it-1]*k_term)

      #update t, y, and dydt
      #fourth order accuracy
      dy4[it] = h[it-1]*((25.0/216.0)*k[0] + (0.0)*k[1] + (1408.0/2565.0)*k[2] + (2197.0/4104.0)*k[3] + (-1.0/5.0)*k[4] + (0.0)*k[5])
      #fifth order accuracy
      dy5[it] = h[it-1]*((16.0/135.0)*k[0] + (0.0)*k[1] + (6656.0/12825.0)*k[2] + (28561.0/56430.0)*k[3] + (-9.0/50.0)*k[4] + (2.0/55.0)*k[5])

      #calculate error
      diff45[it] = dy5[it] - dy4[it]
      for i in range(6):
        error_terms[it][i] = np.linalg.norm(diff45[it][i])/np.linalg.norm(y[it-1][i])
      rel_error[it] = error_terms[it][0]+error_terms[it][1]+error_terms[it][2]+error_terms[it][3]+error_terms[it][4]+error_terms[it][5]

    #if statement to test error with tolerance (relative error test)
    #if pass test, set new step size and move on to next iterate
    if rel_error[it] < tol:
      #set dy with 5th order approximation
      dy[it] = dy5[it]
      #set new step size for next iterate
      h_new = 0.9*h[it-1]*(tol/rel_error[it])**(1.0/5.0)
      h[it] = h_new
      #set state and time for iterate
      y[it] = y[it-1] + dy[it]
      t[it] = t[it-1] + h[it]
      
      t_temp = t[it]
      it += 1
      
    #initialize state arrays
    position = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(it))
      
    for idx in range(it):
      #separate position and momentum arrays
      #note: index of each position and momentum 0,1,2 = x,y,z cartesian coordinates
      #position of body 1,2,3
      position[idx] = np.array([y[idx][0].transpose(), y[idx][1].transpose(), y[idx][2].transpose()])
      
    r12_vec = np.array([np.zeros(3)]*(it))
    n12_vec = np.array([np.zeros(3)]*(it))
    #noramlize pos vect between body 1 and 2
    for i in range(it):
        r12_vec[i] = (position[i][1] - position[i][0])
        n12_vec[i] = r12_vec[i] / np.linalg.norm(r12_vec[i]) #/r
        
    #calc number of orbits
    delta_phi = np.zeros(it)
    sum_dp = 0
    for i in range(it):
        #calc delta phi
        delta_phi[i] = np.arccos(np.dot(n12_vec[i-1], n12_vec[i]))
        #calc sum of phis
        sum_dp += delta_phi[i]
    #calc num of orbits
    orbits = sum_dp / (2.0*math.pi)
    #print('number of orbits:', orbits)
    num_orbits.append(orbits)
    #print(orbits)
      
  #print(t)
  n_new = 1
  for it in range(1,n+1):
      if t[it] != 0:
          n_new += 1
  #n_new += 1
  t = t[:n_new]
  y = y[:n_new]
  dy = dy[:n_new]
  h = h[:n_new]
  #num_orbits[:n_new]
  
  #print(orbits, num_orbits)
  
  n_new -= 1
          
  #print(t)
      
#      sep = y[it][1] - y[it][0]
      
#      if write_disp == 10000:
      
           #write to text file to store time and state data (one line at a time)
#          with open('fig_6_time.txt', 'a') as t_file:
#              for i in range(write_disp+1):
#                  current = it - (write_disp - i) - 1
#                  t_file.write(str(t[current])+'\n')
#          #write only 10000th term
#          with open('fig_6_time.txt', 'a') as t_file:
#              t_file.write(str(t[write_disp])+'\n') 
#          time = (t[current]/3600.0)/8760.0
#          print('iterate:',it, 'current time (yrs): ', time)
    
          # # # reshaping the y np.array from 3D to 2D matrice.
          # # # saving reshaped y np.array to txt file.
#          with open('fig_6_y.txt', 'a') as y_file:
#              for i in range(write_disp+1):
#                 current = it - (write_disp - i)
#                 np.savetxt(y_file, np.reshape(y[current], (1,18)))
#          #write only 10000th term
#          with open('fig_6_y.txt', 'a') as y_file:
#              np.savetxt(y_file, np.reshape(y[write_disp], (1,18)))
#          print('sep 1-2: ', sep)
    
          # # # reshaping the dy np.array from 3D to 2D matrice.
          # # # saving reshaped dy np.array to txt file.
#          with open('fig_6_dy.txt', 'a') as dy_file:
#              for i in range(write_disp+1):
#                 current = it - (write_disp - i)
#                 np.savetxt(dy_file,  np.reshape(dy[current], (1,18)))
#          #write only 10000th term
#          with open('fig_6_dy.txt', 'a') as dy_file:
#              np.savetxt(dy_file, np.reshape(dy[write_disp], (1,18)))
    
#          with open('fig_6_stepsize.txt', 'a') as h_file:
#              for i in range(write_disp+1):
#                 current = it - (write_disp - i)
#                 h_file.write(str(h[current])+'\n')
#          #write only 10000th term
#          with open('fig_6_stepsize.txt', 'a') as h_file:
#              h_file.write(str(h[write_disp])+'\n')
          #stepsize = (h[it]/3600.0)/8760.0
          
#          write_disp = 0
#      else:
#          write_disp += 1
          
      

  return t, y, dy, h, n_new, orbits, num_orbits

#calculate hamiltonian energy and angular momentum
#@profile
def hamiltonianEnergy(n, position, momentum, xdot, pdot, vel, cm_pos_12, cm_vel_12):
  #declare variables
  # PE = [0] * (n+1)
  # KE = [0] * (n+1)
  E = [0] * (n+1) #total energy
  # E2 = [0] * (n+1)

  #angular momentum of each body and total
  #angular momentum body 1,2,3
  AM_array = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
  AM_in = np.array([np.zeros(3)]*(n+1))
  AM_out = np.array([np.zeros(3)]*(n+1))
  AM_total = np.array([np.zeros(3)]*(n+1))
  
  #declare state vars
  n_vec = np.zeros(shape=(3,3,3))
  r_vec = np.zeros(shape=(3,3,3))
  xdot = np.zeros(shape=(3,3))
  pdot = np.zeros(shape=(3,3))
  rdot = np.zeros(shape=(3,3))
  r_vecdot = np.zeros(shape=(3,3,3))

  #flags determine which newtonian/PN terms are used in eqns of motion
  flag_N = 1
  flag_PN = 1
  flag_25PN = 1
  
  #initialize Hamiltonian sub-terms
  H0term1 = np.zeros(n+1)
  H0term2 = np.zeros(n+1)
  H1term1 = np.zeros(n+1)
  H1term2 = np.zeros(n+1)
  H1term3 = np.zeros(n+1)
  
  chi = np.zeros(shape=(3,3))
  chi_dot = np.zeros(shape=(3,3))
  
  chi_term1 = np.zeros(n+1)
  chi_term2 = np.zeros(n+1)
  chi_dot_term1 = np.zeros(n+1)
  chi_dot_term2 = np.zeros(n+1)

  #initialize Hamiltonian terms
  H0 = np.zeros(n+1)
  H1 = np.zeros(n+1)
  H25 = np.zeros(n+1)

  #initialize Kronecker delta variable
  delta = np.array([np.zeros(3)]*(3))

  #calculate Kronecker delta
  for i in range(3):
    for j in range(3):
      if i == j:
        delta[i][j] = 1
      else:
        delta[i][j] = 0
  
  #update distances
  r12 = np.linalg.norm(position[0] - position[1])
  r13 = np.linalg.norm(position[0] - position[2])
  r23 = np.linalg.norm(position[1] - position[2])
  r = [[0,r12,r13],[r12,0,r23],[r13,r23,0]]     #r1(1,2,3),r2(1,2,3),r3(1,2,3)
  
  #for loop to initialize variables to calculate energy
  for it in range(n+1):
    #Bonetti eqn (7) -- includes all eqns in this block
    for alpha in range(3):
      for beta in range(3):
        if alpha != beta:
          r_vec[alpha][beta] = (position[it][alpha] - position[it][beta])
          n_vec[alpha][beta] = r_vec[alpha][beta] / np.linalg.norm(r_vec[alpha][beta]) #/r
          r_vecdot[alpha][beta] = xdot[alpha] - xdot[beta]
          rdot[alpha][beta] = np.dot(r_vec[alpha][beta], r_vecdot[alpha][beta])/np.linalg.norm(r_vec[alpha][beta]) #/r

    ## update energy ##

    # PE[i-1] = (-G * (M1 * M2) / (np.linalg.norm(y[i-1][0] - y[i-1][1]))) + (-G * (M1 * M3) / (np.linalg.norm(y[i-1][0] - y[i-1][2]))) + (-G * (M2 * M3) / (np.linalg.norm(y[i-1][1] - y[i-1][2]))) #could be p2 - p1 or p1 - p2 .. magnitude
    # KE[i-1] = (0.5 * M1 * np.linalg.norm(y[i-1][3]) ** 2.0 ) + (0.5 * M2 * np.linalg.norm(y[i-1][4]) ** 2.0) + (0.5 * M3 * np.linalg.norm(y[i-1][5]) ** 2.0)
    # E[i-1] = PE[i-1] + KE[i-1]
    # E2[i-1] = - (G * (M1*M2))/(2*a[i]) - (G * (M1*M3))/(2*b[i]) - (G * (M2*M3))/(2*c[i])

    #calculate 0PN (Newtonian term)
    #equation from Bonetti (A1)
    if flag_N == 1:
      for alpha in range(3):
        H0term1[it] += 1.0/2.0 * (np.linalg.norm(momentum[it][alpha])**2.0/MASS[alpha]) 
        for beta in range(3):
          if alpha != beta:
            H0term2[it] += (-G/2.0)*(MASS[alpha]*MASS[beta])/r[alpha][beta]
      H0[it] += H0term1[it] + H0term2[it]

    #calculate 1PN term
    #equation from Bonetti (A2)
    if flag_PN == 1:
      for alpha in range(3):
        H1term1[it] += -1.0/8.0 * (MASS[alpha]*((np.linalg.norm(momentum[it][alpha])**2.0)/MASS[alpha]**2.0)**2.0)
        for beta in range(3):
          if alpha != beta:
            H1term2[it] += ((-G/4.0)/r[alpha][beta])*(6.0*((MASS[beta]/MASS[alpha])*(np.linalg.norm(momentum[it][alpha])**2.0)))
            H1term2[it] += ((-G/4.0)/r[alpha][beta])*(-7.0*np.dot(momentum[it][alpha],momentum[it][beta]))
            H1term2[it] += ((-G/4.0)/r[alpha][beta])*(-np.dot(n_vec[alpha][beta], momentum[it][alpha])*np.dot(n_vec[alpha][beta], momentum[it][beta]))
          for gamma in range(3):
            if alpha != beta and alpha != gamma:
              H1term3[it] += ((G**2.0)/2.0)*((MASS[alpha]*MASS[beta]*MASS[gamma])/(r[alpha][beta]*r[alpha][gamma]))
      H1[it] += H1term1[it] + H1term2[it] + H1term3[it]
    
    #calculate 2.5PN term
    #eqns from Bonetti eqns (5)-(9)
    #unindent ###
    if flag_25PN == 1:
      for i in range(3):
        for j in range(3):
          #chi - eqn (5), chi_dot - eqn (6)
          for alpha in range(3):
            chi_term1[it] += (2.0/MASS[alpha])*((np.linalg.norm(momentum[it][alpha])**2.0)*delta[i][j])
            chi_term1[it] += (2.0/MASS[alpha])*(-3.0*momentum[it][alpha][i]*momentum[it][alpha][j])
            chi_dot_term1[it] += (2.0/MASS[alpha])*(2.0*np.dot(pdot[alpha],momentum[it][alpha])*delta[i][j])
            chi_dot_term1[it] += (2.0/MASS[alpha])*(-3.0*pdot[alpha][i]*momentum[it][alpha][j])
            chi_dot_term1[it] += (2.0/MASS[alpha])*(-3.0*momentum[it][alpha][i]*pdot[alpha][j])
            for beta in range(3):
              if alpha != beta:
                chi_term2[it] += ((G*MASS[alpha]*MASS[beta])/r[alpha][beta])*(3.0*n_vec[alpha][beta][i]*n_vec[alpha][beta][j])
                chi_term2[it] += ((G*MASS[alpha]*MASS[beta])/r[alpha][beta])*(-delta[i][j])
                chi_dot_term2[it] += ((G*MASS[alpha]*MASS[beta])/((r[alpha][beta])**2.0))*(3.0*r_vecdot[alpha][beta][i]*n_vec[alpha][beta][j])
                chi_dot_term2[it] += ((G*MASS[alpha]*MASS[beta])/(r[alpha][beta])**2.0)*(3.0*n_vec[alpha][beta][i]*r_vecdot[alpha][beta][j])
                chi_dot_term2[it] += ((G*MASS[alpha]*MASS[beta])/(r[alpha][beta])**2.0)*(np.dot(n_vec[alpha][beta],r_vecdot[alpha][beta])*delta[i][j])
                chi_dot_term2[it] += ((G*MASS[alpha]*MASS[beta])/(r[alpha][beta])**2.0)*(np.dot(n_vec[alpha][beta],r_vecdot[alpha][beta])*(-9.0*n_vec[alpha][beta][i]*n_vec[alpha][beta][j]))
          #Bonetti eqn (5)
          chi[i][j] = chi_term1[it] + chi_term2[it]
          #Bonetti eqn (6)
          chi_dot[i][j] = chi_dot_term1[it] + chi_dot_term2[it] #chi_dot terms both 0 ??
          #Bonetti eqn (4)
          H25[it] += (G/10.0)*chi[i][j]*chi_dot[i][j]
          #print(H25[it])
    
    #update energy using Hamiltonian terms (Bonetti eqn (1))
    E[it] = H0[it] + (1.0/(C**2.0))*H1[it] + (1.0/(C**5.0))*H25[it]

    
    #update angular momentum
    for i in range(3):
        AM_array[it][i] = np.cross(position[it][i], momentum[it][i])
    #update inner/outer angular momentum
    #change to diff_pos/diff_moment "equivalent" instead of center mass
    AM_in[it] = MASS[0]*np.cross(position[it][0], vel[it][0]) + MASS[1]*np.cross(position[it][1], vel[it][1]) - (MASS[0] + MASS[1])*np.cross(cm_pos_12[it], cm_vel_12[it]) #np.cross(diff_position_in[it-1], diff_velocity_out[it-1]) #np.cross(position[it-1][0]-cm_pos_12[it-1], momentum[it-1][0]-cm_moment_12[it-1]) + np.cross(position[it-1][1]-cm_pos_12[it-1], momentum[it-1][1]-cm_moment_12[it-1])
    AM_out[it] = MASS[2]*np.cross(position[it][2], vel[it][2]) + (MASS[0] + MASS[1])*np.cross(cm_pos_12[it], cm_vel_12[it])#np.cross(diff_position_out[it-1], diff_velocity_out[it-1]) #AM_in[it-1] + AM3[it-1]
    #update total angular momentum
    AM_total[it] = AM_array[it][0] + AM_array[it][1] + AM_array[it][2]
  

  #return energy(s)
  return E, AM_array, AM_in, AM_out, AM_total #, a25_dot, e25_dot

#calculate gravitational waves of system
#@profile
def grav_waves(n, n_theta, n_phi, time, position, velocity):
   #create quadrupole moment matrix and quadrupole formula matrix
   r = 100*3e24 #Mpc #distance of black hole system from earth (observational perspective)
   
   # n_theta = 21
   # n_phi = 15
   
   dz = 2./(n_theta-1)
   cth = np.arange(-1,1,dz)
   cth = np.append(cth,1.0)
   th = np.arccos(cth)
   sth = np.sin(th)
   dph = 2.*np.pi/n_phi
   pp = np.arange(0,2.*np.pi,dph)
  
   #declare quadrupole moment, gravitational wave (quadrupole), and delta matrix arrays
   quad = np.zeros((n+1,3,3))
   mass_octupole = np.zeros((n+1,3,3,3))
   current_quad = np.zeros((n+1,3,3,3))
   gw_total = np.zeros((n+1, n_theta, n_phi, 3,3))
   gw_old = np.zeros((n+1,3,3))
   gw_quad = np.zeros((n+1, n_theta, n_phi, 3,3))
   gw_oct = np.zeros((n+1, n_theta, n_phi, 3,3))
   gw_curr = np.zeros((n+1, n_theta, n_phi, 3,3))
   projTensor = np.zeros((n_theta,n_phi,3,3,3,3)) #np.zeros((n+1,3,3,3,3))
  
  
   delta = np.array([np.zeros(3)]*(3))
   P = np.zeros((n_theta,n_phi,3,3)) #np.array([np.zeros(3)]*(3))
   nVec = np.zeros((n_theta,n_phi, 3)) #[sth[ith]*np.cos(pp[iph]),sth[ith]*np.sin(pp[iph]),cth[ith]]

   #calculate Kronecker delta
   for i in range(3):
      for j in range(3):
         if i == j:
            delta[i][j] = 1
         else:
            delta[i][j] = 0
    
   # projection tensor calculation
   for ith in range(n_theta):
      for iph in range(n_phi):
         nVec[ith,iph,:] = [ sth[ith] * np.cos( pp[iph] ), sth[ith] * np.sin( pp[iph] ), cth[ith] ]
         for i in range(3):
            for j in range(3):
               P[ith][iph][i][j] = delta[i][j] - nVec[ith][iph][i]*nVec[ith][iph][j]
               #calculate projection tensor
         for i in range(3):
            for j in range(3):
               for k in range(3):
                  for l in range(3):
                     projTensor[ith][iph][i][j][k][l] = P[ith][iph][i][k]*P[ith][iph][j][l] - 0.5*P[ith][iph][i][j]*P[ith][iph][k][l]


   #calculate quadrupole moment
   for t in range(n+1):
      #[a_xx, a_xy, a_xz,
      #a_yx, a_yy, a_yz,
      #a_zx, a_zy, a_zz]
      for i in range(3):
         for j in range(3):
            for a in range(3):
               # quad[t][i][j] += MASS[a]*((3.0 * position[t][a][i] * position[t][a][j])-((np.linalg.norm(position[t][a]))**2.0) * delta[i][j])
               quad[t][i][j] += MASS[a] * ( position[t][a][i] * position[t][a][j] ) # -((np.linalg.norm(position[t][a]))**2.0) * delta[i][j])
                              # m1*X1[it,i]*X1[it,j] + m2*X2[it,i]*X2[it,j ] + m3*X3[it,i]*X3[it,j]
              
   for t in range(n+1):
      #[a_xx, a_xy, a_xz,
      #a_yx, a_yy, a_yz,
      #a_zx, a_zy, a_zz]
      for i in range(3):
         for j in range(3):
            for k in range(3):
               for a in range(3):
                  mass_octupole[t][i][j][k] += MASS[a] * ( position[t][a][i] * position[t][a][j] * position[t][a][k] )
            
                  # m1*X1[it,i]*X1[it,j]*X1[it,k] + m2*X2[it,i]*X2[it,j]*X2[it,k] + m3*X3[it,i]*X3[it,j]*X3[it,k]
            
                  current_quad[t][i][j][k] +=  MASS[a] * (( position[t][a][i] * position[t][a][k] * velocity[t][a][j] )
                                                       + ( position[t][a][j] * position[t][a][k] * velocity[t][a][i] )
                                                       - 2.0 * ( position[t][a][i] * position[t][a][j] * velocity[t][a][k] ))
            
                            # (m1*(X1[it,i]*X1[it,k]*V1[it,j]
                            #     +X1[it,j]*X1[it,k]*V1[it,i]
                            #     -2.*X1[it,i]*X1[it,j]*V1[it,k])
                            # +m2*(X2[it,i]*X2[it,k]*V2[it,j]
                            #       +X2[it,j]*X2[it,k]*V2[it,i]
                            #       -2.*X2[it,i]*X2[it,j]*V2[it,k])
                            # +m3*(X3[it,i]*X3[it,k]*V3[it,j]
                            #       +X3[it,j]*X3[it,k]*V3[it,i]
                            #       -2.*X3[it,i]*X3[it,j]*V3[it,k]))
            
   # plt.plot(time,mass_octupole[:,0,0,0], label='mass oct') # in z-axis -- should be non-zero at orbital frequency
   # plt.plot(time,current_quad[:,0,0,0], label='current quad') #z_axis
   # plt.title("oct and curr plot")
   # plt.legend()
   # plt.show() 
              
                    

   #declare first and second time derivatives of quadrupole moment for quadrupole equation calculation
   quad_dot = np.zeros((n+1,3,3))
   quad_ddot = np.zeros((n+1,3,3))
   quad_3dot = np.zeros((n+1,3,3))
   quad_4dot = np.zeros((n+1,3,3))
   quad_5dot = np.zeros((n+1,3,3))
  
   oct_dot = np.zeros((n+1,3,3,3))
   oct_ddot = np.zeros((n+1,3,3,3))
   oct_3dot = np.zeros((n+1,3,3,3))
  
   curr_quad_dot = np.zeros((n+1,3,3,3))
   curr_quad_ddot = np.zeros((n+1,3,3,3))
   curr_quad_3dot = np.zeros((n+1,3,3,3))
  
  # tmp = np.zeros(n+1)
  
  # for i in range(3):
  #   for j in range(3):
  #     tmp[:] = quad[:,i,j]
  #     tmp=np.gradient(tmp,time,edge_order=2)
  #     quad_dot[:,i,j]=tmp[:]
  #     tmp=np.gradient(tmp,time,edge_order=2)
  #     quad_ddot[:,i,j]=tmp[:]
  #     tmp=np.gradient(tmp,time,edge_order=2)
  #     quad_3dot[:,i,j]=tmp[:]
      
  # for i in range(3):
  #   for j in range(3):
  #     for k in range(3):
  #       tmp[:]=mass_octupole[:,i,j,k]
  #       tmp=np.gradient(tmp,time,edge_order=2)
  #       oct_dot[:,i,j,k]=tmp[:]
  #       tmp=np.gradient(tmp,time,edge_order=2)
  #       oct_ddot[:,i,j,k]=tmp[:]
  #       tmp=np.gradient(tmp,time,edge_order=2)
  #       oct_3dot[:,i,j,k]=tmp[:]
        
  # for i in range(3):
  #   for j in range(3):
  #     for k in range(3):
  #       tmp[:]=current_quad[:,i,j,k]
  #       tmp=np.gradient(tmp,time,edge_order=2)
  #       curr_quad_dot[:,i,j,k]=tmp[:]
  #       tmp=np.gradient(tmp,time,edge_order=2)
  #       curr_quad_ddot[:,i,j,k]=tmp[:]
  #       tmp=np.gradient(tmp,time,edge_order=2)
  #       curr_quad_3dot[:,i,j,k]=tmp[:]

   #calculate first time derivative of quadrupole moment
   # for t in range(1, n):
   for i in range(3):
      for j in range(3):
         quad_dot[:,i,j] = np.gradient(quad[:,i,j], time, edge_order=2) # does this destroy quad? does quad = quad_dot now?
         # quad_dot[t][i][j] = (quad[t+1][i][j] - quad[t-1][i][j])/(time[t+1] - time[t-1])
         for k in range(3):
            oct_dot[:,i,j,k] = np.gradient(mass_octupole[:,i,j,k], time, edge_order=2)
            curr_quad_dot[:,i,j,k] = np.gradient(current_quad[:,i,j,k], time, edge_order=2)

   #calculate second time derivative of quadrupole moment and quadrupole equation
   #for t in range(2, n-1):
   for i in range(3):
      for j in range(3):
         quad_ddot[:,i,j] = np.gradient(quad_dot[:,i,j], time, edge_order=2)
         # quad_ddot[t][i][j] = (quad_dot[t+1][i][j] - quad_dot[t-1][i][j])/(time[t+1] - time[t-1])
         gw_old[:,i,j] = (2.0 * G)/((C**4.0)*r) * quad_ddot[:,i,j] #quad_ddot(time[t]-r/C)
        
         for k in range(3):
            oct_ddot[:,i,j,k] = np.gradient(oct_dot[:,i,j,k], time, edge_order=2)
            curr_quad_ddot[:,i,j,k] = np.gradient(curr_quad_dot[:,i,j,k], time, edge_order=2)

   #calculate third time derivative of quadrupole moment
   # for t in range(3, n-2):
   for i in range(3):
      for j in range(3):
         quad_3dot[:,i,j] = np.gradient(quad_ddot[:,i,j], time, edge_order=2)
         # quad_3dot[t][i][j] = (quad_ddot[t+1][i][j] - quad_ddot[t-1][i][j])/(time[t+1] - time[t-1])
         for k in range(3):
            oct_3dot[:,i,j,k] = np.gradient(oct_ddot[:,i,j,k], time, edge_order=2)
            curr_quad_3dot[:,i,j,k] = np.gradient(curr_quad_ddot[:,i,j,k], time, edge_order=2)

  # #calculate fourth time derivative of quadrupole moment
  # for t in range(4, n-3):
  #   for i in range(3):
  #     for j in range(3):
  #       quad_4dot[t][i][j] = (quad_3dot[t+1][i][j] - quad_3dot[t-1][i][j])/(time[t+1] - time[t-1])

  # #calculate fifth time derivative of quadrupole moment
  # for t in range(5, n-4):
  #   for i in range(3):
  #     for j in range(3):
  #       quad_5dot[t][i][j] = (quad_4dot[t+1][i][j] - quad_4dot[t-1][i][j])/(time[t+1] - time[t-1])
  
  
   # COMMENT 6
    # plt.plot(time,quad[:,0,0]) # blue
    # plt.show()
    # plt.plot(time,mass_octupole[:,0,0,0])
    # plt.show()
  
    # #plot the multipole moments of the source
    # plt.plot(time,quad_ddot[:,0,0])
    # plt.title('quad_ddot (ddMij)')
    # plt.show()
  
    # plt.plot(time,quad_ddot[:,0,0], label='quad_ddot (ddMij)')
    # plt.plot(time,oct_3dot[:,0,0,0]/C, label='oct_3dot (dddMijk)') #z_axis
    # plt.plot(time,curr_quad_ddot[:,0,0,0]/C, label='curr_quad_ddot (ddSijk)') # in z-axis (z=2)-- should be non-zero at orbital frequency otherwise
    # plt.title("grav wave deriv plot")
    # plt.legend()
    # plt.show()
  
   # #plot the multipole moments of the source
   # plt.plot(tt,ddMij[:,0,0])
   # plt.plot(tt,dddMijk[:,0,0,0])
   # plt.plot(tt,ddSijk[:,0,0,0])
   # plt.show()

   #calculate Levi-Civita
   epsilon = np.zeros((3,3,3))
   for i in range(1,3):
      for j in range(1,3):
         for k in range(1,3):
            if (i == 1 and j == 2 and k == 3) or (i == 2 and j == 3 and k == 1) or (i == 3 and j == 1 and k == 2):
               epsilon[i-1][j-1][k-1] = 1.0
            elif (i == 3 and j == 2 and k == 1) or (i == 1 and j == 3 and k == 2) or (i == 2 and j == 1 and k == 3):
               epsilon[i-1][j-1][k-1] = -1.0
            elif i == j or j == k or k == i:
               epsilon[i-1][j-1][k-1] = 0.0
          
   #calculate the quadrupole equation
   for t in range(n): #2,n-1
      for ith in range(n_theta):
         for iph in range(n_phi):
            for i in range(3):
               for j in range(3):
                  # gw[t][i][j] = (2.0 * G)/((C**4.0)*r) * np.matmul( projTensor[t][i][j][:][:], quad_ddot[t][:][:] )
                  for k in range(3):
                     for l in range(3):
                        gw_quad[t][ith][iph][i][j] += ( ( (2.0 * G)/((C**4.0)*r) * projTensor[ith][iph][i][j][k][l] )
                                                   * quad_ddot[t][k][l] )
                        for m in range(3):
                           gw_oct[t][ith][iph][i][j] += ( ( (2.0 * G)/((C**4.0)*r) * projTensor[ith][iph][i][j][k][l] )
                                                     * ( ( nVec[ith][iph][m] / (3.0 * C) ) * oct_3dot[t,k,l,m] ) )
                          
                           gw_curr[t][ith][iph][i][j] += ( ( (2.0 * G)/((C**4.0)*r) * projTensor[ith][iph][i][j][k][l] )
                                                      * ( ( nVec[ith][iph][m] / (3.0 * C) ) * ( 2.0 * curr_quad_ddot[t,k,l,m] ) ) )
                          # gw_total[t][ith][iph][i][j] +=  (( ( (2.0 * G)/((C**4.0)*r) * projTensor[ith][iph][i][j][k][l] )
                          #                            * quad_ddot[t][k][l] ) + ( ( (2.0 * G)/((C**4.0)*r) * projTensor[ith][iph][i][j][k][l] )
                          #                                                      * ( ( nVec[ith][iph][m] / (3.0 * C) ) * oct_3dot[t,k,l,m] ) )
                          #                            + ( ( (2.0 * G)/((C**4.0)*r) * projTensor[ith][iph][i][j][k][l] )
                          #                                                       * ( ( nVec[ith][iph][m] / (3.0 * C) ) * ( 2.0 * curr_quad_ddot[t,k,l,m] ) ) ) )
                          
   for t in range(n): #2,n-1
      for ith in range(n_theta):
         for iph in range(n_phi):
            for i in range(3):
               for j in range(3):
  #                # gw[t][i][j] = (2.0 * G)/((C**4.0)*r) * np.matmul( projTensor[t][i][j][:][:], quad_ddot[t][:][:] )
  #                for k in range(3):
  #                   for l in range(3):
                          # gw_total[t][ith][iph][i][j] += ( ( (2.0 * G)/((C**4.0)*r) * projTensor[ith][iph][i][j][k][l] ) * ( quad_ddot[t][k][l] + ( ( nVec[ith][iph][m] / (3.0 * C) ) * ( oct_3dot[t,k,l,m] + ( 2.0 * curr_quad_ddot[t,k,l,m]) ) ) ) )
                  gw_total[t][ith][iph][i][j] = gw_quad[t][ith][iph][i][j] + gw_oct[t][ith][iph][i][j] + gw_curr[t][ith][iph][i][j]
                       

   #calculate change of source mass, angular momentum, and radiation reaction
   dM_dt = np.zeros(n+1)
   dJ_dt = np.zeros((n+1,3))
   for t in range(n): #1,n+1
      for i in range(3):
         for j in range(3):
            dM_dt[t] = dM_dt[t] - (1.0/5.0)*(quad_3dot[t][i][j]**2.0)
         for k in range(3):
            for m in range(3):
               dJ_dt[t][i] = dJ_dt[t][i] -(2.0/5.0)*epsilon[i][j][k]*quad_ddot[t][j][m]*quad_3dot[t][k][m]

   return gw_old, gw_total, gw_quad, gw_oct, gw_curr

#calculate coupled ode for sm_axis_dot and eccen_dot
#eqns from: Bonetti (35) and (36) --> from Peters & Mathews 1964 eqns (5.6) and (5.7)
def ode(t, conds):
  #set initial sm-axis and eccen
  axis = conds[0]
  eccen = conds[1]

  #calculate semi-major axis deriv
  sma_dot = (-64.0/5.0)*(((G**3.0)*MASS[0]*MASS[1]*(MASS[0]+MASS[1]))/((C**5.0)*(axis**3.0)*(1.0 - eccen**2.0)**(7.0/2.0)))*(1.0 + (73.0/24.0*(eccen**2.0)) + (37.0/96.0*(eccen**4.0)))
  #calculate eccentricity deriv
  ecc_dot = (-304.0/15.0)*eccen*(((G**3.0)*MASS[0]*MASS[1]*(MASS[0]+MASS[1]))/((C**5.0)*(axis**4.0)*(1.0 - eccen**2.0)**(5.0/2.0)))*(1 + (121.0/304.0*(eccen**2.0)))

  return np.array([sma_dot, ecc_dot])

#function to determine when sma and ecc reach 0
def eventZero(t,y):
    return y[1]

#function used to determine coupled ode sm_axis_dot and eccen_dot
#equations for ode are in "ode" function above
def integrate(times, n, sma0, ecc0):
  #set initial values to calculate coupled ode
  ode0 = np.array([sma0, ecc0])
  #set timestep for ode
  #times = np.linspace(time0, time_final, n+1)

  #end integration when sma and ecc reach 0
  eventZero.terminal = True

  #calculate 4th order runge kutta method (solve_ivp = initial value problem) calling ode function
  #set a random final time (expected greater than when sma and ecc hit 0), then override this final time s.t. t_final --> sma, ecc = 0
  solution = solve_ivp(ode, [times[0], 200], ode0, events=eventZero, max_step=0.5) #, t_eval=times) #

  #get resulting sm-axis, eccentricity, and time array and return these values
  sma = solution.y[0]
  ecc = solution.y[1]
  integrate_time = solution.t

  return sma, ecc, integrate_time

#calculate kelarian coordinates
#@profile
def keplarian(time, n, pos, diff_pos12, diff_pos13, diff_pos23, diff_pos_out, diff_vel_in, diff_vel_out, corot1, corot2, corot3, max_orbit, orbits_list):
    #declare variables
    R_sq_12 = np.zeros(n+1)
    R_sq_13 = np.zeros(n+1)
    R_sq_23 = np.zeros(n+1)
    R_sq_out = np.zeros(n+1)
    V_sq = np.zeros(n+1)
    R_Rdot = np.zeros(n+1)
    h_vec = np.array([np.zeros(3)]*(n+1))
    h_vec_out = np.array([np.zeros(3)]*(n+1))
    #Rdot = np.zeros(n+1)
    h_sq = np.zeros(n+1)
    h_sq_out = np.zeros(n+1)
    
    sm_axis = np.zeros(n+1)
    eccentricity = np.zeros(n+1)
    circularity = np.zeros(n+1)
    inclination_in = np.zeros(n+1)
    inclination_out = np.zeros(n+1)
    rel_inclination = np.zeros(n+1)
    
    #sma_evol = np.zeros(n+1)
    #ecc_evol = np.zeros(n+1)
    
    R12 = np.zeros(n+1)
    R13 = np.zeros(n+1)
    R23 = np.zeros(n+1)
    R_out = np.zeros(n+1)
    #p1_r = np.zeros(n+1)
    #p2_r = np.zeros(n+1)
    
    delta_phi2 = np.arctan2(pos[:,1,1],pos[:,1,0])
    # delta_phi2 = np.arctan2(corot2[:,1],corot2[:,0]) #pos[:,1,1],pos[:,1,0])
    
    # plot delta_phi2
    plt.figure(0)
    plt.plot(time, delta_phi2)
    plt.title("Delta Phi2")
    plt.show()


    for i in range(len(delta_phi2)):
        
        if abs(delta_phi2[i] - delta_phi2[i-1]) > math.pi:
            delta_phi2[i:] += 2.0*math.pi 
        #     #if delta_phi2[i] < 0:
        #         new_start = i
        #         break
        #     else:
        #         new_start = len(adjusted_delta_phi2)
        #         ended = True
        # for j in range(new_start, len(adjusted_delta_phi2)):
        #     adjusted_delta_phi2[j] += 2*math.pi
        #adjusted_delta_phi2[new_start:] = [adjusted_delta_phi2[i] += 2*math.pi for i in range(new_start, len(adjusted_delta_phi2))]
    
    # plot adjusted_delta_phi2
    plt.figure(0)
    plt.plot(time, delta_phi2)
    plt.title("New Delta Phi2")
    plt.show()
  
    # delta_phi2 = np.arctan2(corot2[:,1],corot2[:,0]) #pos[:,1,1],pos[:,1,0])
    # delta_phi3 = np.arctan2(corot3[:,1],corot3[:,0])
    
    # add 2*pi every negative (plot delta phi2 to confirm)
    
  
    phi2_m, phi2_b = np.polyfit(time, delta_phi2, 1)
    # phi3_m, phi3_b = np.polyfit(time, delta_phi3, 1)
  
    phi2_lin_trend = phi2_m*time + phi2_b
    # phi3_lin_trend = phi3_m*time + phi3_b
  
    adjusted_delta_phi2 = [math.sin(a - b) for a, b in zip(delta_phi2, phi2_lin_trend)]
    # adjusted_delta_phi3 = [math.sin(a - b) for a, b in zip(delta_phi3, phi3_lin_trend)]
    
    # plot adjusted_delta_phi2
    plt.figure(0)
    plt.plot(time, adjusted_delta_phi2)
    plt.title("Adjusted Delta Phi2")
    plt.show()
    
    for i in range(n+1):
      #pg 52 eqns 2.126-2.130
      R_sq_12[i] = (diff_pos12[i][0])**2.0 + (diff_pos12[i][1])**2.0 + (diff_pos12[i][2])**2.0
      R_sq_13[i] = (diff_pos13[i][0])**2.0 + (diff_pos13[i][1])**2.0 + (diff_pos13[i][2])**2.0
      R_sq_23[i] = (diff_pos23[i][0])**2.0 + (diff_pos23[i][1])**2.0 + (diff_pos23[i][2])**2.0
      R_sq_out[i] = (diff_pos_out[i][0])**2.0 + (diff_pos_out[i][1])**2.0 + (diff_pos_out[i][2])**2.0
      V_sq[i] = (diff_vel_in[i][0])**2.0 + (diff_vel_in[i][1])**2.0 + (diff_vel_in[i][2])**2.0
      R_Rdot[i] = (diff_pos12[i][0] * diff_vel_in[i][0]) + (diff_pos12[i][1] * diff_vel_in[i][1]) + (diff_pos12[i][2] * diff_vel_in[i][2])
      
      h_vec[i][0] = (diff_pos12[i][1]*diff_vel_in[i][2]) - (diff_pos12[i][2]*diff_vel_in[i][1])
      h_vec[i][1] = (diff_pos12[i][2]*diff_vel_in[i][0]) - (diff_pos12[i][0]*diff_vel_in[i][2])
      h_vec[i][2] = (diff_pos12[i][0]*diff_vel_in[i][1]) - (diff_pos12[i][1]*diff_vel_in[i][0])
      h_sq[i] = np.dot(h_vec[i], h_vec[i])
    
      h_vec_out[i][0] = (diff_pos_out[i][1]*diff_vel_out[i][2]) - (diff_pos_out[i][2]*diff_vel_out[i][1])
      h_vec_out[i][1] = (diff_pos_out[i][2]*diff_vel_out[i][0]) - (diff_pos_out[i][0]*diff_vel_out[i][2])
      h_vec_out[i][2] = (diff_pos_out[i][0]*diff_vel_out[i][1]) - (diff_pos_out[i][1]*diff_vel_out[i][0])
      h_sq_out[i] = np.dot(h_vec_out[i], h_vec_out[i])
    
    for i in range(n+1):
      #pg 53 eqns 2.134-2.136 (kepler formula)
      sm_axis[i] = ((2.0/math.sqrt(R_sq_12[i])) - (V_sq[i]/(G*(MASS[0]+MASS[1]))))**(-1.0)
      eccentricity[i] = math.sqrt(abs(1 - (h_sq[i]/(G*(MASS[0]+MASS[1])*sm_axis[i]))))
      circularity[i] = 1.0 - eccentricity[i]
      inclination_in[i] = np.arccos(h_vec[i][2]/math.sqrt(h_sq[i]))
      inclination_out[i] = np.arccos(h_vec_out[i][2]/math.sqrt(h_sq_out[i]))
      rel_inclination[i] = np.arccos((np.dot(h_vec[i]/math.sqrt(h_sq[i]), h_vec_out[i]/math.sqrt(h_sq_out[i]))))
    
      #p1_r[i] = math.sqrt((p1[i][0])**2.0 + (p1[i][1])**2.0 + (p1[i][2])**2.0)
      #p2_r[i] = math.sqrt((p2[i][0])**2.0 + (p2[i][1])**2.0 + (p2[i][2])**2.0)
    
      R12[i] = math.sqrt(abs(R_sq_12[i]))
      R13[i] = math.sqrt(abs(R_sq_13[i]))
      R23[i] = math.sqrt(abs(R_sq_23[i]))
      R_out[i] = math.sqrt(abs(R_sq_out[i]))
      
      # r2_max_array = [] 
      # r2_min_array = []
      avg_rad2_ecc_array = []
      avg_rad2_sma_array = []
    
      # r3_max_array = [] 
      # r3_min_array = []
      # avg_rad3_ecc_array = []
      # avg_rad3_sma_array = []
    
      # phi_max_array = [] 
      # phi_min_array = []
      # avg_phi_ecc_array = []
      # avg_phi_sma_array = []
    
      # phi2_max_array = [] 
      # phi2_min_array = []
      avg_phi2_ecc_array = []
      # #avg_phi2_sma_array = []
    
      # phi3_max_array = [] 
      # phi3_min_array = []
      # avg_phi3_ecc_array = []
      # #avg_phi3_sma_array = []
    
      new_time = []
           
      #orbits_list = orbits_array.tolist()
      #orbits_int_list = [int(o) for o in orbits_list]
    
      # angle_M2_M3 = np.zeros(n+1) #[0] * (n+1)
      # total_angle_M2_M3 = 0
      # for i in range(n+1):
      #   dot_product = np.dot(pos[i][1], pos[i][2])
      #   cos_angle = dot_product / (np.linalg.norm(pos[i][1]) * np.linalg.norm(pos[i][2]))
      #   temp_angle = np.arccos(cos_angle)
      #   angle_M2_M3[i] = temp_angle
    
      # angle_M1_M2 = np.zeros(n+1) #[0] * (n+1)
      # total_angle_M1_M2 = 0
      # for i in range(n+1):
      #  dot_product = np.dot(pos[i][0], pos[i][1])
      #  cos_angle = dot_product / (np.linalg.norm(pos[i][0]) * np.linalg.norm(pos[i][1]))
      #  temp_angle = np.arccos(cos_angle)
      #  angle_M1_M2[i] = temp_angle
      
      # angle_M1_M3 = np.zeros(n+1) #[0] * (n+1)
      # total_angle_M1_M3 = 0
      # for i in range(n+1):
      #  dot_product = np.dot(pos[i][0], pos[i][2])
      #  cos_angle = dot_product / (np.linalg.norm(pos[i][0]) * np.linalg.norm(pos[i][2]))
      #  temp_angle = np.arccos(cos_angle)
      #  angle_M1_M3[i] = temp_angle
      
      # angle_M2 = np.zeros(n+1) #[0] * (n+1)
      # total_angle_M1_M2 = 0
      # for i in range(1,n+1):
      #    dot_product = np.dot(pos[i][1], pos[i-1][1])
      #    cos_angle = dot_product / (np.linalg.norm(pos[i][1]) * np.linalg.norm(pos[i-1][1]))
      #    temp_angle = np.arccos(cos_angle)
      #    angle_M2[i] = temp_angle
    
      # angle_M3 = np.zeros(n+1) #[0] * (n+1)
      # total_angle_M1_M3 = 0
      # for i in range(1,n+1):
      #    dot_product = np.dot(pos[i][2], pos[i-1][2])
      #    cos_angle = dot_product / (np.linalg.norm(pos[i][2]) * np.linalg.norm(pos[i-1][2]))
      #    temp_angle = np.arccos(cos_angle)
      #    angle_M3[i] = temp_angle
    
      # # Roll orbit window over 10 orbits.
      # o_span = 10
      r12_temp = []
      # orbit_phases = [o_span]
      # # r13_temp = []
      # # phi_temp = []
      phi2_temp = []
      # # phi3_temp = []
      
      # # Roll window until reach max number of orbits.
      # while o_span <= int(max_orbit):
      #    for o in orbits_list:
      #        if o_span - int(o) <= 5 and o_span - int(o) >= 0:
          
      # Each orbit is about 200 time steps.
      for o in range(len(orbits_list)):
         if o >= len(orbits_list) - 201:
             break
         r12_temp = R12[o:o+200]
         phi2_temp = adjusted_delta_phi2[o:o+200]
         # for i in range(o, o+200):
         #     r12_temp.append(R12[i]) #orbits_list.index(i)])
                 # r13_temp.append(R13[orbits_list.index(o)])
                 # phi_temp.append(angle_M2_M3[orbits_list.index(o)])
                 # phi2_temp.append(adjusted_delta_phi2[orbits_list.index(o)])
                 # phi3_temp.append(adjusted_delta_phi3[orbits_list.index(o)])
                 #final_orbit_index = orbits_list.index(o)
         # final_orbit_index = (R12.tolist()).index(r12_temp[-1])
         # #print(R12.tolist().index(r12_temp[0]), R12.tolist().index(r12_temp[-1]))
         # new_time.append(time[final_orbit_index])
         temp_r2_max = max(r12_temp)
         temp_r2_min = min(r12_temp)
         
         #
         #r12_temp = R12[i-200:i]
        
        
         # temp_r3_max = max(r13_temp)
         # temp_r3_min = min(r13_temp)
         # temp_phi_max = max(phi_temp)
         # temp_phi_min = min(phi_temp)
         temp_phi2_max = max(phi2_temp)
         temp_phi2_min = min(phi2_temp)
         # temp_phi3_max = max(phi3_temp)
         # temp_phi3_min = min(phi3_temp)
         # r2_max_array.append(temp_r2_max)
         # r2_min_array.append(temp_r2_min)
         # r3_max_array.append(temp_r3_max)
         # r3_min_array.append(temp_r3_min)
         # phi_max_array.append(temp_phi_max)
         # phi_min_array.append(temp_phi_min)
         # phi2_max_array.append(temp_phi2_max)
         # phi2_min_array.append(temp_phi2_min)
         # phi3_max_array.append(temp_phi3_max)
         # phi3_min_array.append(temp_phi3_min)
        
         avg_rad2_sma_array.append((temp_r2_max + temp_r2_min)/2.0)
         avg_rad2_ecc_array.append((temp_r2_max - temp_r2_min)/(temp_r2_max + temp_r2_min))
        
         # avg_rad3_sma_array.append((temp_r3_max + temp_r3_min)/2.0)
         # avg_rad3_ecc_array.append((temp_r3_max - temp_r3_min)/(temp_r3_max + temp_r3_min))
        
         # avg_phi_sma_array.append((temp_phi_max + temp_phi_min)/2.0)
         # avg_phi_ecc_array.append((temp_phi_max - temp_phi_min)/(temp_phi_max + temp_phi_min))
        
         avg_phi2_ecc_array.append((temp_phi2_max - temp_phi2_min)/(2.0*math.pi))
         # avg_phi3_ecc_array.append((temp_phi3_max - temp_phi3_min)/(2.0*math.pi))
         # avg_phi2_ecc_array.append((temp_phi2_max - temp_phi2_min)/(temp_phi2_max + temp_phi2_min))
         #avg_phi3_ecc_array.append((temp_phi3_max - temp_phi3_min)/(temp_phi3_max + temp_phi3_min))
        
         # # Move rolling window forward by 1 orbits every time.
         # o_span += 1
         # orbit_phases.append(o_span)
         r12_temp = []
         
         # r13_temp = []
         # phi_temp = []
         phi2_temp = []
         # phi3_temp = []
         #final_orbit_index = 0
        
    
     #print(o_limit)
     #print(new_time)
     #print(R12)
     #print(avg_sma_array)
     #print(avg_ecc_array)  
    
     # o_limit = 10
     # r12_temp = []
     # for o in orbits_array:
     #     if o < o_limit:
     #         r12_temp.append(R12[orbits_list.index(o)])
     #     else:
     #         new_time.append(time[orbits_list.index(o)])
     #         temp_r_max = max(r12_temp)
     #         temp_r_min = min(r12_temp)
     #         r_max_array.append(temp_r_max)
     #         r_min_array.append(temp_r_min)
     #         avg_sma_array.append((temp_r_max + temp_r_min)/2.0)
     #         avg_ecc_array.append((temp_r_max - temp_r_min)/(temp_r_max + temp_r_min))
            
     #         o_limit += 1
     #         r12_temp = []
           
          
    
    #   #find max/min radius and average orbital sm axis and eccentricity (in)
    #   r_max12 = max(R12)
    #   r_min12 = min(R12)
    #   avg_sm_axis = (r_max12 + r_min12)/2.0
    #   avg_eccen = (r_max12 - r_min12)/(r_max12 + r_min12)
    
    #   #print("a0_in:", avg_sm_axis/(3.086*1e18))
    #   #print("e0_in:", avg_eccen)
    
    #   #find max/min radius and average orbital sm axis and eccentricity (out)
    #   r_max_out = max(R_out)
    #   r_min_out = min(R_out)
    #   avg_out_sm_axis = (r_max_out + r_min_out)/2.0
    #   avg_out_eccen = (r_max_out - r_min_out)/(r_max_out + r_min_out)
    
    
    #   phi_max = max(angle_M2_M3)
    #   phi_min = min(angle_M2_M3)
    #   avg_ecc_phi = (phi_max - phi_min)/(phi_max + phi_min)
    
    #   phi2_max = max(adjusted_delta_phi2)
    #   phi2_min = min(adjusted_delta_phi2)
    #   avg_ecc_phi2 = (phi2_max - phi2_min)/(2.0*math.pi)
      
    #   phi3_max = max(adjusted_delta_phi3)
    #   phi3_min = min(adjusted_delta_phi3)
    #   avg_ecc_phi3 = (phi3_max - phi3_min)/(2.0*math.pi)
    
    
    #   print("a0_out:", avg_out_sm_axis/(3.086*1e18))
    #   print("e0_out:", avg_out_eccen)
    
    # # initial semi-major axis and eccentricity
    # sma_init = (160.0*G*(MASS[0]+MASS[1]))/(C**2.0) #160 #2.7888*1e7 #
    # ecc_init = 0.1 #0.1 #0.5
    # sma_init = sm_axis[0] 
    # ecc_init = eccentricity[0]
    # # call integrate function to calculate semi-major axis and eccentricity
    # sma_evol, ecc_evol, int_time = integrate(time, n, sma_init, ecc_init)
    
    # # shift time of integration by difference between sim and integrate results
    # int_time = int_time - (int_time[-1] - time[-1]) #0.08650597666
    
    # # initial semi-major axis and eccentricity using average orbital initial conditions
    # sma_init2 = avg_in_sm_axis
    # ecc_init2 = avg_in_eccen 
    # # call integrate function to calculate semi-major axis and eccentricity
    # sma_evol2, ecc_evol2, int_time2 = integrate(time, n, sma_init2, ecc_init2)
    
    return avg_rad2_sma_array, avg_rad2_ecc_array, avg_phi2_ecc_array #sm_axis, eccentricity#, avg_rad2_sma_array, avg_rad2_ecc_array, avg_rad3_sma_array, avg_rad3_ecc_array, avg_phi_sma_array, avg_phi_ecc_array, avg_phi2_ecc_array, avg_phi3_ecc_array, avg_sm_axis, avg_eccen, avg_ecc_phi, avg_ecc_phi2, avg_ecc_phi3, circularity, inclination_in, inclination_out, rel_inclination, R12, R13, R23, r_min12, r_max12, new_time, angle_M1_M2, angle_M1_M3, angle_M2_M3, angle_M2, angle_M3 #, int_time, int_time2, sma_evol, ecc_evol, sma_evol2, ecc_evol2, R_sq, V_sq, R_Rdot, sqrt_R_sq, sqrt_R_sq_out

def grav_components( time, total_orbits, orbits_list, n, n_theta, n_phi, gravWaves_old, gravity_waves, grav_quad, grav_oct, grav_curr ):
    # delta_phi = np.zeros(it)
    # sum_dp = 0
    # for i in range(it):
    #     #calc delta phi
    #     delta_phi[i] = np.arccos(np.dot(n12_vec[i-1], n12_vec[i]))
    #     #calc sum of phis
    #     sum_dp += delta_phi[i]
    # #calc num of orbits
    # orbits = sum_dp / (2.0*math.pi)
    # #print('number of orbits:', orbits)
    # num_orbits[i] = orbits
    
    
    #calculate frequency
    # f = np.array([0.0] * (n+1)) #frequency
    # df = 1/(t_final) #1/t_final
    # for i in range(n+1):
    #   f[i] = float(i) * df     
    # f = list(f)
    
    # #calculate amplitude (from frequency)
    # #y * e^(i*k*t)
    # fourier = np.array(np.fft.fft(gravity_waves[:,0,0]))
    # #magnitude = fourier * complex conj (power/amp)
    # #scale -- angular frequency (rad/s) = (2*pi)/t_final -- frequency (Hz) = 1/t_final
    # amp = abs(fourier)
    
    # np.zeros((n+1, n_theta, n_phi, 3,3))
    
    # w/o noise removal (4:n-2)
    h_old_TT = gravWaves_old[4:n-2,:,:]
    h_TT = gravity_waves[4:n-2,:,:,:,:]
    h_TT_quad = grav_quad[4:n-2,:,:,:,:]
    h_TT_oct = grav_oct[4:n-2,:,:,:,:]
    h_TT_curr = grav_curr[4:n-2,:,:,:,:]
    
    adjusted_time = time[4:n-2]
    adjusted_orbits_list = orbits_list[4:n-2]
    
    
    
    # adjusted_time = adjusted_time / (2*math.pi*omega)
    
    adjusted_n = n - 6 # n-6
    
    dz = 2.0/(n_theta-1)
    cth = np.arange(-1,1,dz)
    cth = np.append(cth,1.0)
    th = np.arccos(cth)
    sth = np.sin(th)
    dph = 2.*np.pi/n_phi
    pp = np.arange(0,2.*np.pi,dph)
    
    # plt.plot(adjusted_time,h_old_TT[:,0,1])
    # plt.title("Old GW Plot")
    # plt.show()
    
    # # print(h_TT)
    # plt.plot(adjusted_time,h_TT[:,0,0,0,1])
    # plt.title("GW Plot")
    # plt.show()
    
    # COMMENT 1
    # # index = t, theta, phi, i, j
    # plt.plot(adjusted_time,h_TT[:,view_incl,0,0,1], label='total') # use theta=5 ~ 60degrees to get non-zero oct and current quad
    # plt.plot(adjusted_time,h_TT_quad[:,view_incl,0,0,1], label='mass quad')
    # plt.plot(adjusted_time,h_TT_oct[:,view_incl,0,0,1], label='mass oct')
    # plt.plot(adjusted_time,h_TT_curr[:,view_incl,0,0,1], label='current quad')
    # plt.title("GW Components Plot")
    # plt.legend()
    # plt.show()
    
    
    ###########################################################################
    # add in break pt
    # plot H_TT_quad for few different inclinations 
    # plt.plot(adjusted_time,h_TT_quad[:,view_incl,0,0,1], label='mass quad')
    ###########################################################################
    
    
    
    
    # plt.plot(adjusted_time,h_TT_oct[:,5,0,0,1], label='mass oct')
    # plt.title("GW mass oct Plot")
    # plt.legend()
    # plt.show()
    
    
    #theta = 0
    #phi = 0
    # n_theta = 21
    # n_phi = 15
    
    Torb = adjusted_time[-1] / adjusted_orbits_list[-1] #total_orbits
    
    # ni_thph = np.zeros((n_theta,n_phi,3))
    Lthi_thph = np.zeros((n_theta,n_phi,3))
    Lphi_thph = np.zeros((n_theta,n_phi,3))
    
    # h_TT_th_th = h_plus
    # h_TT_th_ph = h_cross
    h_total = np.zeros((adjusted_n, n_theta, n_phi, 3, 3))
    
    h_quad = np.zeros((adjusted_n, n_theta, n_phi, 3, 3))
    
    h_oct = np.zeros((adjusted_n, n_theta, n_phi, 3, 3))
    
    h_curr = np.zeros((adjusted_n, n_theta, n_phi, 3, 3))
    
    h_old_plus = np.zeros((adjusted_n)) #np.zeros((n_theta,n_phi))
    h_old_cross = np.zeros((adjusted_n)) #np.zeros((n_theta,n_phi))
    
    
    dh_total = np.zeros((adjusted_n, n_theta, n_phi, 3, 3))
    dh_quad = np.zeros((adjusted_n, n_theta, n_phi, 3, 3))
    dh_oct = np.zeros((adjusted_n, n_theta, n_phi, 3, 3))
    dh_curr = np.zeros((adjusted_n, n_theta, n_phi, 3, 3))
    
    P_plus_quad = np.zeros((n_theta,n_phi))
    P_cross_quad = np.zeros((n_theta,n_phi))
    P_plus_oct = np.zeros((n_theta,n_phi))
    P_cross_oct = np.zeros((n_theta,n_phi))
    P_plus_curr = np.zeros((n_theta,n_phi))
    P_cross_curr = np.zeros((n_theta,n_phi))
    
    #Calculate the Lambda projection tensor over the sphere of (z,phi)
    for ith in range(n_theta):
      for iph in range(n_phi):
        # ni_thph[ith,iph,:]=[sth[ith]*np.cos(pp[iph]),sth[ith]*np.sin(pp[iph]),cth[ith]]
        Lthi_thph[ith,iph,:]=[cth[ith]*np.cos(pp[iph]),cth[ith]*np.sin(pp[iph]),-sth[ith]]
        Lphi_thph[ith,iph,:]=[-np.sin(pp[iph]),np.cos(pp[iph]),0]
    
    for ith in range(n_theta):
        for iph in range(n_phi):
            # Lthi_thph[ith,iph,:] = [ np.cos(ith)*np.cos(iph),
            #                         np.cos(ith)*np.sin(iph),
            #                         -np.sin(ith) ]
            # Lphi_thph[ith,iph,:] = [ np.sin(iph), np.cos(iph), 0 ]
            for i in range(3):
                for j in range(3):
                  h_total[:,ith,iph,0,0] += Lthi_thph[ith,iph,i] * Lthi_thph[ith,iph,j] * h_TT[:,ith,iph,i,j]
                  h_total[:,ith,iph,0,1] += Lthi_thph[ith,iph,i] * Lphi_thph[ith,iph,j] * h_TT[:,ith,iph,i,j]
                  
                   # h_quad[:,ith,iph,0,0] += Lthi_thph[ith,iph,i]*Lthi_thph[ith,iph,j]*h_TT_quad[:,ith,iph,i,j]
                   # h_quad[:,ith,iph,1,0] += Lphi_thph[ith,iph,i]*Lthi_thph[ith,iph,j]*h_TT_quad[:,ith,iph,i,j]
                   # h_quad[:,ith,iph,0,1] += Lthi_thph[ith,iph,i]*Lphi_thph[ith,iph,j]*h_TT_quad[:,ith,iph,i,j]
                   # h_quad[:,ith,iph,1,1] += Lphi_thph[ith,iph,i]*Lphi_thph[ith,iph,j]*h_TT_quad[:,ith,iph,i,j]
    
                  h_quad[:,ith,iph,0,0] += Lthi_thph[ith,iph,i] * Lthi_thph[ith,iph,j] * h_TT_quad[:,ith,iph,i,j] # 0,0
                  h_quad[:,ith,iph,0,1] += Lthi_thph[ith,iph,i] * Lphi_thph[ith,iph,j] * h_TT_quad[:,ith,iph,i,j] #0,1
                  
                  h_oct[:,ith,iph,0,0] += Lthi_thph[ith,iph,i] * Lthi_thph[ith,iph,j] * h_TT_oct[:,ith,iph,i,j] # 0,0
                  h_oct[:,ith,iph,0,1] += Lthi_thph[ith,iph,i] * Lphi_thph[ith,iph,j] * h_TT_oct[:,ith,iph,i,j] #0,1
                  
                  h_curr[:,ith,iph,0,0] += Lthi_thph[ith,iph,i] * Lthi_thph[ith,iph,j] * h_TT_curr[:,ith,iph,i,j] # 0,0
                  h_curr[:,ith,iph,0,1] += Lthi_thph[ith,iph,i] * Lphi_thph[ith,iph,j] * h_TT_curr[:,ith,iph,i,j] #0,1
            
            for i in range(2):
              for j in range(2):
                  dh_total[:,ith,iph, i, j]=np.gradient(h_total[:,ith,iph,i,j],adjusted_time,edge_order=2)
                  dh_quad[:,ith,iph, i, j]=np.gradient(h_quad[:,ith,iph,i,j],adjusted_time,edge_order=2)
                  dh_oct[:,ith,iph, i, j]=np.gradient(h_oct[:,ith,iph,i,j],adjusted_time,edge_order=2)
                  dh_curr[:,ith,iph, i, j]=np.gradient(h_curr[:,ith,iph,i,j],adjusted_time,edge_order=2)
                  # tmp[:] = h_quad[:,ith,iph,i,j]
                  # dh_quad[:,ith,iph,i,j]=np.gradient(tmp,adjusted_time,edge_order=2)
            
        
            P_plus_quad[ith,iph] = np.mean(dh_quad[(adjusted_time>=0.5*Torb)&(adjusted_time<1.5*Torb),ith,iph,0,0]**2.0)
            P_cross_quad[ith,iph] = np.mean(dh_quad[(adjusted_time>=0.5*Torb)&(adjusted_time<1.5*Torb),ith,iph,0,1]**2.0)
            
            P_plus_oct[ith,iph] = np.mean(dh_oct[(adjusted_time>=0.5*Torb)&(adjusted_time<1.5*Torb),ith,iph,0,0]**2.0)
            P_cross_oct[ith,iph] = np.mean(dh_oct[(adjusted_time>=0.5*Torb)&(adjusted_time<1.5*Torb),ith,iph,0,1]**2.0)
            P_plus_curr[ith,iph] = np.mean(dh_curr[(adjusted_time>=0.5*Torb)&(adjusted_time<1.5*Torb),ith,iph,0,0]**2.0)
            P_cross_curr[ith,iph] = np.mean(dh_curr[(adjusted_time>=0.5*Torb)&(adjusted_time<1.5*Torb),ith,iph,0,1]**2.0)
                  
    h_old_plus[:] = h_old_TT[:,0,0]
    h_old_cross[:] = h_old_TT[:,0,1]
    
    # plt.plot(adjusted_time,h_quad[:,5,0,0,0], label='h+ Mass Quadrupole')
    # plt.plot(adjusted_time,h_quad[:,5,0,0,1], label='hx Mass Quadrupole')
    # plt.plot(adjusted_time,h_oct[:,5,0,0,0], label='h+ Mass Octupole')
    # plt.plot(adjusted_time,h_oct[:,5,0,0,1], label='hx Mass Octupole')
    # plt.plot(adjusted_time,h_curr[:,5,0,0,0], label='h+ Current Quadrupole')
    # plt.plot(adjusted_time,h_curr[:,5,0,0,1], label='hx Current Quadrupole')
    # plt.title("Multipole Moment Component")
    # plt.xlabel("Time (sec)")
    # plt.ylabel("TODO")
    # plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    # plt.show()
    
    
    # plt.plot(adjusted_time,dh_quad[:,10,0,0,0])
    # plt.plot(adjusted_time,dh_quad[:,10,0,0,1])
    # plt.plot(adjusted_time,dh_oct[:,10,0,0,0])
    # plt.plot(adjusted_time,dh_oct[:,10,0,0,1])
    # plt.plot(adjusted_time,dh_curr[:,10,0,0,0])
    # plt.plot(adjusted_time,dh_curr[:,10,0,0,1])
    # plt.title("grav component derivs")
    # plt.show()
    
    # print("cos(th): ", np.cos(th))
    
    # plt.plot(np.cos(th),P_plus_quad[:,0])
    # plt.plot(np.cos(th),P_cross_quad[:,0])
    # plt.show()
    # plt.plot(np.cos(th),P_plus_oct[:,0])
    # plt.plot(np.cos(th),P_cross_oct[:,0])
    # plt.show()
    # plt.plot(np.cos(th),P_plus_curr[:,0])
    # plt.plot(np.cos(th),P_cross_curr[:,0])
    # plt.show()
                  
    # h_TT_ph_ph = Lphi_thph * Lphi_thph* h_TT
    #quad add h_plus and h_cross
    # h_plus = h_TT_th_th
    #h_cross = h_TT_th_ph
    #calculate amplitude (from frequency)
    # fft_h_plus = np.array(np.fft.fft(h_plus))
    # amp_h_plus = list(abs(fft_h_plus))
    
    # #calculate amplitude (from frequency)
    # fft_h_cross = np.array(np.fft.fft(h_cross))
    # amp_h_cross = list(abs(fft_h_cross))
    
    
    # gw_tot = [0] * (n+1)
    # for i in range(n+1):
    #     gw_tot[i] = math.sqrt(amp_h_plus[i]**2.0 + amp_h_cross[i]**2.0)
    
    #save time and grav wave to files
    # np.savetxt("time_troj_gw_oct.txt", time)
    # np.savetxt("gw_troj_oct_hp.txt", h_plus)
    # np.savetxt("gw_troj_oct_hc.txt", h_cross)
    # np.savetxt("gw_troj_old_hp.txt", h_old_plus)
    # np.savetxt("gw_troj_old_hc.txt", h_old_cross)
    #np.savetxt("gw_troj_oct_tot.txt", gw_tot)
    
    # with open("time_troj_gw_oct.txt") as f:
    #     time = f.read()
    
    # with open("gw_troj_oct_hp.txt") as f:
    #     h_plus = f.read()
    
    # with open("gw_troj_oct_hc.txt") as f:
    #     h_cross = f.read()
    
    # with open("gw_troj_old_hp.txt") as f:
    #     h_old_plus = f.read()
    
    # with open("gw_troj_old_hc.txt") as f:
    #     h_old_cross = f.read()
    
        
    # # COMMENT 2
    # # index = t, theta, phi, i, j
    # plt.plot(adjusted_time,h_plus[:,view_incl,0], label='h+') # compare to -- theta=n_theta-1, phi=0 (0=+ and 1=x)
    #                                     #replace ij with tp to compare                                    
    # plt.plot(adjusted_time,h_cross[:,view_incl,0], label='hx')
    # plt.title("GW total")
    # plt.legend()
    # plt.show()
    
    # plt.plot(adjusted_time,h_plus_quad[:,view_incl,0], label='h+') # compare to -- theta=n_theta-1, phi=0 (0=+ and 1=x)
    #                                     #replace ij with tp to compare                                    
    # plt.plot(adjusted_time,h_cross_quad[:,view_incl,0], label='hx')
    # plt.title("GW mass quadrupole")
    # plt.legend()
    # plt.show()
    
    # plt.plot(adjusted_time,h_plus_oct[:,view_incl,0], label='h+') # compare to -- theta=n_theta-1, phi=0 (0=+ and 1=x)
    #                                     #replace ij with tp to compare                                    
    # plt.plot(adjusted_time,h_cross_oct[:,view_incl,0], label='hx')
    # plt.title("GW mass octupole")
    # plt.legend()
    # plt.show()
    
    # plt.plot(adjusted_time,h_plus_curr[:,view_incl,0], label='h+') # compare to -- theta=n_theta-1, phi=0 (0=+ and 1=x)
    #                                     #replace ij with tp to compare                                    
    # plt.plot(adjusted_time,h_cross_curr[:,view_incl,0], label='hx')
    # plt.title("GW current quadrupole")
    # plt.legend()
    # plt.show()
    
    # # h+ plot
    # plt.plot(adjusted_time,h_plus[:,view_incl,0], 'black', label='total')   
    # plt.plot(adjusted_time,h_plus_quad[:,view_incl,0], 'blue', label='mass quad')  
    # plt.plot(adjusted_time,h_plus_oct[:,view_incl,0], 'red', label='mass oct')   
    # plt.plot(adjusted_time,h_plus_curr[:,view_incl,0], 'green', label='curr quad')                           
    # plt.title("h+ components")
    # plt.legend()
    # plt.show()
    
    # # hx plot
    # plt.plot(adjusted_time,h_cross[:,view_incl,0], label='total')   
    # plt.plot(adjusted_time,h_cross_quad[:,view_incl,0], label='mass quad')  
    # plt.plot(adjusted_time,h_cross_oct[:,view_incl,0], label='mass oct')   
    # plt.plot(adjusted_time,h_cross_curr[:,view_incl,0], label='curr quad')                           
    # plt.title("hx components")
    # plt.legend()
    # plt.show()
    
    # plt.plot(time,h_cross[:,0,0])
    # plt.show()
    # plt.plot(time,h_plus[:,0,0]) # compare to -- theta=n_theta-1, phi=0 (0=+ and 1=x)
    #                                     #replace ij with tp to compare
    # plt.show()    
    
    # plt.plot(time,h_old_plus[:])
    # # plt.plot(time,h_old_cross[:,0,0])
    # # plt.show()
    # plt.plot(time,h_old_cross[:])
    # plt.show()
    
    return adjusted_time, adjusted_n, Torb, h_TT, h_TT_quad, h_TT_oct, h_TT_curr, h_total, h_quad, h_oct, h_curr

def grav_power( title, adjusted_time, adjusted_n, view_incl, f, equal_step_time, h_total, h_quad, h_oct, h_curr ):
    # print("h_len: ", len(h_total[:adjusted_n,5,0]))
    print("view_incl = ", view_incl)
    
    # # hx plot
    # plt.plot(adjusted_time,h_total[:,view_incl,0], label='total')   
    # plt.plot(adjusted_time,h_quad[:,view_incl,0], label='mass quad')  
    # plt.plot(adjusted_time,h_oct[:,view_incl,0], label='mass oct')   
    # plt.plot(adjusted_time,h_curr[:,view_incl,0], label='curr quad')                           
    # plt.title("h2 components")
    # plt.legend()
    # plt.show()
    
    h_total_new = np.interp( equal_step_time, adjusted_time, h_total[:,view_incl,0] ) #,0,1
    h_quad_new = np.interp( equal_step_time, adjusted_time, h_quad[:,view_incl,0] ) # ,0,1
    h_oct_new = np.interp( equal_step_time, adjusted_time, h_oct[:,view_incl,0] ) # ,0,1
    h_curr_new = np.interp( equal_step_time, adjusted_time, h_curr[:,view_incl,0] ) # ,0,1
    
    #calculate amplitude (from frequency)
    #y * e^(i*k*t)
    fft_total = np.array(np.fft.fft(h_total_new[:]))
    fft_quad = np.array(np.fft.fft(h_quad_new[:]))
    fft_oct = np.array(np.fft.fft(h_oct_new[:]))
    fft_curr = np.array(np.fft.fft(h_curr_new[:]))
    #magnitude = fourier * complex conj (power/amp)
    #scale -- angular frequency (rad/s) = (2*pi)/t_final -- frequency (Hz) = 1/t_final
    amp_total = abs(fft_total)
    amp_quad = abs(fft_quad)
    amp_oct = abs(fft_oct)
    amp_curr = abs(fft_curr)
    
    # calculate fundamental orbital frequency max amp_quad -- 2x OF
    fund_amp_id = np.where(amp_quad == max(amp_quad))
    fund_of = 0.5*(f[fund_amp_id])[0]
    print("fundamental orbital frequency: ", fund_of)
    # of2 = max(amp_quad)
    # of1 = 0.5*(of2)
    # of3 = 1.5*(of2)
    
    # calculate area under each curve
    limit1_amp_total_sq = []
    limit1_amp_quad_sq = []
    limit1_amp_oct_sq = []
    limit1_amp_curr_sq = []
    limit1_f = []
    
    limit2_amp_total_sq = []
    limit2_amp_quad_sq = []
    limit2_amp_oct_sq = []
    limit2_amp_curr_sq = []
    limit2_f = []
    
    limit3_amp_total_sq = []
    limit3_amp_quad_sq = []
    limit3_amp_oct_sq = []
    limit3_amp_curr_sq = []
    limit3_f = []
    
    # limit_amp_total = []
    # limit_amp_quad = []
    # limit_amp_oct = []
    # limit_amp_curr = []
    # limit_f = []
    
    for i in range(len(f)):
        if 0.5*fund_of <= f[i] and f[i] <= 1.5*fund_of:
            limit1_f.append( f[i] )
            limit1_amp_total_sq.append( amp_total[i] **2.0)
            limit1_amp_quad_sq.append( amp_quad[i]**2.0 )
            limit1_amp_oct_sq.append( amp_oct[i]**2.0 )
            limit1_amp_curr_sq.append( amp_curr[i]**2.0 )
        if 1.5*fund_of <= f[i] and f[i] <= 2.5*fund_of:
            limit2_f.append( f[i] )
            limit2_amp_total_sq.append( amp_total[i]**2.0 )
            limit2_amp_quad_sq.append( amp_quad[i]**2.0 )
            limit2_amp_oct_sq.append( amp_oct[i]**2.0 )
            limit2_amp_curr_sq.append( amp_curr[i]**2.0 )
        if 2.5*fund_of <= f[i] and f[i] <= 3.5*fund_of:
            limit3_f.append( f[i] )
            limit3_amp_total_sq.append( amp_total[i]**2.0 )
            limit3_amp_quad_sq.append( amp_quad[i]**2.0 )
            limit3_amp_oct_sq.append( amp_oct[i]**2.0 )
            limit3_amp_curr_sq.append( amp_curr[i]**2.0 )
    
    ## using numpy Trapezoidal method
    total_area1 = np.trapz( limit1_amp_total_sq, limit1_f )
    quad_area1 = np.trapz( limit1_amp_quad_sq, limit1_f )
    oct_area1 = np.trapz( limit1_amp_oct_sq, limit1_f )
    curr_area1 = np.trapz( limit1_amp_curr_sq, limit1_f )
    
    total_area2 = np.trapz( limit2_amp_total_sq, limit2_f )
    quad_area2 = np.trapz( limit2_amp_quad_sq, limit2_f )
    oct_area2 = np.trapz( limit2_amp_oct_sq, limit2_f )
    curr_area2 = np.trapz( limit2_amp_curr_sq, limit2_f )
    
    total_area3 = np.trapz( limit3_amp_total_sq, limit3_f )
    quad_area3 = np.trapz( limit3_amp_quad_sq, limit3_f )
    oct_area3 = np.trapz( limit3_amp_oct_sq, limit3_f )
    curr_area3 = np.trapz( limit3_amp_curr_sq, limit3_f )
    
    # ## using scipy Trapezoidal method
    # spTrap_total = trapezoid( limit_amp_total, limit_f )
    # spTrap_quad = trapezoid( limit_amp_quad, limit_f )
    # spTrap_oct = trapezoid( limit_amp_oct, limit_f )
    # spTrap_curr = trapezoid( limit_amp_curr, limit_f )
    
    # ## using scipy Simpsons rule
    # spSimp_total = simpson( limit_amp_total, limit_f )
    # spSimp_quad = simpson( limit_amp_quad, limit_f )
    # spSimp_oct = simpson( limit_amp_oct, limit_f )
    # spSimp_curr = simpson( limit_amp_curr, limit_f )
    
    
    # print("=====GW AMP===========")
    # print("\t\t np.trapz \t scipy.trapezoid \t scipy.simpson")
    # print("total: ", npTrap_total, "\t", spTrap_total, "\t", spSimp_total )
    # print("quad: ", npTrap_quad, "\t", spTrap_quad, "\t", spSimp_quad )
    # print("oct: ", npTrap_oct, "\t", spTrap_oct, "\t", spSimp_oct )
    # print("curr: ", npTrap_curr, "\t", spTrap_curr, "\t", spSimp_curr )
    
    print("\t\t OF1 \t\t\t OF2 \t\t\t OF3")
    print("total: {:.2e} \t\t {:.2e} \t\t {:.2e}".format(total_area1, total_area2, total_area3) )
    print("quad: {:.2e} \t\t {:.2e} \t\t {:.2e}".format(quad_area1, quad_area2, quad_area3) )
    print("oct: {:.2e} \t\t {:.2e} \t\t {:.2e}".format(oct_area1, oct_area2, oct_area3) )
    print("curr: {:.2e} \t\t {:.2e} \t\t {:.2e}".format(curr_area1, curr_area2, curr_area3) )
    
    #plot GW total libration frequency
    #plt.plot(np.real(fft_total), amp_total)
    # plt.loglog(f, amp_total)
    # plt.title("Gravitational Wave Total Amplitude")
    # plt.ylabel('Amplitude (cm)') #units?
    # plt.xlabel('Frequency (Hz)')
    # plt.show()
    
    # plt.loglog(f, amp_quad)
    # plt.title("Gravitational Wave Quad Amplitude")
    # plt.ylabel('Amplitude (cm)') #units?
    # plt.xlabel('Frequency (Hz)')
    # plt.show()
    
    # plt.loglog(f, amp_oct)
    # plt.title("Gravitational Wave Octupole Amplitude")
    # plt.ylabel('Amplitude (cm)') #units?
    # plt.xlabel('Frequency (Hz)')
    # plt.show()
    
    # plt.loglog(f, amp_curr)
    # plt.title("Gravitational Wave Current Amplitude")
    # plt.ylabel('Amplitude (cm)') #units?
    # plt.xlabel('Frequency (Hz)')
    # plt.show()
    
    # remove noise
    # print(len(f))
    # for i in range(len(f)):
    #     if f[i] >= 10e-1:
    #         np.delete(f, i) # np.where(f ==
    
    f_new = f[f<0.05]
    # np.clip( f, a_min = None, a_max = 0.05 )
            
    # print(len(f_new))
    # print("end f: ", f_new[-1])
            
    adjusted_n = len(f_new)
    #adjusted_time = adjusted_time[:adjusted_n]
    
    # COMMENT 4
    # plt.loglog(f_new, amp_total[f<0.05], label='total')
    # plt.loglog(f_new, amp_quad[f<0.05], label='quad')
    # plt.loglog(f_new, amp_oct[f<0.05], label='oct')
    # plt.loglog(f_new, amp_curr[f<0.05], label='curr')
    # plt.title( title )
    # plt.ylabel('Amplitude (cm)') #units?
    # plt.xlabel('Frequency (Hz)')
    # plt.legend()
    # plt.show()
    
    return total_area1, total_area2, total_area3, quad_area1, quad_area2, quad_area3, oct_area1, oct_area2, oct_area3, curr_area1, curr_area2, curr_area3
    



# #declare constants
# M_sol = 1.989e34
# M_val = 1.989e38
# G = 6.67408e-8 #gravitational constant -- in cgs
# #M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
# #M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
# #M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
# M1 = 0.997*M_val #3*1.989e34 #1.989e38 #1e9*1.989e33 #1.989e38
# M2 = 0.002*M_val #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
# M3 = 1.989e5 #0.001*M_val # M2 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
# MASS = np.array([M1, M2, M3]) #array of the bodies masses
# C = 3e10 #speed of light

def main_pn(a0_coeff, v0_coeff, m2_coeff, m3_coeff, lambda_coeff):
    #declare constants
    G = 6.67408e-8 #gravitational constant -- in cgs
    #M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
    #M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
    #M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
    M1 = 1.0e5*M_sol #0.996*M_val #1.989e38 #1e9*1.989e33 #1.989e38
    M2 = m2_coeff #0.002*M_val # m2_coeff #*1.989e34 #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
    M3 = m3_coeff #1.989e5 #0.001*M_val # 1.989e5 # m3_coeff #*1.989e34 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
    MASS = np.array([M1, M2, M3]) #array of the bodies masses
    C = 3e10 #speed of light
    
    #declare time variables
    t_0 = 0
    t_g = (G*(MASS[0]+MASS[1]+MASS[2]))/(C**3.0)
    t_final = 5e5 #5e5 #3e3 #5e5 #2.5e3 #5e5 #1.55e4 #1e5 #5 #3.75e4 #5.0*1e6 #5.0*1e5 #5.0*1e6 #2.0*1e2
    timestep = 0.5*3.6e3 #0.25 #25.0*t_g
    target_orbits = 200.1 #23.6 #600.0 #10.0 #750.0
    
    #declare state variables
    n = 10000*int((t_final - t_0) / timestep) #number of total steps #0000
    t = np.zeros(n+1) #time array
    y = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #position/momentum of all bodies
    dy = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #deriv pos/momentum of all bodies
    
    #calculate initial inner binary sm_axis, eccen, and radius
    #r_g = (G*(MASS[0]+MASS[1]+MASS[2]))/(C**2.0)
    #a0_in = 0.44*3.086*1e18 #160.0*r_g #100.0*r_g #85.0 and above: times surpass t_final (had to adjust integrate to use times[-1] as t_final)
    #e0_in = 0.8
    #r0_in = a0_in*(1.0+e0_in) #apocenter
    r_g = (G*(M1+M2+M3))/(C**2.0) #r_g different than sw
    a0 = a0_coeff*r_g #1.56e13 #50.0*r_g #a0_coeff*r_g #1.56e13 #a0_coeff*r_g #150 #1.56e13 #50
    
    print('a0 = ', a0)
    
    P0 = math.sqrt((a0**3.0)*(4.0 * math.pi**2.0)/ (G * (M1 + M2 + M3))) # Kepler's law
    v0 = v0_coeff*(2.0*math.pi*a0)/P0 #2.917e9 #1.055* #v0_coeff*
    
    # #display initial radius in
    # #print('r0_in', r0_in)
    
    # #calculate initial outer orbit sm_axis, eccen, and radius
    # #a0_out = 4.43*3.086*1e18
    # #e0_out = 0.5
    # #r0_out = a0_out*(1.0+e0_out)
    
    # #display initial radius out
    # #print('r0_out', r0_out)
    
    # #3 body -- initial radii
    # #r1_0 = (M2/(M1+M2))*r0_in
    # #r2_0 = (M1/(M1+M2))*r0_in
    # #r3_0 = ((M1+M2)/(M1+M2+M3))*r0_out
    
    # #calculate radius of center of mass
    # #r_cm_0 = M3/(M1+M2+M3)*r0_out
    
    #set angles for M2 and M3
    lambda20 = 0.0
    lambda30 = (math.pi/3.0)
    
    # # #horseshoe orbits
    # lambda2 = 0.01 #normally 0
    # lambda3 = (math.pi/3.0) - 0.01 #normally pi/3
    #same mass breaks at 0.015
    #2x mass breaks at 0.052
    #3x mass breaks at 0.065
    #5x M2 = breaks at 0.1
    
    # a2_0 = a0 * 1.01
    # a3_0 = a0 * 0.99
    
    # #tadpole orbits
    # #lambda2 = 0.1 #normally 0
    # #lambda3 = (math.pi/3.0) - 0.1 #normally pi/3 
    # #all M2 = breaks at 0.48 (max 0.47)
    
    lambda2 = lambda_coeff
    lambda3 = (math.pi/3.0) - lambda_coeff
    
    a2_0 = a0
    a3_0 = a0
    
    # #circular orbit
    # #lambda2 = 0
    # #lambda3 = (math.pi/3.0)
    
    # # 3 body -- initial positions
    # #adjust initial positions to center of mass
    # #x1_0 = np.array([r1_0-r_cm_0, 0, 0])
    # #x2_0 = np.array([-r2_0-r_cm_0, 0, 0])
    # #x3_0 = np.array([r3_0, 0, 0])
    # x1_0 = np.array([0,1,0])
    # x2_0 = np.array([np.sqrt(3.0)/2.0,0.5,0]) # np.array([(a2_0) * math.cos(lambda2), (a2_0) * math.sin(lambda2), 0]) #(cm) ###np.array([6.9e12,0,0]) #mercury initial position.
    # x3_0 = np.array([0,0,0]) # np.array([(a3_0) * math.cos(lambda3), (a3_0) * math.sin(lambda3), 0]) ###np.array([8.19e13,0,0]) #jupiter initial position.
    # x1_0 = -(x2_0*M2 + x3_0*M3)/M1
    
    x1_0 = np.array([0,0,0])
    x2_0 = np.array([(a2_0) * math.cos(lambda2), (a2_0) * math.sin(lambda2), 0]) #(cm) ###np.array([6.9e12,0,0]) #mercury initial position.
    x3_0 = np.array([(a3_0) * math.cos(lambda3), (a3_0) * math.sin(lambda3), 0]) ###np.array([8.19e13,0,0]) #jupiter initial position.
    x1_0 = -(x2_0*M2 + x3_0*M3)/M1
    
    # #set new center mass adjusted positions as state variables
    y[0][0] = x1_0
    y[0][1] = x2_0
    y[0][2] = x3_0
    
    #calculate center of mass pos to confirm = 0
    center_mass_pos = (MASS[0]*x1_0 + MASS[1]*x2_0 + MASS[2]*x3_0)/(MASS[0]+MASS[1]+MASS[2])
    # print('center of mass pos (1): ', center_mass_pos)
    
    
    # # 3 body -- initial velocity/momentum
    # #v1_0 = 0.45*(M2/(M1+M2))*math.sqrt((G*(M1+M2))/(r0_in)) #multiply by some constant -- changing 1.0 #1.0004* for e0=0
    # #v2_0 = (M1/M2)*(v1_0)
    # #v3_0 = 0.709*((M1+M2)/(M1+M2+M3))*math.sqrt((G*(M1+M2+M3))/(r0_out)) #multiply by some constant -- changing 1.0
    
    # ##calculate velocity of center of mass
    # #v_cm_0 = (M3/(M1+M2))*v3_0
    
    # #set initial inclination (80 degrees total, 40 each direc)
    # #i0 = 40.0 *(math.pi/180.0)
    
    # #adjust initial velocities to center of mass
    # #vel1_0 = np.array([0, (v1_0 - v_cm_0)*math.cos(i0), (-v1_0 - v_cm_0)*math.sin(i0)]) ## introduce inclination y coord: *cos(80 degrees), z coord: *sin(80 degrees) -- do to all velocities??
    # #vel2_0 = np.array([0, (-v2_0 - v_cm_0)*math.cos(i0), (v2_0 - v_cm_0)*math.sin(i0)]) 
    # #vel3_0 = np.array([0, v3_0*math.cos(i0), v3_0*math.sin(i0)])
    
    # #p1_0 = np.array([0, (v1_0 - v_cm_0), 0])
    # #p2_0 = np.array([0, (-v2_0 - v_cm_0), 0])
    # #p3_0 = np.array([0, v3_0, 0])
    
    
    #use lambda 2 and 3 here as well
    
    vel1_0 = np.array([0,0,0]) #np.array([0, -1.307e3, 0]) #cm/s #2.9979245800 (3e10)
    vel2_0 = np.array([-(v0) * math.sin(lambda20), (v0) * math.cos(lambda20), 0])
    vel3_0 = np.array([-(v0) * math.sin(lambda30), (v0) * math.cos(lambda30), 0])
    #(v1_0*M1 + v2_0*M2 + v3_0*M3)/(M1+M2+M3) = cm_velocity (want = 0, set v1_0 = (-v2_0*M2 - v3_0*M3)/M1)
    #same as position
    vel1_0 = -(vel2_0*MASS[1] + vel3_0*MASS[2])/MASS[0]
    
    #calculate center of mass vel to confirm = 0
    center_mass_vel = (MASS[0]*vel1_0 + MASS[1]*vel2_0 + MASS[2]*vel3_0)/(MASS[0]+MASS[1]+MASS[2])
    # print('center of mass vel (1): ', center_mass_vel)
    #print('center of mass vel:', center_mass_vel)
    
    #convert velocity to momentum
    #set new adjusted momentum as state variables
    y[0][3] = vel1_0*MASS[0]
    y[0][4] = vel2_0*MASS[1]
    y[0][5] = vel3_0*MASS[2]
    
    
    
    
    
    
    ## START OCT TESTING INITIAL CONDS ##   
    
    # # asada and t papers initial conditions
    # v1 = MASS[0]/ (MASS[0]+MASS[1]+MASS[2])
    # v2 = MASS[1]/ (MASS[0]+MASS[1]+MASS[2])
    # v3 = MASS[2]/ (MASS[0]+MASS[1]+MASS[2])
    # center_mass_pos = [ a0*((math.sqrt(3.0)*v2)/2.0), a0*((v2+v3)/2.0), 0.0 ]
    
    # omega = math.sqrt( ( G * (MASS[0]+MASS[1]+MASS[2]) ) / a0**3.0 )
    
    # a1 = math.sqrt( center_mass_pos[0]**2.0 + center_mass_pos[1]**2.0 )
    # a2 = math.sqrt( ( (3.0**0.5)*(a0/2.0) - center_mass_pos[0] )**2.0 + ( (a0/2.0) - center_mass_pos[1] )**2.0 )
    # a3 = math.sqrt( center_mass_pos[0]**2.0 + (a0 - center_mass_pos[1])**2.0 )
    
    # theta_1 = 0.0
    # theta_2 = math.acos(( a2**2.0 + a1**2.0 - a0**2.0 ) / ( 2.0*a2*a1 ))
    # theta_3 = 2.0*math.pi - math.acos(( a1**2.0 + a3**2.0 - a0**2.0 ) / ( 2.0*a1*a3 ))
    
    # # t = 0
    # x1_0 = np.array([ a1 * math.cos(theta_1) , a1 * math.sin(theta_1) , 0.0 ]) # [ math.cos( math.sqrt(omega_sq)*0.0 + theta_1 ) , math.sin( math.sqrt(omega_sq)*0.0 + theta_1 ) , 0 ]
    # x2_0 = np.array([ a2 * math.cos(theta_2) , a2 * math.sin(theta_2) , 0.0 ])
    # x3_0 = np.array([ a3 * math.cos(theta_3) , a3 * math.sin(theta_3) , 0.0 ])
    
    # #set new center mass adjusted positions as state variables
    # y[0][0] = x1_0
    # y[0][1] = x2_0
    # y[0][2] = x3_0
    
    # # t = 0
    # vel1_0 = np.array([ -a1 * omega * math.sin(theta_1) , a1 * omega * math.cos(theta_1) , 0.0 ]) # [ math.cos( math.sqrt(omega_sq)*0.0 + theta_1 ) , math.sin( math.sqrt(omega_sq)*0.0 + theta_1 ) , 0 ]
    # vel2_0 = np.array([ -a2 * omega * math.sin(theta_2) , a2 * omega * math.cos(theta_2) , 0.0 ])
    # vel3_0 = np.array([ -a3 * omega * math.sin(theta_3) , a3 * omega * math.cos(theta_3) , 0.0 ])
    
    # #convert velocity to momentum
    # #set new adjusted momentum as state variables
    # y[0][3] = vel1_0*MASS[0]
    # y[0][4] = vel2_0*MASS[1]
    # y[0][5] = vel3_0*MASS[2]
    
    # #calc three body center of mass
    # center_mass0 = (y[0][0] * M1 + y[0][1] * M2 + y[0][2] * M3) / (M1 + M2 + M3)
    # center_mass_velocity0 = (y[0][3] + y[0][4] + y[0][5]) / (M1 + M2 + M3)
    
    # y[0][0] = y[0][0] - center_mass0
    # y[0][1] = y[0][1] - center_mass0
    # y[0][2] = y[0][2] - center_mass0
    # y[0][3] = y[0][3] - ( center_mass_velocity0 * M1 )
    # y[0][4] = y[0][4] - ( center_mass_velocity0 * M2 )
    # y[0][5] = y[0][5] - ( center_mass_velocity0 * M3 )
    
    # print(center_mass0)
    # print(center_mass_velocity0)
    
    
    
    # calculate and subtract center_mass before evolution 
    
    
    
    
    # #call adaptive runge-kutta-fehlburg order 4/5 embedded pair method to calculate pos and momentum at each time step
    time, y, dy, stepsizes, n, total_orbits, orbits_list = adaptiveRKF45(t,t_final,y,dy,n,timestep,target_orbits)
    
   
    # save data to pickle files
    with open('time_troj200_tad015_30.pkl', 'wb') as f:
        pkl.dump(time, f)
    
    with open('y_troj200_tad015_30.pkl', 'wb') as f:
        pkl.dump(y, f)
        
    with open('dy_troj200_tad015_30.pkl', 'wb') as f:
        pkl.dump(dy, f)
        
    with open('stepsizes_troj200_tad015_30.pkl', 'wb') as f:
        pkl.dump(stepsizes, f)
    
    with open('n_troj200_tad015_30.pkl', 'wb') as f:
        pkl.dump(n, f)

    with open('total_orbits_troj200_tad015_30.pkl', 'wb') as f:
        pkl.dump(total_orbits, f)
        
    with open('orbits_list_troj200_tad015_30.pkl', 'wb') as f:
        pkl.dump(orbits_list, f)
    
    
    
    # # save data to pickle files
    # with open('time2_sing200.pkl', 'wb') as f:
    #     pkl.dump(time, f)
    
    # with open('y_sing200.pkl', 'wb') as f:
    #     pkl.dump(y, f)
        
    # with open('dy_sing200.pkl', 'wb') as f:
    #     pkl.dump(dy, f)
        
    # with open('stepsizes_sing200.pkl', 'wb') as f:
    #     pkl.dump(stepsizes, f)
    
    # with open('n_sing200.pkl', 'wb') as f:
    #     pkl.dump(n, f)

    # with open('total_orbits_sing200.pkl', 'wb') as f:
    #     pkl.dump(total_orbits, f)
        
    # with open('orbits_list_sing200.pkl', 'wb') as f:
    #     pkl.dump(orbits_list, f)
    
    print("saved orbital phase")
    
    # with open('time2_troj200.pkl', 'rb') as f:
    #     time = pkl.load(f)

    # with open('y_troj200.pkl', 'rb') as f:
    #     y = pkl.load(f)
        
    # with open('dy_troj200.pkl', 'rb') as f:
    #     dy = pkl.load(f)
        
    # with open('stepsizes_troj200.pkl', 'rb') as f:
    #     stepsizes = pkl.load(f)
    
    # with open('n_troj200.pkl', 'rb') as f:
    #     n = pkl.load(f)

    # with open('total_orbits_troj200.pkl', 'rb') as f:
    #     total_orbits = pkl.load(f)
        
    # with open('orbits_list_troj200.pkl', 'rb') as f:
    #     orbits_list = pkl.load(f)
    
    # print("read orbital phase")
    
    
    
    
    # # save data to pickle files
    # with open('time2_sing200.pkl', 'rb') as f:
    #     pkl.dump(time, f)
    
    # with open('y_sing200.pkl', 'rb') as f:
    #     pkl.dump(y, f)
        
    # with open('dy_sing200.pkl', 'rb') as f:
    #     pkl.dump(dy, f)
        
    # with open('stepsizes_sing200.pkl', 'rb') as f:
    #     pkl.dump(stepsizes, f)
    
    # with open('n_sing200.pkl', 'rb') as f:
    #     pkl.dump(n, f)

    # with open('total_orbits_sing200.pkl', 'rb') as f:
    #     pkl.dump(total_orbits, f)
        
    # with open('orbits_list_sing200.pkl', 'rb') as f:
    #     pkl.dump(orbits_list, f)
    
    
    # with open('time2_sing200.pkl', 'rb') as f:
    #     time = pkl.load(f)

    # with open('y_sing200.pkl', 'rb') as f:
    #     y = pkl.load(f)
        
    # with open('dy_sing200.pkl', 'rb') as f:
    #     dy = pkl.load(f)
        
    # with open('stepsizes_sing200.pkl', 'rb') as f:
    #     stepsizes = pkl.load(f)
    
    # with open('n_sing200.pkl', 'rb') as f:
    #     n = pkl.load(f)

    # with open('total_orbits_sing200.pkl', 'rb') as f:
    #     total_orbits = pkl.load(f)
        
    # with open('orbits_list_sing200.pkl', 'rb') as f:
    #     orbits_list = pkl.load(f)
   
    
   #print('# of orbits:', num_orbits)
    
    #write to text file to store time and state data
    #np.savetxt("fig_7_time.txt", time)
    # reshaping the y np.array from 3D to 2D matrice.
    #np.savetxt("fig_7_y.txt", np.reshape(y, (int(read_size),18)))
    # # reshaping the dy np.array from 3D to 2D matrice.
    #np.savetxt("fig_7_dy.txt", np.reshape(dy, (int(read_size),18)))
    #np.savetxt("fig_7_stepsize.txt", stepsizes)
    
    
    # #read data from text files
    # #read time data
    #with open("fig_7_time.txt") as time_file:
       #lines = time_file.readlines()
       #float_lines = [float(item) for item in lines]
       #time = np.array(float_lines)
    #read_size = len(time_array) 
       
    # #read y data and reshape
    #y_list = []
    #with open("/Users/vanessa/Desktop/fig_6_y.txt") as y_file:
    #    lines = y_file.readlines()
    #    for line in lines:
    #        line_list = []
    #        for item in line.split():
    #            line_list.append(float(item))
    #        y_list.append(line_list)
    #    y = np.reshape(y_list, (int(read_size),6,3))  
    
    # #read dy data and reshape
    #dy_list = []
    #with open("/Users/vanessa/Desktop/fig_6_dy.txt") as dy_file:
    #    lines = dy_file.readlines()
    #    for line in lines:
    #        line_list = []
    #        for item in line.split():
    #            line_list.append(float(item))
    #        dy_list.append(line_list)
    #    dy = np.reshape(dy_list, (int(read_size),6,3)) 
         
    # #read stepsize data
    #with open("fig_7_stepsize.txt") as step_file:
       #lines = step_file.readlines()
       #float_lines = [float(item) for item in lines]
       #stepsizes = np.array(float_lines)
    
    #print('files loaded')
    
    #set new n
    #n = len(time) - 1
    
    #initialize state arrays
    position = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
    adjusted_position = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
    momentum = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
    adjusted_momentum = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
    xdot = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
    pdot = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
    
    #for loop after runge-kutta timesteps to declare resulting variables
    for it in range(n+1):
      #separate position and momentum arrays
      #note: index of each position and momentum 0,1,2 = x,y,z cartesian coordinates
      #position of body 1,2,3
      position[it] = np.array([y[it][0].transpose(), y[it][1].transpose(), y[it][2].transpose()])
      #momentum of body 1,2,3
      momentum[it] = np.array([y[it][3].transpose(), y[it][4].transpose(), y[it][5].transpose()])
      #position deriv of body 1,2,3
      xdot[it] = np.array([dy[it][0].transpose(), dy[it][1].transpose(), dy[it][2].transpose()])
      #momentum deriv of body 1,2,3
      pdot[it] = np.array([dy[it][3].transpose(), dy[it][4].transpose(), dy[it][5].transpose()])
    
    #initialize center of mass arrays  
    cm_pos_12 = np.array([np.zeros(3)]*(n+1))
    cm_vel_12 = np.array([np.zeros(3)]*(n+1))
    center_mass = np.array([np.zeros(3)]*(n+1))
    center_mass_velocity = np.array([np.zeros(3)]*(n+1))
    
    #initialize difference arrays
    diff_pos12 = np.array([np.zeros(3)]*(n+1))
    diff_pos13 = np.array([np.zeros(3)]*(n+1))
    diff_pos23 = np.array([np.zeros(3)]*(n+1))
    diff_pos_out = np.array([np.zeros(3)]*(n+1))
    diff_vel_in = np.array([np.zeros(3)]*(n+1))
    diff_vel_out = np.array([np.zeros(3)]*(n+1))
    
    #initialize velocity array for center mass and diff calculations
    vel = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
    
    for i in range(n+1):
      #calc velocities
      vel[i][0] = momentum[i][0]/MASS[0]
      vel[i][1] = momentum[i][1]/MASS[1]
      vel[i][2] = momentum[i][2]/MASS[2]
      #calc pos of center of mass between body 1 and 2
      cm_pos_12[i] = (MASS[0]*position[i][0] + MASS[1]*position[i][1])/(MASS[0]+MASS[1])
      #calc vel of center of mass between body 1 and 2
      cm_vel_12[i] = (momentum[i][0] + momentum[i][1])/(MASS[0]+MASS[1])
      #calc three body center of mass
      center_mass[i] = (position[i][0] * M1 + position[i][1] * M2 + position[i][2] * M3) / (M1 + M2 + M3)
      center_mass_velocity[i] = (momentum[i][0] + momentum[i][1] + momentum[i][2]) / (M1 + M2 + M3)
      
      if i == 0:
          for j in range(3):
              position[i][j] = position[i][j] - center_mass[i]
              momentum[i][j] = momentum[i][j] - center_mass_velocity[i]*MASS[j]
          
      #calc difference in body states
      diff_pos12[i] = (position[i][1] - position[i][0])
      diff_pos13[i] = (position[i][2] - position[i][0])
      diff_pos23[i] = (position[i][2] - position[i][1])
      diff_pos_out[i] = (position[i][2] - cm_pos_12[i])
      diff_vel_in[i] = vel[i][1] - vel[i][0]
      diff_vel_out[i] = vel[i][2] - cm_vel_12[i]
      
      center_mass[i] = (position[i][0] * M1 + position[i][1] * M2 + position[i][2] * M3) / (M1 + M2 + M3)
      center_mass_velocity[i] = (momentum[i][0] + momentum[i][1] + momentum[i][2]) / (M1 + M2 + M3)
      
    # print('center mass pos (2): ', center_mass[0])
    # print('center mass vel (2): ', center_mass_velocity[0])
    
    #define BH's distance from center of mass
    distance1 = [0] * (n+1)
    distance2 = [0] * (n+1)
    distance3 = [0] * (n+1)
    
    
    
    
    
    # angle_M2_M3 = np.zeros(n+1) #[0] * (n+1)
    # total_angle_M2_M3 = 0
    # for i in range(n+1):
    #   dot_product = np.dot(position[i][1], position[i][2])
    #   cos_angle = dot_product / (np.linalg.norm(position[i][1]) * np.linalg.norm(position[i][2]))
    #   temp_angle = np.arccos(cos_angle)
    #   angle_M2_M3[i] = temp_angle
    
    
    # delta_phi2 = np.arctan2(corot2[:,1],corot2[:,0])
    # delta_phi3 = np.arctan2(corot3[:,1],corot3[:,0])
      

    # phi2_m, phi2_b = np.polyfit(time, delta_phi2, 1)
    # phi3_m, phi3_b = np.polyfit(time, delta_phi3, 1)

    # phi2_lin_trend = phi2_m*time + phi2_b
    # phi3_lin_trend = phi3_m*time + phi3_b

    # adjusted_delta_phi2 = [a - b for a, b in zip(delta_phi2, phi2_lin_trend)]
    # adjusted_delta_phi3 = [a - b for a, b in zip(delta_phi3, phi3_lin_trend)]
    
    # pos2y_orbit1 = []
    # for o in orbits_list:
    #     if int(o) <= 1:
    #         pos2y_orbit1.append(position[orbits_list.index(o)][1][1])
    # max_pos2y = max(pos2y_orbit1)
    # min_pos2y = min(pos2y_orbit1)
    
    # diff_pos2y = (max_pos2y - min_pos2y)/2.0
    
    angle_phi2 = np.zeros(n+1)
    # angle_rho2 = np.zeros(n+1)
    #calculate omega
    total_angle = 0
    for i in range(1,n+1):
      dot_product = np.dot(position[i][1], position[i - 1][1])
      cos_angle = dot_product / (np.linalg.norm(position[i][1]) * np.linalg.norm(position[i - 1][1]))
      temp_angle = np.arccos(cos_angle)
      # angle_rho2[i] = angle_phi2[i] - (diff_pos2y*math.sin(time[i]))
      total_angle += temp_angle # angle_rho2[i]
      angle_phi2[i] = total_angle
    average_omega = ( total_angle / time[-1] ) 
    print("average omega:", average_omega) 
    
    
      
    #define co-rotating positions
    #M2_long = [0] * (n+1)
    theta = np.zeros(n+1) #[0] * (n+1)
    corot_pos1 = np.array([np.zeros(3)]*(n+1))
    corot_pos2 = np.array([np.zeros(3)]*(n+1))
    corot_pos3 = np.array([np.zeros(3)]*(n+1))
    rotation = np.zeros(3)
    
    # orbit_step = 0
    # temp_avg_omega = []
    # temp_phi2_total = 0
    # avg_omega2 = []
    # num_orbits = 1
    # avg_omega2 = []
    # #temp_phi2 = []
    
            
    
    # while num_orbits <= math.trunc(total_orbits): #1, 40
    #     for o in orbits_list:
    #         if num_orbits - math.trunc(o) <= num_orbits and num_orbits - math.trunc(o) >= 0:
    #             temp_phi2_total += angle_phi2[orbits_list.index(o)]
    #     avg_omega2.append(temp_phi2_total / time[orbits_list.index(o)])
    #     num_orbits += 1
    # j = 0
    sep12_2 = []
    for i in range(n+1): #n+1
      # if math.trunc(orbits_list[i]) > j and j < 39: #len(avg_omega2):
      #     j += 1
          
      #print(j)
      # for j in range(temp):
      #     temp_phi2 += angle_phi2[j]
      
      #average_omega = total_angle / time[-1]
      #M2_long[i] = math.atan2(position[i][1][1], position[i][1][0])
      
      #### changed average_omega to omega ###
      theta[i] = -average_omega * time[i] #avg_omega2[j] * time[i] #average_omega * time[i]
      # # theta[i] = 0.0 #theta[i] # + 0.01
      # #print(theta[i])
      # #total_jupiter_angle += jupiter_long[i]
      
      #define rotational matrix
      rotation = np.array([[math.cos(theta[i]), -math.sin(theta[i]), 0], [math.sin(theta[i]), math.cos(theta[i]),0], [0,0,1]])
    
      #set corotating frame of reference
      corot_pos1[i] = rotation @ position[i][0]
      corot_pos2[i] = rotation @ position[i][1]
      corot_pos3[i] = rotation @ position[i][2]
    
      #each BH's distance from center of mass
      distance1[i] = np.linalg.norm(corot_pos1[i]-center_mass[i]) # center_mass[i] # center_mass_pos
      distance2[i] = np.linalg.norm(corot_pos2[i]-center_mass[i])
      distance3[i] = np.linalg.norm(corot_pos3[i]-center_mass[i])
      
    #   sep12_2.append(math.sqrt(((corot_pos2[i][0]-corot_pos1[i][0])**2) + ((corot_pos2[i][1]-corot_pos1[i][1])**2)))
    
    
    # sep_12 = [a / r_g for a in distance2]
    # sep_12_2 = [a / r_g for a in sep12_2]
    # print('sep_12:', sep_12)
    # print('sep_12_2', sep_12_2)
    
    corot_sep1x = [a / r_g for a in corot_pos1[:,0]]
    corot_sep1y = [a / r_g for a in corot_pos1[:,1]]
    corot_sep2x = [a / r_g for a in corot_pos2[:,0]]
    corot_sep2y = [a / r_g for a in corot_pos2[:,1]]
    corot_sep3x = [a / r_g for a in corot_pos3[:,0]]
    corot_sep3y = [a / r_g for a in corot_pos3[:,1]]
    
    
    
    
    
    
    #plot potision (x-y projection)
    # plt.plot(position[:,0,0],position[:,0,1],'black', label='M1 (SMBH)', linewidth=5.0)#2.5)
    # plt.plot(position[:,1,0],position[:,1,1],'green', label='M2 (BH)')
    # plt.plot(position[:,2,0],position[:,2,1],'blue', label='M3 (BH)')
    # plt.gca().set_aspect('equal', adjustable='box')
    # #plt.xlim(-2*1e11, 6*1e11)
    # #plt.ylim(-2*1e11, 5*1e11)
    # plt.title("Position (x-y Projection)")
    # plt.ylabel('Position-Y (cm)')
    # plt.xlabel('Position-X (cm)')
    # plt.legend(loc='upper left') #loc='lower left'
    # plt.show()
    
    # COMMENT 6
    # #plot potision (x-y projection)
    plt.plot(corot_sep1x,corot_sep1y,'black', label='M1 (SMBH)', linewidth=5.0)#2.5)
    plt.plot(corot_sep2x,corot_sep2y,'green', label='M2 (BH)')
    if M3 != 1.989e4:
        plt.plot(corot_sep3x,corot_sep3y,'blue', label='M3 (BH)')
    plt.gca().set_aspect('equal', adjustable='box')
    # plt.xlim(-35, 35)
    # plt.ylim(-35, 35)
    plt.title("Position (x-y Projection)")
    plt.ylabel('Position-Y (r_g)')
    plt.xlabel('Position-X (r_g)')
    plt.legend(loc='upper left')
    plt.show()
    
    
    
    
    print('begin kep eqns')
    # call keplarian function to calculate semi-major axis and eccentricity
    sm_axis, eccentricity, phi_eccentricity = keplarian(time, n, position, diff_pos12, diff_pos13, diff_pos23, diff_pos_out, diff_vel_in, diff_vel_out, corot_pos1, corot_pos2, corot_pos3, total_orbits, orbits_list)
    #, integrate_time, integrate_time2, sma_evol, ecc_evol, sma_evol2, ecc_evol2, R_sq, V_sq, R_Rdot, R_in, R_out
    print('kep eqns done')
    
    
    
    
    
    
    
    
    
    # #call gravitational wave function to calculate gw waves
    # n_theta = 21
    # n_phi = 15
    
    
    # gravWaves_old, gravity_waves, grav_quad, grav_oct, grav_curr = grav_waves(n, n_theta, n_phi, time, position, vel)
    
    # COMMENT 5
    # total_plus_area_inc = [[],[],[]]  
    # quad_plus_area_inc = [[],[],[]]   
    # oct_plus_area_inc = [[],[],[]]  
    # curr_plus_area_inc = [[],[],[]]   
    
    # total_cross_area_inc = [[],[],[]]   
    # quad_cross_area_inc = [[],[],[]]   
    # oct_cross_area_inc = [[],[],[]]   
    # curr_cross_area_inc = [[],[],[]]  
    
    #for lambda_adjust in np.arange(0.0, 0.5, 0.01):
    # adjusted_times_incl_list = []
    # h_total_incl_list = []
        
    # for i in view_incl_list:
    #     print("\n view incl = ", i)
    
    #     adjusted_time, adjusted_n, h_TT, h_TT_quad, h_TT_oct, h_TT_curr, h_total, h_quad, h_oct, h_curr = grav_components( time, total_orbits, orbits_list, n, n_theta, n_phi, gravWaves_old, gravity_waves, grav_quad, grav_oct, grav_curr )
    #     adjusted_times_incl_list.append(adjusted_time)
    #     h_total_incl_list.append(h_total)
        
    # adjusted_time, adjusted_n, Torb, h_TT, h_TT_quad, h_TT_oct, h_TT_curr, h_total, h_quad, h_oct, h_curr = grav_components( time, total_orbits, orbits_list, n, n_theta, n_phi, gravWaves_old, gravity_waves, grav_quad, grav_oct, grav_curr )
    
    # return adjusted_time, Torb, h_total, h_quad, h_oct, h_curr, sm_axis, eccentricity    
    return sm_axis, eccentricity, phi_eccentricity
    #     #calculate frequency
    #     # print("adjusted_n: ", adjusted_n)
    #     f = np.array([0.0] * (adjusted_n)) #frequency
    #     df = 1/(adjusted_time[-1]) # (t_final) ## 1/t_final ## DONT USE T_FINAL HERE, USE ORBIT T_FINAL ## 
    #     for n_id in range(adjusted_n):
    #       f[n_id] = float(n_id) * df     
          
    #     #f = list(f)
        
    #     # interpolate
    #     equal_step_time = np.linspace( adjusted_time[0], adjusted_time[-1], adjusted_n) 
    #     #np.arange(adjusted_time[0], adjusted_time[-1], ((adjusted_time[-1] - adjusted_time[0])/adjusted_n)-1) 
        
    #     # print("interp_len: ", len(equal_step_time))
    #     # print("time_len: ", len(adjusted_time))
        
    #     # print("=====GW AMP===========")
    #     # title = "Gravitational Wave Amplitude"
    #     # grav_power( title, adjusted_time, adjusted_n, f, equal_step_time, h_TT, h_TT_quad, h_TT_oct, h_TT_curr )
    #     print("=====H+ AMP===========")
    #     title = "Gravitational Wave H+ Amplitude"
    #     total_plus_area1, total_plus_area2, total_plus_area3, quad_plus_area1, quad_plus_area2, quad_plus_area3, oct_plus_area1, oct_plus_area2, oct_plus_area3, curr_plus_area1, curr_plus_area2, curr_plus_area3 = grav_power( title, adjusted_time, adjusted_n, i, f, equal_step_time, h_plus, h_plus_quad, h_plus_oct, h_plus_curr )
    #     print("=====Hx AMP===========")
    #     title = "Gravitational Wave Hx Amplitude"
    #     total_cross_area1, total_cross_area2, total_cross_area3, quad_cross_area1, quad_cross_area2, quad_cross_area3, oct_cross_area1, oct_cross_area2, oct_cross_area3, curr_cross_area1, curr_cross_area2, curr_cross_area3 = grav_power( title, adjusted_time, adjusted_n, i, f, equal_step_time, h_cross, h_cross_quad, h_cross_oct, h_cross_curr )

    # # delta_phi = np.zeros(it)
    # # sum_dp = 0
    # # for i in range(it):
    # #     #calc delta phi
    # #     delta_phi[i] = np.arccos(np.dot(n12_vec[i-1], n12_vec[i]))
    # #     #calc sum of phis
    # #     sum_dp += delta_phi[i]
    # # #calc num of orbits
    # # orbits = sum_dp / (2.0*math.pi)
    # # #print('number of orbits:', orbits)
    # # num_orbits[i] = orbits
    
    
    # # return corot_sep1x, corot_sep1y, f
    
    # # return total_plus_area1, total_plus_area2, total_plus_area3, quad_plus_area1, quad_plus_area2, quad_plus_area3, oct_plus_area1, oct_plus_area2, oct_plus_area3, curr_plus_area1, curr_plus_area2, curr_plus_area3, total_cross_area1, total_cross_area2, total_cross_area3, quad_cross_area1, quad_cross_area2, quad_cross_area3, oct_cross_area1, oct_cross_area2, oct_cross_area3, curr_cross_area1, curr_cross_area2, curr_cross_area3
    
    


        # total_plus_area1, total_plus_area2, total_plus_area3, quad_plus_area1, quad_plus_area2, quad_plus_area3, oct_plus_area1, oct_plus_area2, oct_plus_area3, curr_plus_area1, curr_plus_area2, curr_plus_area3, total_cross_area1, total_cross_area2, total_cross_area3, quad_cross_area1, quad_cross_area2, quad_cross_area3, oct_cross_area1, oct_cross_area2, oct_cross_area3, curr_cross_area1, curr_cross_area2, curr_cross_area3 = main_pn(30.0, 1.0785, M_sol, M_sol, 0, i)
        
    #     total_plus_area_inc[0].append(total_plus_area1) 
    #     total_plus_area_inc[1].append(total_plus_area2) 
    #     total_plus_area_inc[2].append(total_plus_area3) 
        
    #     quad_plus_area_inc[0].append(quad_plus_area1) 
    #     quad_plus_area_inc[1].append(quad_plus_area2) 
    #     quad_plus_area_inc[2].append(quad_plus_area3) 
        
    #     oct_plus_area_inc[0].append(oct_plus_area1) 
    #     oct_plus_area_inc[1].append(oct_plus_area2) 
    #     oct_plus_area_inc[2].append(oct_plus_area3) 
        
        
    #     curr_plus_area_inc[0].append(curr_plus_area1) 
    #     curr_plus_area_inc[1].append(curr_plus_area2) 
    #     curr_plus_area_inc[2].append(curr_plus_area3) 
    
    #     total_cross_area_inc[0].append(total_cross_area1) 
    #     total_cross_area_inc[1].append(total_cross_area2) 
    #     total_cross_area_inc[2].append(total_cross_area3) 
        
    #     quad_cross_area_inc[0].append(quad_cross_area1) 
    #     quad_cross_area_inc[1].append(quad_cross_area2) 
    #     quad_cross_area_inc[2].append(quad_cross_area3) 
        
    #     oct_cross_area_inc[0].append(oct_cross_area1) 
    #     oct_cross_area_inc[1].append(oct_cross_area2) 
    #     oct_cross_area_inc[2].append(oct_cross_area3) 
        
        
    #     curr_cross_area_inc[0].append(curr_cross_area1) 
    #     curr_cross_area_inc[1].append(curr_cross_area2) 
    #     curr_cross_area_inc[2].append(curr_cross_area3) 
    
    # COMMENT 3
    # # h+ plot
    # plt.plot(view_incl_list,total_plus_area_inc[0], 'black', label='total')   
    # plt.plot(view_incl_list,quad_plus_area_inc[0], 'blue', label='mass quad')  
    # plt.plot(view_incl_list,oct_plus_area_inc[0], 'red', label='mass oct')   
    # plt.plot(view_incl_list,curr_plus_area_inc[0], 'green', label='curr quad')                           
    # plt.title("h+ OF1 components")
    # plt.xlabel("Viewing Inclination Angle")
    # plt.ylabel("Area Under the Curve")
    # plt.legend()
    # plt.show()
    
    # plt.plot(view_incl_list,total_plus_area_inc[1], 'black', label='total')   
    # plt.plot(view_incl_list,quad_plus_area_inc[1], 'blue', label='mass quad')  
    # plt.plot(view_incl_list,oct_plus_area_inc[1], 'red', label='mass oct')   
    # plt.plot(view_incl_list,curr_plus_area_inc[1], 'green', label='curr quad')                           
    # plt.title("h+ OF2 components")
    # plt.xlabel("Viewing Inclination Angle")
    # plt.ylabel("Area Under the Curve")
    # plt.legend()
    # plt.show()
    
    # plt.plot(view_incl_list,total_plus_area_inc[2], 'black', label='total')   
    # plt.plot(view_incl_list,quad_plus_area_inc[2], 'blue', label='mass quad')  
    # plt.plot(view_incl_list,oct_plus_area_inc[2], 'red', label='mass oct')   
    # plt.plot(view_incl_list,curr_plus_area_inc[2], 'green', label='curr quad')                           
    # plt.title("h+ OF3 components")
    # plt.xlabel("Viewing Inclination Angle")
    # plt.ylabel("Area Under the Curve")
    # plt.legend()
    # plt.show()
    
    # # hx plot
    # plt.plot(view_incl_list,total_cross_area_inc[0], 'black', label='total')   
    # plt.plot(view_incl_list,quad_cross_area_inc[0], 'blue', label='mass quad')  
    # plt.plot(view_incl_list,oct_cross_area_inc[0], 'red', label='mass oct')   
    # plt.plot(view_incl_list,curr_cross_area_inc[0], 'green', label='curr quad')                           
    # plt.title("hx OF1 components")
    # plt.xlabel("Viewing Inclination Angle")
    # plt.ylabel("Area Under the Curve")
    # plt.legend()
    # plt.show()
    
    # plt.plot(view_incl_list,total_cross_area_inc[1], 'black', label='total')   
    # plt.plot(view_incl_list,quad_cross_area_inc[1], 'blue', label='mass quad')  
    # plt.plot(view_incl_list,oct_cross_area_inc[1], 'red', label='mass oct')   
    # plt.plot(view_incl_list,curr_cross_area_inc[1], 'green', label='curr quad')                           
    # plt.title("hx OF2 components")
    # plt.xlabel("Viewing Inclination Angle")
    # plt.ylabel("Area Under the Curve")
    # plt.legend()
    # plt.show()
    
    # plt.plot(view_incl_list,total_cross_area_inc[2], 'black', label='total')   
    # plt.plot(view_incl_list,quad_cross_area_inc[2], 'blue', label='mass quad')  
    # plt.plot(view_incl_list,oct_cross_area_inc[2], 'red', label='mass oct')   
    # plt.plot(view_incl_list,curr_cross_area_inc[2], 'green', label='curr quad')                           
    # plt.title("hx OF3 components")
    # plt.xlabel("Viewing Inclination Angle")
    # plt.ylabel("Area Under the Curve")
    # plt.legend()
    # plt.show()


# constants

#declare constants
M_sol = 1.989e33
# M_val = 1.989e38
G = 6.67408e-8 #gravitational constant -- in cgs
#M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
#M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
#M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
# M1 = 0.997*M_val #3*1.989e34 #1.989e38 #1e9*1.989e33 #1.989e38
# M2 = 0.002*M_val #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
# M3 = 1.989e5 #0.001*M_val # M2 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
# MASS = np.array([M1, M2, M3]) #array of the bodies masses
C = 3e10 #speed of light

######## MASS RATIO PLOTS ############

# total_plus_area_list = [[],[],[]]  
# quad_plus_area_list = [[],[],[]]   
# oct_plus_area_list = [[],[],[]]  
# curr_plus_area_list = [[],[],[]]   

# total_cross_area_list = [[],[],[]]   
# quad_cross_area_list = [[],[],[]]   
# oct_cross_area_list = [[],[],[]]   
# curr_cross_area_list = [[],[],[]]   

# trojan vs single emri
# M_scale = 0.004*M_val
# m2_coeffs = [0.5*M_scale, M_scale-1.989e4] # 0.5*M_scale, (2.0/3.0)*M_scale, (3.0/4.0)*M_scale
# m3_coeffs = [0.5*M_scale, 1.989e4] # 0.5*M_scale, (1.0/3.0)*M_scale, (1.0/4.0)*M_scale

M_scale = 20.0*M_sol
m2_coeffs = [0.5*M_scale] #, #[0.5*M_scale, M_scale-1.989e4] # 0.5*M_scale, (2.0/3.0)*M_scale, (3.0/4.0)*M_scale
m3_coeffs = [0.5*M_scale] #, #[0.5*M_scale, 1.989e4] # 0.5*M_scale, (1.0/3.0)*M_scale, (1.0/4.0)*M_scale

# mass_ratios = []
# index 0 = trojan, 1 = single
adjusted_times_lists = []
Torbs_list = []
h_total_lists = []
h_quad_lists = []
h_oct_lists = []
h_curr_lists = []
sm_axis_lists = []
eccen_lists = []
phi_eccen_lists = []
    
for i in range(len(m2_coeffs)):
    
    # #M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
    # #M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
    # #M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
    # M1 = 0.996*M_val # 1.989e38 #3*1.989e34 #1.989e38 #1e9*1.989e33 #1.989e38
    # M2 = m2_coeffs[i]#*1.989e34 #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
    # M3 = m3_coeffs[i]#*1.989e34 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
    # MASS = np.array([M1, M2, M3]) #array of the bodies masses
    
    #M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
    #M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
    #M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
    M1 = 1.0e5*M_sol # 1.989e38 #3*1.989e34 #1.989e38 #1e9*1.989e33 #1.989e38
    M2 = m2_coeffs[i]#*1.989e34 #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
    M3 = m3_coeffs[i]#*1.989e34 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
    MASS = np.array([M1, M2, M3]) #array of the bodies masses
    
    r_g = (G*(M1+M2+M3))/(C**2.0)
    
    
    # # print("\n Mass Ratio M2:M3 = ", M2/M_sol, ":", M3/M_sol)
    # # mass_ratios.append( (M2/M_sol) / (M3/M_sol) )
    
    # # adjusted_time, Torb, h_total, h_quad, h_oct, h_curr, sm_axis, eccentricity
    # sm_axis, eccentricity, phi_eccentricity = main_pn(30.0, 1.0785, M2, M3, 0.15) #0.005 #0.05)#0.01) #0.1) #0) #30*rg vo = 1.0785
    # # , sm_axis, eccentricity
    
    # # # save data to pickle files
    # # with open('time_troj200.pkl', 'wb') as f:
    # #     pkl.dump(adjusted_time, f)
    
    # # with open('torb_troj200.pkl', 'wb') as f:
    # #     pkl.dump(Torb, f)
        
    # # with open('h_total_troj200.pkl', 'wb') as f:
    # #     pkl.dump(h_total, f)
        
    # # with open('h_quad_troj200.pkl', 'wb') as f:
    # #     pkl.dump(h_quad, f)
    
    # # with open('h_oct_troj200.pkl', 'wb') as f:
    # #     pkl.dump(h_oct, f)

    # # with open('h_curr_troj200.pkl', 'wb') as f:
    # #     pkl.dump(h_curr, f)

    # # with open('orbital_phases_troj200_2.pkl', 'wb') as f:
    # #     pkl.dump(orbital_phases, f)
        
    # # with open('sm_axis_troj200_2.pkl', 'wb') as f:
    # #     pkl.dump(sm_axis, f)

    # # with open('eccen_troj200_2.pkl', 'wb') as f:
    # #     pkl.dump(eccentricity, f)

    # # with open('phi_eccen_troj200_2.pkl', 'wb') as f:
    # #     pkl.dump(phi_eccentricity, f)


    # with open('sm_axis_troj200_tad015_30.pkl', 'wb') as f:
    #     pkl.dump(sm_axis, f)

    # with open('eccen_troj200_tad015_30.pkl', 'wb') as f:
    #     pkl.dump(eccentricity, f)

    # with open('phi_eccen_troj200_tad015_30.pkl', 'wb') as f:
    #     pkl.dump(phi_eccentricity, f)
        
    
    
    # save data to pickle files
    # with open('time_sing2000.pkl', 'wb') as f:
    #     pkl.dump(adjusted_time, f)
    
    # with open('torb_sing2000.pkl', 'wb') as f:
    #     pkl.dump(Torb, f)
        
    # with open('h_total_sing2000.pkl', 'wb') as f:
    #     pkl.dump(h_total, f)
        
    # with open('h_quad_sing2000.pkl', 'wb') as f:
    #     pkl.dump(h_quad, f)
    
    # with open('h_oct_sing2000.pkl', 'wb') as f:
    #     pkl.dump(h_oct, f)

    # with open('h_curr_sing2000.pkl', 'wb') as f:
    #     pkl.dump(h_curr, f)
    
    # with open('orbital_phases_sing200_2.pkl', 'wb') as f:
    #     pkl.dump(orbital_phases, f)
    
    # with open('sm_axis_sing200_2.pkl', 'wb') as f:
    #     pkl.dump(sm_axis, f)

    # with open('eccen_sing200_2.pkl', 'wb') as f:
    #     pkl.dump(eccentricity, f)

    # with open('phi_eccen_sing200_2.pkl', 'wb') as f:
    #     pkl.dump(phi_eccentricity, f)
    
    
    
    
# read data from pickle files
with open('time_troj200.pkl', 'rb') as f:
    adjusted_time = pkl.load(f)

with open('torb_troj200.pkl', 'rb') as f:
    Torb = pkl.load(f)
    
# with open('h_total_troj200.pkl', 'rb') as f:
#     h_total = pkl.load(f)

# with open('h_quad_troj200.pkl', 'rb') as f:
#     h_quad = pkl.load(f)

# with open('h_oct_troj200.pkl', 'rb') as f:
#     h_oct = pkl.load(f)

# with open('h_curr_troj200.pkl', 'rb') as f:
#     h_curr = pkl.load(f)




# with open('sm_axis_troj200_fund.pkl', 'rb') as f:
#     sm_axis = pkl.load(f)  

# with open('eccen_troj200_fund.pkl', 'rb') as f:
#     eccentricity = pkl.load(f)

# with open('phi_eccen_troj200_fund.pkl', 'rb') as f:
#     phi_eccentricity = pkl.load(f)  
    



# with open('sm_axis_troj200_tad.pkl', 'rb') as f:
#     sm_axis = pkl.load(f)  

# with open('eccen_troj200_tad.pkl', 'rb') as f:
#     eccentricity = pkl.load(f)

# with open('phi_eccen_troj200_tad.pkl', 'rb') as f:
#     phi_eccentricity = pkl.load(f)      




with open('sm_axis_troj200_tad015_30.pkl', 'rb') as f:
    sm_axis = pkl.load(f)  

with open('eccen_troj200_tad015_30.pkl', 'rb') as f:
    eccentricity = pkl.load(f)

with open('phi_eccen_troj200_tad015_30.pkl', 'rb') as f:
    phi_eccentricity = pkl.load(f)  


adjusted_times_lists.append(adjusted_time)
Torbs_list.append(Torb)
# h_total_lists.append(h_total)
# h_quad_lists.append(h_quad)
# h_oct_lists.append(h_oct)
# h_curr_lists.append(h_curr)
sm_axis_lists.append(sm_axis)
eccen_lists.append(eccentricity)
phi_eccen_lists.append(phi_eccentricity)



# # read data from pickle files
# with open('time_sing200_tad.pkl', 'rb') as f:
#     adjusted_time = pkl.load(f)

# with open('torb_sing2000.pkl', 'rb') as f:
#     Torb = pkl.load(f)
    
# # with open('h_total_sing2000.pkl', 'rb') as f:
# #     h_total = pkl.load(f)
    
# # with open('h_quad_sing2000.pkl', 'rb') as f:
# #     h_quad = pkl.load(f)

# # with open('h_oct_sing2000.pkl', 'rb') as f:
# #     h_oct = pkl.load(f)

# # with open('h_curr_sing2000.pkl', 'rb') as f:
# #     h_curr = pkl.load(f)

# with open('sm_axis_sing200_tad.pkl', 'rb') as f:
#     sm_axis = pkl.load(f)  

# with open('eccen_sing200_tad.pkl', 'rb') as f:
#     eccentricity = pkl.load(f)  

# with open('phi_eccen_sing200_tad.pkl', 'rb') as f:
#     phi_eccentricity = pkl.load(f)  



# adjusted_times_lists.append(adjusted_time)
# Torbs_list.append(Torb)
# # h_total_lists.append(h_total)
# # h_quad_lists.append(h_quad)
# # h_oct_lists.append(h_oct)
# # h_curr_lists.append(h_curr)
# sm_axis_lists.append(sm_axis)
# eccen_lists.append(eccentricity)
# phi_eccen_lists.append(phi_eccentricity)
    
trojan_times = adjusted_times_lists[0]

n = len(trojan_times)

trojan_phases = [t/Torbs_list[0] for t in trojan_times]#[:-194] #fund [:-194] #? [:-201]
# trojan_h_total = h_total_lists[0]
# trojan_h_quad = h_quad_lists[0]
# trojan_h_oct = h_oct_lists[0]
# trojan_h_curr = h_curr_lists[0]
trojan_sm_axis = [s/r_g for s in sm_axis_lists[0]][:-1921] #[:-681]#[:-1921] #[:-681]#tad02 [:-3169]
trojan_eccen = eccen_lists[0][:-1921]#[:-681]#[:-1921] #[:-681]#[:-3169]
trojan_phi_eccen = phi_eccen_lists[0][:-1921]#[:-681]#[:-1921] #[:-681]#[:-3169]


# single_times = adjusted_times_lists[1]
# single_phases = [t/Torbs_list[1] for t in single_times][:-201]
# # single_h_total = h_total_lists[1]
# # single_h_quad = h_quad_lists[1]
# # single_h_oct = h_oct_lists[1]
# # single_h_curr = h_curr_lists[1]
# single_sm_axis = [s/r_g for s in sm_axis_lists[1]]
# single_eccen = eccen_lists[1]
# single_phi_eccen = phi_eccen_lists[1]

# # view_incl_list = [0, 5, 10] #, 15, 20]

# # for i in view_incl_list:
# #     fig, ax = plt.subplots(2, sharex=True, sharey=True) #plt.subplots(2)
# #     ax[0].plot(single_phases, single_h_total[:,i,0,0,0], color='#ff7f0e', label='Single')
# #     ax[1].plot(single_phases, single_h_total[:,i,0,0,1], color='#ff7f0e')#, label='Single')
# #     ax[0].plot(trojan_phases, trojan_h_total[:,i,0,0,0], color='#1f77b4', label='Trojan')
# #     ax[1].plot(trojan_phases, trojan_h_total[:,i,0,0,1], color='#1f77b4')#, label='Trojan')
# #     ax[0].legend(loc='upper right')#loc='center left', bbox_to_anchor=(1, 0.5))
# #     # ax[1].legend(loc='upper right')#loc='center left', bbox_to_anchor=(1, 0.5))
# #     # ax[0].set_xlim([-5e-21, 5e-21])
# #     ax[1].set_ylim([-3e-20, 3e-20]) # <---
# #     # fig.xlabel("Time (sec)")
# #     # fig.ylabel("strain")
# #     #fig.legend(loc='upper right')#, bbox_to_anchor=(1, 0.5))
# #     fig.supxlabel("Orbital Phase")
# #     fig.supylabel("strain") 
# #     fig.suptitle(f"Fundamental Multipole Moment Total (h+,hx) at Viewing Inclination = {i}, Mass-Ratio: 1:1")
# #     # plt.show()
    
# # # for i in range(len(seps)):
# # for i in view_incl_list:
# #     fig, ax = plt.subplots(2, sharex=True, sharey=True)
# #     # if ( i == 0 ):
# #     ax[0].plot(trojan_phases,trojan_h_quad[:,i,0,0,0], label='Mass Quadrupole')
# #     ax[0].plot(trojan_phases,trojan_h_oct[:,i,0,0,0], label='Mass Octupole')
# #     ax[0].plot(trojan_phases,trojan_h_curr[:,i,0,0,0], label='Current Quadrupole')
# #     ax[0].text(0.95, 0.9, "Trojan", horizontalalignment='right', verticalalignment='top', transform=ax[0].transAxes)
# #         # ax[i].text(0.7, 0.25, "sep={seps[i]}")
# #     # else:
# #     ax[1].plot(single_phases,single_h_quad[:,i,0,0,0])
# #     ax[1].plot(single_phases,single_h_oct[:,i,0,0,0])
# #     ax[1].plot(single_phases,single_h_curr[:,i,0,0,0])
# #     ax[1].text(0.95, 0.9, "Single", horizontalalignment='right', verticalalignment='top', transform=ax[1].transAxes)
# #     ax[1].set_ylim([-3e-20, 3e-20]) # <---
# #         # ax[i].text(0.7, 0.25, "sep={seps[i]}")
# # # ax[1].plot(adjusted_times[1],h_quads[1,:,5,0,0,0], label='Mass Quadrupole')
# # # ax[1].plot(adjusted_times[1],h_octs[1,:,5,0,0,0], label='Mass Octupole')
# # # ax[1].plot(adjusted_times[1],h_currs[1,:,5,0,0,0], label='Current Quadrupole')
# #     # ax[i].set_title(f"sep={seps[i]}")
# #     fig.legend(loc='center left', bbox_to_anchor=(0.9, 0.5))
# #     fig.suptitle(f"Fundamental Multipole Moment h+ Components at Viewing Inclination = {i}, Mass-Ratio: 1:1")
# #     fig.supxlabel("Orbital Period")
# #     fig.supylabel("strain") 



# # temp = [i for i in range(31)]

# # # linear fit/slope of sm-axis and eccen
# # troj_sm_m, troj_sm_b = np.polyfit(temp, trojan_sm_axis, 1)
# # troj_sm_lin_trend = [troj_sm_m*trojan_phase + troj_sm_b for trojan_phase in temp]

# # sing_sm_m, sing_sm_b = np.polyfit(temp, single_sm_axis, 1)
# # sing_sm_lin_trend = [sing_sm_m*single_phase + sing_sm_b for single_phase in temp]

# # troj_ecc_m, troj_ecc_b = np.polyfit(temp, trojan_eccen, 1)
# # troj_ecc_lin_trend = [troj_ecc_m*trojan_phase + troj_ecc_b for trojan_phase in temp]

# # sing_ecc_m, sing_ecc_b = np.polyfit(temp, single_eccen, 1)
# # sing_ecc_lin_trend = [sing_ecc_m*single_phase + sing_ecc_b for single_phase in temp]

# # print(f"sm-axis slopes (dot(a)): \t trojan = {troj_sm_m:.5e} \t single = {sing_sm_m:.5e}")
# # print(f"eccen slopes (dot(e)): \t trojan = {troj_ecc_m:.5e} \t single = {sing_ecc_m:.5e}")

# # plot sm-axis and eccentiricities to compare
# plt.figure(0)
# plt.plot(temp, trojan_sm_axis, color='#1f77b4', label='Trojan')
# # plt.plot(temp, single_sm_axis, color='#ff7f0e', label='Single')
# # plt.plot(temp, troj_sm_lin_trend, color='k')
# # plt.plot(temp, sing_sm_lin_trend, color='k')
# plt.title("Semi-Major Axis Evolution")
# plt.xlabel("Orbital Phase")
# plt.ylabel("sm-axis (r_g)")
# plt.legend()
# plt.show()

# plt.figure(0)
# plt.plot(temp, trojan_eccen, color='#1f77b4', label='Trojan')
# # plt.plot(temp, single_eccen, color='#ff7f0e', label='Single')
# # plt.plot(temp, troj_ecc_lin_trend, color='k')
# # plt.plot(temp, sing_ecc_lin_trend, color='k')
# plt.title("Eccentiricity Evolution")
# plt.xlabel("Orbital Phase")
# plt.ylabel("eccentricity")
# plt.legend()
# plt.show()


print("########## FUND ###############")

def fit_func(x, m, b, c, d, e):
    # lin trend + sine trend
    return m*x + b + c*np.sin(d*x + e)


sm_params, _ = curve_fit(fit_func, trojan_phases, trojan_sm_axis, p0=[-2e-5, 30, 1, 0.2, 1]) #p0=[-2e-5, 30, 1, 0.25, 1]) #tad02 p0=[-2e-5, 30, 1, 0.2, 1]) #fund + tad01 p0=[-2e-5, 30, 1, 0.25, 1])
print("fit params: ", sm_params)


# linear fit/slope of sm-axis and eccen
troj_sm_m, troj_sm_b = np.polyfit(trojan_phases, trojan_sm_axis, 1)
troj_sm_lin_trend = [sm_params[0]*trojan_phase + sm_params[1] for trojan_phase in trojan_phases]

# sing_sm_m, sing_sm_b = np.polyfit(single_phases, single_sm_axis, 1)
# sing_sm_lin_trend = [sing_sm_m*single_phase + sing_sm_b for single_phase in single_phases]




# sing_ecc_m, sing_ecc_b = np.polyfit(single_phases, single_eccen, 1)
# sing_ecc_lin_trend = [sing_ecc_m*single_phase + sing_ecc_b for single_phase in single_phases]


ecc_params, _ = curve_fit(fit_func, trojan_phases, trojan_eccen, p0=[-2e-5, 0.1148, 1, 0.25, 1]) # fund p0=[-2e-5, 30, 1, 0.5, 1]) #tad02 p0=[-2e-5, 30, 1, 0.15, 1]) #tad01 p0=[-2e-5, 0.1148, 1, 0.25, 1])
print("fit params: ", ecc_params)

# troj_ecc_m, troj_ecc_b = np.polyfit(trojan_phases, trojan_eccen, 1)
troj_ecc_lin_trend = [ecc_params[0]*trojan_phase + ecc_params[1] for trojan_phase in trojan_phases]



phi_ecc_params, _ = curve_fit(fit_func, trojan_phases, trojan_phi_eccen,  p0=[-2e-5, 30, 1, 0.2, 1]) #fund + tad02 p0=[-2e-5, 30, 1, 0.2, 1]) #tad 01 p0=[-2e-5, 0.078, -0.01, 0.5, 1])
print("fit params: ", phi_ecc_params)


# troj_phi_ecc_m, troj_phi_ecc_b = np.polyfit(trojan_phases, trojan_phi_eccen, 1)
troj_phi_ecc_lin_trend = [phi_ecc_params[0]*trojan_phase + phi_ecc_params[1] for trojan_phase in trojan_phases]

# sing_phi_ecc_m, sing_phi_ecc_b = np.polyfit(single_phases, single_phi_eccen, 1)
# sing_phi_ecc_lin_trend = [sing_phi_ecc_m*single_phase + sing_phi_ecc_b for single_phase in single_phases]





# print(f"sm-axis slopes (dot(a)): \t trojan = {troj_sm_m:.5e}") # \t single = {sing_sm_m:.5e}")
print(f"sm-axis slopes (dot(a)): \t trojan = {sm_params[0]:.5e}")

# print(f"eccen slopes (dot(e)): \t trojan = {troj_ecc_m:.5e}") # \t single = {sing_ecc_m:.5e}")
print(f"eccen slopes (dot(e)): \t trojan = {ecc_params[0]:.5e}")

# print(f"phi eccen slopes (dot(e_phi)): \t trojan = {troj_phi_ecc_m:.5e}") # \t single = {sing_phi_ecc_m:.5e}")
print(f"phi eccen slopes (dot(e_phi)): \t trojan = {phi_ecc_params[0]:.5e}")

# plot sm-axis and eccentiricities to compare
plt.figure(0)
plt.plot(trojan_phases, trojan_sm_axis, color='#1f77b4', label='Trojan')
# plt.plot(single_phases, single_sm_axis, color='#ff7f0e', label='Single')
plt.plot(trojan_phases, troj_sm_lin_trend, color='k', label='Linear Fit')
# plt.plot(trojan_phases, fit_func(np.array(trojan_phases), *sm_params), 'r-', label='fit')
# plt.plot(single_phases, sing_sm_lin_trend, color='k')
# plt.title("TAD015 Semi-Major Axis Evolution")
plt.xlabel("Orbital Phase")
plt.ylabel("Semi-Major Axis")
# plt.legend()
plt.show()

plt.figure(0)
plt.plot(trojan_phases, trojan_eccen, color='#1f77b4', label='Trojan')
# plt.plot(single_phases, single_eccen, color='#ff7f0e', label='Single')
plt.plot(trojan_phases, troj_ecc_lin_trend, color='k', label='Linear Fit')
plt.plot(trojan_phases, fit_func(np.array(trojan_phases), *ecc_params), 'r-', label='fit')
# plt.plot(single_phases, sing_ecc_lin_trend, color='k')
# plt.title("Eccentiricity Evolution")
plt.xlabel("Orbital Phase")
plt.ylabel("Eccentricity")
# plt.legend()
plt.show()

plt.figure(0)
plt.plot(trojan_phases, trojan_phi_eccen, color='#1f77b4', label='Trojan')
# plt.plot(single_phases, single_phi_eccen, color='#ff7f0e', label='Single')
plt.plot(trojan_phases, troj_phi_ecc_lin_trend, color='k', label='lin fit')
plt.plot(trojan_phases, fit_func(np.array(trojan_phases), *phi_ecc_params), 'r-', label='fit')
# plt.plot(single_phases, sing_phi_ecc_lin_trend, color='k')
plt.title("Phi Eccentiricity Evolution")
plt.xlabel("Orbital Phase")
plt.ylabel("eccentricity")
plt.legend()
plt.show()











# fig, ax = plt.subplots(2,5)
# for i in range(len(view_incl_list)):
#     ax[0,i].plot(trojan_times, trojan_h_total[:,view_incl_list[i],0,0,0])#, label='Trojan')
#     ax[1,i].plot(trojan_times, trojan_h_total[:,view_incl_list[i],0,0,1])#, label='Trojan')
#     ax[0,i].plot(single_times, single_h_total[:,view_incl_list[i],0,0,0])#, label='Single')
#     ax[1,i].plot(single_times, single_h_total[:,view_incl_list[i],0,0,1])#, label='Single')
#     # ax[0,i].legend(loc='upper right')#loc='center left', bbox_to_anchor=(1, 0.5))
#     # ax[1,i].legend(loc='upper right')#loc='center left', bbox_to_anchor=(1, 0.5))
#     # fig.xlabel("Time (sec)")
#     # fig.ylabel("strain")
#     fig.supxlabel("Time (sec)")
#     fig.supylabel("strain") 
#     ax[0,i].set_title(f" I = {i}")
#     # plt.show()


    
    
# # h+ plot
# plt.plot(mass_ratios,total_plus_area_list[0], 'black', label='total')   
# plt.plot(mass_ratios,quad_plus_area_list[0], 'blue', label='mass quad')  
# plt.plot(mass_ratios,oct_plus_area_list[0], 'red', label='mass oct')   
# plt.plot(mass_ratios,curr_plus_area_list[0], 'green', label='curr quad')                           
# plt.title("h+ OF1 components")
# plt.xlabel("Mass Ratio M2:M3")
# plt.ylabel("Area Under the Curve")
# plt.legend()
# plt.show()

# plt.plot(mass_ratios,total_plus_area_list[1], 'black', label='total')   
# plt.plot(mass_ratios,quad_plus_area_list[1], 'blue', label='mass quad')  
# plt.plot(mass_ratios,oct_plus_area_list[1], 'red', label='mass oct')   
# plt.plot(mass_ratios,curr_plus_area_list[1], 'green', label='curr quad')                           
# plt.title("h+ OF2 components")
# plt.xlabel("Mass Ratio M2:M3")
# plt.ylabel("Area Under the Curve")
# plt.legend()
# plt.show()

# plt.plot(mass_ratios,total_plus_area_list[2], 'black', label='total')   
# plt.plot(mass_ratios,quad_plus_area_list[2], 'blue', label='mass quad')  
# plt.plot(mass_ratios,oct_plus_area_list[2], 'red', label='mass oct')   
# plt.plot(mass_ratios,curr_plus_area_list[2], 'green', label='curr quad')                           
# plt.title("h+ OF3 components")
# plt.xlabel("Mass Ratio M2:M3")
# plt.ylabel("Area Under the Curve")
# plt.legend()
# plt.show()

# # hx plot
# plt.plot(mass_ratios,total_cross_area_list[0], 'black', label='total')   
# plt.plot(mass_ratios,quad_cross_area_list[0], 'blue', label='mass quad')  
# plt.plot(mass_ratios,oct_cross_area_list[0], 'red', label='mass oct')   
# plt.plot(mass_ratios,curr_cross_area_list[0], 'green', label='curr quad')                           
# plt.title("hx OF1 components")
# plt.xlabel("Mass Ratio M2:M3")
# plt.ylabel("Area Under the Curve")
# plt.legend()
# plt.show()

# plt.plot(mass_ratios,total_cross_area_list[1], 'black', label='total')   
# plt.plot(mass_ratios,quad_cross_area_list[1], 'blue', label='mass quad')  
# plt.plot(mass_ratios,oct_cross_area_list[1], 'red', label='mass oct')   
# plt.plot(mass_ratios,curr_cross_area_list[1], 'green', label='curr quad')                           
# plt.title("hx OF2 components")
# plt.xlabel("Mass Ratio M2:M3")
# plt.ylabel("Area Under the Curve")
# plt.legend()
# plt.show()

# plt.plot(mass_ratios,total_cross_area_list[2], 'black', label='total')   
# plt.plot(mass_ratios,quad_cross_area_list[2], 'blue', label='mass quad')  
# plt.plot(mass_ratios,oct_cross_area_list[2], 'red', label='mass oct')   
# plt.plot(mass_ratios,curr_cross_area_list[2], 'green', label='curr quad')                           
# plt.title("hx OF3 components")
# plt.xlabel("Mass Ratio M2:M3")
# plt.ylabel("Area Under the Curve")
# plt.legend()
# plt.show()






# m2_coeffs = [1, 1, 1]
# m3_coeffs = [1, 2, 3]
    
# total_plus_area_list = [[],[],[]]  
# quad_plus_area_list = [[],[],[]]   
# oct_plus_area_list = [[],[],[]]  
# curr_plus_area_list = [[],[],[]]   

# total_cross_area_list = [[],[],[]]   
# quad_cross_area_list = [[],[],[]]   
# oct_cross_area_list = [[],[],[]]   
# curr_cross_area_list = [[],[],[]]   
    
# for i in range(len(m2_coeffs)): 
#     total_plus_area1, total_plus_area2, total_plus_area3, quad_plus_area1, quad_plus_area2, quad_plus_area3, oct_plus_area1, oct_plus_area2, oct_plus_area3, curr_plus_area1, curr_plus_area2, curr_plus_area3, total_cross_area1, total_cross_area2, total_cross_area3, quad_cross_area1, quad_cross_area2, quad_cross_area3, oct_cross_area1, oct_cross_area2, oct_cross_area3, curr_cross_area1, curr_cross_area2, curr_cross_area3 = main_pn(30.0, 1.0785, m2_coeffs[i], m3_coeffs[i], 0, 5)
    
#     total_plus_area_list[0].append(total_plus_area1) 
#     total_plus_area_list[1].append(total_plus_area2) 
#     total_plus_area_list[2].append(total_plus_area3) 
    
#     quad_plus_area_list[0].append(quad_plus_area1) 
#     quad_plus_area_list[1].append(quad_plus_area2) 
#     quad_plus_area_list[2].append(quad_plus_area3) 
    
#     oct_plus_area_list[0].append(oct_plus_area1) 
#     oct_plus_area_list[1].append(oct_plus_area2) 
#     oct_plus_area_list[2].append(oct_plus_area3) 
    
    
#     curr_plus_area_list[0].append(curr_plus_area1) 
#     curr_plus_area_list[1].append(curr_plus_area2) 
#     curr_plus_area_list[2].append(curr_plus_area3) 

#     total_cross_area_list[0].append(total_cross_area1) 
#     total_cross_area_list[1].append(total_cross_area2) 
#     total_cross_area_list[2].append(total_cross_area3) 
    
#     quad_cross_area_list[0].append(quad_cross_area1) 
#     quad_cross_area_list[1].append(quad_cross_area2) 
#     quad_cross_area_list[2].append(quad_cross_area3) 
    
#     oct_cross_area_list[0].append(oct_cross_area1) 
#     oct_cross_area_list[1].append(oct_cross_area2) 
#     oct_cross_area_list[2].append(oct_cross_area3) 
    
    
#     curr_cross_area_list[0].append(curr_cross_area1) 
#     curr_cross_area_list[1].append(curr_cross_area2) 
#     curr_cross_area_list[2].append(curr_cross_area3) 

# main_pn(30.0, 1.0785, M2, M3, 0)





