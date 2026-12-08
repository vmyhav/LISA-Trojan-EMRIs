# -*- coding: utf-8 -*-
"""PN EMRI System"""

#imports
import numpy as np
from matplotlib import pyplot as plt
import math
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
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
      
    #calculate #orbits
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
def grav_waves(n, time, position):
  #create quadrupole moment matrix and quadrupole formula matrix
  r = 1 #distance of black hole system from earth (observational perspective)
  #declare quadrupole moment, gravitational wave (quadrupole equation), and delta matrix arrays
  quad = np.zeros((n+1,3,3))
  gw = np.zeros((n+1,3,3))
  delta = np.array([np.zeros(3)]*(3))

  #calculate Kronecker delta
  for i in range(3):
    for j in range(3):
      if i == j:
        delta[i][j] = 1
      else:
        delta[i][j] = 0

  #calculate quadrupole moment
  for t in range(n+1):
    #[a_xx, a_xy, a_xz,
    #a_yx, a_yy, a_yz,
    #a_zx, a_zy, a_zz]
    for i in range(2):
      for j in range(2):
          for a in range(3):
              quad[t][i][j] += MASS[a]*((3.0 * position[t][a][i] * position[t][a][j])-((np.linalg.norm(position[t][a]))**2.0) * delta[i][j])

  #declare first and second time derivatives of quadrupole moment for quadrupole equation calculation
  quad_dot = np.zeros((n+1,3,3))
  quad_ddot = np.zeros((n+1,3,3))
  quad_3dot = np.zeros((n+1,3,3))
  quad_4dot = np.zeros((n+1,3,3))
  quad_5dot = np.zeros((n+1,3,3))

  #calculate first time derivative of quadrupole moment
  for t in range(1, n):
    for i in range(2):
      for j in range(2):
        quad_dot[t][i][j] = (quad[t+1][i][j] - quad[t-1][i][j])/(time[t+1] - time[t-1])

  #calculate second time derivative of quadrupole moment and quadrupole equation
  for t in range(2, n-1):
    for i in range(2):
      for j in range(2):
        quad_ddot[t][i][j] = (quad_dot[t+1][i][j] - quad_dot[t-1][i][j])/(time[t+1] - time[t-1])
        gw[t][i][j] = (2.0 * G)/((C**4.0)*r) * quad_ddot[t][i][j] #quad_ddot(time[t]-r/C)

  #calculate third time derivative of quadrupole moment
  for t in range(3, n-2):
    for i in range(2):
      for j in range(2):
        quad_3dot[t][i][j] = (quad_ddot[t+1][i][j] - quad_ddot[t-1][i][j])/(time[t+1] - time[t-1])

  #calculate fourth time derivative of quadrupole moment
  for t in range(4, n-3):
    for i in range(2):
      for j in range(2):
        quad_4dot[t][i][j] = (quad_3dot[t+1][i][j] - quad_3dot[t-1][i][j])/(time[t+1] - time[t-1])

  #calculate fifth time derivative of quadrupole moment
  for t in range(5, n-4):
    for i in range(2):
      for j in range(2):
        quad_5dot[t][i][j] = (quad_4dot[t+1][i][j] - quad_4dot[t-1][i][j])/(time[t+1] - time[t-1])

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

  #calculate change of source mass, angular momentum, and radiation reaction
  dM_dt = np.zeros(n+1)
  dJ_dt = np.zeros((n+1,3))
  for t in range(1,n):
    for i in range(2):
      for j in range(2):
        dM_dt[t] = dM_dt[t] - (1.0/5.0)*(quad_3dot[t][i][j]**2.0)
        for k in range(2):
          for m in range(2):
            dJ_dt[t][i] = dJ_dt[t][i] -(2.0/5.0)*epsilon[i][j][k]*quad_ddot[t][j][m]*quad_3dot[t][k][m]

  return gw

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
  #R_sq_out = np.zeros(n+1)
  V_sq = np.zeros(n+1)
  R_Rdot = np.zeros(n+1)
  h_vec = np.array([np.zeros(3)]*(n+1))
  #h_vec_out = np.array([np.zeros(3)]*(n+1))
  #Rdot = np.zeros(n+1)
  h_sq = np.zeros(n+1)
  #h_sq_out = np.zeros(n+1)

  sm_axis = np.zeros(n+1)
  eccentricity = np.zeros(n+1)
  circularity = np.zeros(n+1)
  inclination_in = np.zeros(n+1)
  #inclination_out = np.zeros(n+1)
  #rel_inclination = np.zeros(n+1)

  #sma_evol = np.zeros(n+1)
  #ecc_evol = np.zeros(n+1)

  R12 = np.zeros(n+1)
  R13 = np.zeros(n+1)
  R23 = np.zeros(n+1)
  #R_out = np.zeros(n+1)
  #p1_r = np.zeros(n+1)
  #p2_r = np.zeros(n+1)

  for i in range(n+1):
    #pg 52 eqns 2.126-2.130
    R_sq_12[i] = (diff_pos12[i][0])**2.0 + (diff_pos12[i][1])**2.0 + (diff_pos12[i][2])**2.0
    R_sq_13[i] = (diff_pos13[i][0])**2.0 + (diff_pos13[i][1])**2.0 + (diff_pos13[i][2])**2.0
    R_sq_23[i] = (diff_pos23[i][0])**2.0 + (diff_pos23[i][1])**2.0 + (diff_pos23[i][2])**2.0
    # R_sq_out[i] = (diff_pos_out[i][0])**2.0 + (diff_pos_out[i][1])**2.0 + (diff_pos_out[i][2])**2.0
    V_sq[i] = (diff_vel_in[i][0])**2.0 + (diff_vel_in[i][1])**2.0 + (diff_vel_in[i][2])**2.0
    R_Rdot[i] = (diff_pos12[i][0] * diff_vel_in[i][0]) + (diff_pos12[i][1] * diff_vel_in[i][1]) + (diff_pos12[i][2] * diff_vel_in[i][2])
    
    h_vec[i][0] = (diff_pos12[i][1]*diff_vel_in[i][2]) - (diff_pos12[i][2]*diff_vel_in[i][1])
    h_vec[i][1] = (diff_pos12[i][2]*diff_vel_in[i][0]) - (diff_pos12[i][0]*diff_vel_in[i][2])
    h_vec[i][2] = (diff_pos12[i][0]*diff_vel_in[i][1]) - (diff_pos12[i][1]*diff_vel_in[i][0])
    h_sq[i] = np.dot(h_vec[i], h_vec[i])

    # h_vec_out[i][0] = (diff_pos_out[i][1]*diff_vel_out[i][2]) - (diff_pos_out[i][2]*diff_vel_out[i][1])
    # h_vec_out[i][1] = (diff_pos_out[i][2]*diff_vel_out[i][0]) - (diff_pos_out[i][0]*diff_vel_out[i][2])
    # h_vec_out[i][2] = (diff_pos_out[i][0]*diff_vel_out[i][1]) - (diff_pos_out[i][1]*diff_vel_out[i][0])
    # h_sq_out[i] = np.dot(h_vec_out[i], h_vec_out[i])

  for i in range(n+1):
    #pg 53 eqns 2.134-2.136 (kepler formula)
    sm_axis[i] = ((2.0/math.sqrt(R_sq_12[i])) - (V_sq[i]/(G*(MASS[0]+MASS[1]))))**(-1.0)
    eccentricity[i] = math.sqrt(abs(1 - (h_sq[i]/(G*(MASS[0]+MASS[1])*sm_axis[i]))))
    circularity[i] = 1.0 - eccentricity[i]
    inclination_in[i] = np.arccos(h_vec[i][2]/math.sqrt(h_sq[i]))
    # inclination_out[i] = np.arccos(h_vec_out[i][2]/math.sqrt(h_sq_out[i]))
    #rel_inclination[i] = np.arccos((np.dot(h_vec[i]/math.sqrt(h_sq[i]), h_vec_out[i]/math.sqrt(h_sq_out[i]))))

    #p1_r[i] = math.sqrt((p1[i][0])**2.0 + (p1[i][1])**2.0 + (p1[i][2])**2.0)
    #p2_r[i] = math.sqrt((p2[i][0])**2.0 + (p2[i][1])**2.0 + (p2[i][2])**2.0)

    R12[i] = math.sqrt(abs(R_sq_12[i]))
    R13[i] = math.sqrt(abs(R_sq_13[i]))
    R23[i] = math.sqrt(abs(R_sq_23[i]))
    # R_out[i] = math.sqrt(abs(R_sq_out[i]))
    
  r2_max_array = [] 
  r2_min_array = []
  avg_rad2_ecc_array = []
  avg_rad2_sma_array = []
  
  r3_max_array = [] 
  r3_min_array = []
  avg_rad3_ecc_array = []
  avg_rad3_sma_array = []
  
  phi_max_array = [] 
  phi_min_array = []
  avg_phi_ecc_array = []
  avg_phi_sma_array = []
  
  phi2_max_array = [] 
  phi2_min_array = []
  avg_phi2_ecc_array = []
  #avg_phi2_sma_array = []
  
  phi3_max_array = [] 
  phi3_min_array = []
  avg_phi3_ecc_array = []
  #avg_phi3_sma_array = []
  
  new_time = []
         
  #orbits_list = orbits_array.tolist()
  #orbits_int_list = [int(o) for o in orbits_list]
  
  angle_M2_M3 = np.zeros(n+1) #[0] * (n+1)
  total_angle_M2_M3 = 0
  for i in range(n+1):
    dot_product = np.dot(pos[i][1], pos[i][2])
    cos_angle = dot_product / (np.linalg.norm(pos[i][1]) * np.linalg.norm(pos[i][2]))
    temp_angle = np.arccos(cos_angle)
    angle_M2_M3[i] = temp_angle

  angle_M1_M2 = np.zeros(n+1) #[0] * (n+1)
  total_angle_M1_M2 = 0
  for i in range(n+1):
    dot_product = np.dot(pos[i][0], pos[i][1])
    cos_angle = dot_product / (np.linalg.norm(pos[i][0]) * np.linalg.norm(pos[i][1]))
    temp_angle = np.arccos(cos_angle)
    angle_M1_M2[i] = temp_angle
    
  angle_M1_M3 = np.zeros(n+1) #[0] * (n+1)
  total_angle_M1_M3 = 0
  for i in range(n+1):
    dot_product = np.dot(pos[i][0], pos[i][2])
    cos_angle = dot_product / (np.linalg.norm(pos[i][0]) * np.linalg.norm(pos[i][2]))
    temp_angle = np.arccos(cos_angle)
    angle_M1_M3[i] = temp_angle
    
  angle_M2 = np.zeros(n+1) #[0] * (n+1)
  total_angle_M1_M2 = 0
  for i in range(1,n+1):
      dot_product = np.dot(pos[i][1], pos[i-1][1])
      cos_angle = dot_product / (np.linalg.norm(pos[i][1]) * np.linalg.norm(pos[i-1][1]))
      temp_angle = np.arccos(cos_angle)
      angle_M2[i] = temp_angle
  
  angle_M3 = np.zeros(n+1) #[0] * (n+1)
  total_angle_M1_M3 = 0
  for i in range(1,n+1):
      dot_product = np.dot(pos[i][2], pos[i-1][2])
      cos_angle = dot_product / (np.linalg.norm(pos[i][2]) * np.linalg.norm(pos[i-1][2]))
      temp_angle = np.arccos(cos_angle)
      angle_M3[i] = temp_angle
  
  
  delta_phi2 = np.arctan2(corot2[:,1],corot2[:,0]) #pos[:,1,1],pos[:,1,0])
  delta_phi3 = np.arctan2(corot3[:,1],corot3[:,0])
    

  phi2_m, phi2_b = np.polyfit(time, delta_phi2, 1)
  phi3_m, phi3_b = np.polyfit(time, delta_phi3, 1)

  phi2_lin_trend = phi2_m*time + phi2_b
  phi3_lin_trend = phi3_m*time + phi3_b

  adjusted_delta_phi2 = [math.sin(a - b) for a, b in zip(delta_phi2, phi2_lin_trend)]
  adjusted_delta_phi3 = [math.sin(a - b) for a, b in zip(delta_phi3, phi3_lin_trend)]
  
  o_limit = 20
  r12_temp = []
  r13_temp = []
  phi_temp = []
  phi2_temp = []
  phi3_temp = []
  while o_limit <= int(max_orbit):
      for o in orbits_list:
          if o_limit - int(o) <= 5 and o_limit - int(o) >= 0:
              r12_temp.append(R12[orbits_list.index(o)])
              r13_temp.append(R13[orbits_list.index(o)])
              phi_temp.append(angle_M2_M3[orbits_list.index(o)])
              phi2_temp.append(delta_phi2[orbits_list.index(o)]) #delta_phi2
              phi3_temp.append(delta_phi3[orbits_list.index(o)])
              #final_orbit_index = orbits_list.index(o)
      final_orbit_index = (R12.tolist()).index(r12_temp[-1])
      #print(R12.tolist().index(r12_temp[0]), R12.tolist().index(r12_temp[-1]))
      new_time.append(time[final_orbit_index])
      temp_r2_max = max(r12_temp)
      temp_r2_min = min(r12_temp)
      temp_r3_max = max(r13_temp)
      temp_r3_min = min(r13_temp)
      temp_phi_max = max(phi_temp)
      temp_phi_min = min(phi_temp)
      temp_phi2_max = max(phi2_temp)
      temp_phi2_min = min(phi2_temp)
      temp_phi3_max = max(phi3_temp)
      temp_phi3_min = min(phi3_temp)
      r2_max_array.append(temp_r2_max)
      r2_min_array.append(temp_r2_min)
      r3_max_array.append(temp_r3_max)
      r3_min_array.append(temp_r3_min)
      phi_max_array.append(temp_phi_max)
      phi_min_array.append(temp_phi_min)
      phi2_max_array.append(temp_phi2_max)
      phi2_min_array.append(temp_phi2_min)
      phi3_max_array.append(temp_phi3_max)
      phi3_min_array.append(temp_phi3_min)
      
      avg_rad2_sma_array.append((temp_r2_max + temp_r2_min)/2.0)
      avg_rad2_ecc_array.append((temp_r2_max - temp_r2_min)/(temp_r2_max + temp_r2_min))
      
      avg_rad3_sma_array.append((temp_r3_max + temp_r3_min)/2.0)
      avg_rad3_ecc_array.append((temp_r3_max - temp_r3_min)/(temp_r3_max + temp_r3_min))
      
      avg_phi_sma_array.append((temp_phi_max + temp_phi_min)/2.0)
      avg_phi_ecc_array.append((temp_phi_max - temp_phi_min)/(temp_phi_max + temp_phi_min))
      
      avg_phi2_ecc_array.append((temp_phi2_max - temp_phi2_min)/(2.0*math.pi))
      avg_phi3_ecc_array.append((temp_phi3_max - temp_phi3_min)/(2.0*math.pi))
      #avg_phi2_ecc_array.append((temp_phi2_max - temp_phi2_min)/(temp_phi2_max + temp_phi2_min))
      #avg_phi3_ecc_array.append((temp_phi3_max - temp_phi3_min)/(temp_phi3_max + temp_phi3_min))
      
      o_limit += 1
      r12_temp = []
      r13_temp = []
      phi_temp = []
      phi2_temp = []
      phi3_temp = []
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
         
        

  #find max/min radius and average orbital sm axis and eccentricity (in)
  r_max12 = max(R12)
  r_min12 = min(R12)
  avg_sm_axis = (r_max12 + r_min12)/2.0
  avg_eccen = (r_max12 - r_min12)/(r_max12 + r_min12)

  #print("a0_in:", avg_sm_axis/(3.086*1e18))
  #print("e0_in:", avg_eccen)

  #find max/min radius and average orbital sm axis and eccentricity (out)
  # r_max_out = max(R_out)
  # r_min_out = min(R_out)
  # avg_out_sm_axis = (r_max_out + r_min_out)/2.0
  # avg_out_eccen = (r_max_out - r_min_out)/(r_max_out + r_min_out)
  
  
  phi_max = max(angle_M2_M3)
  phi_min = min(angle_M2_M3)
  avg_ecc_phi = (phi_max - phi_min)/(phi_max + phi_min)
  
  phi2_max = max(adjusted_delta_phi2)
  phi2_min = min(adjusted_delta_phi2)
  avg_ecc_phi2 = (phi2_max - phi2_min)/(2.0*math.pi)
    
  phi3_max = max(adjusted_delta_phi3)
  phi3_min = min(adjusted_delta_phi3)
  avg_ecc_phi3 = (phi3_max - phi3_min)/(2.0*math.pi)
  

  #print("a0_out:", avg_out_sm_axis/(3.086*1e18))
  #print("e0_out:", avg_out_eccen)

  #initial semi-major axis and eccentricity
  #sma_init = (160.0*G*(MASS[0]+MASS[1]))/(C**2.0) #160 #2.7888*1e7 #
  #ecc_init = 0.1 #0.1 #0.5
  #sma_init = sm_axis[0] 
  #ecc_init = eccentricity[0]
  #call integrate function to calculate semi-major axis and eccentricity
  #sma_evol, ecc_evol, int_time = integrate(time, n, sma_init, ecc_init)

  #shift time of integration by difference between sim and integrate results
  #int_time = int_time - (int_time[-1] - time[-1]) #0.08650597666

  #initial semi-major axis and eccentricity using average orbital initial conditions
  #sma_init2 = avg_in_sm_axis
  #ecc_init2 = avg_in_eccen 
  #call integrate function to calculate semi-major axis and eccentricity
  #sma_evol2, ecc_evol2, int_time2 = integrate(time, n, sma_init2, ecc_init2)

  return sm_axis, eccentricity, avg_rad2_sma_array, avg_rad2_ecc_array, avg_rad3_sma_array, avg_rad3_ecc_array, avg_phi_sma_array, avg_phi_ecc_array, avg_phi2_ecc_array, avg_phi3_ecc_array, avg_sm_axis, avg_eccen, avg_ecc_phi, avg_ecc_phi2, avg_ecc_phi3, circularity, inclination_in, R12, R13, R23, r_min12, r_max12, new_time, angle_M1_M2, angle_M1_M3, angle_M2_M3, angle_M2, angle_M3 #, int_time, int_time2, sma_evol, ecc_evol, sma_evol2, ecc_evol2, R_sq, V_sq, R_Rdot, sqrt_R_sq, sqrt_R_sq_out

def sin_test(x, a, b, c, d, m):
    return ((((a * np.sin((b * x) + c))) + d) + m*x)

#declare constants
G = 6.67408e-8 #gravitational constant -- in cgs
#M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
#M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
#M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
M1 = 1.989e38 #1e9*1.989e33 #1.989e38
M2 = 1.989e34 #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
M3 = M2 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
MASS = np.array([M1, M2, M3]) #array of the bodies masses
C = 3e10 #speed of light

def main_pn(a0_coeff, v0_coeff, lambda_coeff):
    #declare constants
    G = 6.67408e-8 #gravitational constant -- in cgs
    #M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
    #M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
    #M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
    M1 = 1.989e38 #1e9*1.989e33 #1.989e38
    M2 = 1.989e34 #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
    M3 = M2 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
    MASS = np.array([M1, M2, M3]) #array of the bodies masses
    C = 3e10 #speed of light
    
    #declare time variables
    #t_0 = 0
    #t_g = (G*(MASS[0]+MASS[1]+MASS[2]))/(C**3.0)
    t_final = 5e5 #5e5 #3e3 #5e5 #2.5e3 #5e5 #1.55e4 #1e5 #5 #3.75e4 #5.0*1e6 #5.0*1e5 #5.0*1e6 #2.0*1e2
    #timestep = 0.5*3.6e3 #0.25 #25.0*t_g
    #target_orbits = 250.0 #600.0 #10.0 #750.0
    
    #declare state variables
    #n = 100000*int((t_final - t_0) / timestep) #number of total steps
    #t = np.zeros(n+1) #time array
    #y = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #position/momentum of all bodies
    #dy = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #deriv pos/momentum of all bodies
    
    #calculate initial inner binary sm_axis, eccen, and radius
    #r_g = (G*(MASS[0]+MASS[1]+MASS[2]))/(C**2.0)
    #a0_in = 0.44*3.086*1e18 #160.0*r_g #100.0*r_g #85.0 and above: times surpass t_final (had to adjust integrate to use times[-1] as t_final)
    #e0_in = 0.8
    #r0_in = a0_in*(1.0+e0_in) #apocenter
    r_g = (G*(M1+M2+M3))/(C**2.0) #r_g different than sw
    a0 = a0_coeff*r_g#1.56e13 #50.0*r_g #a0_coeff*r_g #1.56e13 #a0_coeff*r_g #150 #1.56e13 #50
    
    P0 = math.sqrt((a0**3.0)*(4.0 * math.pi**2.0)/ (G * (M1 + M2 + M3)))
    v0 = v0_coeff*(2.0*math.pi*a0)/P0 #2.917e9 #1.055* #v0_coeff*
    
    #display initial radius in
    #print('r0_in', r0_in)
    
    #calculate initial outer orbit sm_axis, eccen, and radius
    #a0_out = 4.43*3.086*1e18
    #e0_out = 0.5
    #r0_out = a0_out*(1.0+e0_out)
    
    #display initial radius out
    #print('r0_out', r0_out)
    
    #3 body -- initial radii
    #r1_0 = (M2/(M1+M2))*r0_in
    #r2_0 = (M1/(M1+M2))*r0_in
    #r3_0 = ((M1+M2)/(M1+M2+M3))*r0_out
    
    #calculate radius of center of mass
    #r_cm_0 = M3/(M1+M2+M3)*r0_out
    
    #set angles for M2 and M3
    lambda20 = 0.0
    lambda30 = (math.pi/3.0)
    
    #horseshoe orbits
    #lambda2 = 0.01 #normally 0
    #lambda3 = (math.pi/3.0) - 0.01 #normally pi/3
    #same mass breaks at 0.015
    #2x mass breaks at 0.052
    #3x mass breaks at 0.065
    #5x M2 = breaks at 0.1
    
    #a2_0 = a0 * 1.01
    #a3_0 = a0 * 0.99
    
    #tadpole orbits
    #lambda2 = 0.01 #normally 0
    #lambda3 = (math.pi/3.0) - 0.01 #normally pi/3 
    #all M2 = breaks at 0.48 (max 0.47)
    
    #circular orbit
    #lambda2 = 0
    #lambda3 = (math.pi/3.0)
    
    lambda2 = lambda_coeff
    lambda3 = (math.pi/3.0) - lambda_coeff
    
    a2_0 = a0
    a3_0 = a0
    
    # 3 body -- initial positions
    #adjust initial positions to center of mass
    #x1_0 = np.array([r1_0-r_cm_0, 0, 0])
    #x2_0 = np.array([-r2_0-r_cm_0, 0, 0])
    #x3_0 = np.array([r3_0, 0, 0])
    x1_0 = np.array([0,0,0])
    x2_0 = np.array([(a2_0) * math.cos(lambda2), (a2_0) * math.sin(lambda2), 0]) #(cm) ###np.array([6.9e12,0,0]) #mercury initial position.
    x3_0 = np.array([(a3_0) * math.cos(lambda3), (a3_0) * math.sin(lambda3), 0]) ###np.array([8.19e13,0,0]) #jupiter initial position.
    x1_0 = -(x2_0*M2 + x3_0*M3)/M1
    
    #set new center mass adjusted positions as state variables
    # y[0][0] = x1_0
    # y[0][1] = x2_0
    # y[0][2] = x3_0
    
    #calculate center of mass pos to confirm = 0
    center_mass_pos = (MASS[0]*x1_0 + MASS[1]*x2_0 + MASS[2]*x3_0)/(MASS[0]+MASS[1]+MASS[2])
    #print('center of mass pos:', center_mass_pos)
    
    
    # 3 body -- initial velocity/momentum
    #v1_0 = 0.45*(M2/(M1+M2))*math.sqrt((G*(M1+M2))/(r0_in)) #multiply by some constant -- changing 1.0 #1.0004* for e0=0
    #v2_0 = (M1/M2)*(v1_0)
    #v3_0 = 0.709*((M1+M2)/(M1+M2+M3))*math.sqrt((G*(M1+M2+M3))/(r0_out)) #multiply by some constant -- changing 1.0
    
    ##calculate velocity of center of mass
    #v_cm_0 = (M3/(M1+M2))*v3_0
    
    #set initial inclination (80 degrees total, 40 each direc)
    #i0 = 40.0 *(math.pi/180.0)
    
    #adjust initial velocities to center of mass
    #vel1_0 = np.array([0, (v1_0 - v_cm_0)*math.cos(i0), (-v1_0 - v_cm_0)*math.sin(i0)]) ## introduce inclination y coord: *cos(80 degrees), z coord: *sin(80 degrees) -- do to all velocities??
    #vel2_0 = np.array([0, (-v2_0 - v_cm_0)*math.cos(i0), (v2_0 - v_cm_0)*math.sin(i0)]) 
    #vel3_0 = np.array([0, v3_0*math.cos(i0), v3_0*math.sin(i0)])
    
    #p1_0 = np.array([0, (v1_0 - v_cm_0), 0])
    #p2_0 = np.array([0, (-v2_0 - v_cm_0), 0])
    #p3_0 = np.array([0, v3_0, 0])
    
    
    #use lambda 2 and 3 here as well
    
    vel1_0 = np.array([0,0,0]) #np.array([0, -1.307e3, 0]) #cm/s #2.9979245800 (3e10)
    vel2_0 = np.array([-(v0) * math.sin(lambda20), (v0) * math.cos(lambda20), 0])
    vel3_0 = np.array([-(v0) * math.sin(lambda30), (v0) * math.cos(lambda30), 0])
    #(v1_0*M1 + v2_0*M2 + v3_0*M3)/(M1+M2+M3) = cm_velocity (want = 0, set v1_0 = (-v2_0*M2 - v3_0*M3)/M1)
    #same as position
    vel1_0 = -(vel2_0*MASS[1] + vel3_0*MASS[2])/MASS[0]
    
    #calculate center of mass vel to confirm = 0
    center_mass_vel = (MASS[0]*vel1_0 + MASS[1]*vel2_0 + MASS[2]*vel3_0)/(MASS[0]+MASS[1]+MASS[2])
    #print('center of mass vel:', center_mass_vel)
    
    #convert velocity to momentum
    #set new adjusted momentum as state variables
    # y[0][3] = vel1_0*MASS[0]
    # y[0][4] = vel2_0*MASS[1]
    # y[0][5] = vel3_0*MASS[2]
    
    #call adaptive runge-kutta-fehlburg order 4/5 embedded pair method to calculate pos and momentum at each time step
    #time, y, dy, stepsizes, n, total_orbits, orbits_list = adaptiveRKF45(t,t_final,y,dy,n,timestep, target_orbits)
    
    
    filename = '/Users/myhaver/Documents/research/Data/2000_orbit_troj_30_10785_0/troj_10785v0_0L0_30rg_2000orbit_time.txt' #.format(a0) #sing
    read_file = open(filename, 'r')
    
    #read_file.write('time = {} \n'.format(time.tolist()))
    
    time_str = read_file.read()
    
    read_file.close()
    
    new_time_str = time_str.replace("time = [", "")
    new_time_str = new_time_str.replace("] \n", "")
    time = new_time_str.split(", ")
    time = [float(i) for i in time]
    #print(type(time[0]))
    
    
    #write_file.write('new_time = {} \n'.format(new_time))
    #gravity_waves.reshape(len(gravity_waves),9))
    #print(y.shape)
    #print(dy.shape)
    
    #np.savetxt('troj_10762v0_-00L0_30rg_2000orbit_y.txt', np.reshape(y,(len(y),18)))
    
    y = np.genfromtxt('/Users/myhaver/Documents/research/Data/2000_orbit_troj_30_10785_0/troj_10785v0_0L0_30rg_2000orbit_y.txt')
    y = np.reshape(y, (len(y), 6, 3))
    
    #np.savetxt('troj_10762v0_-00L0_30rg_2000orbit_dy.txt', np.reshape(dy,(len(dy),18)))
    
    dy = np.genfromtxt('/Users/myhaver/Documents/research/Data/2000_orbit_troj_30_10785_0/troj_10785v0_0L0_30rg_2000orbit_dy.txt')
    dy = np.reshape(dy, (len(dy), 6, 3))
    
    filename = '/Users/myhaver/Documents/research/Data/2000_orbit_troj_30_10785_0/troj_10785v0_0L0_30rg_2000orbit_etc.txt' #.format(a0) #sing
    read_file2 = open(filename, 'r')
    
    stepsizes_str = read_file2.readline()
    n_str = read_file2.readline()
    total_orbits_str = read_file2.readline()
    orbits_list_str = read_file2.readline()
    
    # write_file2.write('stepsizes = {} \n'.format(stepsizes.tolist()))
    # write_file2.write('n = {} \n'.format(n))
    # write_file2.write('total_orbits = {} \n'.format(total_orbits))
    # write_file2.write('orbits_list = {} \n'.format(orbits_list))
    
    read_file2.close()
    
    new_step_str = stepsizes_str.replace("stepsizes = [", "")
    new_step_str = new_step_str.replace("]", "")
    stepsizes = new_step_str.split(", ")
    stepsizes = [float(i) for i in stepsizes]
    
    new_n_str = n_str.replace("n = ", "")
    #print(new_n_str)
    n = int(new_n_str)
    #print(type(n))
    
    new_orbits_str = total_orbits_str.replace("total_orbits = ", "")
    total_orbits = float(new_orbits_str)
    
    new_orbits_list_str = orbits_list_str.replace("orbits_list = [", "")
    new_orbits_list_str = new_orbits_list_str.replace("]", "")
    orbits_list = new_orbits_list_str.split(", ")
    orbits_list = [float(i) for i in orbits_list]
    
    print('files read')
    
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
    momentum = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1))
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
      #calc difference in body states
      diff_pos12[i] = (position[i][1] - position[i][0])
      diff_pos13[i] = (position[i][2] - position[i][0])
      diff_pos23[i] = (position[i][2] - position[i][1])
      diff_pos_out[i] = (position[i][2] - cm_pos_12[i])
      diff_vel_in[i] = vel[i][1] - vel[i][0]
      diff_vel_out[i] = vel[i][2] - cm_vel_12[i]
      
    
    #define BH's distance from center of mass
    distance1 = [0] * (n+1)
    distance2 = [0] * (n+1)
    distance3 = [0] * (n+1)
    
    time = np.array(time)
    
    
    #pos2y_orbit1 = []
    # for o in orbits_list:
    #     if int(o) <= 1:
    #         pos2y_orbit1.append(position[orbits_list.index(o)][1][1])
    # max_pos2y = max(pos2y_orbit1)
    # min_pos2y = min(pos2y_orbit1)
    
    # diff_pos2y = (max_pos2y - min_pos2y)/2.0
    
    angle_phi2 = np.zeros(n+1)
    #angle_rho2 = np.zeros(n+1)
    #calculate omega
    total_angle = 0
    for i in range(1,n+1):
      dot_product = np.dot(position[i][1], position[i - 1][1])
      cos_angle = dot_product / (np.linalg.norm(position[i][1]) * np.linalg.norm(position[i - 1][1]))
      temp_angle = np.arccos(cos_angle)
      #angle_rho2[i] = angle_phi2[i] - (diff_pos2y*math.sin(time[i]))
      total_angle += temp_angle #angle_rho2[i]
      angle_phi2[i] = total_angle
    average_omega = total_angle / time[-1]
    #print("average omega:", average_omega) 


    phi2_m, phi2_b = np.polyfit(time, angle_phi2, 1)
    # phi3_m, phi3_b = np.polyfit(time, delta_phi3, 1)

    phi2_lin_trend = phi2_m*time + phi2_b
    # phi3_lin_trend = phi3_m*time + phi3_b

    lin_adjusted_phi2 = [a - b for a, b in zip(angle_phi2, phi2_lin_trend)]
    #adjusted_delta_phi3 = [math.sin(a - b) for a, b in zip(delta_phi3, phi3_lin_trend)]
    
    
    def quad_test(x, a, b, c): #, f, g):
        return a*(x**2) + b*x + c
    #a*(x**6) + b*(x**5) + c*(x**4) + d*(x**3) + e*(x**2) + f*x + g

    # p0_vals = [0.0045, max_ang_freq, math.pi/2, 0.07, -6e-10] # 2.5e-5
    param, param_cov = curve_fit(quad_test, time, lin_adjusted_phi2) #, p0=p0_vals)
    print(param)
    
    quad_fit = param[0]*(time**2) + param[1]*time + param[2]
    #param[0]*(time**6) + param[1]*(time**5) + param[2]*(time**4) + param[3]*(time**3) + param[4]*(time**2) + param[5]*time + param[6]
    
    quad_adjusted_phi2 = [a - b for a, b in zip(lin_adjusted_phi2, quad_fit)]
    
    # def quart_test(x, a, b, c, d, e):
    #     return a*(x**4) + b*(x**3) + c*(x**2) + d*x + e
    # #a*(x**6) + b*(x**5) + c*(x**4) + d*(x**3) + e*(x**2) + f*x + g

    # #p0_vals = [0.0045, max_ang_freq, math.pi/2, 0.07, -6e-10] # 2.5e-5
    # quart_param, quart_param_cov = curve_fit(quart_test, time, lin_adjusted_phi2) #, p0=p0_vals)
    # print(quart_param)
    
    # quart_fit = quart_param[0]*(time**4) + quart_param[1]*(time**3) + quart_param[2]*(time**2) + quart_param[3]*time + quart_param[4]
    # #param[0]*(time**6) + param[1]*(time**5) + param[2]*(time**4) + param[3]*(time**3) + param[4]*(time**2) + param[5]*time + param[6]
    
    # quart_adjusted_phi2 = [a - b for a, b in zip(lin_adjusted_phi2, quart_fit)]
    
    
      
    #define co-rotating positions
    M2_long = [0] * (n+1)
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
    
    
    corot_phi2 = np.zeros(n+1)
    
    # sep12_2 = []
    for i in range(n+1): #n+1
      # if math.trunc(orbits_list[i]) > j and j < 39: #len(avg_omega2):
      #     j += 1
          
      #print(j)
      # for j in range(temp):
      #     temp_phi2 += angle_phi2[j]
      
      #average_omega = total_angle / time[-1]
      #M2_long[i] = math.atan2(position[i][1][1], position[i][1][0])
      theta[i] = -(phi2_lin_trend[i] + quad_fit[i]) #average_omega * time[i] #avg_omega2[j] * time[i] #average_omega * time[i]
      #-angle_phi2[i]
      #theta[i] = theta[i] + 0.01
      #print(theta[i])
      #total_jupiter_angle += jupiter_long[i]
    theta_m, theta_b = np.polyfit(time, theta, 1)
    # phi3_m, phi3_b = np.polyfit(time, delta_phi3, 1)

    theta_lin_trend = theta_m*time + theta_b
    # phi3_lin_trend = phi3_m*time + phi3_b

    lin_adjusted_theta = [a - b for a, b in zip(theta, theta_lin_trend)]  
      
    for i in range(n+1):
      #define rotational matrix
      rotation = np.array([[math.cos(theta[i]), -math.sin(theta[i]), 0], [math.sin(theta[i]), math.cos(theta[i]),0], [0,0,1]])
      #np.array([[math.cos(lin_adjusted_theta[i]), -math.sin(lin_adjusted_theta[i]), 0], [math.sin(lin_adjusted_theta[i]), math.cos(lin_adjusted_theta[i]),0], [0,0,1]])
      #np.array([[math.cos(theta[i]), 0, math.sin(theta[i])], [0,1,0], [-math.sin(theta[i]), 0, math.cos(theta[i])]])
    
      #set corotating frame of reference
      corot_pos1[i] = rotation @ position[i][0]
      corot_pos2[i] = rotation @ position[i][1]
      corot_pos3[i] = rotation @ position[i][2]
      
      corot_phi2[i] = np.arctan2(corot_pos2[i][1], corot_pos2[i][0])
    
    #   #each BH's distance from center of mass
    #   distance1[i] = np.linalg.norm(corot_pos1[i]-center_mass[i])
    #   distance2[i] = np.linalg.norm(corot_pos2[i]-center_mass[i])
    #   distance3[i] = np.linalg.norm(corot_pos3[i]-center_mass[i])
      
    #   sep12_2.append(math.sqrt(((corot_pos2[i][0]-corot_pos1[i][0])**2) + ((corot_pos2[i][1]-corot_pos1[i][1])**2)))
    
    
    # sep_12 = [a / r_g for a in distance2]
    # sep_12_2 = [a / r_g for a in sep12_2]
    # print('sep_12:', sep_12)
    # print('sep_12_2', sep_12_2)
    
    
    angle_M2_M3 = np.zeros(n+1) #[0] * (n+1)
    total_angle_M2_M3 = 0
    for i in range(n+1):
      dot_product = np.dot(position[i][1], position[i][2])
      cos_angle = dot_product / (np.linalg.norm(position[i][1]) * np.linalg.norm(position[i][2]))
      temp_angle = np.arccos(cos_angle)
      angle_M2_M3[i] = temp_angle
    
    
    delta_phi2 = np.arctan2(corot_pos2[:,1],corot_pos2[:,0])
    delta_phi3 = np.arctan2(corot_pos3[:,1],corot_pos3[:,0])
      

    phi2_m, phi2_b = np.polyfit(time, delta_phi2, 1)
    phi3_m, phi3_b = np.polyfit(time, delta_phi3, 1)

    phi2_lin_trend = phi2_m*time + phi2_b
    phi3_lin_trend = phi3_m*time + phi3_b

    adjusted_delta_phi2 = [a - b for a, b in zip(delta_phi2, phi2_lin_trend)]
    adjusted_delta_phi3 = [a - b for a, b in zip(delta_phi3, phi3_lin_trend)]
    
    
    # pos2y_orbit1 = []
    # for o in orbits_list:
    #     if int(o) <= 1:
    #         pos2y_orbit1.append(corot_pos2[orbits_list.index(o)][1])
    # max_pos2y = max(pos2y_orbit1)
    # min_pos2y = min(pos2y_orbit1)
    
    # diff_pos2y = (max_pos2y - min_pos2y)/2.0

    
    # delta_phi2 = np.arctan2(corot_pos2[:,1],corot_pos2[:,0]) #delta_phi2 = np.arctan2(pos[:,1,1],pos[:,1,0]) #corot2[:,1],corot2[:,0]) position[:,1,1],position[:,1,0])
    # #delta_phi3 = np.arctan2(position[:,2,1],position[:,2,0])
    # delta_phi3 = np.arctan2(corot_pos3[:,1],corot_pos3[:,0])
      

    
    plt.figure(1)
    plt.plot(time, angle_phi2)
    #plt.plot(time, phi_m*time + phi_b)
    plt.title("phase body 2")
    plt.ylabel('Phi (rad)')
    plt.xlabel('time (s)')
    plt.show()
    
    plt.plot(time, lin_adjusted_phi2, label='lin adj phi2')
    plt.plot(time, quad_fit, label='quad fit')
    #plt.plot(time, phi_m*time + phi_b)
    plt.title("lin adjusted phase body 2 -- residual")
    plt.ylabel('Phi (rad)')
    plt.xlabel('time (s)')
    plt.legend()
    plt.show()
    
    plt.plot(time, quad_adjusted_phi2)
    #plt.plot(time, phi_m*time + phi_b)
    plt.title("quad adjusted phase body 2 -- residual")
    plt.ylabel('Phi (rad)')
    plt.xlabel('time (s)')
    plt.show()
    
    # plt.plot(time, lin_adjusted_phi2, label='lin adj phi2')
    # plt.plot(time, quart_fit, label='quart fit')
    # #plt.plot(time, phi_m*time + phi_b)
    # plt.title("lin adjusted phase body 2 -- residual")
    # plt.ylabel('Phi (rad)')
    # plt.xlabel('time (s)')
    # plt.legend()
    # plt.show()
    
    # plt.plot(time, quart_adjusted_phi2)
    # #plt.plot(time, phi_m*time + phi_b)
    # plt.title("quart adjusted phase body 2 -- residual")
    # plt.ylabel('Phi (rad)')
    # plt.xlabel('time (s)')
    # plt.show()
    
    # plt.figure(1)
    # plt.plot(time, theta)
    # #plt.plot(time, phi_m*time + phi_b)
    # plt.title("corot theta")
    # plt.ylabel('Phi (rad)')
    # plt.xlabel('time (s)')
    # plt.show()
    
    # plt.figure(1)
    # plt.plot(time, lin_adjusted_theta)
    # #plt.plot(time, phi_m*time + phi_b)
    # plt.title("lin adjusted theta")
    # plt.ylabel('Phi (rad)')
    # plt.xlabel('time (s)')
    # plt.show()
    
    plt.figure(1)
    plt.plot(time, corot_phi2)
    #plt.plot(time, phi_m*time + phi_b)
    plt.title("corot phase body 2")
    plt.ylabel('Phi (rad)')
    plt.xlabel('time (s)')
    plt.show()
    
    # delta_rho2 = []
    # theta2 = []
    # for i in range(n+1):
    #     theta2.append(0.1*math.sin(time[i]))
    #     delta_rho2.append(adjusted_delta_phi2[i] - theta2)
    
    #call energy to calculate hamiltonian energy at each time step
    #energy, am_array, am_in, am_out, am_total = hamiltonianEnergy(n, position, momentum, xdot, pdot, vel, cm_pos_12, cm_vel_12) #a25_dot, e25_dot
    
    #print('done energy')
    
    #call gravitational wave function to calculate gw waves
    gravity_waves = grav_waves(n, time, position)
    
    #print('begin kep eqns')
    #call keplarian function to calculate semi-major axis and eccentricity
    sm_axis, eccentricity, avg_rad2_sma_list, avg_rad2_ecc_list, avg_rad3_sma_list, avg_rad3_ecc_list, avg_phi_sma_list, avg_phi_ecc_list, avg_phi2_ecc_list, avg_phi3_ecc_list, avg_sma, avg_ecc, avg_ecc_phi, avg_ecc_phi2, avg_ecc_phi3, circularity, inclination_in, R12, R13, R23, r_min, r_max, new_time, angle_M1_M2, angle_M1_M3, angle_M2_M3, angle_M2, angle_M3 = keplarian(time, n, position, diff_pos12, diff_pos13, diff_pos23, diff_pos_out, diff_vel_in, diff_vel_out, corot_pos1, corot_pos2, corot_pos3, total_orbits, orbits_list)
    #, integrate_time, integrate_time2, sma_evol, ecc_evol, sma_evol2, ecc_evol2, R_sq, V_sq, R_Rdot, R_in, R_out
    #print('kep eqns done')
    
    new_time = np.array(new_time)
    
    #set orbital period, omega, and confirm energy
    #a0 = np.linalg.norm(y[0][0] - y[0][1])
    #P = math.sqrt((a0**3.0)*(4 * math.pi**2.0)/ (G * (M1 + M2))) #orbital period from kepler's law
    #OMEGA = (2.0 * math.pi)/P #average angular velocity
    
    #display avg (PE + KE)
    #print("numerical approx of energy:", energy)
    #mean_energy = 0
    #for i in range (n+1):
    #  mean_energy += energy[i]
    #mean_energy = mean_energy / (n+1)
    #print("mean energy:", mean_energy)
    
    #display avg energy
    #print("numerical approx of new energy:", energy_new)
    #mean_energy2 = 0
    #for i in range (n+1):
    #  mean_energy2 += energy_new[i]
    #mean_energy2 = mean_energy2 / (n+1)
    #print("new mean energy:", mean_energy2)
    
    #print('initial sm_axis', sm_axis[0])
    #print('initial eccen', eccentricity[0])

    
    #calculate #orbits
    # r12_vec = np.array([np.zeros(3)]*(n+1))
    # n12_vec = np.array([np.zeros(3)]*(n+1))
    # #noramlize pos vect between body 1 and 2
    # for i in range(n+1):
    #     r12_vec[i] = (position[i][1] - position[i][0])
    #     n12_vec[i] = r12_vec[i] / np.linalg.norm(r12_vec[i]) #/r
    # #calc number of orbits
    # delta_phi = np.zeros(n+1)
    # sum_dp = 0
    # for i in range(n):
    #     #calc delta phi
    #     delta_phi[i] = np.arccos(np.dot(n12_vec[i], n12_vec[i+1]))
    #     #calc sum of phis
    #     sum_dp += delta_phi[i]
    # #calc num of orbits
    # orbits = sum_dp / (2.0*math.pi)
    # print('number of orbits:', orbits)
        

    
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
    f = np.array([0.0] * (n+1)) #frequency
    df = 1/(t_final) #1/t_final
    for i in range(n+1):
      f[i] = float(i) * df     
    f = list(f)
    
    #calculate amplitude (from frequency)
    #y * e^(i*k*t)
    fourier = np.array(np.fft.fft(gravity_waves[:,0,0]))
    #magnitude = fourier * complex conj (power/amp)
    #scale -- angular frequency (rad/s) = (2*pi)/t_final -- frequency (Hz) = 1/t_final
    amp = abs(fourier)
    
    #quad add h_plus and h_cross
    h_plus = gravity_waves[:,0,0]
    h_cross = gravity_waves[:,0,1]
    
    #calculate amplitude (from frequency)
    fft_h_plus = np.array(np.fft.fft(h_plus))
    amp_h_plus = list(abs(fft_h_plus))
    
    #calculate amplitude (from frequency)
    fft_h_cross = np.array(np.fft.fft(h_cross))
    amp_h_cross = list(abs(fft_h_cross))
    
    
    gw_tot = [0] * (n+1)
    for i in range(n+1):
        gw_tot[i] = math.sqrt(amp_h_plus[i]**2.0 + amp_h_cross[i]**2.0)
    
    #save time and grav wave to files
    np.savetxt("time_troj_hs_30_h1.txt", time)
    #np.savetxt("gw_troj_hs_30_hp1.txt", h_plus)
    np.savetxt("gw_troj_hs_30_hc1.txt", h_cross)
    np.savetxt("gw_troj_hs_30_tot1.txt", gw_tot)
    
    
    #return avg_ecc, time, sm_axis, eccentricity
    
      
    #convert units of sma and eccen (cm --> km --> pc)
    #convert units of time (s --> hr --> yr)
    #sm_axis = (sm_axis)/(3.086*1e18)
    #sma_evol = sma_evol*1e-5
    #eccentricity = eccentricity
    #ecc_evol = ecc_evol
    #time = (time/3600.0)/8760.0
    #integrate_time = (integrate_time/3600.0)/8760.0
    #stepsizes = (stepsizes/3600.0)/8760.0
    
    #print('sm slope:', m)
    #plot semi-major axis (sim vs integrated)
    #plt.plot(time[::10], sm_axis[::10], label='simulation')
    #plt.plot(time[::10], m*time[::10] + b)
    
    
    
    
    # def update(num, d1, d2, d3, line1, line2, line3):
    #   line1.set_data(d1[0][:num], d1[1][:num])
    #   line2.set_data(d2[0][:num], d2[1][:num])
    #   line3.set_data(d3[0][:num], d3[1][:num])
    #   return [line1, line2, line3]

    # data1 = np.array([corot_pos1[:,0], corot_pos1[:,1]])
    # data2 = np.array([corot_pos2[:,0], corot_pos2[:,1]])
    # data3 = np.array([corot_pos3[:,0], corot_pos3[:,1]])

    # fig1 = plt.figure()
    # # print(data)
    # l1, = plt.plot([], [], 'black',label='SMBH',linewidth=5.0)
    # l2, = plt.plot([], [], 'g',label='BH1')
    # l3, = plt.plot([], [], 'b',label='BH2')
    # plt.xlim(-2.0 * 10 ** 11, 5.0 * 10 ** 11)
    # plt.ylim(-2.0 * 10 ** 11, 5.0 * 10 ** 11)
    # plt.gca().set_aspect('equal', adjustable='box')
    # plt.title("Position (x-y Projection)")
    # plt.ylabel('Position-Y (cm)')
    # plt.xlabel('Position-X (cm)')
    # plt.legend(loc="upper left")
    # #plt.gca().set_aspect('equal', adjustable='box')
    # line_ani = animation.FuncAnimation(fig1, update, fargs=[data1, data2, data3, l1, l2, l3], frames=1000, interval=0.05, cache_frame_data=False, blit=True)
    # f = "trojanTest2.gif"
    # writergif = animation.PillowWriter(fps=100, bitrate=1800)
    # open(f, 'w+')
    # line_ani.save(f, writer=writergif)
    # plt.show()
    
    
    # def update(num, d1, d2, d3, line1, line2, line3):
    #     line1.set_data(d1[0][:num], d1[1][:num])
    #     line2.set_data(d2[0][:num], d2[1][:num])
    #     line3.set_data(d3[0][:num], d3[1][:num])
    #     return [line1, line2, line3]

    # data1 = np.array([corot_pos1[:,0], corot_pos1[:,1]])
    # data2 = np.array([corot_pos2[:,0], corot_pos2[:,1]])
    # data3 = np.array([corot_pos3[:,0], corot_pos3[:,1]])
    
    # fig1 = plt.figure()
    # # print(data)
    # l1, = plt.plot([], [], 'r')
    # l2, = plt.plot([], [], 'g')
    # l3, = plt.plot([], [], 'b')
    
    # def init():
    #     l1.set_data([], [])
    #     l2.set_data([], [])
    #     l3.set_data([], [])
    #     return l1,l2,l3,
    # #plt.xlim(-2.5 * 10 ** 13, 2.5 * 10 ** 13)
    # #plt.ylim(-2.5 * 10 ** 13, 2.5 * 10 ** 13)
    # plt.title('test')
    # #plt.gca().set_aspect('equal', adjustable='box')
    # line_ani = animation.FuncAnimation(fig1, update, init_func = init, fargs=[data2, l2], frames=200, interval=20, blit=True) #interval=100,
    # #f = "trojanTest.gif"
    # #writergif = animation.PillowWriter(fps=30)
    # #open(f, 'w+')
    # #line_ani.save(f, writer=writergif)
    # plt.show()
        
    
    # xs = np.linspace(0, 650, num=20, endpoint = True)
    # ys = np.random.rand(20)

    # fig = plt.figure()
    # line1, = plt.plot([],[],'og')

    # plt.gca().set_xlim(0,650)

    # def init():
    #     return line1,

    # def animate(i):

    #     line1.set_data(xs[:i], ys[:i])
    #     return line1,

    # anim = animation.FuncAnimation(fig, animate, init_func=init, interval=100, blit=True)
    # plt.show()
    
    # plt.plot(position[:,0,0],position[:,0,1],'blue', label='M1')
    # plt.plot(position[:,1,0],position[:,1,1],'green', label='M2')
    # plt.plot(position[:,2,0],position[:,2,1],'purple', label='M3')
    # plt.gca().set_aspect('equal', adjustable='box')
    # #plt.xlim(-1.5*1e19, 1.5*1e19)
    # #plt.ylim(-1.5*1e19, 1.5*1e19)
    # plt.title("Position (x-y Projection)")
    # plt.ylabel('Position-Y (cm)') #units?
    # plt.xlabel('Position-X (cm)')
    # plt.show()
    
    # plt.plot(distance1[:,0],distance1[:,1],'black', label='M1 (SMBH)', linewidth=2.5)
    # plt.plot(distance2[:,0],distance2[:,1],'green', label='M2 (BH)')
    # plt.plot(distance3[:,0],distance3[:,1],'blue', label='M3 (BH)')
    # plt.gca().set_aspect('equal', adjustable='box')
    # #plt.xlim(-1.5*1e19, 1.5*1e19)
    # #plt.ylim(-1.5*1e19, 1.5*1e19)
    # plt.title("Position (x-y Projection)")
    # plt.ylabel('Position-Y (cm)') #units?
    # plt.xlabel('Position-X (cm)')
    # plt.show()
    
    
    
    
    
    
    
    
    
    
    ## make gif of corot frame ##
    
    # init_orbits = []
    # init_orbits_indx = []
    # #orbits_list = orbits_array.tolist()
    # for o in orbits_list:
    #     if int(o) <= 4:
    #         init_orbits.append(o)
    #         init_orbits_indx.append(orbits_list.index(o))
    #     else:
    #         break
    
    # first_init_indx = init_orbits_indx[0]
    # final_init_indx = init_orbits_indx[-1]
    # #print(first_init_indx, final_init_indx)
    
    # images = []
    
    # # for i in range(0,len(init_orbits_indx), 10):
    # #     plt.plot(corot_pos1[0:i+1,0],corot_pos1[0:i+1,1],'black',linewidth=5.0)#2.5)
    # #     plt.plot(corot_pos2[0:i+1,0],corot_pos2[0:i+1,1],'green')
    # #     plt.plot(corot_pos3[0:i+1,0],corot_pos3[0:i+1,1],'blue')
    # #     plt.gca().set_aspect('equal', adjustable='box')
    # #     plt.xlim(-2.0 * 10 ** 11, 5.0 * 10 ** 11)
    # #     plt.ylim(-2.0 * 10 ** 11, 5.0 * 10 ** 11)
    # #     #plt.xlim(-3*1e11, 9.8*1e11)
    # #     #plt.ylim(-3*1e11, 10*1e11)
    # #     plt.title("Position (x-y Projection)")
    # #     plt.ylabel('Position-Y (cm)')
    # #     plt.xlabel('Position-X (cm)')
    # #     #plt.legend(loc='upper left') #loc='lower left'
    # #     plt.savefig("animations/ani{0}.jpg".format(i))
    # #     im = Image.open(r"animations/ani{0}.jpg".format(i)) 
    # #     images.append(im)
    
        
        
    # # #frame = images[0]
    # # #frame.save("animations/test.gif", format="GIF", append_images=images,
    # # #           save_all=True, duration=100, loop=0)
        
  
    # #print(len(orbits_list))    
    # len_orbits_rem = len(orbits_list) - final_init_indx
    # #print(len_orbits_rem)
    
    # for i in range(0, len_orbits_rem, 10):
    #     start = i + first_init_indx
    #     stop = i + final_init_indx
    #     #print(start, stop)
    #     #plt.figure()
    #     plt.plot(corot_pos1[start:stop,0],corot_pos1[start:stop,1],'black',linewidth=5.0)#2.5)
    #     plt.plot(corot_pos2[start:stop,0],corot_pos2[start:stop,1],'green')
    #     plt.plot(corot_pos3[start:stop,0],corot_pos3[start:stop,1],'blue')
    #     plt.gca().set_aspect('equal', adjustable='box')
    #     plt.xlim(-1.0 * 10 ** 11, 5.0 * 10 ** 11)
    #     plt.ylim(-1.0 * 10 ** 11, 5.0 * 10 ** 11)
    #     #plt.xlim(-3*1e11, 9.8*1e11)
    #     #plt.ylim(-3*1e11, 10*1e11)
    #     plt.title("Position (x-y Projection)")
    #     plt.ylabel('Position-Y (cm)')
    #     plt.xlabel('Position-X (cm)')
    #     #plt.legend(loc='upper left') #loc='lower left'
    #     plt.savefig("animations/ani{0}.jpg".format(stop))
    #     plt.show()
    #     im = Image.open(r"animations/ani{0}.jpg".format(stop)) 
    #     images.append(im)
    
        
        
    # frame = images[0]
    # frame.save("animations/troj_11v0_-005L0_30rg.gif", format="GIF", append_images=images,
    #             save_all=True, duration=100, loop=0)
    
    ## end gif ##
    
    
    
    
    
    corot_sep1x = [a / r_g for a in corot_pos1[:,0]]
    corot_sep1y = [a / r_g for a in corot_pos1[:,1]]
    corot_sep2x = [a / r_g for a in corot_pos2[:,0]]
    corot_sep2y = [a / r_g for a in corot_pos2[:,1]]
    corot_sep3x = [a / r_g for a in corot_pos3[:,0]]
    corot_sep3y = [a / r_g for a in corot_pos3[:,1]]
    
    
    
    
    
    
    #plot potision (x-y projection)
    # plt.plot(corot_pos1[:,0],corot_pos1[:,1],'black', label='M1 (SMBH)', linewidth=5.0)#2.5)
    # plt.plot(corot_pos2[:,0],corot_pos2[:,1],'green', label='M2 (BH)')
    # plt.plot(corot_pos3[:,0],corot_pos3[:,1],'blue', label='M3 (BH)')
    # plt.gca().set_aspect('equal', adjustable='box')
    # #plt.xlim(-2*1e11, 6*1e11)
    # #plt.ylim(-2*1e11, 5*1e11)
    # plt.title("Position (x-y Projection)")
    # plt.ylabel('Position-Y (cm)')
    # plt.xlabel('Position-X (cm)')
    # plt.legend(loc='upper left') #loc='lower left'
    # plt.show()
    
    #plot potision (x-y projection)
    plt.plot(corot_sep1x,corot_sep1y,'black', label='M1 (SMBH)', linewidth=5.0)#2.5)
    plt.plot(corot_sep2x,corot_sep2y,'green', label='M2 (BH)')
    plt.plot(corot_sep3x,corot_sep3y,'blue', label='M3 (BH)')
    plt.gca().set_aspect('equal', adjustable='box')
    #plt.xlim(-2*1e11, 6*1e11)
    #plt.ylim(-2*1e11, 5*1e11)
    plt.title("Position (x-y Projection)")
    plt.ylabel('Position-Y (r_g)')
    plt.xlabel('Position-X (r_g)')
    plt.legend(loc='upper left') #loc='lower left'
    plt.show()
    
    
    # m_ecc, b_ecc = np.polyfit(new_time, avg_ecc_list,1)
    # #print('polyfit ecc slope:', m_ecc)
    
    # mins_ecc = argrelextrema(np.array(avg_ecc_list), np.less)
    # print(mins_ecc)
    # mins1_ind_ecc = mins_ecc[0][0]
    # mins2_ind_ecc = mins_ecc[0][-1]
    # #print(mins1_ind, mins2_ind)
    # min_change_ecc = avg_ecc_list[mins2_ind_ecc] - avg_ecc_list[mins1_ind_ecc]
    # #print(change_ecc)
    # min_change_time_ecc = time[mins2_ind_ecc] - time[mins1_ind_ecc]
    # #print(change_time)
    # min_slope_ecc = min_change_ecc / min_change_time_ecc
    # #print('min ecc slope:', min_slope_ecc)
    
    # maxs_ecc = argrelextrema(np.array(avg_ecc_list), np.greater)
    # print(maxs_ecc)
    # maxs1_ind_ecc = maxs_ecc[0][0]
    # maxs2_ind_ecc = maxs_ecc[0][-1]
    # #print(mins1_ind, mins2_ind)
    # max_change_ecc = avg_ecc_list[maxs2_ind_ecc] - avg_ecc_list[maxs1_ind_ecc]
    # #print(change_ecc)
    # max_change_time_ecc = time[maxs2_ind_ecc] - time[maxs1_ind_ecc]
    # #print(change_time)
    # max_slope_ecc = max_change_ecc / max_change_time_ecc
    # #print('max ecc slope:', max_slope_ecc)

    # ecc_slope = (min_slope_ecc + max_slope_ecc)/2
    # #print('avg ecc slope:', ecc_slope)
    
    
    
    # m_sma, b_sma = np.polyfit(new_time, avg_sma_list,1)
    # #print('polyfit sma slope:', m_sma)

    # mins_sma = argrelextrema(np.array(avg_sma_list), np.less)
    # print(mins_sma)
    # mins1_ind_sma = mins_sma[0][0]
    # mins2_ind_sma = mins_sma[0][-1]
    # #print(mins1_ind, mins2_ind)
    # min_change_sma = avg_sma_list[mins2_ind_sma] - avg_sma_list[mins1_ind_sma]
    # #print(change_ecc)
    # min_change_time_sma = time[mins2_ind_sma] - time[mins1_ind_sma]
    # #print(change_time)
    # min_slope_sma = min_change_sma / min_change_time_sma
    # #print('min sma slope:', min_slope_sma)

    # maxs_sma = argrelextrema(np.array(avg_sma_list), np.greater)
    # print(maxs_ecc)
    # maxs1_ind_sma = maxs_sma[0][0]
    # maxs2_ind_sma = maxs_sma[0][-1]
    # #print(mins1_ind, mins2_ind)
    # max_change_sma = avg_sma_list[maxs2_ind_sma] - avg_sma_list[maxs1_ind_sma]
    # #print(change_ecc)
    # max_change_time_sma = time[maxs2_ind_sma] - time[maxs1_ind_sma]
    # #print(change_time)
    # max_slope_sma = max_change_sma / max_change_time_sma
    # #print('max sma slope:', max_slope_sma)

    # sma_slope = (min_slope_sma + max_slope_sma)/2
    #print('avg sma slope:', sma_slope)

    
    #return avg_ecc, time #, m_sma, m_ecc #sma_slope, ecc_slope

    #r0 = math.sqrt(abs((diff_pos12[0][0])**2.0 + (diff_pos12[0][1])**2.0 + (diff_pos12[0][2])**2.0))
    #return r_min, r_max, avg_ecc#, R12

    #return time, sm_axis, f, gw_tot
    
    #print(avg_sma_list)
    #print(avg_ecc_list)

    
    
    
    
    # plt.figure(1)
    plt.plot(new_time, avg_rad2_ecc_list)
    #plt.plot(new_time, m_ecc*new_time + b_ecc,  label='polyfit')
    #plt.plot(time, ecc_slope*time + b_ecc, label='max/min')
    plt.title("avg rad2 ecc")
    #plt.legend()
    plt.ylabel('eccen') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    # plt.figure(1)
    plt.plot(new_time, avg_rad2_sma_list)
    #plt.plot(new_time, m_sma*new_time + b_sma,  label='polyfit')
    #plt.plot(time, sma_slope*time + b_sma, label='max/min')
    plt.title("avg rad2 sma")
    #plt.legend()
    plt.ylabel('sma') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    # plt.figure(1)
    plt.plot(new_time, avg_rad3_ecc_list)
    #plt.plot(new_time, m_ecc*new_time + b_ecc,  label='polyfit')
    #plt.plot(time, ecc_slope*time + b_ecc, label='max/min')
    plt.title("avg rad3 ecc")
    #plt.legend()
    plt.ylabel('eccen') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    # plt.figure(1)
    plt.plot(new_time, avg_rad3_sma_list)
    #plt.plot(new_time, m_sma*new_time + b_sma,  label='polyfit')
    #plt.plot(time, sma_slope*time + b_sma, label='max/min')
    plt.title("avg rad3 sma")
    #plt.legend()
    plt.ylabel('sma') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    
    # plt.figure(1)
    avg_rad23_ecc_list = [((x+y)/2.0) for x,y in zip(avg_rad2_ecc_list,avg_rad3_ecc_list)]
    
    
## lin adjustments for e=0 troj case ##
    
    # rad23_ecc_m, rad23_ecc_b = np.polyfit(new_time, avg_rad23_ecc_list, 1)
    # print('rad23_ecc slope = ', rad23_ecc_m)
    
    # rad23_ecc_lin_trend = rad23_ecc_m*new_time + rad23_ecc_b
    
    # adjusted_rad23_ecc = [a - b for a, b in zip(avg_rad23_ecc_list, rad23_ecc_lin_trend)]
    
    
    
## sin and lin adjustments for e=-0.1 troj case ##

#    def sin_test(x, a, b, c, d, m):
#        return (((a * np.sin((b * x) + c))) + d+ m*x)

    # p0_vals = [0.0035, 3.5e-5, math.pi/2, 0.23, -2e-9]# 2.5e-5
    param, param_cov = curve_fit(sin_test, new_time, avg_rad23_ecc_list) #, p0=p0_vals)
    print('rad_ecc param vals:', param)

    ans_rad = (((param[0]*(np.sin((param[1]*new_time)+param[2])))) + param[3]) + param[4]*new_time #- param[3]) #+ param[4]*new_time
    
    adjusted_rad23_ecc = avg_rad23_ecc_list - ans_rad
    
    #avg_ecc23_list = (avg_rad2_ecc_list + avg_rad3_ecc_list)/2.0
    plt.plot(new_time, avg_rad2_ecc_list, label='M2')
    plt.plot(new_time, avg_rad3_ecc_list, label='M3')
    plt.plot(new_time, avg_rad23_ecc_list, label='Average')
    #plt.plot(new_time, m_ecc*new_time + b_ecc,  label='polyfit')
    #plt.plot(time, ecc_slope*time + b_ecc, label='max/min')
    plt.title("Average Radial Eccentricity")
    plt.legend()
    plt.ylabel('eccen') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    plt.plot(new_time, avg_rad23_ecc_list, label='Average')
    plt.plot(new_time, ans_rad, label='Sin and Lin Fit')
    #plt.plot(new_time, rad23_ecc_lin_trend, label='Lin Fit')
    #plt.plot(new_time, m_ecc*new_time + b_ecc,  label='polyfit')
    #plt.plot(time, ecc_slope*time + b_ecc, label='max/min')
    plt.title("Average Radial Eccentricity Curve Fit")
    plt.legend()
    plt.ylabel('eccen') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    plt.plot(new_time, adjusted_rad23_ecc)
    plt.title("Curve Adjusted Average Radial Eccentricity")
    plt.ylabel('eccen') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    
    
    
    
    # plt.figure(1)
    avg_rad23_sma_list = [((x+y)/2.0) for x,y in zip(avg_rad2_sma_list,avg_rad3_sma_list)]
    
    rad23_sma_m, rad23_sma_b = np.polyfit(new_time, avg_rad23_sma_list, 1)
    print('rad23_sma slope = ', rad23_sma_m)
    
    rad23_sma_lin_trend = rad23_sma_m*new_time + rad23_sma_b
    
    adjusted_rad23_sma = [a - b for a, b in zip(avg_rad23_sma_list, rad23_sma_lin_trend)]
    
    # p0_vals = [0.03*1e11, 2.5e-5, math.pi/2, 0.07, -2e-11]# 2.5e-5
    # param, param_cov = curve_fit(sin_test, new_time, avg_rad23_sma_list, p0=p0_vals)
    # print('rad_sma param vals:', param)

    # ans_sma = (((param[0]*(np.sin((param[1]*new_time)+param[2])))) + param[3]) + param[4]*new_time #- param[3]) #+ param[4]*new_time
    
    # adjusted_rad23_sma = avg_rad23_sma_list - ans_sma
    
    #avg_ecc23_list = (avg_rad2_ecc_list + avg_rad3_ecc_list)/2.0
    plt.plot(new_time, avg_rad2_sma_list, label='M2')
    plt.plot(new_time, avg_rad3_sma_list, label='M3')
    plt.plot(new_time, avg_rad23_sma_list, linewidth=1.5, label='Average')
    #plt.plot(new_time, m_ecc*new_time + b_ecc,  label='polyfit')
    #plt.plot(time, ecc_slope*time + b_ecc, label='max/min')
    plt.title("Average Radial Semi-Major Axis")
    plt.legend()
    plt.ylabel('sma (cm)') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    plt.plot(new_time, avg_rad23_sma_list, label='Average')
    plt.plot(new_time, rad23_sma_lin_trend, label='Lin Fit')
    #plt.plot(new_time, ans_sma, label='Sin and Lin Fit')
    #plt.plot(new_time, m_ecc*new_time + b_ecc,  label='polyfit')
    #plt.plot(time, ecc_slope*time + b_ecc, label='max/min')
    plt.title("Average Radial Semi-Major Axis Lin Fit")
    plt.legend()
    plt.ylabel('sma (cm)') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    plt.plot(new_time, adjusted_rad23_sma)
    plt.title("Lin Adjusted Average Radial Semi-Major Axis")
    plt.ylabel('sma (cm)') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    # # plt.figure(1)
    # plt.plot(new_time, avg_phi_ecc_list)
    # #plt.plot(new_time, m_ecc*new_time + b_ecc,  label='polyfit')
    # #plt.plot(time, ecc_slope*time + b_ecc, label='max/min')
    # #plt.title("")
    # plt.title("avg phi23 ecc")
    # #plt.legend()
    # plt.ylabel('eccen_phi') #units?
    # plt.xlabel('time (sec)')
    # plt.show()
    
    # # plt.figure(1)
    # plt.plot(new_time, avg_phi_sma_list)
    # #plt.plot(new_time, m_sma*new_time + b_sma,  label='polyfit')
    # #plt.plot(time, sma_slope*time + b_sma, label='max/min')
    # #plt.title("")
    # #plt.legend()
    # plt.title("avg phi23 sma")
    # plt.ylabel('sma_phi') #units?
    # plt.xlabel('time (sec)')
    # plt.show()
    
    plt.figure(1)
    plt.plot(new_time, avg_phi2_ecc_list)
    #plt.plot(new_time, m_ecc*new_time + b_ecc,  label='polyfit')
    #plt.plot(time, ecc_slope*time + b_ecc, label='max/min')
    #plt.title("")
    #plt.legend()
    plt.title("avg phi2 ecc")
    plt.ylabel('eccen_phi') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    plt.figure(1)
    plt.plot(new_time, avg_phi3_ecc_list)
    #plt.plot(new_time, m_ecc*new_time + b_ecc,  label='polyfit')
    #plt.plot(time, ecc_slope*time + b_ecc, label='max/min')
    #plt.title("")
    #plt.legend()
    plt.title("avg phi3 ecc")
    plt.ylabel('eccen_phi') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    
    
    
    # plt.figure(1)
    #avg_ecc23_list = (avg_phi2_ecc_list + avg_phi3_ecc_list)/2.0
    avg_phi23_ecc_list = [((x+y)/2.0) for x,y in zip(avg_phi2_ecc_list,avg_phi3_ecc_list)]
    
    plt.plot(new_time, avg_phi2_ecc_list, label='M2')
    plt.plot(new_time, avg_phi3_ecc_list, label='M3')
    plt.plot(new_time, avg_phi23_ecc_list, label='Average')
    #plt.plot(new_time, m_ecc*new_time + b_ecc,  label='polyfit')
    #plt.plot(time, ecc_slope*time + b_ecc, label='max/min')
    plt.title("Average Phi Eccentricity")
    plt.legend()
    plt.ylabel('eccen') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
## lin adjustments for e=0 troj case ##
    
    # phi23_ecc_m, phi23_ecc_b = np.polyfit(new_time, avg_phi23_ecc_list, 1)
    # print('phi23_ecc slope = ', phi23_ecc_m)
    
    # phi23_ecc_lin_trend = phi23_ecc_m*new_time + phi23_ecc_b
    
    # adjusted_phi23_ecc = [a - b for a, b in zip(avg_phi23_ecc_list, phi23_ecc_lin_trend)]
    
## sin and lin adjustments for e=-0.1 troj case ##

    # p0_vals = [0.008, 3.5e-5, math.pi/2, 0.163, -1e-11] #, -6e-10] # 2.5e-5
    param, param_cov = curve_fit(sin_test, new_time, avg_phi23_ecc_list) #, p0=p0_vals)
    print('phi_ecc param vals:', param)

    ans_phi = (((param[0]*(np.sin((param[1]*new_time)+param[2])))) + param[3]) + param[4]*new_time #- param[3]) #+ param[4]*new_time
    
    adjusted_phi23_ecc = avg_phi23_ecc_list - ans_phi
    
    plt.plot(new_time, avg_phi23_ecc_list, label='Average')
    plt.plot(new_time, ans_phi, label='Sin and Lin Fit')
    #plt.plot(new_time, phi23_ecc_lin_trend, label='Lin Fit')
    #plt.plot(new_time, m_ecc*new_time + b_ecc,  label='polyfit')
    #plt.plot(time, ecc_slope*time + b_ecc, label='max/min')
    plt.title("Average Phi Eccentricity Curve Fit")
    plt.legend()
    plt.ylabel('eccen') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    plt.plot(new_time, adjusted_phi23_ecc)
    plt.title("Curve Adjusted Average Phi Eccentricity")
    plt.ylabel('eccen') #units?
    plt.xlabel('time (sec)')
    plt.show()
    
    
    
    # # # ## plot angles ##
    
    # plt.figure(1)
    # plt.plot(time, delta_phi_23)
    # #plt.plot(time, phi_m*time + phi_b)
    # plt.title("delta phi 23")
    # plt.ylabel('Phi (rad)')
    # plt.xlabel('time (s)')
    # plt.show()
    
    # # # plt.figure(1)
    # # # plt.plot(time, delta_phi20)
    # # # #plt.plot(time, phi2_m*time + phi2_b)
    # # # plt.ylabel('Phi (rad)')
    # # # plt.xlabel('time (s)')
    # # # plt.show()
    
    # # # plt.figure(1)
    # # # plt.plot(time, delta_phi30)
    # # # #plt.plot(time, phi3_m*time + phi3_b)
    # # # plt.ylabel('Phi (rad)')
    # # # plt.xlabel('time (s)')
    # # # plt.show()
    
    # plt.figure(1)
    # plt.plot(time, delta_phi2)
    # plt.plot(time, phi2_m*time + phi2_b)
    # plt.ylabel('Phi (rad)')
    # plt.xlabel('time (s)')
    # plt.title("delta phi 2")
    # plt.show()
    
    # plt.figure(1)
    # plt.plot(time, adjusted_delta_phi2)
    # #plt.plot(time, phi2_m*time + phi2_b)
    # plt.title("delta phi 2")
    # plt.ylabel('Phi (rad)')
    # plt.xlabel('time (s)')
    # plt.title("adjusted delta phi 2")
    # plt.show()
    
    # # plt.figure(1)
    # # plt.plot(time, theta2)
    # # #plt.plot(time, phi2_m*time + phi2_b)
    # # plt.title("delta rho 2")
    # # plt.ylabel('Phi (rad)')
    # # plt.xlabel('time (s)')
    # # plt.show()
    
    # plt.figure(1)
    # plt.plot(time, delta_phi3)
    # plt.plot(time, phi3_m*time + phi3_b)
    # plt.ylabel('Phi (rad)')
    # plt.xlabel('time (s)')
    # plt.title("delta phi 3")
    # plt.show()
    
    # plt.figure(1)
    # plt.plot(time, adjusted_delta_phi3)
    # #plt.plot(time, phi2_m*time + phi2_b)
    # plt.title("adjusted delta phi 3")
    # plt.ylabel('Phi (rad)')
    # plt.xlabel('time (s)')
    # plt.show()
    
    
    # # print('ecc_phi2', ecc_phi2)
    # # print('ecc_phi3', ecc_phi3)
    
    # # mins_phi = argrelextrema(np.array(delta_phi_23), np.less)
    # # first_min = mins_phi[0][0]
    # # #print(mins_phi)
    # # phi_adjust = copy.copy(delta_phi_23.tolist())
    # # temp_phi = delta_phi_23[:first_min-1]
    
    # # for i in mins_phi[0]:
    # #     #temp_phi = angle_M2_M3[:i-1]
    # #     phi_adjust = phi_adjust[:i] + [x + (2.0*math.pi) for x in phi_adjust[i:]] #phi_adjust[i:]*(2.0*math.pi)
        
    # phi2_m, phi2_b = np.polyfit(time, phi_adjust, 1)
    # plt.figure(1)
    # plt.plot(time, phi_adjust)
    # plt.plot(time, phi2_m*time + phi2_b)
    # plt.ylabel('Phi (rad)')
    # plt.xlabel('time (s)')
    # plt.show()


    # filename = 'troj_11v0_-005L0_30rg_2000orbit_2.txt' #.format(a0) #sing
    # write_file = open(filename, 'w')
    
    # write_file.write('time = {} \n'.format(time.tolist()))
    # write_file.write('new_time = {} \n'.format(new_time))
    
    # write_file.write('avg_rad2_ecc_list = {} \n'.format(avg_rad2_ecc_list))
    # write_file.write('avg_rad2_sma_list = {} \n'.format(avg_rad2_sma_list))
    # write_file.write('avg_rad3_ecc_list = {} \n'.format(avg_rad3_ecc_list))
    # write_file.write('avg_rad3_sma_list = {} \n'.format(avg_rad3_sma_list))
    # write_file.write('avg_rad23_ecc_list = {} \n'.format(avg_rad23_ecc_list))
    # write_file.write('avg_rad23_sma_list = {} \n'.format(avg_rad23_sma_list))

    # write_file.write('avg_phi_ecc_list = {} \n'.format(avg_phi_ecc_list))
    # write_file.write('avg_phi_sma_list = {} \n'.format(avg_phi_sma_list))
    # write_file.write('avg_phi2_ecc_list = {} \n'.format(avg_phi2_ecc_list))
    # write_file.write('avg_phi3_ecc_list = {} \n'.format(avg_phi3_ecc_list))
    # write_file.write('avg_phi23_ecc_list = {} \n'.format(avg_phi23_ecc_list))
    
    
    # write_file.write('angle_M1_M2 = {} \n'.format(angle_M1_M2.tolist()))
    # write_file.write('angle_M1_M3 = {} \n'.format(angle_M1_M3.tolist()))
    # write_file.write('angle_M2_M3 = {} \n'.format(angle_M2_M3.tolist()))
    # write_file.write('angle_M2 = {} \n'.format(angle_M2.tolist()))
    # write_file.write('angle_M3 = {} \n'.format(angle_M3.tolist()))
    
    
    # write_file.write('adjusted_delta_phi2 = {} \n'.format(adjusted_delta_phi2))
    # write_file.write('adjusted_delta_phi3 = {} \n'.format(adjusted_delta_phi3))
    
    # filename2 = 'troj_11v0_-005L0_30rg_2000orbit_f_gwtot_2.txt' #.format(a0) #sing
    # write_file2 = open(filename2, 'w')
    
    # write_file2.write('freq = {} \n'.format(f))
    # #write_file.write('gravity_waves = {} \n'.format(gravity_waves))
    # write_file2.write('gw_tot = {} \n'.format(gw_tot))
    # # write_file.write('lambda_array = {} \n'.format(lambda_array))
    # # write_file.write('rad_ecc_array = {} \n'.format(rad_ecc_array))
    # # write_file.write('phi_ecc_array = {} \n'.format(phi_ecc_array))
    # # write_file.write('phi2_ecc_array = {} \n'.format(phi2_ecc_array))
    # # write_file.write('phi3_ecc_array = {} \n'.format(phi3_ecc_array))
    # write_file.close()
    # write_file2.close()
    
    # np.savetxt('troj_11v0_-005L0_30rg_2000orbit_gw_2.txt', gravity_waves.reshape(len(gravity_waves),9))
    # #np.savetxt('troj_11v0_-005L0_30rg_2000orbit_gw.txt', gravity_waves[:,1])
    # #np.savetxt('troj_11v0_-005L0_30rg_2000orbit_gw.txt', gravity_waves[:,2])
    # #return r_min, r_max, avg_ecc
    # #return avg_ecc, avg_ecc_phi, avg_ecc_phi2, avg_ecc_phi3 #time
    
    # #filename3 = 'troj_11v0_-005L0_30rg_2000orbit_corot_2.txt' #.format(a0) #sing
    # #write_file3 = open(filename3, 'w')
    # #print(corot_pos1.shape)
    # np.savetxt('troj_11v0_-005L0_30rg_2000orbit_corot1_2.txt', corot_pos1)
    # np.savetxt('troj_11v0_-005L0_30rg_2000orbit_corot2_2.txt', corot_pos2)
    # np.savetxt('troj_11v0_-005L0_30rg_2000orbit_corot3_2.txt', corot_pos3)
    # # write_file3.write('corot_pos1 = {} \n'.format(corot_pos1.tolist()))
    # # write_file3.write('corot_pos2 = {} \n'.format(corot_pos2.tolist()))
    # # write_file3.write('corot_pos3 = {} \n'.format(corot_pos3.tolist()))
    # # write_file3.close()
    
    
    
    # #eccen slope (eccen_dot)
    # mins_ecc = argrelextrema(np.array(avg_rad23_ecc_list), np.less)
    # mins1e_ind = mins_ecc[0][0]
    # mins2e_ind = mins_ecc[0][-1]
    # #print(mins1_ind, mins2_ind)
    # change_ecc = avg_rad23_ecc_list[mins2e_ind] - avg_rad23_ecc_list[mins1e_ind]
    # #print(change_ecc)
    # change_timee = time[mins2e_ind] - time[mins1e_ind]
    # #print(change_time)
    # rad_eccen_dot = change_ecc / change_timee
    # print('rad_ecc_dot = ', rad_eccen_dot)
    
    # #eccen slope (eccen_dot)
    # mins_ecc_phi = argrelextrema(np.array(avg_phi23_ecc_list), np.less)
    # mins1e_ind = mins_ecc_phi[0][0]
    # mins2e_ind = mins_ecc_phi[0][-1]
    # #print(mins1_ind, mins2_ind)
    # change_ecc_phi = avg_phi23_ecc_list[mins2e_ind] - avg_phi23_ecc_list[mins1e_ind]
    # #print(change_ecc)
    # change_timee = time[mins2e_ind] - time[mins1e_ind]
    # #print(change_time)
    # phi_eccen_dot = change_ecc_phi / change_timee
    # print('phi_ecc_dot = ', phi_eccen_dot)
    
    # #sma slope (sma_dot)
    # mins_sma = argrelextrema(np.array(avg_rad23_sma_list), np.less)
    # mins1s_ind = mins_sma[0][0]
    # mins2s_ind = mins_sma[0][-1]
    # #print(mins1_ind, mins2_ind)
    # change_sma = avg_rad23_sma_list[mins2s_ind] - avg_rad23_sma_list[mins1s_ind]
    # #print(change_ecc)
    # change_times = time[mins2s_ind] - time[mins1s_ind]
    # #print(change_time)
    # sma_dot = change_sma / change_times
    # print('rad_sma_dot = ', sma_dot)
    
    
    # eccen_dot2, b1 = np.polyfit(np.array(time), np.array(avg_rad23_ecc_list),1)
    # phi_eccen_dot2, phi_b1 = np.polyfit(np.array(time), np.array(avg_phi23_ecc_list),1)
    # sma_dot2, b2 = np.polyfit(np.array(time), np.array(avg_rad23_sma_list),1)
    
    # print('slope rad_ecc_dot, phi_ecc_dot, rad_sma_dot = ', eccen_dot2, phi_eccen_dot2, sma_dot2)
    
    
    
    # avg_rad_sma_dot = sum(sma_dot)/len(sma_dot)
    # avg_rad_eccen_dot = sum(rad_eccen_dot)/len(rad_eccen_dot)
    # avg_phi_eccen_dot = sum(phi_eccen_dot)/len(phi_eccen_dot)
    
    # print('avg_rad_ecc_dot, avg_phi_ecc_dot, avg_rad,_sma_dot = ', avg_rad_eccen_dot, avg_phi_eccen_dot, avg_rad_sma_dot)

#for lambda_adjust in np.arange(0.0, 0.5, 0.01):
main_pn(30, 1.0785, 0)#1.0771) #r_min, r_max, avg_eccen, r12 =
# #print(r0, r_min, r_max)
# #print(r12)