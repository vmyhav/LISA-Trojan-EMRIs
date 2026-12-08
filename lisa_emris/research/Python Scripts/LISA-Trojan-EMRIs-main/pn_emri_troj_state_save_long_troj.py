# -*- coding: utf-8 -*-
"""
Created on Tue Dec 10 19:21:00 2024

@author: vmyhaver
"""

#imports
import time
import numpy as np
from matplotlib import pyplot as plt
import math
from scipy.integrate import solve_ivp
import pickle as pkl
from scipy.optimize import curve_fit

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
  tol = 10.0**(-9.0) #tolerance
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
    
    print(f'a0 = {a0_coeff} * r_g = {a0}')
    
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
    
    
    # TODO: skip everything above, pass the y variable (state) with the first state array populated
    # above does exactly this, populates just the initial state to run the next 200 orbits
    
    
    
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
    
   
    # # save data to pickle files
    # with open('time_troj200_tad015_30.pkl', 'wb') as f:
    #     pkl.dump(time, f)
    
    # with open('y_troj200_tad015_30.pkl', 'wb') as f:
    #     pkl.dump(y, f)
        
    # with open('dy_troj200_tad015_30.pkl', 'wb') as f:
    #     pkl.dump(dy, f)
        
    # with open('stepsizes_troj200_tad015_30.pkl', 'wb') as f:
    #     pkl.dump(stepsizes, f)
    
    # with open('n_troj200_tad015_30.pkl', 'wb') as f:
    #     pkl.dump(n, f)

    # with open('total_orbits_troj200_tad015_30.pkl', 'wb') as f:
    #     pkl.dump(total_orbits, f)
        
    # with open('orbits_list_troj200_tad015_30.pkl', 'wb') as f:
    #     pkl.dump(orbits_list, f)

    return time, y, dy, stepsizes, n, total_orbits, orbits_list

# # #declare constants
# # M_sol = 1.989e34
# # M_val = 1.989e38
# # G = 6.67408e-8 #gravitational constant -- in cgs
# # #M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
# # #M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
# # #M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
# # M1 = 0.997*M_val #3*1.989e34 #1.989e38 #1e9*1.989e33 #1.989e38
# # M2 = 0.002*M_val #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
# # M3 = 1.989e5 #0.001*M_val # M2 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
# # MASS = np.array([M1, M2, M3]) #array of the bodies masses
# # C = 3e10 #speed of light

# # constants
# start_time = time.time()

# declare constants
# M_sol = 1.989e33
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

M_sol = 1.989e33
M_scale = 20.0*M_sol
M1 = 1.0e5*M_sol
M2 = 0.5*M_scale
M3 = 0.5*M_scale
MASS = np.array([M1, M2, M3])

# ######## MASS RATIO PLOTS ############

# # total_plus_area_list = [[],[],[]]  
# # quad_plus_area_list = [[],[],[]]   
# # oct_plus_area_list = [[],[],[]]  
# # curr_plus_area_list = [[],[],[]]   

# # total_cross_area_list = [[],[],[]]   
# # quad_cross_area_list = [[],[],[]]   
# # oct_cross_area_list = [[],[],[]]   
# # curr_cross_area_list = [[],[],[]]   

# # trojan vs single emri
# # M_scale = 0.004*M_val
# # m2_coeffs = [0.5*M_scale, M_scale-1.989e4] # 0.5*M_scale, (2.0/3.0)*M_scale, (3.0/4.0)*M_scale
# # m3_coeffs = [0.5*M_scale, 1.989e4] # 0.5*M_scale, (1.0/3.0)*M_scale, (1.0/4.0)*M_scale

# M_scale = 20.0*M_sol
# m2_coeffs = [0.5*M_scale] #, #[0.5*M_scale, M_scale-1.989e4] # 0.5*M_scale, (2.0/3.0)*M_scale, (3.0/4.0)*M_scale
# m3_coeffs = [0.5*M_scale] #, #[0.5*M_scale, 1.989e4] # 0.5*M_scale, (1.0/3.0)*M_scale, (1.0/4.0)*M_scale

# # mass_ratios = []
# # index 0 = trojan, 1 = single
# adjusted_times_lists = []
# Torbs_list = []
# h_total_lists = []
# h_quad_lists = []
# h_oct_lists = []
# h_curr_lists = []
# sm_axis_lists = []
# eccen_lists = []
# phi_eccen_lists = []
    
# for i in range(len(m2_coeffs)):
    
#     # #M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
#     # #M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
#     # #M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
#     # M1 = 0.996*M_val # 1.989e38 #3*1.989e34 #1.989e38 #1e9*1.989e33 #1.989e38
#     # M2 = m2_coeffs[i]#*1.989e34 #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
#     # M3 = m3_coeffs[i]#*1.989e34 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
#     # MASS = np.array([M1, M2, M3]) #array of the bodies masses
    
#     #M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
#     #M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
#     #M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
#     M1 = 1.0e5*M_sol # 1.989e38 #3*1.989e34 #1.989e38 #1e9*1.989e33 #1.989e38
#     M2 = m2_coeffs[i]#*1.989e34 #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
#     M3 = m3_coeffs[i]#*1.989e34 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
#     MASS = np.array([M1, M2, M3]) #array of the bodies masses
    
#     r_g = (G*(M1+M2+M3))/(C**2.0)
    
    
#     # # print("\n Mass Ratio M2:M3 = ", M2/M_sol, ":", M3/M_sol)
#     # # mass_ratios.append( (M2/M_sol) / (M3/M_sol) )
    
#     # # adjusted_time, Torb, h_total, h_quad, h_oct, h_curr, sm_axis, eccentricity
#     time_array, y, dy, stepsizes, n, total_orbits, orbits_list = main_pn(30.0, 1.0785, M2, M3, 0) #0.005 #0.05)#0.01) #0.1) #0) #30*rg vo = 1.0785
#     # # , sm_axis, eccentricity
#     # sm_axis, eccentricity, phi_eccentricity = 


#     # TODO:
#     # run 200 orbits, save state at the moment of 200 orbits
#     # use as initial condition
#     # run for 9800 orbits to get to separate
#       # need to have print statements within the long run (positions and velocity)
#       # run 1000 orbits, check sma, ecc, etc are evolving --> see how stability of run looks
#         # if becomes unstable w/ this run, can try for ecc = 0.05
#       # See figure 7 for potential snapshot

# end_time = time.time()

# elapsed_time = end_time - start_time
# print(f"pn emri fund 200 orbits took {elapsed_time:.2f} seconds using tol = 10.0**(-9.0).") 


# # - run tadpole main pn w/ tolerance = 10^-8 and compare to speed of 10^-10 (might want to use 10^-10 for the long runs)
# #     - pn emri fund 100 orbits using tol = 10.0**(-8.0):
# #         -  260.82 seconds = 4.347 minutes
# #     - pn emri fund 100 orbits using tol = 10.0**(-9.0):
# #         - 594.16 seconds = 9.903 minutes
# #     - pn emri fund 100 orbits using tol = 10.0**(-10.0):
# #         - 1382.87 seconds = 23.048 minutes

# #     - Using 9.903 mins for 100 orbits:
# #         - 100 orbits gets 0.01 sep decrease —> to get from 30 -> 29 sep would take: 1 sep / 0.01 slope = run 100 orbit loop 100x to run per sep
# #         - 100 * (30-13) * 9.903 = 16835.1 minutes = 280.585 hours = 11.69 days to run whole script w/o issue w/ saving data