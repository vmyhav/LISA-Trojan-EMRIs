# -*- coding: utf-8 -*-
"""PN EMRI System"""

#imports
import numpy as np
from matplotlib import pyplot as plt
import math
from scipy.integrate import solve_ivp
import pickle as pkl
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
  flag_25PN = 1 # TODO: can turn off 2.5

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

def adaptiveRKF45(t, t_final, y, dy, h_init):
  
    # Define variables
    h = [h_init]
    tol = 10.0**(-8.0)
    num_orbits = [0]

    # RKF constant matrix
    butcherConst = [[0,0,0,0,0],
             [(1.0/4.0),0,0,0,0],
             [(3.0/32.0),(9.0/32.0),0,0,0],
             [(1932.0/2197.0),(-7200.0/2197.0),(7296.0/2197.0),0,0],
             [(439.0/216.0),(-8.0),(3680.0/513.0),(-845.0/4104.0),0],
             [(-8.0/27.0),(2.0),(-3544.0/2565.0),(1859.0/4104.0),(-11.0/40.0)]]

    def compute_k(y_prev, h_cur):
        k = [None] * 6
        for i in range(6):
            k_term = 0
            for j in range(i):
                k_term += butcherConst[i][j] * k[j]
            k[i] = dydt(y_prev + h_cur * k_term)
        return k

    def compute_dy(k, h_cur):
        dy4 = h_cur * ((25.0/216.0)*k[0] + (1408.0/2565.0)*k[2] + (2197.0/4104.0)*k[3] + (-1.0/5.0)*k[4])
        dy5 = h_cur * ((16.0/135.0)*k[0] + (6656.0/12825.0)*k[2] + (28561.0/56430.0)*k[3] + (-9.0/50.0)*k[4] + (2.0/55.0)*k[5])
        return dy4, dy5

    def compute_rel_error(dy4, dy5, y_prev):
        diff = dy5 - dy4
        rel_error = sum(
            np.linalg.norm(diff[i]) / np.linalg.norm(y_prev[i])
            for i in range(6)
        )
        return rel_error

    orbits = 0
    last_orbit_prt = -1
    sum_dp = 0.0
    last_n12 = None

    while t[-1] < t_final:
        h_cur = h[-1]
        y_prev = y[-1]

        # Clamp step size so we don't overshoot t_final
        if t[-1] + h_cur > t_final:
            h_cur = t_final - t[-1]

        # Compute k values and errors, shrinking step until within tolerance
        k = compute_k(y_prev, h_cur)
        dy4, dy5 = compute_dy(k, h_cur)
        rel_error = compute_rel_error(dy4, dy5, y_prev)

        while rel_error >= tol:
            h_cur = 0.9 * h_cur * (tol / rel_error) ** (1.0 / 5.0)
            k = compute_k(y_prev, h_cur)
            dy4, dy5 = compute_dy(k, h_cur)
            rel_error = compute_rel_error(dy4, dy5, y_prev)

        # Accept step with 5th order approximation
        dy_new = dy5
        h_next = 0.9 * h_cur * (tol / rel_error) ** (1.0 / 5.0)
        y_new = y_prev + dy_new
        t_new = t[-1] + h_cur

        # Append to lists
        dy.append(dy_new)
        y.append(y_new)
        t.append(t_new)
        h.append(h_next)

        # Incrementally update orbit count
        r12 = y_new[1] - y_new[0]
        n12 = r12 / np.linalg.norm(r12)

        if last_n12 is not None:
            delta_phi = np.arccos(np.clip(np.dot(last_n12, n12), -1.0, 1.0))
            sum_dp += delta_phi

        last_n12 = n12
        orbits = sum_dp / (2.0 * math.pi)

        # Print every 100 orbits
        next_orbit_prt = math.floor(orbits / 100)
        if next_orbit_prt > last_orbit_prt:
            last_orbit_prt = next_orbit_prt
            print(f'Orbits: {orbits:.2f} | Time: {t_new:.4e}')
        num_orbits.append(orbits)

    return t, y, dy, h, len(y) - 1, orbits, num_orbits

def adaptiveRKF45_orbits(t, t_final, y, dy, h_init, target_orbits):
  
    # Define variables
    h = [h_init]
    tol = 10.0**(-8.0)
    num_orbits = [0]

    # RKF constant matrix
    butcherConst = [[0,0,0,0,0],
             [(1.0/4.0),0,0,0,0],
             [(3.0/32.0),(9.0/32.0),0,0,0],
             [(1932.0/2197.0),(-7200.0/2197.0),(7296.0/2197.0),0,0],
             [(439.0/216.0),(-8.0),(3680.0/513.0),(-845.0/4104.0),0],
             [(-8.0/27.0),(2.0),(-3544.0/2565.0),(1859.0/4104.0),(-11.0/40.0)]]

    def compute_k(y_prev, h_cur):
        k = [None] * 6
        for i in range(6):
            k_term = 0
            for j in range(i):
                k_term += butcherConst[i][j] * k[j]
            k[i] = dydt(y_prev + h_cur * k_term)
        return k

    def compute_dy(k, h_cur):
        dy4 = h_cur * ((25.0/216.0)*k[0] + (1408.0/2565.0)*k[2] + (2197.0/4104.0)*k[3] + (-1.0/5.0)*k[4])
        dy5 = h_cur * ((16.0/135.0)*k[0] + (6656.0/12825.0)*k[2] + (28561.0/56430.0)*k[3] + (-9.0/50.0)*k[4] + (2.0/55.0)*k[5])
        return dy4, dy5

    def compute_rel_error(dy4, dy5, y_prev):
        diff = dy5 - dy4
        rel_error = sum(
            np.linalg.norm(diff[i]) / np.linalg.norm(y_prev[i])
            for i in range(6)
        )
        return rel_error

    orbits = 0
    last_orbit_prt = -1
    sum_dp = 0.0
    last_n12 = None  # track previous n12 vector

    while orbits < target_orbits:
        h_cur = h[-1]
        y_prev = y[-1]

        # Compute k values and errors, shrinking step until within tolerance
        k = compute_k(y_prev, h_cur)
        dy4, dy5 = compute_dy(k, h_cur)
        rel_error = compute_rel_error(dy4, dy5, y_prev)

        while rel_error >= tol:
            h_cur = 0.9 * h_cur * (tol / rel_error) ** (1.0 / 5.0)
            k = compute_k(y_prev, h_cur)
            dy4, dy5 = compute_dy(k, h_cur)
            rel_error = compute_rel_error(dy4, dy5, y_prev)

        # Accept step with 5th order approximation
        dy_new = dy5
        h_next = 0.9 * h_cur * (tol / rel_error) ** (1.0 / 5.0)
        y_new = y_prev + dy_new
        t_new = t[-1] + h_next

        # Append to lists
        dy.append(dy_new)
        y.append(y_new)
        t.append(t_new)
        h.append(h_next)

        # # Compute orbits
        # it = len(y)
        # position = np.array([[y[idx][0], y[idx][1], y[idx][2]] for idx in range(it)])

        # r12_vec = position[:, 1] - position[:, 0]
        # norms = np.linalg.norm(r12_vec, axis=1, keepdims=True)
        # n12_vec = r12_vec / norms

        # delta_phi = np.array([
        #     np.arccos(np.clip(np.dot(n12_vec[i-1], n12_vec[i]), -1.0, 1.0))
        #     for i in range(it)
        # ])
        # orbits = delta_phi.sum() / (2.0 * math.pi)

        # Incrementally update orbit count
        r12 = y_new[1] - y_new[0]
        n12 = r12 / np.linalg.norm(r12)

        if last_n12 is not None:
            delta_phi = np.arccos(np.clip(np.dot(last_n12, n12), -1.0, 1.0))
            sum_dp += delta_phi
        
        last_n12 = n12
        orbits = sum_dp / (2.0 * math.pi)

        next_orbit_prt = math.floor(orbits / 50)
        if next_orbit_prt > last_orbit_prt:
            last_orbit_prt = next_orbit_prt
            print('number of orbits:', orbits)
        num_orbits.append(orbits)

    return t, y, dy, h, len(y) - 1, orbits, num_orbits

# #RKF45 adaptive step size method -- using numerical textbook
# #@profile
# def adaptiveRKF45(t, t_final, y, dy, n, h_init, target_orbits):
  
#   #define variables
#   h = np.zeros(n+1) #stepsize
#   h[0] = h_init #initial stepsize
#   tol = 10.0**(-8.0) #tolerance
#   dy4 = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #RKF4
#   dy5 = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #RKF5
#   diff45 = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #difference between RKF 4 and 5
#   error_terms = np.array([np.zeros(6)]*(n+1)) #error array
#   rel_error = np.zeros(n+1) #relative error
#   num_orbits = [0]#np.zeros(n+1)
#   #RKF constant matrix
#   butcherConst = [[0,0,0,0,0],
#            [(1.0/4.0),0,0,0,0],
#            [(3.0/32.0),(9.0/32.0),0,0,0],
#            [(1932.0/2197.0),(-7200.0/2197.0),(7296.0/2197.0),0,0],
#            [(439.0/216.0),(-8.0),(3680.0/513.0),(-845.0/4104.0),0],
#            [(-8.0/27.0),(2.0),(-3544.0/2565.0),(1859.0/4104.0),(-11.0/40.0)]]
  
  
#   #for loop through RKF45 timesteps
# #  write_disp = 0
#   it = 1
#   t_temp = 0
#   #for it in range(1, n+1): #read_size (replaces 1 if reading in file first)
#   orbits = 0
#   last_orbit_prt = -1
#   while orbits < target_orbits:
#   #while t_temp < t_final:
#     orbits = 0
#     k = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*6)
# #    trunc_term = 0
#     #update runge kutta fehlberg iterates
#     for i in range(6):
#       k_term = 0
#       for j in range(i): #j in range 0 to i
#         k_term += butcherConst[i][j]*k[j]
#       k[i] = dydt(y[it-1] + h[it-1]*k_term)

#     #update dy4, dy5, and errors (truncation and relative)
#     #fourth order accuracy
#     dy4[it] = h[it-1]*((25.0/216.0)*k[0] + (0.0)*k[1] + (1408.0/2565.0)*k[2] + (2197.0/4104.0)*k[3] + (-1.0/5.0)*k[4] + (0.0)*k[5])
#     #fifth order accuracy
#     dy5[it] = h[it-1]*((16.0/135.0)*k[0] + (0.0)*k[1] + (6656.0/12825.0)*k[2] + (28561.0/56430.0)*k[3] + (-9.0/50.0)*k[4] + (2.0/55.0)*k[5])

#     #calculate error
#     diff45[it] = dy5[it] - dy4[it]
#     for i in range(6):
#       error_terms[it][i] = np.linalg.norm(diff45[it][i])/np.linalg.norm(y[it-1][i])
#     rel_error[it] = error_terms[it][0]+error_terms[it][1]+error_terms[it][2]+error_terms[it][3]+error_terms[it][4]+error_terms[it][5]

#     #run relative error test
#     while rel_error[it] >= tol:
#       #set new timestep value and rerun current step
#       h_new = 0.9*h[it-1]*(tol/rel_error[it])**(1.0/5.0)
#       h[it-1] = h_new
#       k = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*6)
#       for i in range(6):
#         k_term = 0
#         for j in range(i):
#           k_term += butcherConst[i][j]*k[j]
#         k[i] = dydt(y[it-1] + h[it-1]*k_term)

#       #update t, y, and dydt
#       #fourth order accuracy
#       dy4[it] = h[it-1]*((25.0/216.0)*k[0] + (0.0)*k[1] + (1408.0/2565.0)*k[2] + (2197.0/4104.0)*k[3] + (-1.0/5.0)*k[4] + (0.0)*k[5])
#       #fifth order accuracy
#       dy5[it] = h[it-1]*((16.0/135.0)*k[0] + (0.0)*k[1] + (6656.0/12825.0)*k[2] + (28561.0/56430.0)*k[3] + (-9.0/50.0)*k[4] + (2.0/55.0)*k[5])

#       #calculate error
#       diff45[it] = dy5[it] - dy4[it]
#       for i in range(6):
#         error_terms[it][i] = np.linalg.norm(diff45[it][i])/np.linalg.norm(y[it-1][i])
#       rel_error[it] = error_terms[it][0]+error_terms[it][1]+error_terms[it][2]+error_terms[it][3]+error_terms[it][4]+error_terms[it][5]

#     #if statement to test error with tolerance (relative error test)
#     #if pass test, set new step size and move on to next iterate
#     if rel_error[it] < tol:
#       #set dy with 5th order approximation
#       dy[it] = dy5[it]
#       #set new step size for next iterate
#       h_new = 0.9*h[it-1]*(tol/rel_error[it])**(1.0/5.0)
#       h[it] = h_new
#       #set state and time for iterate
#       y[it] = y[it-1] + dy[it]
#       t[it] = t[it-1] + h[it]
      
#       t_temp = t[it]
#       it += 1
      
#     #initialize state arrays
#     position = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3)])]*(it))
      
#     for idx in range(it):
#       #separate position and momentum arrays
#       #note: index of each position and momentum 0,1,2 = x,y,z cartesian coordinates
#       #position of body 1,2,3
#       position[idx] = np.array([y[idx][0].transpose(), y[idx][1].transpose(), y[idx][2].transpose()])
      
#     r12_vec = np.array([np.zeros(3)]*(it))
#     n12_vec = np.array([np.zeros(3)]*(it))
#     #noramlize pos vect between body 1 and 2
#     for i in range(it):
#         r12_vec[i] = (position[i][1] - position[i][0])
#         n12_vec[i] = r12_vec[i] / np.linalg.norm(r12_vec[i]) #/r
        
#     #calc number of orbits
#     delta_phi = np.zeros(it)
#     sum_dp = 0
#     for i in range(it):
#         #calc delta phi
#         delta_phi[i] = np.arccos(np.dot(n12_vec[i-1], n12_vec[i]))
#         #calc sum of phis
#         sum_dp += delta_phi[i]
#     #calc num of orbits
#     orbits = sum_dp / (2.0*math.pi)
#     next_orbit_prt = math.floor(orbits / 100)
#     if next_orbit_prt > last_orbit_prt:
#       last_orbit_prt = next_orbit_prt
#       print('number of orbits:', orbits)
#     num_orbits.append(orbits)
#     #print(orbits)
      
#   #print(t)
#   n_new = 1
#   for it in range(1,n+1):
#       if t[it] != 0:
#           n_new += 1
#   #n_new += 1
#   t = t[:n_new]
#   y = y[:n_new]
#   dy = dy[:n_new]
#   h = h[:n_new]
#   #num_orbits[:n_new]
  
#   #print(orbits, num_orbits)
  
#   n_new -= 1
          
#   return t, y, dy, h, n_new, orbits, num_orbits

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
  solution = solve_ivp(ode, [times[0], times[-1]], ode0, events=eventZero, max_step=0.5) #, t_eval=times) #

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
    
    r12 = np.zeros(n+1)
    r13 = np.zeros(n+1)
    r23 = np.zeros(n+1)
    R_out = np.zeros(n+1)
    #p1_r = np.zeros(n+1)
    #p2_r = np.zeros(n+1)
    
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
    
      r12[i] = math.sqrt(abs(R_sq_12[i]))
      r13[i] = math.sqrt(abs(R_sq_13[i]))
      r23[i] = math.sqrt(abs(R_sq_23[i]))
      R_out[i] = math.sqrt(abs(R_sq_out[i]))
      
      # r2_max_array = [] 
      # r2_min_array = []
      # avg_rad2_ecc_array = []
      # avg_rad2_sma_array = []
    
      # # r3_max_array = [] 
      # # r3_min_array = []
      # # avg_rad3_ecc_array = []
      # # avg_rad3_sma_array = []
    
      # # phi_max_array = [] 
      # # phi_min_array = []
      # # avg_phi_ecc_array = []
      # # avg_phi_sma_array = []
    
      # # phi2_max_array = [] 
      # # phi2_min_array = []
      # # avg_phi2_ecc_array = []
      # # #avg_phi2_sma_array = []
    
      # # phi3_max_array = [] 
      # # phi3_min_array = []
      # # avg_phi3_ecc_array = []
      # # #avg_phi3_sma_array = []
    
      # new_time = []
           
      # #orbits_list = orbits_array.tolist()
      # #orbits_int_list = [int(o) for o in orbits_list]
    
      # # angle_M2_M3 = np.zeros(n+1) #[0] * (n+1)
      # # total_angle_M2_M3 = 0
      # # for i in range(n+1):
      # #   dot_product = np.dot(pos[i][1], pos[i][2])
      # #   cos_angle = dot_product / (np.linalg.norm(pos[i][1]) * np.linalg.norm(pos[i][2]))
      # #   temp_angle = np.arccos(cos_angle)
      # #   angle_M2_M3[i] = temp_angle
    
      # # angle_M1_M2 = np.zeros(n+1) #[0] * (n+1)
      # # total_angle_M1_M2 = 0
      # # for i in range(n+1):
      # #  dot_product = np.dot(pos[i][0], pos[i][1])
      # #  cos_angle = dot_product / (np.linalg.norm(pos[i][0]) * np.linalg.norm(pos[i][1]))
      # #  temp_angle = np.arccos(cos_angle)
      # #  angle_M1_M2[i] = temp_angle
      
      # # angle_M1_M3 = np.zeros(n+1) #[0] * (n+1)
      # # total_angle_M1_M3 = 0
      # # for i in range(n+1):
      # #  dot_product = np.dot(pos[i][0], pos[i][2])
      # #  cos_angle = dot_product / (np.linalg.norm(pos[i][0]) * np.linalg.norm(pos[i][2]))
      # #  temp_angle = np.arccos(cos_angle)
      # #  angle_M1_M3[i] = temp_angle
      
      # # angle_M2 = np.zeros(n+1) #[0] * (n+1)
      # # total_angle_M1_M2 = 0
      # # for i in range(1,n+1):
      # #    dot_product = np.dot(pos[i][1], pos[i-1][1])
      # #    cos_angle = dot_product / (np.linalg.norm(pos[i][1]) * np.linalg.norm(pos[i-1][1]))
      # #    temp_angle = np.arccos(cos_angle)
      # #    angle_M2[i] = temp_angle
    
      # # angle_M3 = np.zeros(n+1) #[0] * (n+1)
      # # total_angle_M1_M3 = 0
      # # for i in range(1,n+1):
      # #    dot_product = np.dot(pos[i][2], pos[i-1][2])
      # #    cos_angle = dot_product / (np.linalg.norm(pos[i][2]) * np.linalg.norm(pos[i-1][2]))
      # #    temp_angle = np.arccos(cos_angle)
      # #    angle_M3[i] = temp_angle
    
    
      # # delta_phi2 = np.arctan2(corot2[:,1],corot2[:,0]) #pos[:,1,1],pos[:,1,0])
      # # delta_phi3 = np.arctan2(corot3[:,1],corot3[:,0])
      
    
      # # phi2_m, phi2_b = np.polyfit(time, delta_phi2, 1)
      # # phi3_m, phi3_b = np.polyfit(time, delta_phi3, 1)
    
      # # phi2_lin_trend = phi2_m*time + phi2_b
      # # phi3_lin_trend = phi3_m*time + phi3_b
    
      # # adjusted_delta_phi2 = [math.sin(a - b) for a, b in zip(delta_phi2, phi2_lin_trend)]
      # # adjusted_delta_phi3 = [math.sin(a - b) for a, b in zip(delta_phi3, phi3_lin_trend)]
    
      # o_limit = 1
      # r12_temp = []
      # # r13_temp = []
      # # phi_temp = []
      # # phi2_temp = []
      # # phi3_temp = []
      # while o_limit <= int(max_orbit):
      #    for o in orbits_list:
      #        if o_limit - o <= 0.5 and o_limit - o >= 0:
      #       #  if o_limit - int(o) <= 5 and o_limit - int(o) >= 0:
      #            r12_temp.append(R12[orbits_list.index(o)])
      #            # r13_temp.append(R13[orbits_list.index(o)])
      #            # phi_temp.append(angle_M2_M3[orbits_list.index(o)])
      #            # phi2_temp.append(adjusted_delta_phi2[orbits_list.index(o)])
      #            # phi3_temp.append(adjusted_delta_phi3[orbits_list.index(o)])
      #            #final_orbit_index = orbits_list.index(o)
      #    final_orbit_index = (R12.tolist()).index(r12_temp[-1])
      #    #print(R12.tolist().index(r12_temp[0]), R12.tolist().index(r12_temp[-1]))
      #    new_time.append(time[final_orbit_index])
      #    temp_r2_max = max(r12_temp)
      #    temp_r2_min = min(r12_temp)
         
         
        #  r12_temp = R12[i-200:i]
        
        
      #    # temp_r3_max = max(r13_temp)
      #    # temp_r3_min = min(r13_temp)
      #    # temp_phi_max = max(phi_temp)
      #    # temp_phi_min = min(phi_temp)
      #    # temp_phi2_max = max(phi2_temp)
      #    # temp_phi2_min = min(phi2_temp)
      #    # temp_phi3_max = max(phi3_temp)
      #    # temp_phi3_min = min(phi3_temp)
      #    # r2_max_array.append(temp_r2_max)
      #    # r2_min_array.append(temp_r2_min)
      #    # r3_max_array.append(temp_r3_max)
      #    # r3_min_array.append(temp_r3_min)
      #    # phi_max_array.append(temp_phi_max)
      #    # phi_min_array.append(temp_phi_min)
      #    # phi2_max_array.append(temp_phi2_max)
      #    # phi2_min_array.append(temp_phi2_min)
      #    # phi3_max_array.append(temp_phi3_max)
      #    # phi3_min_array.append(temp_phi3_min)
        
      # avg_rad2_sma_array.append((temp_r2_max + temp_r2_min)/2.0)
        #  avg_rad2_ecc_array.append((temp_r2_max - temp_r2_min)/(temp_r2_max + temp_r2_min))
        
      #    # avg_rad3_sma_array.append((temp_r3_max + temp_r3_min)/2.0)
      #    # avg_rad3_ecc_array.append((temp_r3_max - temp_r3_min)/(temp_r3_max + temp_r3_min))
        
      #    # avg_phi_sma_array.append((temp_phi_max + temp_phi_min)/2.0)
      #    # avg_phi_ecc_array.append((temp_phi_max - temp_phi_min)/(temp_phi_max + temp_phi_min))
        
      #    # avg_phi2_ecc_array.append((temp_phi2_max - temp_phi2_min)/(2.0*math.pi))
      #    # avg_phi3_ecc_array.append((temp_phi3_max - temp_phi3_min)/(2.0*math.pi))
      #    #avg_phi2_ecc_array.append((temp_phi2_max - temp_phi2_min)/(temp_phi2_max + temp_phi2_min))
      #    #avg_phi3_ecc_array.append((temp_phi3_max - temp_phi3_min)/(temp_phi3_max + temp_phi3_min))
        
      #    o_limit += 1
      #    r12_temp = []
      #    # r13_temp = []
      #    # phi_temp = []
      #    # phi2_temp = []
      #    # phi3_temp = []
      #    #final_orbit_index = 0
        
    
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
    # sma_init = (160.0*G*(MASS[0]+MASS[1]+MASS[2]))/(C**2.0) #160 #2.7888*1e7 #
    # ecc_init = 0.1 #0.1 #0.5
    # # sma_init = sm_axis[0] 
    # # ecc_init = eccentricity[0]
    # # call integrate function to calculate semi-major axis and eccentricity
    # sma_evol, ecc_evol, int_time = integrate(time, n, sma_init, ecc_init)
    
    # # shift time of integration by difference between sim and integrate results
    # int_time = int_time - (int_time[-1] - time[-1]) #0.08650597666
    
    # # initial semi-major axis and eccentricity using average orbital initial conditions
    # sma_init2 = avg_in_sm_axis
    # ecc_init2 = avg_in_eccen 
    # # call integrate function to calculate semi-major axis and eccentricity
    # sma_evol2, ecc_evol2, int_time2 = integrate(time, n, sma_init2, ecc_init2)
    
    # avg_rad2_sma_array, avg_rad2_ecc_array
    return sm_axis, eccentricity, circularity, inclination_in, inclination_out, rel_inclination, r12, r13, r23  #, avg_rad2_sma_array, avg_rad2_ecc_array # avg_rad3_sma_array, avg_rad3_ecc_array, avg_phi_sma_array, avg_phi_ecc_array, avg_phi2_ecc_array, avg_phi3_ecc_array, avg_sm_axis, avg_eccen, avg_ecc_phi, avg_ecc_phi2, avg_ecc_phi3, circularity, inclination_in, inclination_out, rel_inclination, R12, R13, R23, r_min12, r_max12, new_time, angle_M1_M2, angle_M1_M3, angle_M2_M3, angle_M2, angle_M3 #, int_time, int_time2, sma_evol, ecc_evol, sma_evol2, ecc_evol2, R_sq, V_sq, R_Rdot, sqrt_R_sq, sqrt_R_sq_out

def main_pn(a0_coeff, v0_coeff, m1_coeff, m2_coeff, m3_coeff, lambda_coeff):
    #declare constants
    G = 6.67408e-8 #gravitational constant -- in cgs
    #M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
    #M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
    #M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
    M1 = m1_coeff #0.996*M_val #1.989e38 #1e9*1.989e33 #1.989e38
    M2 = m2_coeff #0.002*M_val # m2_coeff #*1.989e34 #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
    M3 = m3_coeff #1.989e5 #0.001*M_val # 1.989e5 # m3_coeff #*1.989e34 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
    M_IN = M1 + M2
    M_TOT = M_IN+M3
    MASS = np.array([M1, M2, M3]) #array of the bodies masses
    C = 3e10 #speed of light

    #declare time variables
    t_0 = 0
    # t_g = (G*(MASS[0]+MASS[1]+MASS[2]))/(C**3.0)
    # 5e7 years = 50,000,000 years = 1.5768e15 sec
    # 2.2e8 years = 6.938e16 sec
    t_final = 1.6e15 # 1.5768e15 # sec #5e5 #3e3 #5e5 #2.5e3 #5e5 #1.55e4 #1e5 #5 #3.75e4 #5.0*1e6 #5.0*1e5 #5.0*1e6 #2.0*1e2
    timestep = 0.5*3.6e3 #0.25 #25.0*t_g
    # target_orbits = 70000.1 #23.6 #600.0 #10.0 #750.0
    
    #declare state variables
    # n = 100000*int((t_final - t_0) / timestep) #number of total steps
    # t = np.zeros(n+1) #time array
    # y = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #position/momentum of all bodies
    # dy = np.array([np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])]*(n+1)) #deriv pos/momentum of all bodies

    # n = 100000*int((t_final - t_0) / timestep) #number of total steps
    t = [0.0] #time array
    y0 = np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)]) #position/momentum of all bodies
    #dy0 = np.array([np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)]) #deriv pos/momentum of all bodies
    
    #calculate initial inner binary sm_axis, eccen, and radius
    r_g = (G*(MASS[0]+MASS[1]+MASS[2]))/(C**2.0)
    a0_in = 0.44*3.086*1e18 # 160.0*r_g #100.0*r_g #85.0 and above: times surpass t_final (had to adjust integrate to use times[-1] as t_final)
    e0_in = 0.0
    r0_in = a0_in*(1.0+e0_in) # apocenter
    # r_g = (G*(M1+M2+M3))/(C**2.0) #r_g different than sw
    # a0 = a0_coeff*r_g #1.56e13 #50.0*r_g #a0_coeff*r_g #1.56e13 #a0_coeff*r_g #150 #1.56e13 #50
    
    P0 = math.sqrt((a0_in**3.0)*(4.0 * math.pi**2.0)/ (G * (M1 + M2 + M3)))
    v0 = v0_coeff*(2.0*math.pi*a0_in)/P0 #2.917e9 #1.055* #v0_coeff*
    
    #display initial radius in
    print('r0_in', r0_in)
    
    # calculate initial outer orbit sm_axis, eccen, and radius
    a0_out = 4.43*3.086*1e18
    e0_out = 0.5
    r0_out = a0_out*(1.0+e0_out)
    
    # display initial radius out
    print('r0_out', r0_out)
    
    # r1_0 = (M2/(M1+M2))*r0_in
    # r2_0 = (M1/(M1+M2))*r0_in
    # r3_0 = ((M1+M2)/(M1+M2+M3))*r0_out

    # x1_0 = np.array([-r1_0, 0, 0])
    # x2_0 = np.array([r2_0, 0, 0])
    # x3_0 = np.array([r3_0, 0, 0])

    # # calculate radius of center of mass
    # r_cm_0 = (x1_0*M1 + x2_0*M2 + x3_0*M3)/(M1+M2+M3)

    # x1_0 -= r_cm_0
    # x2_0 -= r_cm_0
    # x3_0 -= r_cm_0
    

    # OPTION 2:
    # calculate radius of center of mass
    # r_cm_0 = M3/(M1+M2+M3)*r0_out
    
    # 3 body -- initial positions
    #adjust initial positions to center of mass
    # x1_0 = np.array([r1_0-r_cm_0, 0, 0])
    # x2_0 = np.array([-r2_0-r_cm_0, 0, 0])
    # x3_0 = np.array([r3_0, 0, 0])
    x1_0 = np.array([-a0_in*(1+e0_in)*(M2/M_IN), 0, 0])
    x2_0 = np.array([a0_in*(1+e0_in)*(M1/M_IN), 0, 0])
    x3_0 = np.array([a0_out*(1+e0_out)*(M_IN/M_TOT), 0, 0])
    x1_0 = x1_0-x3_0*(M3/M_IN)
    x2_0 = x2_0-x3_0*(M3/M_IN)
    # # x1_0 = np.array([0,0,0])
    # # x2_0 = np.array([(a2_0) * math.cos(lambda2), (a2_0) * math.sin(lambda2), 0]) #(cm) ###np.array([6.9e12,0,0]) #mercury initial position.
    # # x3_0 = np.array([(a3_0) * math.cos(lambda3), (a3_0) * math.sin(lambda3), 0]) ###np.array([8.19e13,0,0]) #jupiter initial position.
    # # x1_0 = -(x2_0*M2 + x3_0*M3)/M1

    x_cm_0 = (x1_0*M1 + x2_0*M2 + x3_0*M3)/(M1+M2+M3)

    #set new center mass adjusted positions as state variables
    y0[0] = x1_0 - x_cm_0
    y0[1] = x2_0 - x_cm_0
    y0[2] = x3_0 - x_cm_0
    
    #calculate center of mass pos to confirm = 0
    # center_mass_pos = (MASS[0]*x1_0 + MASS[1]*x2_0 + MASS[2]*x3_0)/(MASS[0]+MASS[1]+MASS[2])
    #print('center of mass pos:', center_mass_pos)

    # P0 = math.sqrt((a0**3.0)*(4.0 * math.pi**2.0)/ (G * (M1 + M2 + M3)))
    # v0 = v0_coeff*(2.0*math.pi*a0)/P0 #2.917e9 #1.055* #v0_coeff*
    
    
    # 3 body -- initial velocity/momentum
    # Then subtract the center of mass velocity
    # 3 velocity will be a 1+2 body object (using same eqns below here commented out)
    # r_g = (G*(M1+M2+M3))/(C**2.0) #r_g different than sw
    # a0 = a0_coeff*r_g #1.56e13 #50.0*r_g #a0_coeff*r_g #1.56e13 #a0_coeff*r_g #150 #1.56e13 #50
    
    # print('a0 = ', a0)
    
    # P0 = math.sqrt((a0**3.0)*(4.0 * math.pi**2.0)/ (G * (M1 + M2 + M3))) # Kepler's law
    # v0 = v0_coeff*(2.0*math.pi*a0)/P0 #2.917e9 #1.055* #v0_coeff*

    # v0 = v0 * (math.sqrt((1 - ecc_target) / (1 + ecc_target)))

    # v1_0 = (np.sqrt((1-e0_in)/(1+e0_in)))*(M2/(M1+M2))*math.sqrt((G*(M1+M2))/(a0_in)) #multiply by some constant -- changing 1.0 #1.0004* for e0=0 #0.45* #0.33*
    # v2_0 = (M1/M2)*(v1_0)
    # v3_0 = (np.sqrt((1-e0_out)/(1+e0_out)))*((M1+M2)/(M1+M2+M3))*math.sqrt((G*(M1+M2+M3))/(a0_out)) #multiply by some constant -- changing 1.0 #0.709* #0.577* # TODO: is this the correct "fudge" factor?
    
    ##calculate velocity of center of mass
    # v_cm_0 = (M3/(M1+M2))*v3_0
    
    #set initial inclination (80 degrees total, 40 each direc)
    i0 = 80.0 * (math.pi/180.0)

    # # use this after account for the center of mass velocity
    # vel1_0 = np.array([0, -v1_0, 0]) ## introduce inclination y coord: *cos(80 degrees), z coord: *sin(80 degrees) -- do to all velocities??
    # vel2_0 = np.array([0, v2_0, 0]) 
    # vel3_0 = np.array([0, (v3_0)*math.cos(i0), (v3_0)*math.sin(i0)])

    # vel1_0 = vel1_0 - vel3_0 * (M3 / (M1 + M2))
    # vel2_0 = vel2_0 - vel3_0 * (M3 / (M1 + M2))

    # # then recenter center of mass again for velocities
    # v_cm_0 = (vel1_0*M1 + vel2_0*M2 + vel3_0*M3)/(M1+M2+M3)
    # v_cm_0 = (M3/(M1+M2))*v3_0
    
    #adjust initial velocities to center of mass
    # vel1_0 = np.array([0, (v1_0 - v_cm_0)*math.cos(i0), (-v1_0 - v_cm_0)*math.sin(i0)]) ## introduce inclination y coord: *cos(80 degrees), z coord: *sin(80 degrees) -- do to all velocities??
    # vel2_0 = np.array([0, (-v2_0 - v_cm_0)*math.cos(i0), (v2_0 - v_cm_0)*math.sin(i0)]) 
    # vel3_0 = np.array([0, v3_0*math.cos(i0), v3_0*math.sin(i0)])

    vel1_0 = np.array([0, -np.sqrt(M_IN*G*(2./(a0_in*(1.+e0_in))-1./a0_in))*(M2/M_IN), 0])
    vel2_0 = np.array([0, np.sqrt(M_IN*G*(2./(a0_in*(1.+e0_in))-1./a0_in))*(M1/M_IN), 0])
    vel3_0 = np.array([0, np.sqrt(M_TOT*G*(2./(a0_out*(1.+e0_out))-1./a0_out))*(M_IN/M_TOT)*np.cos(i0), np.sqrt(M_TOT*G*(2./(a0_out*(1.+e0_out))-1./a0_out))*(M_IN/M_TOT)*np.sin(i0)])

    vel1_0 = vel1_0-vel3_0*(M3/M_IN)
    vel2_0 = vel2_0-vel3_0*(M3/M_IN)

    v_cm_0 = (vel1_0*M1 + vel2_0*M2 + vel3_0*M3)/(M1+M2+M3)

    vel1_0 -= v_cm_0
    vel2_0 -= v_cm_0
    vel3_0 -= v_cm_0

    y0[3] = vel1_0*MASS[0]
    y0[4] = vel2_0*MASS[1]
    y0[5] = vel3_0*MASS[2]

    # p1_0 = np.array([0, vel1_0, 0])
    # p2_0 = np.array([0, -vel2_0, 0])
    # p3_0 = np.array([0, vel3_0, 0])
    
    # p1_0 = np.array([0, (v1_0 - v_cm_0), 0])
    # p2_0 = np.array([0, (-v2_0 - v_cm_0), 0])
    # p3_0 = np.array([0, v3_0, 0])
    
    
    
    #use lambda 2 and 3 here as well
    
    # vel1_0 = np.array([0,0,0]) #np.array([0, -1.307e3, 0]) #cm/s #2.9979245800 (3e10)
    # vel2_0 = np.array([-(v0) * math.sin(lambda20), (v0) * math.cos(lambda20), 0])
    # vel3_0 = np.array([-(v0) * math.sin(lambda30), (v0) * math.cos(lambda30), 0])
    # #(v1_0*M1 + v2_0*M2 + v3_0*M3)/(M1+M2+M3) = cm_velocity (want = 0, set v1_0 = (-v2_0*M2 - v3_0*M3)/M1)
    # #same as position
    # vel1_0 = -(vel2_0*MASS[1] + vel3_0*MASS[2])/MASS[0]
    
    #calculate center of mass vel to confirm = 0
    # center_mass_vel = (MASS[0]*vel1_0 + MASS[1]*vel2_0 + MASS[2]*vel3_0)/(MASS[0]+MASS[1]+MASS[2])
    #print('center of mass vel:', center_mass_vel)
    
    #convert velocity to momentum
    #set new adjusted momentum as state variables
    # y[0][3] = vel1_0*MASS[0]
    # y[0][4] = vel2_0*MASS[1]
    # y[0][5] = vel3_0*MASS[2]
    # y[0][3] = vel1_0*MASS[0]
    # y[0][4] = vel2_0*MASS[1]
    # y[0][5] = vel3_0*MASS[2]

    y  = [y0]
    dy = [np.zeros_like(y0)]
    
    #call adaptive runge-kutta-fehlburg order 4/5 embedded pair method to calculate pos and momentum at each time step
    # time, y, dy, stepsizes, n, total_orbits, orbits_list = adaptiveRKF45(t, t_final, y, dy, timestep, target_orbits)
    time, y, dy, stepsizes, n, total_orbits, orbits_list = adaptiveRKF45(t, t_final, y, dy, timestep)

    # with open('time_pm_3000.pkl', 'wb') as f:
    #   pkl.dump(time, f)
    # with open('y_pm_3000.pkl', 'wb') as f:
    #   pkl.dump(y, f)
    # with open('dy_pm_3000.pkl', 'wb') as f:
    #   pkl.dump(dy, f)
    # with open('n_pm_3000.pkl', 'wb') as f:
    #   pkl.dump(n, f)
    # with open('total_orbits_pm_3000.pkl', 'wb') as f:
    #   pkl.dump(total_orbits, f)
    # with open('orbits_list_pm_3000.pkl', 'wb') as f:
    #   pkl.dump(orbits_list, f)
    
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

              # TODO: confirm new center of mass for pos and momentum are 0
          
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
      theta[i] = 0
      rotation = np.array([[math.cos(theta[i]), -math.sin(theta[i]), 0], [math.sin(theta[i]), math.cos(theta[i]),0], [0,0,1]])
      # rotation = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
    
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
    corot_sep1z = [a / r_g for a in corot_pos1[:,2]]
    corot_sep2x = [a / r_g for a in corot_pos2[:,0]]
    corot_sep2y = [a / r_g for a in corot_pos2[:,1]]
    corot_sep2z = [a / r_g for a in corot_pos2[:,2]]
    corot_sep3x = [a / r_g for a in corot_pos3[:,0]]
    corot_sep3y = [a / r_g for a in corot_pos3[:,1]]
    corot_sep3z = [a / r_g for a in corot_pos3[:,2]]
    
    
    
    
    
    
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
    
    # # COMMENT 6
    # # #plot potision (x-y projection)
    # plt.plot(corot_sep1x,corot_sep1y,'black', label='M1 (SMBH)', linewidth=5.0)#2.5)
    # plt.plot(corot_sep2x,corot_sep2y,'green', label='M2 (BH)')
    # if M3 != 1.989e4:
    #     plt.plot(corot_sep3x,corot_sep3y,'blue', label='M3 (BH)')
    # plt.gca().set_aspect('equal', adjustable='box')
    # # plt.xlim(-35, 35)
    # # plt.ylim(-35, 35)
    # plt.title("Position (x-y Projection)")
    # plt.ylabel('Position-Y (r_g)')
    # plt.xlabel('Position-X (r_g)')
    # plt.legend(loc='upper left')
    # # plt.show()
    # plt.savefig('pm_state_bonetti7.png')
    # plt.clf()
    

        
    # COMMENT 6
    # #plot potision (x-z projection)
    plt.plot(corot_sep1x,corot_sep1z,'black', label='M1 (SMBH)', linewidth=5.0)#2.5)
    plt.plot(corot_sep2x,corot_sep2z,'green', label='M2 (BH)')
    if M3 != 1.989e4:
        plt.plot(corot_sep3x, corot_sep3z,'blue', label='M3 (BH)')
    plt.gca().set_aspect('equal', adjustable='box')
    # plt.xlim(-35, 35)
    # plt.ylim(-35, 35)
    plt.title("Position (x-z Projection)")
    plt.ylabel('Position-Z (r_g)')
    plt.xlabel('Position-X (r_g)')
    plt.legend(loc='upper left')
    # plt.show()
    plt.savefig('pm_state_bonetti6_full.png')
    plt.clf()
    
    
    
    print('begin kep eqns')
    # call keplarian function to calculate semi-major axis and eccentricity
    sm_axis, eccentricity, circularity, inclination_in, inclination_out, rel_inclination, r12, r13, r23 = keplarian(time, n, position, diff_pos12, diff_pos13, diff_pos23, diff_pos_out, diff_vel_in, diff_vel_out, corot_pos1, corot_pos2, corot_pos3, total_orbits, orbits_list)
    #, integrate_time, integrate_time2, sma_evol, ecc_evol, sma_evol2, ecc_evol2, R_sq, V_sq, R_Rdot, R_in, R_out
    print('kep eqns done')

    
        
    return time, sm_axis, eccentricity, circularity, inclination_in, inclination_out, rel_inclination, r12, r13, r23


# constants

#declare constants
# M_sol = 1.989e33
G = 6.67408e-8 #gravitational constant -- in cgs
C = 3e10 #speed of light

######## MASS RATIO PLOTS ############

# trojan vs single emri
# M_scale = 0.004*M_val
# m2_coeffs = [0.5*M_scale, M_scale-1.989e4] # 0.5*M_scale, (2.0/3.0)*M_scale, (3.0/4.0)*M_scale
# m3_coeffs = [0.5*M_scale, 1.989e4] # 0.5*M_scale, (1.0/3.0)*M_scale, (1.0/4.0)*M_scale
# m2_coeffs = M_scale - 1.989e4 #, M_scale-1.989e4] # [0.5*M_scale] #, #[0.5*M_scale, M_scale-1.989e4] # 0.5*M_scale, (2.0/3.0)*M_scale, (3.0/4.0)*M_scale
# m3_coeffs = 1.989e4 #, 1.989e4] # [0.5*M_scale] #, #[0.5*M_scale, 1.989e4] # 0.5*M_scale, (1.0/3.0)*M_scale, (1.0/4.0)*M_scale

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

#M1 = 1.989e38 #e33* 10 ** 6 SMBH, convention M1 > M2 #e38 =< M1 =< 40
#M2 = 1.989e36 #BH1 -- e34 =< M2 =< e36 -- e3 =< M1/M2 =< e5
#M3 = 1.989e36 #BH2 -- e34 =< M3 =< e36
M_sol = 1.989e33
# M1 = 2.0e2*m2_coeffs # 1.989e38 #3*1.989e34 #1.989e38 #1e9*1.989e33 #1.989e38
M1 = 1e9 * M_sol #*1.989e34 #(2.0/math.sqrt(3))* for troj #3.0*1e8*1.989e33 #100:1 mass ratio, initial vel, circular orbits, 
M2 = 3.0 * 1e8 * M_sol # 1.989e38 #3*1.989e34 #1.989e38 #1e9*1.989e33 #1.989e38
M3 = 5.0 * 1e8 * M_sol #*1.989e34 #0.5*M2 for troj #1.989e5 #5.0*1e8*1.989e33
MASS = np.array([M1, M2, M3]) #array of the bodies masses

r_g = (G*(M1+M2+M3))/(C**2.0)

# print("\n Mass Ratio M2:M3 = ", M2/M_sol, ":", M3/M_sol)
# mass_ratios.append( (M2/M_sol) / (M3/M_sol) )

# time, sm_axis, eccentricity, circularity, inclination_in, inclination_out, rel_inclination, r12, r13, r23 = main_pn(160.0, 1.0, M1, M2, M3, 0.0) #0.005 #0.05)#0.01) #0.1) #0) #30*rg vo = 1.0785 # 0.715

# with open('time_bonetti6.pkl', 'wb') as f:
#     pkl.dump(time, f)

# with open('sm_axis_bonetti6.pkl', 'wb') as f:
#     pkl.dump(sm_axis, f)

# with open('circ_bonetti6.pkl', 'wb') as f:
#     pkl.dump(circularity, f)

# with open('rel_inc_bonetti6.pkl', 'wb') as f:
#     pkl.dump(rel_inclination, f)

# with open('r12_bonetti6.pkl', 'wb') as f:
#     pkl.dump(r12, f)


with open('time_bonetti7.pkl', 'rb') as f:
    time = pkl.load(f)

with open('sm_axis_bonetti7.pkl', 'rb') as f:
    sm_axis = pkl.load(f)

with open('circ_bonetti7.pkl', 'rb') as f:
    circularity = pkl.load(f)

with open('rel_inc_bonetti7.pkl', 'rb') as f:
    rel_inclination = pkl.load(f)

with open('r12_bonetti7.pkl', 'rb') as f:
    r12 = pkl.load(f)

# integration_time = np.linspace(t_0, t_final, n+1)

# # calculate line of best fit for sm axis
# m, b = np.polyfit(adjusted_time, sm_axis,1)
# print('sm slope:', m)
# # plot semi-major axis (sim vs integrated)
# plt.plot(adjusted_time[::10], sm_axis[::10], label='simulation')
# plt.plot(adjusted_time[::10], m*adjusted_time[::10] + b)
# # plt.xlim(2.0*1e8, 2.2*1e8)
# # plt.xlim(1.0*1e7, 2.0*1e7)
# plt.title("Semi-Major Axis")
# plt.ylabel('sm axis (pc)')
# plt.xlabel('time (yr)')
# plt.legend()
# plt.show()

# #calculate difference in semi-major axis and ratio 
# sma_sim_change = (sm_axis[n]-sm_axis[0])
# sma_evol_change = (sma_evol[n]-sma_evol[0])
# print("sim semi-major axis: ", sma_sim_change)
# print("integrate semi-major axis: ", sma_evol_change)
# print("ratio sim/integrate semi-major axis: ", sma_sim_change/sma_evol_change)

# # Flip the x and y axis data.
# time = time[::-1]
# time_inv = time - time[0]
# integration_time = integration_time[::-1]
# integration_time_inv = integration_time - integration_time[0]
# sm_axis = sm_axis[::-1]
# sm_axis = sm_axis / r_g
# eccentricity = eccentricity[::-1]
# sma_evol = sma_evol[::-1]
# sma_evol = sma_evol / r_g
# ecc_evol = ecc_evol[::-1]


# time_inv = time - time[-1]

# # plot semi-major axis (integrated)
# plt.plot(time_inv, sm_axis, linestyle='dotted', label='simulation', linewidth=4)
# plt.plot(integration_time_inv, sma_evol, label='integration')
# # plt.title("Semi-Major Axis")
# plt.ylabel('sm axis (r_g)') #units?
# plt.xlabel('t - $t_{final}$ (hrs)')
# plt.legend()
# # plt.show()
# plt.savefig('pm_sma_3000.png')
# plt.clf()

# print("initial sma:")
# print("sim sma = ", sm_axis[0])
# # print("avg sma = ", avg_sma[0])
# print("int sma = ", sma_evol[0])

# # plot eccentricity (sim vs integrated)
# plt.plot(adjusted_time[::10], eccentricity[::10], label='simulation')
# plt.plot(integration_time, ecc_evol, label='integration')
# # plt.xlim(2.0*1e8, 2.2*1e8)
# # plt.xlim(1.0*1e7, 2.0*1e7)
# plt.title("Eccentricity")
# plt.ylabel('eccentricity') #units?
# plt.xlabel('time (yr)')
# plt.legend()
# plt.show()

# #calculate difference in eccentricity and ratio 
# ecc_sim_change = (eccentricity[n]-eccentricity[0])
# ecc_evol_change = (ecc_evol[n]-ecc_evol[0])
# print("sim eccentricity: ", ecc_sim_change)
# print("integrate eccentricity: ", ecc_evol_change)
# print("ratio sim/integrate eccentricity: ", ecc_sim_change/ecc_evol_change)

# plot eccentricity (integrated)
# plt.plot(time_inv, eccentricity, linestyle='dotted', label='simulation', linewidth=4)
# plt.plot(integration_time_inv, ecc_evol, label='integration')
# # plt.title("Eccentricity")
# plt.ylabel('eccentricity') #units?
# plt.xlabel('t - $t_{final}$ (sec)')
# plt.legend()
# # plt.show()
# plt.savefig('pm_ecc_3000.png')
# plt.clf()

# print("initial eccens:")
# print("sim ecc = ", eccentricity[0])
# print("int ecc = ", ecc_evol[0])

# smooth sm-axis for fig 6
def moving_average(data, window_size):
    return np.convolve(data, np.ones(window_size)/window_size, mode='same')

window_size = 300  # tune this — bigger = smoother
sm_axis_smooth = moving_average(sm_axis, window_size)


# Convert time to years
time = [t / 3.1536e7 for t in time]

#for fig 7
time_min, time_max = 0.0, 1.3934e7
time = np.array(time)
mask = (time >= time_min) & (time <= time_max)

time_clipped = time[mask]
circularity_clipped = np.array(circularity)[mask]
rel_inclination_clipped = np.array(rel_inclination)[mask]
r12_clipped = np.array(r12)[mask]
sm_axis_clipped = np.array(sm_axis_smooth)[mask]

# plot circularity
plt.plot(time_clipped, circularity_clipped) #[::10], circularity[::10])
plt.yscale("log")
# plt.xlim(3.0*1e7, 5.0*1e7)
# plt.xlim(1.0*1e7, 2.0*1e7)
# plt.ticklabel_format(style='plain')
plt.ylim(0.0,1)
# plt.xlim(0.0, 1.394*1e7)
# plt.title("Circularity")
plt.ylabel('circularity (1-e)') #units?
plt.xlabel('time (yr)')
# plt.tight_layout()
plt.savefig('circ_bonetti7_final.png', bbox_inches='tight')
# plt.show()
plt.close()

# #plot inclination in
# deg_incl_in = (180.0/math.pi)*inclination_in
# plt.plot(time, deg_incl_in) #[::10], deg_incl_in[::10])
# # plt.xlim(2.0*1e8, 2.2*1e8)
# # plt.xlim(1.0*1e7, 2.0*1e7)
# plt.title("Inclination In")
# plt.ylabel('inclination (degrees)') #units?
# plt.xlabel('time (yr)')
# plt.savefig('incl_in_bonetti_200_test_ein06.png')
# # plt.show()
# plt.close()

#plot relative inclination
deg_rel_incl = (180.0/math.pi)*rel_inclination_clipped
plt.plot(time_clipped, deg_rel_incl) #[::10], deg_rel_incl[::10])
# plt.xlim(3.0*1e7, 5.0*1e7)
# plt.xlim(2.0*1e8, 2.2*1e8)
# plt.ylim(60,90)
# plt.xlim(1.0*1e7, 2.0*1e7)
# plt.xlim(0.0, 1.394*1e7)
# plt.ylim(50, 100)
# plt.title("Relative Inclination")
plt.ylabel('inclination (degrees)') #units?
plt.xlabel('time (yr)')
plt.savefig('rel_incl_bonetti7_final.png')
# plt.show()
plt.close()

# #plot inclination out
# deg_incl_out = (180.0/math.pi)*inclination_out
# plt.plot(time, deg_incl_out)
# plt.title("Inclination Out")
# plt.ylabel('inclination (degrees)') #units?
# plt.xlabel('time (yr)')
# # plt.savefig('incl_out_bonetti_200_test_ein06.png')
# plt.show()
# plt.close()

# Convert separations from cm to pc
r12_clipped = [r / 3.086e18 for r in r12_clipped]
sm_axis_clipped = [r / 3.086e18 for r in sm_axis_clipped]
# r13 = [r / 3.086e18 for r in r13]
# r23 = [r / 3.086e18 for r in r23]

# plot all separations in pc
#plot separations
plt.plot(time_clipped, r12_clipped)
plt.plot(time_clipped, sm_axis_clipped, color='red')
plt.yscale("log")
# plt.xlim(3.0*1e7, 5.0*1e7)
plt.ylim(top=1)
# plt.title("Separation 1-2")
# plt.xlim(0.0, 1.394*1e7)
# plt.ylim(1e-3, 1e1)
plt.ylabel('$r_{12}$ (pc)')
plt.xlabel('time (yr)')
plt.savefig('sep12_bonetti7_final.png')
# plt.show()
plt.close()

# plt.plot(time, r13)
# plt.title("Separation 1-3")
# plt.ylabel('$r_{13}$ [pc]')
# plt.xlabel('time (yr)')
# plt.savefig('sep13_bonetti_2000_test7.png')
# # plt.show()
# plt.close()

# plt.plot(time, r23)
# plt.title("Separation 2-3")
# plt.ylabel('$r_{23}$ [pc]')
# plt.xlabel('time (yr)')
# plt.savefig('sep23_bonetti_2000_test7.png')
# # plt.show()
# plt.close()