#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan  3 12:50:46 2023

@author: jschnitt
Modified Feb 3, 2026 for SMBH orbits (Bonetti 2016)
"""
import numpy as np
import matplotlib.pyplot as plt

def DT(y):
  p_ = y[1]
  dx = np.zeros((Nbody,3))
  for i in range(Nbody):
    dx[i]=p_[i]/Mi[i]
  return(dx)

def DV(y):
  x_ = y[0]
  rij = np.zeros((Nbody,Nbody))
  rij_ = np.zeros((Nbody,Nbody,3))
  Fi_ = np.zeros((Nbody,3))
  for i in range(Nbody):
    for j in range(Nbody):
      rij_[i,j]=x_[i]-x_[j]
      rij[i,j]=np.linalg.norm(rij_[i,j])
      if (i != j):
        Fi_[i]+= -G*Mi[i]*Mi[j]*rij_[i,j]/rij[i,j]**3.
  dp = Fi_
  return(dp)

def advanceSy2(y,dt):
  c1 = 0.0
  c2 = 1.0
  d1 = 0.5
  d2 = 0.5
  yn = np.array(y)
  
  dx = DT(yn)
  yn[0]=yn[0]+dt*c1*dx
  dp = DV(yn)
  yn[1]=yn[1]+dt*d1*dp
  dx = DT(yn)
  yn[0]=yn[0]+dt*c2*dx
  dp = DV(yn)
  yn[1]=yn[1]+dt*d2*dp
#  print(dt*d2*dp)
  return(yn)

def advanceSy4(y,dt):
  c1 = 1./(2.*(2.-2.**(1./3.)))
  c2 = c1*(1-2.**(1./3.))
  c3 = c2
  c4 = c1
  d1 = 1./(2.-2.**(1./3.))
  d2 = -d1*2.**(1./3.)
  d3 = d1
  d4 = 0.
  yn = np.array(y)
  dx = DT(yn)
  yn[0]=yn[0]+dt*c1*dx
  dp = DV(yn)
  yn[1]=yn[1]+dt*d1*dp
  dx = DT(yn)
  yn[0]=yn[0]+dt*c2*dx
  dp = DV(yn)
  yn[1]=yn[1]+dt*d2*dp
  dx = DT(yn)
  yn[0]=yn[0]+dt*c3*dx
  dp = DV(yn)
  yn[1]=yn[1]+dt*d3*dp
  dx = DT(yn)
  yn[0]=yn[0]+dt*c4*dx
  dp = DV(yn)
  yn[1]=yn[1]+dt*d4*dp
  return(yn)

def calc_energy(y):
  KE = 0
  PE = 0
  q = y[0]
  p = y[1]
  rij = np.zeros((Nbody,Nbody))
  rij_ = np.zeros((Nbody,Nbody,3))
  E_ = np.zeros(3)

  for i in range(Nbody):
    KE+=0.5*np.linalg.norm(p[i])**2./Mi[i]
    for j in range(i):
      rij_[i,j]=q[i]-q[j]
      rij[i,j]=np.linalg.norm(rij_[i,j])
      PE += -G*Mi[i]*Mi[j]/rij[i,j]

  E_[:]=(KE,PE,KE+PE)
  return(E_)
def calc_angmom(y):
  q = y[0]
  p = y[1]
  L_ = np.zeros(3)

  for i in range(Nbody):
    L_+=np.cross(q[i],p[i])
  return(L_)

def orbital_elements(Mi_Kepler,y_Kepler):
  m1 = Mi_Kepler[0]
  m2 = Mi_Kepler[1]
  mtot = m1+m2
#  mtot = (Mi[1]+Mi[2])*Mi[0]/np.sum(Mi)
  x_ = y_Kepler[0,1]-y_Kepler[0,0]
  vCOM = (y_Kepler[1,0]+y_Kepler[1,1])/mtot
  v_ = y_Kepler[1,1]/m2-y_Kepler[1,0]/m1
#  v_ = (y_Kepler[1,1]-y_Kepler[1,0])/mtot
  V = np.sqrt(np.dot(v_,v_))
  R = np.sqrt(np.dot(x_,x_))
  RRdot = np.dot(x_,v_)
  a = 1./(2./R-V*V/(G*mtot))
  h_ = np.cross(x_,v_)
  h = np.linalg.norm(h_)
  Rdot = np.sqrt(V*V-h*h/(R*R))
  if (RRdot < 0):
    Rdot = -Rdot
  e = np.sqrt(1.-h*h/(G*mtot*a))
  e_ = np.cross(v_,h_)/(G*mtot)-x_/R
  e = np.sqrt(np.dot(e_,e_))
#  e = 0.0549
  inc = np.arccos(h_[2]/h)
  if (h_[2]>=0):
    sinOmega = h_[0]/(h*np.sin(inc))
    cosOmega = -h_[1]/(h*np.sin(inc))
  if (h_[2]<0):
    sinOmega = -h_[0]/(h*np.sin(inc))
    cosOmega = h_[1]/(h*np.sin(inc))
  Omega = np.arctan2(sinOmega,cosOmega)
  sinomgf = x_[2]/(R*np.sin(inc))
  cosomgf = (x_[0]/R+sinOmega*sinomgf*np.cos(inc))/cosOmega
    
  omgf = np.arctan2(sinomgf,cosomgf)
  sinf = a*(1.-e*e)/(h*e)*Rdot
  cosf = 1./e*(a*(1.-e*e)/R-1.)
  f = np.arctan2(sinf,cosf)
  omg = omgf-f
#  omg = (omgf-f+4.*np.pi) % (2.*np.pi)
  tau = 0
  elements = np.zeros(6)
  elements[:]=(a,e,inc,Omega,omg,R)
#  print(elements)
  return(elements)

T0 = 0.0 
Nbody = 3
G = 6.674e-8
AU = 14959787070000.0
PSC = 3.086e18
DAY_SEC = 86400.0
M_SUN = 1.988499e33
M_1 = 3.0e8*M_SUN
M_2 = 1.0e9*M_SUN
M_3 = 5.0e8*M_SUN
M_IN = M_1 + M_2
M_TOT = M_IN+M_3
GM_SUN = 132712440041.93938e15
GM_EARTH = 398600.435436e15
GM_MOON = 4902.800066e15
GMi = np.zeros(Nbody)
Mi = np.zeros(Nbody)
GMi[:]=(GM_SUN,GM_EARTH,GM_MOON)
Mi[:]=(M_1,M_2,M_3)
Mtotal = np.sum(Mi)

tstart = T0
tstop = T0+2e6*365.25 #days
Nt = 500001
tt = np.linspace(tstart,tstop,Nt)
dt = (tt[1]-tt[0])*DAY_SEC

X1 = np.zeros((Nt,3))
X2 = np.zeros((Nt,3))
X3 = np.zeros((Nt,3))

A_IN = 0.44 * PSC
A_OUT = 4.43 * PSC
E_IN = 0.0
E_OUT = 0.5
I_OUT = 80.0 #inclination in degrees
#set up orbit with masses at apocenter along x-axis
X_1 = -A_IN*(1+E_IN)*(M_2/M_IN)
X_2 = A_IN*(1+E_IN)*(M_1/M_IN)
X_3 = A_OUT*(1+E_OUT)*(M_IN/M_TOT)
X_1 = X_1-X_3*(M_3/M_IN)
X_2 = X_2-X_3*(M_3/M_IN)
Y_1 = 0.0
Y_2 = 0.0
Y_3 = 0.0
Z_1 = 0.0
Z_2 = 0.0
Z_3 = 0.0
Vx_1 = 0.0
Vx_2 = 0.0
Vx_3 = 0.0
Vy_1 = -np.sqrt(M_IN*G*(2./(A_IN*(1.+E_IN))-1./A_IN))*(M_2/M_IN)
Vy_2 = np.sqrt(M_IN*G*(2./(A_IN*(1.+E_IN))-1./A_IN))*(M_1/M_IN)
Vy_3 = np.sqrt(M_TOT*G*(2./(A_OUT*(1.+E_OUT))-1./A_OUT))*(M_IN/M_TOT)*np.cos(I_OUT/180.*np.pi)
Vy_1 = Vy_1-Vy_3*(M_3/M_IN)
Vy_2 = Vy_2-Vy_3*(M_3/M_IN)
Vz_1 = 0.0
Vz_2 = 0.0
Vz_3 = 0.0
Vz_3 = np.sqrt(M_TOT*G*(2./(A_OUT*(1.+E_OUT))-1./A_OUT))*(M_IN/M_TOT)*np.sin(I_OUT/180.*np.pi)
Vz_1 = Vz_1-Vz_3*(M_3/M_IN)
Vz_2 = Vz_2-Vz_3*(M_3/M_IN)

V_CM = np.zeros(3)
Vx_CM = (Vx_1*M_1 + Vx_2*M_2 + Vx_3*M_3)/(M_TOT)
Vy_CM = (Vy_1*M_1 + Vy_2*M_2 + Vy_3*M_3)/(M_TOT)
Vz_CM = (Vz_1*M_1 + Vz_2*M_2 + Vz_3*M_3)/(M_TOT)
V_CM[:]=(Vx_CM,Vy_CM,Vz_CM)
P_CM = np.zeros(3)
X_CM = (X_1 * M_1 + X_2*M_2 + X_3*M_3)/(M_TOT)
Y_CM = (Y_1 * M_1 + Y_2*M_2 + Y_3*M_3)/(M_TOT)
Z_CM = (Z_1 * M_1 + Z_2*M_2 + Z_3*M_3)/(M_TOT)
P_CM[:]=(X_CM,Y_CM,Z_CM)

qi = np.zeros((Nbody,3))
pi = np.zeros((Nbody,3))
qi[0,:] = (X_1,Y_1,Z_1)
qi[1,:] = (X_2,Y_2,Z_2)  
qi[2,:] = (X_3,Y_3,Z_3)  
qi[0,:] = (qi[0,:]-P_CM)
qi[1,:] = (qi[1,:]-P_CM)
qi[2,:] = (qi[2,:]-P_CM)
pi[0,:] = (Vx_1,Vy_1,Vz_1)
pi[1,:] = (Vx_2,Vy_2,Vz_2)
pi[2,:] = (Vx_3,Vy_3,Vz_3)
pi[0,:] = (pi[0,:]-V_CM)*M_1
pi[1,:] = (pi[1,:]-V_CM)*M_2
pi[2,:] = (pi[2,:]-V_CM)*M_3
yi = [qi,pi]
yn = np.array(yi)
yn[:]=yi[:]
yi_t = np.zeros((Nt,2,Nbody,3))
yi_t[0]=yi
E_t = np.zeros((Nt,3))
E_t[0]=calc_energy(yn)
L_t = np.zeros((Nt,3))
L_t[0]=calc_angmom(yn)
CM_t = np.zeros((Nt,3))
CMv_t = np.zeros((Nt,3))
for it in range(Nt-1):
  yn = advanceSy4(yn,dt)
  yi_t[it+1]=yn
#  print(tt[it])
#  print(yi_t[it,0,1])
plt.plot(yi_t[:,0,0,0],yi_t[:,0,0,1])
plt.plot(yi_t[:,0,1,0],yi_t[:,0,1,1])
plt.plot(yi_t[:,0,2,0],yi_t[:,0,2,1])
#plt.plot(yi_t[:,0,2,0]-yi_t[:,0,1,0],yi_t[:,0,2,1]-yi_t[:,0,1,1])
plt.gca().set_aspect('equal')
plt.show()

MiKep = np.zeros(2)
yiKep = np.zeros((2,2,3))
elements_in = np.zeros((Nt,6))            
elements_out = np.zeros((Nt,6))            
Rmin = np.zeros(Nt)
Rmax = np.zeros(Nt)
phi_out = np.zeros(Nt)
phi_in = np.zeros(Nt)

for it in range(Nt):
  E_t[it]=calc_energy(yi_t[it])
  L_t[it]=calc_angmom(yi_t[it])
  for i in range(Nbody):
    CM_t[it] += Mi[i]*yi_t[it,0,i]
    CMv_t[it] += yi_t[it,1,i]
  CM_t[it] = CM_t[it]/(Mtotal)
  CMv_t[it] = CMv_t[it]/(Mtotal)
#inner binary
  yiKep[0,0] = yi_t[it,0,0]-CM_t[it]
  yiKep[0,1] = yi_t[it,0,1]-CM_t[it]
  yiKep[1,0] = (yi_t[it,1,0]/Mi[0]-CMv_t[it])*Mi[0]
  yiKep[1,1] = (yi_t[it,1,1]/Mi[1]-CMv_t[it])*Mi[1]
  MiKep[:]=(Mi[0],Mi[1])
  elements_in[it]=orbital_elements(MiKep, yiKep)
#outer binary
  yiKep[0,0] = yi_t[it,0,2]-CM_t[it]
  yiKep[0,1] = (yi_t[it,0,0]*M_1+yi_t[it,0,1]*M_2)/M_IN-CM_t[it]
  yiKep[1,0] = (yi_t[it,1,2]/Mi[2]-CMv_t[it])*Mi[2]
  yiKep[1,1] = ((yi_t[it,1,0]+yi_t[it,1,1])/(Mi[0]+Mi[1])-CMv_t[it])*(Mi[0]+Mi[1])
  MiKep[:]=(Mi[2],Mi[0]+Mi[1])
#  phi_out[it] = np.arctan2(yi_t[it,0,2,1]-yi_t[it,0,1,1],yi_t[it,0,2,0]-yi_t[it,0,1,0])  
#  phi_in[it] = np.arctan2(yi_t[it,0,0,1]-yi_t[it,0,1,1],yi_t[it,0,0,0]-yi_t[it,0,1,0])  
  elements_out[it]=orbital_elements(MiKep, yiKep)
#  if (it > 300):
#    Rmin[it]=np.min(elements_t[it-300:it,5])
#    Rmax[it]=np.max(elements_t[it-300:it,5])

node_t = tt[0]
node_phi = phi_out[0]
peri_t = tt[0]
peri_phi = phi_out[0]
for it in range(1,Nt-1):
  if (phi_out[it]<phi_out[it-1]):
    phi_out[it:]+=2.*np.pi
  if (phi_in[it]<phi_in[it-1]):
    phi_in[it:]+=2.*np.pi
  if ((yi_t[it-1,0,2,2]<0) & (yi_t[it,0,2,2]>0)):
    node_t=np.append(node_t,tt[it])
    node_phi=np.append(node_phi,np.arctan2(yi_t[it,0,2,1]-yi_t[it,0,1,1],yi_t[it,0,2,0]-yi_t[it,0,1,0]))
  if (elements_in[it,5]==np.min(elements_in[it-1:it+2,5])):
    peri_t = np.append(peri_t,tt[it])
    peri_phi = np.append(peri_phi,np.arctan2(yi_t[it,0,2,1]-yi_t[it,0,1,1],yi_t[it,0,2,0]-yi_t[it,0,1,0]))
#plt.plot(tt,2.*np.pi/np.gradient(phi_Moon-phi_Sun,tt))
#plt.show()
