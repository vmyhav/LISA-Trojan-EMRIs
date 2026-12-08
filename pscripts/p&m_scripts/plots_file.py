#plots file... code for all previous plots ran


#plot figures
#plt.figure(1)

# plt.figure(1)
# plt.plot(time, eccentricity)
# plt.plot(time, m_ecc*time + b_ecc,  label='polyfit')
# plt.plot(time, ecc_slope*time + b_ecc, label='max/min')
# #plt.title("")
# plt.legend()
# plt.ylabel('eccen') #units?
# plt.xlabel('time (sec)')
# plt.show()

# plt.figure(1)
# plt.plot(time, sm_axis)
# plt.plot(time, m_sma*time + b_sma,  label='polyfit')
# plt.plot(time, sma_slope*time + b_sma, label='max/min')
# #plt.title("")
# plt.legend()
# plt.ylabel('sma') #units?
# plt.xlabel('time (sec)')
# plt.show()

#plot change of source mass and angular momentum
# plt.plot(time, dM_dt)
# plt.show()

# plt.plot(time, dJ_dt[:,0], 'b')
# plt.plot(time, dJ_dt[:,1], 'g')
# plt.plot(time, dJ_dt[:,2], 'k')
# plt.show()

#theta vs time
#plt.plot(time, theta)
#plt.show()

#gw in AU
#h_plus_au = [x / (1.496*(10**13)) for x in h_plus]
#h_plus = [x / 1e25 for x in h_plus]

#plot gravitational wave
#plt.plot(time[2:], h_plus[2:])
#plt.title("Gravitational Wave") #0-0 (h+)
#plt.ylabel('$h_{+}(t)$') #units?
#plt.xlabel('time (s)')
#plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
#plt.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
#plt.show()

#gw h+ scale 1-^-20

#plot gravitational wave
#plt.plot(time[2:], h_cross[2:])
#plt.title("Gravitational Wave 0-1 (hx)")
#plt.ylabel('Gravitational Wave') #units?
#plt.xlabel('time (yr)')
#plt.show()

#plot gravitational wave
#plt.plot(time[4:-2], gw_tot[4:-2])
#plt.title("Gravitational Wave Total")
#plt.ylabel('Gravitational Wave') #units?
#plt.xlabel('time (yr)')
#plt.show()

#plot angle between M2 and M3 over time
#plt.plot(time, angle_M2_M3, 'b')
#plt.title("Angle Between M2 and M3")
#plt.ylabel('Degrees (radians)')
#plt.xlabel('time (s)')
#plt.show()

#amp_au = [x / (1.496*(10**13)) for x in amp]
#plot libration frequency
#plt.loglog(f, amp[:-1])
#plt.xlim([1e-4,2.5e-2])
#plt.title("Gravitational Wave Amplitude")
#plt.ylabel(r'|$\tilde{h}$|(f)') #fft amplitude 
#plt.xlabel('Frequency (Hz)')
#plt.show()


#plot libration frequency (distance from center of mass: oscillation vs time)
#plt.plot(time, distance1, 'b')
#plt.plot(time, distance2, 'g')
#plt.plot(time, distance3, 'purple')
#plt.title("Distance of Body from Center of Mass")
#plt.ylabel('Distance (cm)') #units?
#plt.xlabel('time (s)')
#plt.show()

#plot x,y center of mass
#plt.plot(time, center_mass[:,0], 'b')
#plt.plot(time, center_mass[:,1], 'g')
#plt.title("Center of Mass")
#plt.ylabel('Location (cm)') #units?
#plt.xlabel('Time (s)')
#plt.show()

#plot longitude and theta
#plt.plot(time, theta,'blue')
#plt.plot(time, M2_long,'green')
#plt.xlim(0, 10 ** 9)
#plt.ylim(-math.pi, math.pi)
#plt.title("Mass 2 (BH) Longitude and Theta")
#plt.ylabel('Degrees (radians)')
#plt.xlabel('Time (s)')
#plt.show()

#plot position (x-y projection)
#plt.plot(position[:,0,0],position[:,0,1],'blue', label='M1')
#plt.plot(position[:,1,0],position[:,1,1],'green', label='M2')
#plt.plot(position[:,2,0],position[:,2,1],'purple', label='M3')
#plt.gca().set_aspect('equal', adjustable='box')
#plt.xlim(-1.5*1e19, 1.5*1e19)
#plt.ylim(-1.5*1e19, 1.5*1e19)
#plt.title("Position (x-y Projection)")
#plt.ylabel('Position-Y (cm)') #units?
#plt.xlabel('Position-X (cm)')
#plt.show()

#for i in [0,1]:
#    corot_pos1[:,i] = [x / (1e5) for x in corot_pos1[:,i]]
#    corot_pos2[:,i] = [x / (1e5) for x in corot_pos2[:,i]]
#    corot_pos3[:,i] = [x / (1e5) for x in corot_pos3[:,i]]
    

#plot potision (x-y projection)
#plt.plot(corot_pos1[:,0],corot_pos1[:,1],'black', label='M1 (SMBH)', linewidth=2.5)
#plt.plot(corot_pos2[:,0],corot_pos2[:,1],'green', label='M2 (BH)')
#plt.plot(corot_pos3[:,0],corot_pos3[:,1],'blue', label='M3 (BH)')
#plt.gca().set_aspect('equal', adjustable='box')
#plt.xlim(-3*1e11, 9.8*1e11)
#plt.ylim(-3*1e11, 10*1e11)
#plt.title("Position (x-y Projection)")
#plt.ylabel('Position-Y (cm)')
#plt.xlabel('Position-X (cm)')
#plt.legend(loc='upper left') #loc='lower left'
#plt.show()

#xz projection
#plt.plot(position1[:,0],position1[:,2],'blue', label='M1')
#plt.plot(position2[:,0],position2[:,2],'green', label='M2')
#plt.plot(position3[:,0],position3[:,2],'purple', label='M3')
#plt.gca().set_aspect('equal', adjustable='box')
#plt.xlim(-1.5*1e19, 1.5*1e19)
#plt.ylim(-1.5*1e19, 1.5*1e19)
#plt.title("Position (x-z Projection)")
#plt.ylabel('Position-Z (cm)')
#plt.xlabel('Position-X (cm)')
#plt.show()

#yz projection
#plt.plot(position1[:,1],position1[:,2],'blue', label='M1')
#plt.plot(position2[:,1],position2[:,2],'green', label='M2')
#plt.plot(position3[:,1],position3[:,2],'purple', label='M3')
#plt.gca().set_aspect('equal', adjustable='box')
#plt.title("Position (y-z Projection)")
#plt.ylabel('Position-Y (cm)') #units?
#plt.xlabel('Position-Z (cm)')
#plt.show()

#plot3D position
#ax = plt.axes(projection='3d')
#ax.plot3D(position1[:,0],position1[:,1],position1[:,2],'blue', label='M1')
#ax.plot3D(position2[:,0],position2[:,1],position2[:,2],'green', label='M2')
#ax.plot3D(position3[:,0],position3[:,1],position3[:,2],'purple', label='M3')
#plt.title("Position (Certesian Projection)")
#plt.show()

#plot momentum (x-y projection)
#plt.plot(momentum1[:,0],momentum1[:,1],'blue')
#plt.plot(momentum2[:,0],momentum2[:,1],'green')
#plt.plot(momentum3[:,0],momentum3[:,1],'purple')
#plt.gca().set_aspect('equal', adjustable='box')
#plt.title("Momentum (x-y Projection)")
#plt.ylabel('X Momentum (cm/s)') #units?
#plt.xlabel('Y Momentum (cm/s)')
#plt.show()

#plot3D position
#ax = plt.axes(projection='3d')
#ax.plot3D(corot_pos1[:,0], corot_pos1[:,1], corot_pos1[:,2], 'blue') #x
#ax.plot3D(corot_pos2[:,0], corot_pos2[:,1], corot_pos2[:,2], 'green') #y
#ax.plot3D(corot_pos3[:,0], corot_pos3[:,1], corot_pos3[:,2], 'purple') #z
#plt.title("Position (Certesian Projection)")
#plt.show()

#plot3D momentum
#ax = plt.axes(projection='3d')
#ax.plot3D(momentum1[:,0], momentum1[:,1], momentum1[:,2], 'blue') #x
#ax.plot3D(momentum2[:,0], momentum2[:,1], momentum2[:,2], 'green') #y
#ax.plot3D(momentum3[:,0], momentum3[:,1], momentum3[:,2], 'purple') #z
#plt.title("Momentum (Cartesian Projection)")
#plt.show()

#plot energy
#plt.plot(t, potential, 'b')
#plt.plot(t, kinetic, 'g')
#plt.plot(time, energy, 'k') #energy/np.mean(energy)
# #plt.plot(t, energy_new, 'b')
#plt.title("Energy")
#plt.ylabel('Energy (J)') #units
#plt.xlabel('time (yr)')
#plt.show()

# #plot angular momentum
# plt.plot(time, am1[:,2], 'b', label='am1')
# plt.plot(time, am2[:,2], 'g', label='am2')
# plt.plot(time, am3[:,2], 'r', label='am3')
# plt.plot(time, np.linalg.norm(am_total, axis=1), 'k', label='am_total')
# plt.title("Conservation of Angular Momentum")
# plt.ylabel('Angular Momentum') #units?
# plt.xlabel('time (s)')
# plt.legend()
# plt.show()

# #plot total angular momentum
# plt.plot(time, np.linalg.norm(am_total, axis=1), 'k', label='am_total')
# plt.title("Conservation of AM_total")
# plt.ylabel('Angular Momentum') #units?
# plt.xlabel('time (s)')
# plt.legend()
# plt.show()

# #plot angular momentum in
#plt.plot(time, am_in[:,0], label='x')
#plt.plot(time, am_in[:,1], label='y')
#plt.plot(time, am_in[:,2], label='z') #np.linalg.norm(am_in, axis=1), 'k', label='am_total')
#plt.plot(time, np.linalg.norm(am_in, axis=1), label='total')
#plt.title("Conservation of AM_in")
#plt.ylabel('Angular Momentum') #units?
#plt.xlabel('time (s)')
#plt.legend()
#plt.show()

# #plot angular momentum out
#plt.plot(time, am_out[:,0], label='x')
#plt.plot(time, am_out[:,1], label='y')
#plt.plot(time, am_out[:,2], label='z') #np.linalg.norm(am_in, axis=1), 'k', label='am_total')
#plt.plot(time, np.linalg.norm(am_out, axis=1), label='total')
#plt.title("Conservation of AM_out")
#plt.ylabel('Angular Momentum') #units?
#plt.xlabel('time (s)')
#plt.legend()
#plt.show()


# diff_pos = diff_pos/(3.086*1e18)
# #plot difference in position between body 1 and 2
# plt.plot(time, diff_pos[:,0], 'b')
# plt.title("Separation 1-2")
# plt.ylabel('r_12 (pc)')
# plt.xlabel('time (yr)')
# plt.show()

#plot sep between body 1 and 2
#R12 = R12/(3.086*1e18)
#mr12, br12 = np.polyfit(time, R12,1)
#print('sep slope 12:', mr12)

#plot sep between body 1 and 2
#plt.plot(time[::10], R12[::10])
#plt.plot(time[::10], mr12*time[::10] + br12)
#plt.plot(time[::10], sm_axis[::10], 'red')
#plt.yscale("log")
#plt.ylim(0.0,1)
#plt.xlim(1.0*1e7, 2.0*1e7)
#plt.ylim(-1.5*1e19, 1.5*1e19)
#plt.title("Separation 1-2")
#plt.ylabel('r_12 (pc)')
#plt.xlabel('time (yr)')
#plt.show()

#plot sep between body 1 and 3
#R13 = R13/(3.086*1e18)
#mr13, br13 = np.polyfit(time, R13,1)
#print('sep slope 13:', mr13)

#plot sep between body 1 and 3
#plt.plot(time[::10], R13[::10])
#plt.plot(time[::10], mr13*time[::10] + br13)
#plt.plot(time[::10], sm_axis[::10], 'red')
#plt.yscale("log")
#plt.ylim(0.0,1)
#plt.xlim(1.0*1e7, 2.0*1e7)
#plt.ylim(-1.5*1e19, 1.5*1e19)
#plt.title("Separation 1-3")
#plt.ylabel('r_13 (pc)')
#plt.xlabel('time (yr)')
#plt.show()

#plot sep between body 2 and 3
#R23 = R23/(3.086*1e18)
#mr23, br23 = np.polyfit(time, R23,1)
#print('sep slope 23:', mr23)

#plot sep between body 2 and 3
#plt.plot(time[::10], R23[::10])
#plt.plot(time[::10], mr23*time[::10] + br23)
#plt.plot(time[::10], sm_axis[::10], 'red')
#plt.yscale("log")
#plt.ylim(0.0,1)
#plt.xlim(1.0*1e7, 2.0*1e7)
#plt.ylim(-1.5*1e19, 1.5*1e19)
#plt.title("Separation 2-3")
#plt.ylabel('r_23 (pc)')
#plt.xlabel('time (yr)')
#plt.show()

#plot angle between body 2 and 3
#theta_23 = angle_M2_M3/(3.086*1e18)
#mt23, bt23 = np.polyfit(time, angle_M2_M3,1)
#print('theta slope 23:', mt23)

#plt.plot(time[::10], angle_M2_M3[::10])
#plt.plot(time[::10], mt23*time[::10] + bt23)
#plt.title("Angle 2-3")
#plt.ylabel('theta_23 (rad)')
#plt.xlabel('time (yr)')
#plt.show()


#plot sep between cm12 and body 3
# R_out = R_out/(3.086*1e18)
# plt.plot(time, R_out)
# plt.title("Separation 3-cm12")
# plt.ylabel('r_out (pc)')
# plt.xlabel('time (yr)')
# plt.show()

#plot difference in momentum
# plt.plot(time, diff_moment[:,0], 'b')
# plt.title("Difference in Momentum (Body 1 and 2)")
# plt.ylabel('Momentum (cm/s)')
# plt.xlabel('time (s)')
# plt.show()

#integration_time = np.linspace(t_0, t_final, n+1)

#calculate line of best fit for sm axis
#m, b = np.polyfit(time, sm_axis,1)
#print('sm slope:', m)
#plot semi-major axis (sim vs integrated)
#plt.plot(time[::10], sm_axis[::10], label='simulation')
#plt.plot(time[::10], m*time[::10] + b)
# #plt.plot(integrate_time, sma_evol, label='integration')
# #plt.plot(integrate_time2, sma_evol2, '--', label='integration2')
#plt.xlim(2.0*1e8, 2.2*1e8)
#plt.xlim(1.0*1e7, 2.0*1e7)
#plt.title("Semi-Major Axis")
#plt.ylabel('sm axis (pc)')
#plt.xlabel('time (yr)')
#plt.legend()
#plt.show()

# #calculate difference in semi-major axis and ratio 
# sma_sim_change = (sm_axis[n]-sm_axis[0])
# sma_evol_change = (sma_evol[n]-sma_evol[0])
# #sma_evol2_change = (sma_evol2[n]-sma_evol2[0])
# print("sim semi-major axis: ", sma_sim_change)
# print("integrate semi-major axis: ", sma_evol_change)
# #print("integrate2 semi-major axis: ", sma_evol2_change)
# print("ratio sim/integrate semi-major axis: ", sma_sim_change/sma_evol_change)
# #print("ratio integrate2/integrate semi-major axis: ", sma_evol2_change/sma_evol_change)

#plot semi-major axis (integrated)
#plt.plot(time, sm_axis, label='simulation')
# plt.plot(integrate_time, sma_evol, label='integration')
# plt.title("Semi-Major Axis")
# plt.ylabel('sm axis (km)') #units?
# plt.xlabel('time (yr)')
# plt.legend()
# plt.show()

#plot eccentricity (sim vs integrated)
#plt.plot(time[::10], eccentricity[::10], label='simulation')
# #plt.plot(integrate_time, ecc_evol, label='integration')
# #plt.plot(integrate_time2, ecc_evol2, '--', label='integration2')
#plt.xlim(2.0*1e8, 2.2*1e8)
#plt.xlim(1.0*1e7, 2.0*1e7)
#plt.title("Eccentricity")
#plt.ylabel('eccentricity') #units?
#plt.xlabel('time (yr)')
#plt.legend()
#plt.show()

# #calculate difference in eccentricity and ratio 
# ecc_sim_change = (eccentricity[n]-eccentricity[0])
# ecc_evol_change = (ecc_evol[n]-ecc_evol[0])
# #ecc_evol2_change = (ecc_evol2[n]-ecc_evol2[0])
# print("sim eccentricity: ", ecc_sim_change)
# print("integrate eccentricity: ", ecc_evol_change)
# #print("integrate2 eccentricity: ", ecc_evol2_change)
# print("ratio sim/integrate eccentricity: ", ecc_sim_change/ecc_evol_change)
# #print("ratio integrate2/integrate eccentricity: ", ecc_evol2_change/ecc_evol_change)

#plot eccentricity (integrated)
#plt.plot(time, eccentricity, label='simulation')
# plt.plot(integrate_time, ecc_evol, label='integration')
# plt.title("Eccentricity")
# plt.ylabel('eccentricity') #units?
# plt.xlabel('time (hr)')
# plt.legend()
# plt.show()

# #plot circularity
#plt.plot(time[::10], circularity[::10])
#plt.yscale("log")
#plt.xlim(2.0*1e8, 2.2*1e8)
#plt.xlim(1.0*1e7, 2.0*1e7)
#plt.ylim(0.0,1)
#plt.title("Circularity")
#plt.ylabel('circularity (1-e)') #units?
#plt.xlabel('time (yr)')
#plt.show()

# #plot inclination in
#deg_incl_in = (180.0/math.pi)*inclination_in
#plt.plot(time[::10], deg_incl_in[::10])
#plt.xlim(2.0*1e8, 2.2*1e8)
#plt.xlim(1.0*1e7, 2.0*1e7)
#plt.title("Inclination In")
#plt.ylabel('inclination (degrees)') #units?
#plt.xlabel('time (yr)')
#plt.show()

# #plot relative inclination
#deg_rel_incl = (180.0/math.pi)*relative_incl
#plt.plot(time[::10], deg_rel_incl[::10])
#plt.xlim(2.0*1e8, 2.2*1e8)
#plt.ylim(60,90)
#plt.xlim(1.0*1e7, 2.0*1e7)
#plt.title("Relative Inclination")
#plt.ylabel('inclination (degrees)') #units?
#plt.xlabel('time (yr)')
#plt.show()

# #plot inclination out
# plt.plot(time, inclination_out)
# plt.title("Inclination")
# plt.ylabel('inclination (degrees)') #units?
# plt.xlabel('time (yr)')
# plt.show()

# #recalculate R_sq, V_sq, R_Rdot from Solar System Dynamics Textbook for plotting purposes
# R = np.zeros(n+1)
# V = np.zeros(n+1)

# for i in range(n+1):
#   R[i] = math.sqrt(R_sq[i])
#   V[i] = math.sqrt(V_sq[i])

# #plot R_sq, V_sq, R_Rdot
# plt.plot(time, R)
# plt.title("R")
# plt.show()

# plt.plot(time, V)
# plt.title("V")
# plt.show()

# plt.plot(time, R_Rdot)
# plt.title("R_Rdot")
# plt.show()

#plot stepsize
#plt.plot(time, stepsizes)
#plt.title('Timesteps')
#plt.ylabel('Step Size (yr)') #units?
#plt.xlabel('time (yr)')
#plt.show()