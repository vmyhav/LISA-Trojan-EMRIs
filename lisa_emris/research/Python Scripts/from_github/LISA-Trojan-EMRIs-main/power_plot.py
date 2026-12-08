from matplotlib import pyplot as plt
import numpy as np
from scipy.interpolate import interp1d #CubicSpline
from scipy.integrate import simps

# #read data from text files
# #read time data
with open("/Users/vmyhaver/Desktop/Research/Data/time_sing_150_4.txt") as ts_file:
   lines = ts_file.readlines()
   float_lines = [float(item) for item in lines]
   time_s = np.array(float_lines)
   
# #read data from text files
# #read time data
with open("/Users/vmyhaver/Desktop/Research/Data/gw_sing_150_4.txt") as gws_file:
   lines = gws_file.readlines()
   float_lines = [float(item) for item in lines]
   gw_s = np.array(float_lines)
   
# #read data from text files
# #read time data
with open("/Users/vmyhaver/Desktop/Research/Data/time_troj_150_7.txt") as tt_file:
   lines = tt_file.readlines()
   float_lines = [float(item) for item in lines]
   time_t = np.array(float_lines)
   
# #read data from text files
# #read time data
with open("/Users/vmyhaver/Desktop/Research/Data/gw_troj_150_7.txt") as gwt_file:
   lines = gwt_file.readlines()
   float_lines = [float(item) for item in lines]
   gw_t = np.array(float_lines)
   
print('-----h total-----')
   
ns = len(time_s)
ns2 = len(gw_s)
tfs = time_s[ns-1]

ts_new = np.linspace(0, tfs, num=ns, endpoint=True)
gws_int = interp1d(ts_new, gw_s)
gws_new = gws_int(ts_new)
#print(gw_new)

nt = len(time_t)
nt2 = len(gw_t)
tft = time_t[nt-1]

tt_new = np.linspace(0, tft, num=nt, endpoint=True)
gwt_int = interp1d(tt_new, gw_t)
gwt_new = gwt_int(tt_new)


#calculate frequency
fs = np.array([0.0] * (ns)) #frequency
dfs = 1/(tfs) #1/t_final (difference freq)
for i in range(ns):
  fs[i] = float(i) * dfs
  
fs = list(fs)
  
#calculate frequency
ft = np.array([0.0] * (nt)) #frequency
dft = 1/(tft) #1/t_final
for i in range(nt):
  ft[i] = float(i) * dft
  
ft = list(ft)


#calculate amplitude (from frequency)
fourier_sing = np.array(np.fft.fft(gw_s))
amp_sing = list(abs(fourier_sing))

#calculate amplitude (from frequency)
fourier_troj = np.array(np.fft.fft(gw_t))
amp_troj = list(abs(fourier_troj))


#set lower and upper freq lim
peak_left_lim = 0.0001
peak_right_lim = 0.0003

#slice list to get range of values for freq
#creates new freq list from range (low, upper) lim
area_freqs = list(freq for freq in fs if peak_left_lim <= freq <= peak_right_lim)
area_freqt = list(freq for freq in ft if peak_left_lim <= freq <= peak_right_lim)

#get index of left and right lim
i1_s = fs.index(area_freqs[0])
i2_s = fs.index(area_freqs[-1])
i1_t = ft.index(area_freqt[0])
i2_t = ft.index(area_freqt[-1])

#create new amp list from freq range (low, upper) lim
area_amps = amp_sing[i1_s:i2_s+1]
area_ampt = amp_troj[i1_t:i2_t+1]

area_sing = simps(area_amps, area_freqs)
area_troj = simps(area_ampt, area_freqt)

print('area single peak:',area_sing)
print('area trojan peak:',area_troj)



#find peak amplitude
copy_amp_sing = list(amp_sing[:])
copy_amp_troj = list(amp_troj[:])

max1_sing = max(copy_amp_sing)
print('single max1:', max1_sing)
copy_amp_sing.remove(max1_sing)
max2_sing = max(copy_amp_sing)
print('single max2:', max2_sing)


max1_troj = max(copy_amp_troj)
print('trojan max1:', max1_troj)
copy_amp_troj.remove(max1_troj)
max2_troj = max(copy_amp_troj)
print('trojan max2:', max2_troj)


#find freq of each max amp
index1_sing = amp_sing.index(max1_sing)
frq1s = fs[index1_sing]
print('single frq1:', frq1s)

index1_troj = amp_troj.index(max1_troj)
frq1t = ft[index1_troj]
print('trojan frq1:', frq1t)

#plot libration frequency
#plt.plot(fs, amp_sing,  linewidth=2.5, label='single')
plt.plot(ft, amp_troj,'--',  label='trojan')
plt.legend()
plt.xlim([0.000005,0.00002])
plt.title("Gravitational Wave Amplitude")
plt.ylabel('Amplitude (cm)') #units?
plt.xlabel('Frequency (Hz)')
plt.show()


#find min/max of gws
max_gws = max(gw_s)
min_gws = min(gw_s)
max_gwt = max(gw_t)
min_gwt = min(gw_t)

print('gw sing range:', min_gws, ' , ', max_gws)
print('gw troj range:', min_gwt, ' , ', max_gwt)

plt.plot(time_s, gw_s)
plt.title("Single EMRI Gravitational Wave")
plt.ylabel('Gravitational Wave Strain (AU)') #units?
plt.xlabel('time (s)')
plt.show()

plt.plot(time_t, gw_t)
plt.title("Resonant Trojan EMRI Gravitational Wave")
plt.ylabel('Gravitational Wave Strain (AU)') #units?
plt.xlabel('time (s)')
plt.show()

#contour plots sing troj
#plt.tricontourf(time_s, fs, gw_s, 20)
#plt.colorbar()
#plt.ylabel('Frequency (Hz)') #units?
#plt.xlabel('Time (s)')
#plt.show()

#plt.tricontourf(time_t, ft, gw_t, 20)
#plt.colorbar()
#plt.ylabel('Frequency (Hz)') #units?
#plt.xlabel('Time (s)')
#plt.show()



#plot gravitational wave
plt.plot(time_s, gw_s)
plt.title("Gravitational Wave Sing")
plt.ylabel('Gravitational Wave') #units?
plt.xlabel('time (s)')
plt.xlim([0,3.5e6])
plt.show()


#plot gravitational wave
plt.plot(time_t, gw_t)
plt.title("Gravitational Wave Troj")
plt.ylabel('Gravitational Wave') #units?
plt.xlabel('time (s)')
plt.show()
