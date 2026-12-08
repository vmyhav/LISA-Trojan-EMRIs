#imports
import time
import numpy as np
import pickle as pkl
from matplotlib import pyplot as plt
from matplotlib import pyplot as plt
from matplotlib import ticker, cm
import math

r0 = 30

title = f"Trojan Gravitational Wave Amplitude sep={int(r0)}*r_g"

with open(f'{r0}_troj_adjusted_n.pkl', 'rb') as f:
    adjusted_n = pkl.load(f)

with open(f'{r0}_troj_freq.pkl', 'rb') as f:
    freq = pkl.load(f)

with open(f'{r0}_troj_amp_quad.pkl', 'rb') as f:
    amp_quad = pkl.load(f)

plt.figure(0)
#plot GW total libration frequency
# plt.plot(np.real(fft_total), amp_total)
plt.loglog(freq[:int(adjusted_n/2)], amp_quad[:int(adjusted_n/2)])
plt.title(title)
plt.xlim(10e-4, 10e-3)
plt.ylabel('Strain') #uAmplitude nits?
plt.xlabel('Frequency (Hz)')
# plt.show()
plt.savefig(f'freq_amp_troj_{r0}_fig.png')