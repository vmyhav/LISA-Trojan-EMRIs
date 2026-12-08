#warnings.filterwarnings('error')
from pn_emri_troj_cont import main_pn

v0_array = []
lambda_array = []
rad_sma_array = []
rad_ecc_array = []
phi_ecc_array = []
phi2_ecc_array = []
phi3_ecc_array = []

a0 = 30.0
v_coeff = 1.0
lambda_coeff = -0.05
#v_coeff = 1.35
#log_str = 'troj a0 = ' + str(a0)
#logging.info(log_str)
#for a0 in np.arange(30, 29, -0.1):
avg_rad_sma, avg_rad_ecc, avg_ecc_phi, avg_ecc_phi2, avg_ecc_phi3 = main_pn(a0, v_coeff, lambda_coeff)
rad_sma_array.append(avg_rad_sma)
rad_ecc_array.append(avg_rad_ecc)
phi_ecc_array.append(avg_ecc_phi)
phi2_ecc_array.append(avg_ecc_phi2)
phi3_ecc_array.append(avg_ecc_phi3)
#v0_array.append(v_coeff)
lambda_array.append(lambda_coeff)
print('write to file: a0 = {}'.format(a0))
a0_name = str(a0).replace('.', '_')
filename = '/users/v/m/vmyhaver/LISA/contour_txt_files/troj_ecc_contour_{}.txt'.format(a0_name)
write_file = open(filename, 'w')
write_file.write('v0_array = {} \n'.format(v0_array))
write_file.write('lambda_array = {} \n'.format(lambda_array))
write_file.write('rad_sma_array = {} \n'.format(rad_sma_array))
write_file.write('rad_ecc_array = {} \n'.format(rad_ecc_array))
write_file.write('phi_ecc_array = {} \n'.format(phi_ecc_array))
write_file.write('phi2_ecc_array = {} \n'.format(phi2_ecc_array))
write_file.write('phi3_ecc_array = {} \n'.format(phi3_ecc_array))
write_file.close()


# for v_coeff in np.arange(0.8,1.5, 0.05): #(0.9,1.4, 0.05):
#     for lambda_coeff in np.arange(-0.3, 0.35, 0.05): #(-0.2,0.25,0.05)
#         try:
#             avg_rad_sma, avg_rad_ecc, avg_ecc_phi, avg_ecc_phi2, avg_ecc_phi3 = main_pn(a0, v_coeff, lambda_coeff)
#             rad_sma_array.append(avg_rad_sma)
#             rad_ecc_array.append(avg_rad_ecc)
#             phi_ecc_array.append(avg_ecc_phi)
#             phi2_ecc_array.append(avg_ecc_phi2)
#             phi3_ecc_array.append(avg_ecc_phi3)
#             v0_array.append(v_coeff)
#             lambda_array.append(lambda_coeff)
#             log_str = 'added:' + str(v_coeff) + str(lambda_coeff)
#             logging.info(log_str)
#         except:
#             log_str = 'passed:' + str(v_coeff) + str(lambda_coeff)
#             logging.info(log_str) #'passed:', v_coeff, lambda_coeff)
#             pass