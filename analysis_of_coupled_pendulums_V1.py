# University of the State of Rio de Janeiro - UERJ.
# Polytechnic Institute - IPRJ.
# Phd Student: Guilherme Morett.
# Date: July 21, 2026.

# Libraries.
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, hilbert
from scipy.optimize import curve_fit
import os
from scipy.signal import butter, filtfilt
import pandas as pd

"""
Summary

1) Function to read the experimental data.
Input: path to file.
Output: time, distance pendulum 1 and distance pendulum 2 vectors.

2) Instruction for the graph of time versus pendulum distance.
Input: time and pendulum vectors, type of pendulum.
Output: none.

3) Function for getting index of the cutoff element.
Input: vector and distance vectors, noise threshold ratio, skip initial peaks, minimum peaks to keep.
Output: values of the index cut.

4) Function to initial fitting experimental data. 
Input: time, distance pendulum 1 and distance pendulum 2 vectors, value of index cut.
Output: time, distance pendulum 1 and distance pendulum 2 cut vectors.

5) Function to create the positive frequencies vector.
Input: time vector and sample time. 
Output: positive frequencies vector.

6) Fast Fourier Transform (FFT) Analysis.
Input: distance pendulum and positive frequencies vectors.
Output: fft, real, imaginary, amplitude and phase dictionaries.

7) Function to get the peaks from FFT analysis.
Input: positive frequencies, amplitude and phase vectors.
Output: frequencies, amplitudes, phases and indices from peaks.

8) Function to estimate de decay rate.
Input: time and distance pendulum cut vectors.
Output: value of decay rate.

9) Function for defining the mathematical model of the pendulum.
Input: time, amplitude 0, amplitude 1, amplitude 2, angular frequency 1, angular frequency 2, phase 1 and phase 2.
Output: expression for the mathematical model.

10) Function to model fitting for experimental data.
Input: mathematical model, time cut vector, distance pendulum cut vector, inital guess (mu1, A1, A2, w1, w2, phi1, phi2), a0 value, maxfev and verbose.
Output: parameters, covariance, best fit parameters and adjusted R^2.

11) Instruction for plotting the graph of experimental data and the theoretical model.
Input: mathematical model, time cut vector, distance pendulum cut vector, adjusted parameters, pendulum type and max time value (optional).
Output: none.

12) Instruction to plot the two pendulums fit.
Input: mathematical model, time cut vector, distance pendulum 1 cut vector, distance pendulum 2 cut vector, pendulum 1 parameters vector, pendulum 2 parameters vector, displacement value and max time value (optional).
Output: none.

13) Instruction to plot the frequencies peaks,
Input: frequencies vector, amplitude pendulum 2, string l, peak frequencies, peak amplitudes , minimum frequency, maximum frequency, minimum amplitude, maximum amplitude
Output: none.

"""

### ---------------------------------------------- 1) FUNCTION TO READ THE EXPERIMENTAL DATA -------------------------------------------------- ###

def read_experimental_data(string_filename):

    string_path = Path(string_filename)

    if not string_path.exists():

        raise FileNotFoundError(f"Arquivo não encontrado:\n{string_path}")

    df = pd.read_csv(string_path, sep = None, engine = 'python', header = None)
    
    df = df.interpolate(method = 'linear', limit_direction = 'both')

    data_matrix = df.to_numpy(dtype = float)

    vector_time = data_matrix[:, 0] - data_matrix[0, 0]
    vector_distance_p1 = data_matrix[:, 1] - np.mean(data_matrix[:, 1])
    vector_distance_p2 = data_matrix[:, 2] - np.mean(data_matrix[:, 2])

    return vector_time, vector_distance_p1, vector_distance_p2

### ------------------------------------ 2) INSTRUCTION FOR THE GRAPH OF TIME VERSUS PENDULUM DISTANCE ---------------------------------------- ###

def plot_time_versus_pendulum(vector_time, vector_distance_p1, pendulum_type):
  
    plt.figure(figsize = (10, 5))

    plt.rcParams.update({"font.size": 25, "axes.labelsize": 25, "axes.titlesize": 22, "xtick.labelsize": 25, "ytick.labelsize": 25, "legend.fontsize": 20})

    plt.plot(vector_time, vector_distance_p1, marker = "o", linestyle = "-", linewidth = 1, markersize = 3, label = f"{pendulum_type} experimental")

    plt.grid(True, which = "both", linestyle = "--", alpha = 0.6)

    plt.xlabel("Tempo (s)")
    plt.ylabel(f"Deslocamento do {pendulum_type}")
    plt.title(f"Tempo vs {pendulum_type}")

    plt.legend()
    plt.tight_layout()

    plt.show()

### ----------------------------------------- 3) FUNCTION TO DETECT THE CROP INTERVAL --------------------------------------------------------- ###

def auto_detect_crop_interval(vector_time, vector_distance, noise_threshold_ratio = 0.05, skip_initial_peaks = 1, min_peaks_to_keep = 15):
    
    vector_distance = np.asarray(vector_distance)
    
    peaks, _ = find_peaks(vector_distance, distance = 5)
    
    if len(peaks) < min_peaks_to_keep:

        peaks, _ = find_peaks(vector_distance, distance = 2)

        if len(peaks) == 0:

            raise ValueError("Nenhum pico encontrado no sinal.")

    peaks = np.sort(peaks)
    
    max_peak_idx_in_list = np.argmax(vector_distance[peaks])
    
    start_peak_list_idx = min(max_peak_idx_in_list + skip_initial_peaks, len(peaks) - 1)
    idx_start = peaks[start_peak_list_idx]

    analytic_signal = hilbert(vector_distance)
    envelope = np.abs(analytic_signal)
    
    window_len = max(5, int(len(vector_distance) * 0.02))
    envelope_smooth = np.convolve(envelope, np.ones(window_len)/window_len, mode = 'same')
    
    max_amplitude = envelope_smooth[idx_start]
    threshold = max_amplitude * noise_threshold_ratio
    
    below_threshold_indices = np.where((envelope_smooth < threshold) & (np.arange(len(envelope_smooth)) > idx_start))[0]
    
    if len(below_threshold_indices) > 0:

        idx_end_candidate = below_threshold_indices[0]

    else:

        idx_end_candidate = len(vector_time) - 1

    min_required_peak_idx = min(start_peak_list_idx + min_peaks_to_keep, len(peaks) - 1)
    idx_min_guaranteed = peaks[min_required_peak_idx]
    
    idx_end = max(idx_end_candidate, idx_min_guaranteed)

    return idx_start, idx_end

### -------------------------------------------- 4) FUNCTION FOR INITIAL FITTING OF THE EXPERIMENTAL DATA -------------------------------------- ###

def initial_fitting_eperimental_data(vector_time, vector_distance_p1, vector_distance_p2, value_index_cut, value_last_time):
    
    last_index = np.argmin(np.abs(vector_time - value_last_time))

    vector_time_cut = vector_time[value_index_cut:last_index+1]
    vector_time_cut = vector_time_cut - vector_time_cut[0]
    vector_distance_p1_cut = vector_distance_p1[value_index_cut:last_index+1]
    vector_distance_p2_cut = vector_distance_p2[value_index_cut:last_index+1]

    return vector_time_cut, vector_distance_p1_cut, vector_distance_p2_cut

### ------------------------------- 5) FUNCTION TO CREATE THE POSITIVE FREQUENCIES VECTOR ------------------------------------------------------ ###

def function_positive_frequencies(vector_time):

    dt = np.mean(np.diff(vector_time))

    n = len(vector_time)

    vector_positive_frequencies = np.fft.rfftfreq(n, d=dt)

    return vector_positive_frequencies

### ------------------------------------------------ 6) FUNCTION FOR FFT ANALYSIS ------------------------------------------------------------- ###

def fft_analysis_pendulum(vector_positive_frequencies, vector_pendulum, pendulum_type, case_type):
    
    save_dir = f"fft_figures_{case_type}_{pendulum_type}"

    os.makedirs(save_dir, exist_ok=True)

    n = len(vector_pendulum)

    fft_p = np.fft.fft(vector_pendulum)
    fft_p_normalized = fft_p / n

    n_half = n // 2

    fft_half = fft_p_normalized[:n_half + 1]

    real_fft = np.real(fft_half)
    imag_fft = np.imag(fft_half)

    amplitude = np.abs(fft_half)

    if n_half > 1:

        amplitude[1:n_half] *= 2

    phase = np.angle(fft_half)

    plt.rcParams.update({"font.size": 25, "axes.labelsize": 25, "axes.titlesize": 22, "xtick.labelsize": 25, "ytick.labelsize": 25, "legend.fontsize": 20})

    plt.figure(figsize = (8, 4))
    plt.plot(vector_positive_frequencies, real_fft, "-o", markersize = 2)
    plt.title(f"Parte real da FFT - {pendulum_type}")
    plt.xlabel("f (Hz)")
    plt.ylabel("Real")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(os.path.join(save_dir, f"{pendulum_type}_fft_real.png"),dpi = 300)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(vector_positive_frequencies, imag_fft, "-o", markersize=2)
    plt.title(f"Parte imaginária da FFT - {pendulum_type}")
    plt.xlabel("f (Hz)")
    plt.ylabel("Im")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(os.path.join(save_dir, f"{pendulum_type}_fft_imag.png"), dpi = 300)
    plt.close()

    plt.figure(figsize = (8, 4))
    plt.plot(vector_positive_frequencies, amplitude, "-o", markersize = 2)
    plt.title(f"Espectro de magnitude do {pendulum_type}")
    plt.xlabel("f (Hz)")
    plt.ylabel("|Y|")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(os.path.join(save_dir, f"{pendulum_type}_fft_amplitude.png"), dpi = 300)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(vector_positive_frequencies, phase, "-o", markersize=2)
    plt.title(f"Espectro da fase do {pendulum_type}")
    plt.xlabel("f (Hz)")
    plt.ylabel("θ (rad)")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(os.path.join(save_dir, f"{pendulum_type}_fft_phase.png"), dpi = 300)
    plt.close()

    dictionary_fft = {"fft": fft_p_normalized, "real": real_fft, "imag": imag_fft, "amplitude": amplitude, "phase": phase}

    return dictionary_fft

### --------------------------------------- 7) FUNCTION TO GET THE PEAKS FROM FFT ANALYSIS ---------------------------------------------------- ###

def get_two_largest_fft_components(vector_positive_frequencies, vector_amplitude, vector_phase):

    vector_positive_frequencies = np.asarray(vector_positive_frequencies)

    vector_amplitude = np.asarray(vector_amplitude)

    vector_phase = np.asarray(vector_phase)

    max_amp = np.max(vector_amplitude)

    peaks_indices, properties = find_peaks(vector_amplitude, prominence = 0.01 * max_amp, distance = 2)

    if len(peaks_indices) < 2:
        peaks_indices, _ = find_peaks(vector_amplitude, distance = 2)

    sorted_by_amp = sorted(peaks_indices, key = lambda idx: vector_amplitude[idx], reverse = True)

    idx1 = sorted_by_amp[0]
    idx2 = sorted_by_amp[1]

    f1, f2 = vector_positive_frequencies[idx1], vector_positive_frequencies[idx2]
    a1, a2 = vector_amplitude[idx1], vector_amplitude[idx2]
    p1, p2 = vector_phase[idx1], vector_phase[idx2]

    peaks = [(f1, a1, p1, idx1), (f2, a2, p2, idx2)]
    peaks_sorted = sorted(peaks, key = lambda x: x[0])

    dictionary_peaks = {"peaks_frequencies": (peaks_sorted[0][0], peaks_sorted[1][0]), "peaks_amplitudes": (peaks_sorted[0][1], peaks_sorted[1][1]), "peaks_phases": (peaks_sorted[0][2], peaks_sorted[1][2]), "peaks_indices": (peaks_sorted[0][3], peaks_sorted[1][3])}

    return dictionary_peaks

### ----------------------------------------- 8) FUNCTION TO ESTIMATE THE DECAY RATE ---------------------------------------------------------- ###

def decay_rate(vector_time_cut, vector_distance_pendulum_cut):
   
    vector_time_cut = np.asarray(vector_time_cut)

    vector_distance_pendulum_cut = np.asarray(vector_distance_pendulum_cut)

    peaks, _ = find_peaks(vector_distance_pendulum_cut)

    if len(peaks) < 2:

        raise ValueError("Less than 2 peaks found.")

    peak_times = vector_time_cut[peaks]
    peak_amps = np.abs(vector_distance_pendulum_cut[peaks])

    log_amp = np.log(peak_amps)

    # log(A) = -μ t + c
    coeffs = np.polyfit(peak_times, log_amp, 1)

    mu = -coeffs[0]

    return np.round(mu, 7)

### ------------------------------------ 9) FUNCTION FOR DEFINING THE MATHEMATICAL MODEL OF THE PENDULUM --------------------------------------- ###

def mathematical_model(t, mu, a1, a2, w1, w2, phi1, phi2):

    expression_model = np.exp(-mu * t) * (a1 * np.sin(w1 * t + phi1) + a2 * np.sin(w2 * t + phi2))

    return expression_model

### ---------------------------------------------- 10) MODEL FITTING FUNCTION FOR EXPERIMENTAL DATA ------------------------------------------- ###

def pendulum_fitting(model, t_data, y_data, mu1, A1, A2, w1, w2, phi1, phi2, maxfev = 10000, verbose = True):

    p0 = [mu1, A1, A2, w1, w2, phi1, phi2]

    params, covariance = curve_fit(model, t_data, y_data, p0 = p0, maxfev = maxfev)

    params = np.array(params, dtype=float)

    keys = ["mu1", "a11", "a12", "w11", "w12", "phi11", "phi12"]

    best_fit_parameters = dict(zip(keys, params))

    residuals = y_data - model(t_data, *params)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_data - np.mean(y_data))**2)

    n = len(y_data)
    p = len(params)

    r2 = 1 - ss_res / ss_tot
    adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    if verbose:

        print(best_fit_parameters)
        print(f"Adjusted R²: {adjusted_r2:.6f}")

    return params, covariance, best_fit_parameters, adjusted_r2

### --------------------------- 11) INSTRUCTION FOR THE GRAPH OF EXPERIMENTAL DATA AND THE THEORETICAL MODEL ---------------------------------- ###

def plot_fit_pendulum(theoretical_model, t_data, y_data, adjusted_params, pendulum_type, round_adjusted_r2_p, t_max):

    if t_max is None:

        t_max = np.max(t_data)

    t_fit = np.linspace(0, t_max, 5000)

    y_fit = theoretical_model(t_fit, *adjusted_params)

    mask = t_data <= t_max

    t_data_plot = t_data[mask]
    y_data_plot = y_data[mask]

    plt.figure(figsize=(10,5))

    plt.plot(t_fit, y_fit, color = "blue", linewidth = 2, label = "Ajuste"
    )

    plt.scatter(t_data_plot, y_data_plot, color = "red", s = 15, label = "Dados experimentais")

    plt.xlabel("Tempo (s)")
    plt.ylabel("Deslocamento (cm)")
    plt.title(f"{pendulum_type.capitalize()}: Ajuste x Dados - $R^2$ = {round_adjusted_r2_p}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.show() 

### ----------------------------------- 12) INSTRUCTION TO PLOT THE TWO PENDULUMS`S FIT -------------------------------------------------------- ###

def plot_two_pendulums(theoretical_model,t_data,y1_data,y2_data,params_p1, params_p2, t_max, string_l, round_adjusted_r2_p1, round_adjusted_r2_p2, displacement = 40):

    if t_max is None:

        t_max = np.max(t_data)

    mask = t_data <= t_max

    t_data_plot = t_data[mask]
    y1_data_plot = y1_data[mask]
    y2_data_plot = y2_data[mask]

    t_fit = np.linspace(0, t_max, 5000)

    y1_fit = theoretical_model(t_fit, *params_p1)

    y2_fit = (theoretical_model(t_fit, *params_p2) - displacement)

    y2_data_shifted = y2_data_plot - displacement

    plt.figure(figsize = (12, 6))

    plt.title(f"Distância de acoplamento: {string_l} cm, Pêndulo 1 - $R^{2}$ = {round_adjusted_r2_p1}, Pêndulo 2 - $R^{2} = {round_adjusted_r2_p2}$")

    plt.scatter(t_data_plot, y1_data_plot, marker = "o", facecolors = "none", edgecolors = "black", s = 80, label = "Dados p1")

    plt.plot(t_fit, y1_fit, color = "darkgreen", linewidth = 3, label = "Modelo p1")

    plt.scatter(t_data_plot, y2_data_shifted, marker = "s", facecolors = "none", edgecolors = "black", s = 80, label = "Dados p2")

    plt.plot(t_fit, y2_fit, color = "purple", linewidth = 3, label = "Modelo p2")

    plt.xlabel("Tempo (s)", fontsize = 30)
    plt.ylabel("Deslocamento (cm)", fontsize = 30)

    plt.grid(True, linestyle = "--", color = "gray", alpha = 0.7)

    plt.legend(loc = "best", ncol = 2, frameon = True)

    plt.tight_layout()

    plt.show()

### ----------------------------------------- 12) INSTRUCTION TO PLOT THE TWO PENDULUMNS`S FIT ------------------------------------------------- ###

def plot_fft_comparison(frequencies, amplitude_p1, amplitude_p2, string_l, peak_freqs = None, peak_amps = None, freq_min = 0.5, freq_max = 1.0, amp_min = 0, amp_max = None):

    plt.figure(figsize = (10, 6))

    plt.title(f"Distância de acoplamento: {string_l} cm")

    plt.plot(frequencies, amplitude_p1, color = "darkgreen", linewidth = 2, label = "Pêndulo 1")

    plt.plot(frequencies, amplitude_p2, color = "purple", linewidth = 2, label = "Pêndulo 2")

    if amp_max is None:

        amp_max = 1.1 * max(np.max(amplitude_p1), np.max(amplitude_p2))

    plt.xlim(freq_min, freq_max)
    plt.ylim(amp_min, amp_max)

    plt.xlabel("Frequência (Hz)", fontsize = 30)
    plt.ylabel("Magnitude (u.a.)", fontsize = 30)

    plt.grid(True, linestyle = "--", color = "gray", alpha = 0.7)

    plt.legend()

    if peak_freqs is not None and peak_amps is not None:

        colors = ["red", "blue", "orange", "black"]

        dx = 0.06 * (freq_max - freq_min)
        dy = 0.06 * (amp_max - amp_min)

        for i, (f_peak, a_peak) in enumerate(zip(peak_freqs, peak_amps)):

            sign = (-1)**i

            plt.annotate(f"{f_peak:.4f} Hz", xy = (f_peak, a_peak), xytext = (f_peak + sign*dx, a_peak + dy), fontsize = 18, fontweight = "bold", color = colors[i % len(colors)], arrowprops=dict(arrowstyle = "->", lw = 2, color = colors[i % len(colors)]))

    plt.tight_layout()

    plt.show()

### ------------------------------------------------------------- MAIN ------------------------------------------------------------------------- ###

def main():

    case_type = "Caso_330"
    file_name = f"Dados_{case_type}.txt"

    l_str = "33,0"

    time, distance_p1, distance_p2 = read_experimental_data(file_name)

    pendulum_type1 = "pêndulo 1"
    pendulum_type2 = "pêndulo 2"

    plot_time_versus_pendulum(time, distance_p1, pendulum_type1)

    idx_start, idx_end = auto_detect_crop_interval(time,  distance_p1, noise_threshold_ratio = 0.04, skip_initial_peaks = 1, min_peaks_to_keep = 20)

    time_cut = time[idx_start:idx_end+1] - time[idx_start]
    distance_p1_cut = distance_p1[idx_start:idx_end+1]
    distance_p2_cut = distance_p2[idx_start:idx_end+1]

    t_max = 30

    print(f"\n--- Processamento Automático: {case_type} ---")
    print(f"Quantidade de dados empregados na análise: {len(time_cut)}")
    print(f"Janela temporal selecionada: 0.0s até {t_max:.2f}s")

    # Gráfico dos dados cortados
    plot_time_versus_pendulum(time_cut, distance_p2_cut, pendulum_type2)

    # Vetor de frequências positivas ajustado ao tamanho do recorte
    positive_frequencies = function_positive_frequencies(time_cut)

    # -------------------------------------------------- PÊNDULO 1 -------------------------------------------------- #

    fft_p1_results = fft_analysis_pendulum(positive_frequencies, distance_p1_cut, pendulum_type1, case_type)
    fft_amplitude_p1 = fft_p1_results["amplitude"]
    fft_phase_p1 = fft_p1_results["phase"]

    # Obtenção dos picos usando a Solução 1 com 'prominence'
    results_peaks_p1 = get_two_largest_fft_components(positive_frequencies, fft_amplitude_p1, fft_phase_p1)

    # Estimativas iniciais (Pêndulo 1)
    mu1 = decay_rate(time_cut, distance_p1_cut)
    print("\nPêndulo 1 - Taxa de decaimento μ =", mu1)

    f11, f12 = results_peaks_p1["peaks_frequencies"]
    A11, A12 = results_peaks_p1["peaks_amplitudes"]
    phi11, phi12 = results_peaks_p1["peaks_phases"]
    w11 = 2 * np.pi * f11
    w12 = 2 * np.pi * f12

    print("\nFrequências dos picos do pêndulo 1:")
    print(f"f1 = {f11:.4f} Hz | f2 = {f12:.4f} Hz")

    print("\nFrequências angulares dos picos do pêndulo 1:")
    print(f"w1 = {w11:.4f} rad/s | w2 = {w12:.4f} rad/s")

    print("\nAmplitudes dos picos do pêndulo 1:")
    print(f"A1 = {A11:.4f} | A2 = {A12:.4f}")

    print("\nÂngulos de fase dos picos do pêndulo 1:")
    print(f"phi1 = {phi11:.4f} rad | phi2 = {phi12:.4f} rad")

    params_p1, cov_p1, best_fit_p1, adj_r2_p1 = pendulum_fitting(mathematical_model, time_cut, distance_p1_cut,mu1, A11, A12, w11, w12, phi11, phi12, maxfev = 10000, verbose = True)
    
    round_adjusted_r2_p1 = round(adj_r2_p1, 3)
    
    plot_fit_pendulum(mathematical_model, time_cut, distance_p1_cut, params_p1,pendulum_type1, round_adjusted_r2_p1, t_max)

    uncertanties_p1 = np.sqrt(np.diag(cov_p1))
    print("Incertezas dos parâmetros do pêndulo 1:", uncertanties_p1)

    # -------------------------------------------------- PÊNDULO 2 -------------------------------------------------- #

    fft_p2_results = fft_analysis_pendulum(positive_frequencies, distance_p2_cut, pendulum_type2, case_type)
    fft_amplitude_p2 = fft_p2_results["amplitude"]
    fft_phase_p2 = fft_p2_results["phase"]

    results_peaks_p2 = get_two_largest_fft_components(positive_frequencies, fft_amplitude_p2, fft_phase_p2)

    mu2 = decay_rate(time_cut, distance_p2_cut)
    print("\nPêndulo 2 - Taxa de decaimento μ =", mu2)

    f21, f22 = results_peaks_p2["peaks_frequencies"]
    A21, A22 = results_peaks_p2["peaks_amplitudes"]
    phi21, phi22 = results_peaks_p2["peaks_phases"]
    w21 = 2 * np.pi * f21
    w22 = 2 * np.pi * f22

    print("\nFrequências dos picos do pêndulo 2:")
    print(f"f1 = {f21:.4f} Hz | f2 = {f22:.4f} Hz")

    print("\nFrequências angulares dos picos do pêndulo 2:")
    print(f"w1 = {w21:.4f} rad/s | w2 = {w22:.4f} rad/s")

    print("\nAmplitudes dos picos do pêndulo 2:")
    print(f"A1 = {A21:.4f} | A2 = {A22:.4f}")

    print("\nÂngulos de fase dos picos do pêndulo 2:")
    print(f"phi1 = {phi21:.4f} rad | phi2 = {phi22:.4f} rad")

    params_p2, cov_p2, best_fit_p2, adj_r2_p2 = pendulum_fitting(mathematical_model, time_cut, distance_p2_cut,mu2, A21, A22, w21, w22, phi21, phi22, maxfev = 10000, verbose = True)
    
    round_adjusted_r2_p2 = round(adj_r2_p2, 3)

    plot_fit_pendulum(mathematical_model, time_cut, distance_p2_cut, params_p2, pendulum_type2, round_adjusted_r2_p2, t_max)
    
    uncertanties_p2 = np.sqrt(np.diag(cov_p2))
    print("Incertezas dos parâmetros do pêndulo 2:", uncertanties_p2)

    plot_two_pendulums(mathematical_model, time_cut, distance_p1_cut, distance_p2_cut, params_p1, params_p2, t_max, l_str, round_adjusted_r2_p1, round_adjusted_r2_p2, displacement = 40)

    plot_fft_comparison(positive_frequencies, fft_amplitude_p1, fft_amplitude_p2, l_str, peak_freqs = [f11, f12], peak_amps = [A11, A12], freq_min = 0.5, freq_max = 1.0, amp_min = 0, amp_max = None)

if __name__ == "__main__":
    main()