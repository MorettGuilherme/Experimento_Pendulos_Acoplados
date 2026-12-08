# University of the State of Rio de Janeiro - UERJ.
# Polytechnic Institute - IPRJ.
# Phd Student: Guilherme Morett.
# Date: June 3, 2026.

# Libraries.
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
import os
from scipy.signal import butter, filtfilt
from tqdm import tqdm
import pandas as pd

"""
Summary

1) Function to read the experimental data.
Input: path to file.
Output: time, distance pendulum 1 and distance pendulum 2 vectors.

2) Instruction for the graph of time versus pendulum distance.
Input: time and pendulum vectores, type of pendulum.
Output: none.

3) Function for getting index of the cutoff element.
Input: distance pendulum 1 vector.
Output: value of the index cut.

4) Function to initial fitting experimental data. 
Input: time, distance pendulum 1 and distance pendulum 2 vectors, value of index cut.
Output: time, distance pendulum 1 and distance pendulum 2 cut vectors.

5) Function to create the positive frequencies vector.
Input: time vector and sample time. 
Output: positive frequencies vector.

6) Fast Fourier Transform Analysis.
Input: distance pendulum and positive frequencies vectors.
Output: fft, real, imaginary, amplitude and phase dictionaries.

7) Function to get the peaks from FFT analysis.
Input: positive frequencies, amplitude and phase vectors.
Output: frequencies, amplitudes, phases and indices from peaks.

8) Function to estimate de decay rate.
Input: time and distance pendulum cut vectors.
Output: value of decay rate.

9) Function for defining the mathematical model of the pendulum.
Input: time, amplitue 0, amplitude 1, amplitude 2, angular frequency 1, angular frequency 2, phase 1 and phase 2.
Output: expression for the mathematical model.

10) Function to model fitting for experimental data.
Input: mathematical model, time cut vector, distance pendulum cut vector, inital guess (mu1, A1, A2, w1, w2, phi1, phi2), a0 value, maxfev and verbose.
Output: parameters, covariance, best fot parameters and adjusted R^2.

11) Instruction for plotting the graph of experimental data and the theoretical model.
Input: mathematical model, time cut vector, distance pendulum cut vector, adjusted parameters, pendulum type and max time value (optional).
Output: none.

12) Instruction to plot the two pendulums' fit.
Input: mathematical model, time cut vector, distance pendulum 1 cut vector, distance pendulum 2 cut vector, pendulum 1 parameters vector, pendulum 2 parameters vector, displacement value and max time value (optional).
Output: none.

"""

### ----------------------------------------------- 1) FUNCTION TO READ THE EXPERIMENTAL DATA -------------------------------------------------- ###

def read_experimental_data(string_filename):

    string_path = Path(string_filename)

    if not string_path.exists():
        raise FileNotFoundError(
            f"File not found:\n{string_path}"
        )

    with string_path.open("r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    first_line = lines[0]
    if ";" in first_line:
        sep = ";"
    elif "\t" in first_line:
        sep = "\t"
    else:
        sep = ","

    data = [line.split(sep) for line in lines]

    Data_Matrix = np.array(data, dtype=float)

    def fill_NaN_values(column):
        
        column = column.copy()

        for i in range(len(column)):
            if np.isnan(column[i]):
                if i == 0:
                    column[i] = 0
                else:
                    column[i] = np.nanmean(column[:i])

        return column

    Data_Matrix_Corrected = np.column_stack([
        fill_NaN_values(Data_Matrix[:, j])
        for j in range(Data_Matrix.shape[1])
    ])

    vector_time = Data_Matrix_Corrected[:, 0]
    vector_distance_p1 = Data_Matrix_Corrected[:, 1]
    vector_distance_p2 = Data_Matrix_Corrected[:, 2]

    vector_time = vector_time-vector_time[0]

    vector_distance_p1 = vector_distance_p1-np.mean(vector_distance_p1)
    vector_distance_p2 = vector_distance_p2-np.mean(vector_distance_p2)

    return vector_time, vector_distance_p1, vector_distance_p2

### ------------------------------------ 2) INSTRUCTION FOR THE GRAPH OF TIME VERSUS PENDULUM DISTANCE ---------------------------------------- ###

def plot_time_versus_pendulum(vector_time, vector_distance_p1, pendulum_type):
  
    plt.figure(figsize=(10, 5))

    plt.rcParams.update({
    "font.size": 18,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18
    })

    plt.plot(
        vector_time,
        vector_distance_p1,
        marker="o",
        linestyle="-",
        linewidth=1,
        markersize=3,
        label=f"{pendulum_type} experimental"
    )

    plt.grid(True, which="both", linestyle="--", alpha=0.6)

    plt.xlabel("Tempo (s)")
    plt.ylabel(f"Deslocamento do {pendulum_type}")
    plt.title(f"Tempo vs {pendulum_type}")

    plt.legend()
    plt.tight_layout()

    plt.show()

### -------------------------------------------- 3) FUNCTION FOR GETTING INDEX OF THE CUTOFF ELEMENT ------------------------------------------ ###

def index_cutoff_element(vector_distance_p1, peak_rank):
    
    vector_distance_p1 = np.asarray(vector_distance_p1)

    unique_values = np.unique(vector_distance_p1)
    unique_values_sorted = np.sort(unique_values)

    if len(unique_values_sorted) < peak_rank:
        raise ValueError(
            f"Vector does not have at least {peak_rank} distinct values."
        )

    # pega o valor correspondente ao pico escolhido
    target_value = unique_values_sorted[-peak_rank]

    indices = np.where(vector_distance_p1 == target_value)[0]

    if len(indices) == 0:
        raise ValueError("Target peak value not found in the vector.")

    return indices[0]

### -------------------------------------------- 4) FUNCTION FOR INITIAL FITTING OF THE EXPERIMENTAL DATA -------------------------------------- ###

def initial_fitting_eperimental_data(vector_time, vector_distance_p1, vector_distance_p2, value_index_cut, value_last_time):
    
    last_index = np.argmin(np.abs(vector_time - value_last_time))

    vector_time_cut = vector_time[value_index_cut:last_index+1]
    vector_time_cut = vector_time_cut - vector_time_cut[0]
    vector_distance_p1_cut = vector_distance_p1[value_index_cut:last_index+1]
    vector_distance_p2_cut = vector_distance_p2[value_index_cut:last_index+1]

    return vector_time_cut, vector_distance_p1_cut, vector_distance_p2_cut

### ------------------------------ 5) FUNCTION TO CREATE THE POSITIVE FREQUENCIES VECTOR ------------------------------------------------------ ###

def function_positive_frequencies(vector_time, value_sample_time=0.05):

    value_sample_frequency = 1.0 / value_sample_time

    number_samples = len(vector_time)
    half_number_samples = number_samples // 2

    vector_positive_frequencies = (
        np.arange(half_number_samples + 1)
        * value_sample_frequency
        / number_samples
    )

    return vector_positive_frequencies

### ------------------------------------------------ 6) FUNCTION FOR FFT ANALYSIS ------------------------------------------------------------- ###

def fft_analysis_pendulum(
    vector_positive_frequencies,
    vector_pendulum,
    pendulum_type,
    case_type
):
    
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

    plt.rcParams.update({
        "font.size": 18,
        "axes.labelsize": 18,
        "axes.titlesize": 18,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 18
    })

    plt.figure(figsize=(8, 4))
    plt.plot(vector_positive_frequencies, real_fft, "-o", markersize=2)
    plt.title(f"Parte real da FFT - {pendulum_type}")
    plt.xlabel("f (Hz)")
    plt.ylabel("Real")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(save_dir, f"{pendulum_type}_fft_real.png"),
        dpi=300
    )
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(vector_positive_frequencies, imag_fft, "-o", markersize=2)
    plt.title(f"Parte imaginária da FFT - {pendulum_type}")
    plt.xlabel("f (Hz)")
    plt.ylabel("Im")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(save_dir, f"{pendulum_type}_fft_imag.png"),
        dpi=300
    )
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(vector_positive_frequencies, amplitude, "-o", markersize=2)
    plt.title(f"Espectro de magnitude do {pendulum_type}")
    plt.xlabel("f (Hz)")
    plt.ylabel("|Y|")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(save_dir, f"{pendulum_type}_fft_amplitude.png"),
        dpi=300
    )
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(vector_positive_frequencies, phase, "-o", markersize=2)
    plt.title(f"Espectro da fase do {pendulum_type}")
    plt.xlabel("f (Hz)")
    plt.ylabel("θ (rad)")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(save_dir, f"{pendulum_type}_fft_phase.png"),
        dpi=300
    )
    plt.close()

    return {
        "fft": fft_p_normalized,
        "real": real_fft,
        "imag": imag_fft,
        "amplitude": amplitude,
        "phase": phase
    }

### --------------------------------------- 7) FUNCTION TO GET THE PEAKS FROM FFT ANALYSIS ---------------------------------------------------- ###

def get_two_largest_fft_components(vector_positive_frequencies, vector_amplitude, vector_phase):
    vector_positive_frequencies = np.asarray(vector_positive_frequencies)
    vector_amplitude = np.asarray(vector_amplitude)
    vector_phase = np.asarray(vector_phase)

    vector_amplitude_copy = vector_amplitude.copy()
    vector_amplitude_copy[0] = 0 

    idx_sorted = np.argsort(vector_amplitude_copy)[::-1]

    idx1 = idx_sorted[0]
    idx2 = idx_sorted[1]

    f1 = vector_positive_frequencies[idx1]
    f2 = vector_positive_frequencies[idx2]

    peaks = [
        (f1, vector_amplitude[idx1], vector_phase[idx1], idx1),
        (f2, vector_amplitude[idx2], vector_phase[idx2], idx2)
    ]

    peaks_sorted = sorted(peaks, key=lambda x: x[0])

    values_peaks_frequencies = (peaks_sorted[0][0], peaks_sorted[1][0])
    values_peaks_amplitudes = (peaks_sorted[0][1], peaks_sorted[1][1])
    values_peaks_phases = (peaks_sorted[0][2], peaks_sorted[1][2])
    values_peaks_indices = (peaks_sorted[0][3], peaks_sorted[1][3])

    return {
        "peaks_frequencies": values_peaks_frequencies,
        "peaks_amplitudes": values_peaks_amplitudes,
        "peaks_phases": values_peaks_phases,
        "peaks_indices": values_peaks_indices
    }

### ----------------------------------------- 8) FUNCTION TO ESTIMATE THE DECAY RATE ---------------------------------------------------------- ###

def decay_rate(vector_time_cut, vector_distance_pendulum_cut):
   
    vector_time_cut = np.asarray(vector_time_cut)
    vector_distance_pendulum_cut = np.asarray(vector_distance_pendulum_cut)

    peaks, _ = find_peaks(vector_distance_pendulum_cut)

    if len(peaks) < 2:
        raise ValueError("Less than 2 peaks found.")

    peak_times = vector_time_cut[peaks]
    peak_amps = np.abs(vector_distance_pendulum_cut[peaks])

    # log linear
    log_amp = np.log(peak_amps)

    # log(A) = -μ t + c
    coeffs = np.polyfit(peak_times, log_amp, 1)

    mu = -coeffs[0]

    return np.round(mu, 7)

### ------------------------------------ 9) FUNCTION FOR DEFINING THE MATHEMATICAL MODEL OF THE PENDULUM --------------------------------------- ###

def mathematical_model(t, mu, a1, a2, w1, w2, phi1, phi2):

    expression_model = np.exp(-mu * t) * (
        a1 * np.sin(w1 * t + phi1) +
        a2 * np.sin(w2 * t + phi2)
    )

    return expression_model

### ---------------------------------------------- 10) MODEL FITTING FUNCTION FOR EXPERIMENTAL DATA ------------------------------------------- ###

def pendulum_fitting(model, t_data, y_data,
                     mu1, A1, A2, w1, w2, phi1, phi2,
                     maxfev=10000, verbose=True):

    p0 = [mu1, A1, A2, w1, w2, phi1, phi2]

    params, covariance = curve_fit(
        model,
        t_data,
        y_data,
        p0=p0,
        maxfev=maxfev
    )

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

def plot_fit_pendulum(theoretical_model, t_data, y_data, adjusted_params, 
                    pendulum_type, round_adjusted_r2_p,
                    t_max):

    if t_max is None:
        t_max = np.max(t_data)

    t_fit = np.linspace(0, t_max, 5000)

    y_fit = theoretical_model(t_fit, *adjusted_params)

    mask = t_data <= t_max

    t_data_plot = t_data[mask]
    y_data_plot = y_data[mask]

    plt.figure(figsize=(10,5))

    plt.plot(
        t_fit,
        y_fit,
        color="blue",
        linewidth=2,
        label="Ajuste"
    )

    plt.scatter(
        t_data_plot,
        y_data_plot,
        color="red",
        s=15,
        label="Dados experimentais"
    )

    plt.xlabel("Tempo (s)")
    plt.ylabel("Deslocamento (cm)")
    plt.title(f"{pendulum_type.capitalize()}: Ajuste x Dados - $R^2$ = {round_adjusted_r2_p}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show() 

### ----------------------------------- 12) INSTRUCTION TO PLOT THE TWO PENDULUMS`S FIT -------------------------------------------------------- ###

def plot_two_pendulums(
    theoretical_model,
    t_data,
    y1_data,
    y2_data,
    params_p1,
    params_p2,
    t_max,
    string_l,
    round_adjusted_r2_p1,
    round_adjusted_r2_p2,
    displacement=25,
):

    if t_max is None:
        t_max = np.max(t_data)

    mask = t_data <= t_max

    t_data_plot = t_data[mask]
    y1_data_plot = y1_data[mask]
    y2_data_plot = y2_data[mask]

    t_fit = np.linspace(0, t_max, 5000)

    y1_fit = theoretical_model(t_fit, *params_p1)

    y2_fit = (
        theoretical_model(t_fit, *params_p2)
        - displacement
    )

    y2_data_shifted = y2_data_plot - displacement

    plt.figure(figsize=(12, 6))

    plt.title(f"Distância de acoplamento: {string_l}, Pêndulo 1 - $R^{2}$ = {round_adjusted_r2_p1}, Pêndulo 2 - $R^{2} = {round_adjusted_r2_p2}$")

    plt.scatter(
        t_data_plot,
        y1_data_plot,
        marker="o",
        facecolors="none",
        edgecolors="black",
        s=80,
        label="Dados p1"
    )

    plt.plot(
        t_fit,
        y1_fit,
        color="darkgreen",
        linewidth=3,
        label="Modelo p1"
    )

    plt.scatter(
        t_data_plot,
        y2_data_shifted,
        marker="s",
        facecolors="none",
        edgecolors="black",
        s=80,
        label="Dados p2"
    )

    plt.plot(
        t_fit,
        y2_fit,
        color="purple",
        linewidth=3,
        label="Modelo p2"
    )

    plt.xlabel("Tempo (s)", fontsize=15)
    plt.ylabel("Deslocamento (cm)", fontsize=15)

    plt.grid(
        True,
        linestyle="--",
        color="gray",
        alpha=0.7
    )

    plt.title

    plt.legend(
    loc="upper right",
    ncol=2,
    frameon=True
    )

    plt.tight_layout()
    plt.show()

### ----------------------------------------- 12) INSTRUCTION TO PLOT THE TWO PENDULUMNS`S FIT ------------------------------------------------- ###

def plot_fft_comparison(
    frequencies,
    amplitude_p1,
    amplitude_p2,
    string_l,
    peak_freqs=None,
    peak_amps=None,
    freq_min=0.5,
    freq_max=1.0,
    amp_min=0,
    amp_max=None
):

    plt.figure(figsize=(10, 6))

    plt.title(f"Distância de acoplamento: {string_l}")

    plt.plot(
        frequencies,
        amplitude_p1,
        color="darkgreen",
        linewidth=2,
        label="Pêndulo 1"
    )

    plt.plot(
        frequencies,
        amplitude_p2,
        color="purple",
        linewidth=2,
        label="Pêndulo 2"
    )

    if amp_max is None:
        amp_max = 1.1 * max(
            np.max(amplitude_p1),
            np.max(amplitude_p2)
        )

    plt.xlim(freq_min, freq_max)
    plt.ylim(amp_min, amp_max)

    plt.xlabel("Frequência (Hz)", fontsize=15)
    plt.ylabel("Magnitude (u.a.)", fontsize=15)

    plt.grid(True, linestyle="--", color="gray", alpha=0.7)

    plt.legend()

    if peak_freqs is not None and peak_amps is not None:

        colors = ["red", "blue", "orange", "black"]

        dx = 0.06 * (freq_max - freq_min)
        dy = 0.06 * (amp_max - amp_min)

        for i, (f_peak, a_peak) in enumerate(
            zip(peak_freqs, peak_amps)
        ):

            sign = (-1)**i

            plt.annotate(
                f"{f_peak:.4f} Hz",
                xy=(f_peak, a_peak),
                xytext=(
                    f_peak + sign*dx,
                    a_peak + dy
                ),
                fontsize=12,
                fontweight="bold",
                color=colors[i % len(colors)],
                arrowprops=dict(
                    arrowstyle="->",
                    lw=2,
                    color=colors[i % len(colors)]
                )
            )

    plt.tight_layout()
    plt.show()
    
def evaluate_fit(
        time,
        distance_p1,
        distance_p2,
        peak_rank,
        last_time):

    try:

        index_cut = index_cutoff_element(distance_p1, peak_rank)

        time_cut, distance_p1_cut, distance_p2_cut = \
            initial_fitting_eperimental_data(
                time,
                distance_p1,
                distance_p2,
                index_cut,
                last_time
            )

        positive_frequencies = function_positive_frequencies(
            time_cut,
            value_sample_time=0.05
        )

        # ---------- Pendulum 1 ----------

        fft_p1 = fft_analysis_pendulum(
            positive_frequencies,
            distance_p1_cut,
            "p1",
            "grid"
        )

        peaks_p1 = get_two_largest_fft_components(
            positive_frequencies,
            fft_p1["amplitude"],
            fft_p1["phase"]
        )

        mu1 = decay_rate(time_cut, distance_p1_cut)

        f11, f12 = peaks_p1["peaks_frequencies"]
        A11, A12 = peaks_p1["peaks_amplitudes"]
        phi11, phi12 = peaks_p1["peaks_phases"]

        params1, cov1, best1, r2_1 = pendulum_fitting(
            mathematical_model,
            time_cut,
            distance_p1_cut,
            mu1,
            A11,
            A12,
            2*np.pi*f11,
            2*np.pi*f12,
            phi11,
            phi12,
            verbose=False
        )

        # ---------- Pendulum 2 ----------

        fft_p2 = fft_analysis_pendulum(
            positive_frequencies,
            distance_p2_cut,
            "p2",
            "grid"
        )

        peaks_p2 = get_two_largest_fft_components(
            positive_frequencies,
            fft_p2["amplitude"],
            fft_p2["phase"]
        )

        mu2 = decay_rate(time_cut, distance_p2_cut)

        f21, f22 = peaks_p2["peaks_frequencies"]
        A21, A22 = peaks_p2["peaks_amplitudes"]
        phi21, phi22 = peaks_p2["peaks_phases"]

        params2, cov2, best2, r2_2 = pendulum_fitting(
            mathematical_model,
            time_cut,
            distance_p2_cut,
            mu2,
            A21,
            A22,
            2*np.pi*f21,
            2*np.pi*f22,
            phi21,
            phi22,
            verbose=False
        )

        return r2_1, r2_2

    except Exception:

        return None
    
def grid_search(
        time,
        distance_p1,
        distance_p2,
        peak_range,
        time_range,
        r2_target = 0.80):

    resultados = []

    melhor = None

    total = len(peak_range) * len(time_range)

    with tqdm(total=total,
              desc="Grid Search") as bar:

        for peak_rank in peak_range:

            for last_time in time_range:

                resultado = evaluate_fit(
                    time,
                    distance_p1,
                    distance_p2,
                    peak_rank,
                    last_time
                )

                if resultado is None:
                    bar.update()
                    continue

                r2_1, r2_2 = resultado

                r2 = (r2_1+r2_2)/2

                resultados.append([
                    peak_rank,
                    last_time,
                    r2_1,
                    r2_2,
                    r2
                ])

                if melhor is None or r2 > melhor["R2"]:

                    melhor = {
                        "peak_rank": peak_rank,
                        "last_time": last_time,
                        "R2": r2,
                        "R2_p1": r2_1,
                        "R2_p2": r2_2
                    }

                    bar.set_postfix(
                        R2=f"{r2:.3f}",
                        peak=peak_rank,
                        t=last_time
                    )

                bar.update()

    tabela = pd.DataFrame(
        resultados,
        columns=[
            "peak_rank",
            "last_time",
            "R2_p1",
            "R2_p2",
            "R2_medio"
        ]
    )

    tabela.sort_values(
        "R2_medio",
        ascending=False,
        inplace=True
    )

    tabela.to_csv(
        "resultado_grid_search.csv",
        index=False
    )

    print("\nMelhor combinação encontrada:")
    print(melhor)

    if melhor["R2"] >= r2_target:
        print(f"\nR² > {r2_target} encontrado!")

    return melhor, tabela

### ------------------------------------------------------------- MAIN ------------------------------------------------------------------------- ###

def main():

    case_type = "Caso_6_275"

    file_name = f"Dados_{case_type}.txt"

    if case_type == "Caso_1_165":

        peak_rank = 2
        t_max = 120
        last_time = 300
        l = "16,5 cm"

    elif case_type == "Caso_2_400":

        peak_rank = 45
        t_max = 10
        last_time = 140
        l = "40,0 cm"

    elif case_type == "Caso_3_490":

        peak_rank = 150
        t_max = 25
        last_time = 250
        l = "49,0 cm"

    elif case_type == "Caso_4_305":

        peak_rank = 45
        t_max = 25
        last_time = 300
        l = "30,5 cm"
        
    elif case_type == "Caso_5_230_1":

        peak_rank = 45
        t_max = 25
        last_time = 160
        l = "23,0 cm"
        
    elif case_type == "Caso_5_230_2":

        peak_rank = 65
        t_max = 25
        last_time = 95
        l = "23,0 cm"
        
    elif case_type == "Caso_6_275":

        peak_rank = 65
        t_max = 25
        last_time = 95
        l = "27,5 cm"
        
    time, distance_p1, distance_p2 = read_experimental_data(file_name)

    pendulum_type1 = "pêndulo 1"

    pendulum_type2 = "pêndulo 2"

    plot_time_versus_pendulum(time, distance_p1, pendulum_type1)
    
    melhor, tabela = grid_search(
    time,
    distance_p1,
    distance_p2,
    peak_range=range(1, 80),
    time_range=np.arange(250, 400, 10),
    r2_target = 0.80
    )

    peak_rank = melhor["peak_rank"]
    last_time = melhor["last_time"]

    print(f"\nUsando peak_rank = {peak_rank}")
    print(f"Usando last_time = {last_time}")

    index_cut = index_cutoff_element(distance_p1, peak_rank)

    time_cut, distance_p1_cut, distance_p2_cut = initial_fitting_eperimental_data(time, distance_p1, distance_p2, index_cut, last_time)

    print(f"Quantidade de dados empregados na análise: {len(time_cut)}")

    plot_time_versus_pendulum(time_cut, distance_p2_cut, pendulum_type2)

    positive_frequencies = function_positive_frequencies(time_cut, value_sample_time=0.05)

    # Pendulum 1.

    fft_p1_results = fft_analysis_pendulum(positive_frequencies, distance_p1_cut, pendulum_type1, case_type)

    fft_amplitude_p1 = fft_p1_results["amplitude"]

    fft_phase_p1 = fft_p1_results["phase"]

    results_peaks_p1 = get_two_largest_fft_components(positive_frequencies, fft_amplitude_p1, fft_phase_p1)

    # Initial estimates.

    mu1 = decay_rate(time_cut, distance_p1_cut)
    print("\nPêndulo 1 - Taxa de decaimento μ =", mu1)

    f11, f12 = results_peaks_p1["peaks_frequencies"]
    A11, A12 = results_peaks_p1["peaks_amplitudes"]
    phi11, phi12 = results_peaks_p1["peaks_phases"]
    w11 = 2*np.pi*f11
    w12 = 2*np.pi*f12

    print("\nFrequências dos picos do pêndulo 1:")
    print(f"f1 = {f11}")
    print(f"f2 = {f12}")

    print("\nFrequências angulares dos picos do pêndulo 1:")
    print(f"w1 = {w11}")
    print(f"w2 = {w12}")

    print("\nAmplitudes dos picos do pêndulo 1:")
    print(f"A1 = {A11}")
    print(f"A2 = {A12}")

    print("\nÂngulos dos picos do pêndulo 1:")
    print(f"phi1 = {phi11}")
    print(f"phi2 = {phi12}")

    params_p1, cov_p1, best_fit_p1, adj_r2_p1 = pendulum_fitting(mathematical_model, time_cut, distance_p1_cut,
                    mu1, A11, A12, w11, w12, phi11, phi12,
                    maxfev=10000, verbose=True)
    
    round_adjusted_r2_p1 = round(adj_r2_p1, 3)
    
    plot_fit_pendulum(mathematical_model, time_cut, distance_p1_cut, params_p1,
                    pendulum_type1, round_adjusted_r2_p1,
                    t_max)

    uncertanties_p1 = np.sqrt(np.diag(cov_p1))

    print("Incertezas dos parâmetros do pêndulo 1:", uncertanties_p1)

    # Pendulum 2.

    fft_p2_results = fft_analysis_pendulum(positive_frequencies, distance_p2_cut, pendulum_type2, case_type)

    fft_amplitude_p2 = fft_p2_results["amplitude"]

    fft_phase_p2 = fft_p2_results["phase"]

    results_peaks_p2 = get_two_largest_fft_components(positive_frequencies, fft_amplitude_p2, fft_phase_p2)

    # Initial estimates.

    mu2 = decay_rate(time_cut, distance_p2_cut)
    print("\nPêndulo 2 - Taxa de decaimento μ =", mu2)

    f21, f22 = results_peaks_p2["peaks_frequencies"]
    A21, A22 = results_peaks_p2["peaks_amplitudes"]
    phi21, phi22 = results_peaks_p2["peaks_phases"]
    w21 = 2*np.pi*f21
    w22 = 2*np.pi*f22

    print("\nFrequências dos picos do pêndulo 2:")
    print(f"f1 = {f21}")
    print(f"f2 = {f22}")

    print("\nFrequências angulares dos picos do pêndulo 2:")
    print(f"w1 = {w21}")
    print(f"w2 = {w22}")

    print("\nAmplitudes dos picos do pêndulo 2:")
    print(f"A1 = {A21}")
    print(f"A2 = {A22}")

    print("\nÂngulos dos picos do pêndulo 2:")
    print(f"phi1 = {phi21}")
    print(f"phi2 = {phi22}")

    params_p2, cov_p2, best_fit_p2, adj_r2_p2 = pendulum_fitting(mathematical_model, time_cut, distance_p2_cut,
                    mu2, A21, A22, w21, w22, phi21, phi22,
                    maxfev=10000, verbose=True)
    
    round_adjusted_r2_p2 = round(adj_r2_p2, 3)

    plot_fit_pendulum(mathematical_model, time_cut, distance_p2_cut, params_p2,
                    pendulum_type2, round_adjusted_r2_p2,
                    t_max)
    
    uncertanties_p2 = np.sqrt(np.diag(cov_p2))

    print("Incertezas dos parâmetros do pêndulo 2:", uncertanties_p2)

    # Two pendulums.

    plot_two_pendulums(
    mathematical_model,
    time_cut,
    distance_p1_cut,
    distance_p2_cut,
    params_p1,
    params_p2, 
    t_max,
    l,
    round_adjusted_r2_p1,
    round_adjusted_r2_p2,
    displacement=25 
    )

    plot_fft_comparison(
    positive_frequencies,
    fft_amplitude_p1,
    fft_amplitude_p2,
    l,
    peak_freqs=[f11, f12],
    peak_amps=[A11, A12],
    freq_min=0.5,
    freq_max=1.0,
    amp_min=0,
    amp_max=None
    )

if __name__ == "__main__":
    main()