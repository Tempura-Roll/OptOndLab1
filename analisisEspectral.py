import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
import os


def analisis_espectral(ruta_archivo, t_inicio=5.0, t_fin=10.0):
    """
    Realiza un análisis espectral de la señal de aceleración de un
    experimento de biela-manivela.

    Args:
        ruta_archivo (str): Ruta al archivo CSV.
        t_inicio (float): Tiempo inicial del intervalo para análisis.
        t_fin (float): Tiempo final del intervalo para análisis.
    """
    # --- 1. Carga y preparación de los datos ---
    try:
        df = pd.read_csv(ruta_archivo)
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo {ruta_archivo}")
        return

    frecuencia_exp = ruta_archivo.split('/')[-1].split('-')[2]
    print(f"\n--- Iniciando Análisis Espectral para: {frecuencia_exp} ---")

    # Seleccionar intervalo periódico y extraer señales
    df_intervalo = df[(df['tiempo'] >= t_inicio) & (df['tiempo'] <= t_fin)].copy()
    t = df_intervalo['tiempo'].values
    a = df_intervalo['aceleracion1'].values
    N = len(t)

    if N < 2:
        print("No hay suficientes datos en el intervalo seleccionado.")
        return

    # Calcular la frecuencia de muestreo promedio en el intervalo
    fs = 1 / np.mean(np.diff(t))

    # --- 2. Aplicación de la Transformada de Fourier (DFT) ---
    yf = fft(a)
    xf = fftfreq(N, 1 / fs)

    # Nos quedamos con la mitad positiva del espectro
    xf_pos = xf[:N // 2]

    # Amplitud (normalizada) y Fase
    amplitudes = 2.0 / N * np.abs(yf[0:N // 2])
    fases = np.angle(yf[0:N // 2])

    # --- 3. Identificación de los dos armónicos dominantes ---
    # Ignoramos el componente DC (frecuencia cero) para la búsqueda de picos
    indices_picos = np.argsort(amplitudes[1:])[-2:] + 1

    f1, f2 = xf_pos[indices_picos]
    A1, A2 = amplitudes[indices_picos]
    phi1, phi2 = fases[indices_picos]

    # Ordenar por frecuencia
    if f1 > f2:
        f1, f2 = f2, f1
        A1, A2 = A2, A1
        phi1, phi2 = phi2, phi1

    # --- 4. Presentación de Resultados ---
    print("\nResultados de los Armónicos Dominantes:")
    print("-------------------------------------------------")
    print(f"| Armónico | Frecuencia (Hz) | Amplitud (m/s²) | Fase (rad) |")
    print("-------------------------------------------------")
    print(f"|    1     |      {f1:8.3f}   |      {A1:8.3f}    |   {phi1:8.3f}  |")
    print(f"|    2     |      {f2:8.3f}   |      {A2:8.3f}    |   {phi2:8.3f}  |")
    print("-------------------------------------------------")

    # --- 5. Reconstrucción de la señal con dos armónicos ---
    a_reconstruida = A1 * np.cos(2 * np.pi * f1 * t + phi1) + \
                     A2 * np.cos(2 * np.pi * f2 * t + phi2)

    # --- 6. Generación de Gráficas ---
    if not os.path.exists('graficas_analisis_espectral'):
        os.makedirs('graficas_analisis_espectral')

    plt.style.use('seaborn-v0_8-whitegrid')

    # Gráfica 1: Espectro de Amplitudes
    plt.figure(figsize=(12, 6))
    plt.plot(xf_pos, amplitudes, color='b', alpha=0.7)
    plt.plot(f1, A1, 'x', color='red', markersize=10, label=f'1er Armónico: {f1:.2f} Hz')
    plt.plot(f2, A2, 'o', color='green', markersize=8, label=f'2do Armónico: {f2:.2f} Hz')
    plt.title(f'Espectro de Amplitudes de la Aceleración - {frecuencia_exp}', fontsize=16)
    plt.xlabel('Frecuencia (Hz)', fontsize=12)
    plt.ylabel('Amplitud (m/s²)', fontsize=12)
    plt.xlim(0, f2 * 1.5)  # Limitar el eje x para mejor visualización
    plt.legend()
    plt.grid(True)
    ruta1 = f'graficas_analisis_espectral/espectro_{frecuencia_exp}.png'
    plt.savefig(ruta1)
    plt.close()
    print(f"\nGráfica del espectro guardada en: {ruta1}")

    # Gráfica 2: Señal Original vs. Reconstruida
    plt.figure(figsize=(12, 6))
    plt.plot(t, a, label='Señal Original a(t)', color='k', linewidth=2)
    plt.plot(t, a_reconstruida, label='Señal Reconstruida (2 Armónicos)', color='r', linestyle='--', linewidth=2.5)
    plt.title(f'Comparación de Señal Original vs. Reconstruida - {frecuencia_exp}', fontsize=16)
    plt.xlabel('Tiempo (s)', fontsize=12)
    plt.ylabel('Aceleración (m/s²)', fontsize=12)
    plt.legend()
    plt.grid(True)
    ruta2 = f'graficas_analisis_espectral/comparacion_{frecuencia_exp}.png'
    plt.savefig(ruta2)
    plt.close()
    print(f"Gráfica de comparación guardada en: {ruta2}")


def main():
    """Función principal que ejecuta el análisis para todos los archivos."""
    archivos = [
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-10Hz_promedio.csv",
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-20Hz_promedio.csv",
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-30Hz_promedio.csv"
    ]
    for archivo in archivos:
        analisis_espectral(archivo)


if __name__ == "__main__":
    main()