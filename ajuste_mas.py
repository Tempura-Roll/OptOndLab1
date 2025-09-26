import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import os


# --- 1. Definición de las funciones del MAS para el ajuste ---

def posicion_mas(t, A0, A, omega, phi):
    """Ecuación de posición para el Movimiento Armónico Simple (MAS)."""
    return A0 + A * np.cos(omega * t + phi)


def velocidad_mas(t, A, omega, phi):
    """Ecuación de velocidad para el MAS."""
    # El ajuste encontrará el A y omega efectivos.
    # La amplitud de la velocidad es A_v = A * omega.
    return -A * omega * np.sin(omega * t + phi)


def aceleracion_mas(t, A, omega, phi):
    """Ecuación de aceleración para el MAS."""
    # La amplitud de la aceleración es A_a = A * omega^2.
    return -A * (omega ** 2) * np.cos(omega * t + phi)


def analizar_movimiento(ruta_archivo, t_inicio, t_fin):
    """
    Realiza el análisis completo para un archivo: carga, ajusta y grafica.

    Args:
        ruta_archivo (str): Ruta al archivo CSV.
        t_inicio (float): Tiempo inicial del intervalo de análisis.
        t_fin (float): Tiempo final del intervalo de análisis.
    """
    # --- 2. Carga y preparación de datos ---
    try:
        df = pd.read_csv(ruta_archivo)
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo {ruta_archivo}")
        return

    frecuencia = ruta_archivo.split('/')[-1].split('-')[2]
    print(f"\n--- Analizando datos para la frecuencia: {frecuencia} ---")

    # Seleccionar el intervalo de tiempo para el análisis
    df_intervalo = df[(df['tiempo'] >= t_inicio) & (df['tiempo'] <= t_fin)].copy()
    t = df_intervalo['tiempo']
    x = df_intervalo['posicion']
    v = df_intervalo['velocidad1']
    a = df_intervalo['aceleracion1']

    # Frecuencias angulares de referencia (para valores iniciales del ajuste)
    omegas_ref = {'10Hz': 2.641, '20Hz': 2.956, '30Hz': 2.691}
    omega_inicial = omegas_ref.get(frecuencia, 2.8)  # Usar 2.8 si no se encuentra

    # --- 3. Estimación de parámetros iniciales y Ajuste No Lineal ---

    # Posición
    A0_inicial = np.mean(x)
    A_inicial = (np.max(x) - np.min(x)) / 2.0
    p0_x = [A0_inicial, A_inicial, omega_inicial, 0]
    params_x, _ = curve_fit(posicion_mas, t, x, p0=p0_x)
    print("\nParámetros ajustados para la Posición [A₀, A, ω, φ]:")
    print(params_x)

    # Velocidad
    # Usamos los parámetros A y ω ya ajustados de la posición para mayor consistencia
    p0_v = [params_x[1], params_x[2], params_x[3]]
    params_v, _ = curve_fit(velocidad_mas, t, v, p0=p0_v)
    print("\nParámetros ajustados para la Velocidad [A, ω, φ]:")
    print(params_v)

    # Aceleración
    p0_a = [params_x[1], params_x[2], params_x[3]]
    params_a, _ = curve_fit(aceleracion_mas, t, a, p0=p0_a)
    print("\nParámetros ajustados para la Aceleración [A, ω, φ]:")
    print(params_a)

    # --- 4. Generación de Gráficas Comparativas ---

    # Crear carpeta para guardar las gráficas
    if not os.path.exists('parte1/graficas_ajuste_mas'):
        os.makedirs('parte1/graficas_ajuste_mas')

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axs = plt.subplots(3, 1, figsize=(12, 18), sharex=True)
    fig.suptitle(f'Ajuste No Lineal MAS - Frecuencia {frecuencia}', fontsize=16)

    # Gráfica de Posición
    axs[0].plot(t, x, 'o', label='Datos Experimentales', markersize=4, alpha=0.7)
    axs[0].plot(t, posicion_mas(t, *params_x), 'r-', label='Ajuste MAS')
    axs[0].set_ylabel('Posición (m)')
    axs[0].legend()
    axs[0].set_title('Posición vs. Tiempo')

    # Gráfica de Velocidad
    axs[1].plot(t, v, 'o', label='Datos Experimentales', color='green', markersize=4, alpha=0.7)
    axs[1].plot(t, velocidad_mas(t, *params_v), 'r-', label='Ajuste MAS')
    axs[1].set_ylabel('Velocidad (m/s)')
    axs[1].legend()
    axs[1].set_title('Velocidad vs. Tiempo')

    # Gráfica de Aceleración
    axs[2].plot(t, a, 'o', label='Datos Experimentales', color='purple', markersize=4, alpha=0.7)
    axs[2].plot(t, aceleracion_mas(t, *params_a), 'r-', label='Ajuste MAS')
    axs[2].set_ylabel('Aceleración (m/s²)')
    axs[2].set_xlabel('Tiempo (s)')
    axs[2].legend()
    axs[2].set_title('Aceleración vs. Tiempo')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    ruta_guardado = f'graficas_ajuste_mas/ajuste_completo_{frecuencia}.png'
    plt.savefig(ruta_guardado)
    plt.close()
    print(f"\nGráfica de ajuste guardada en: {ruta_guardado}")


def main():
    """
    Función principal para ejecutar el análisis en todos los archivos.
    """
    archivos = [
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-10Hz_promedio.csv",
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-20Hz_promedio.csv",
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-30Hz_promedio.csv"
    ]

    # Definimos un intervalo de tiempo donde la señal es estable y periódica
    # para mejorar la calidad del ajuste.
    tiempo_inicio_analisis = 5.0  # segundos
    tiempo_fin_analisis = 10.0  # segundos

    for archivo in archivos:
        analizar_movimiento(archivo, tiempo_inicio_analisis, tiempo_fin_analisis)


if __name__ == "__main__":
    main()