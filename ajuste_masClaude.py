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
    return -A * omega * np.sin(omega * t + phi)


def aceleracion_mas(t, A, omega, phi):
    """Ecuación de aceleración para el MAS."""
    return -A * (omega ** 2) * np.cos(omega * t + phi)


def calcular_r_squared(y_real, y_pred):
    """Calcula el coeficiente de determinación R²"""
    ss_res = np.sum((y_real - y_pred) ** 2)
    ss_tot = np.sum((y_real - np.mean(y_real)) ** 2)
    return 1 - (ss_res / ss_tot)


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

    # Validación de datos
    if len(df_intervalo) == 0:
        print(f"Warning: No hay datos en el intervalo [{t_inicio}, {t_fin}]")
        return

    t = df_intervalo['tiempo'].values
    x = df_intervalo['posicion'].values
    v = df_intervalo['velocidad1'].values
    a = df_intervalo['aceleracion1'].values

    # Frecuencias angulares de referencia (valores iniciales del ajuste)
    omegas_ref = {'10Hz': 2.641, '20Hz': 2.956, '30Hz': 2.961}
    omega_inicial = omegas_ref.get(frecuencia, 2.8)

    # --- 3. Estimación de parámetros iniciales ---

    # Parámetros iniciales más robustos
    A0_inicial = np.mean(x)
    A_inicial = (np.max(x) - np.min(x)) / 2.0
    phi_inicial = 0  # Fase inicial

    print(f"Parámetros iniciales estimados:")
    print(f"A₀ = {A0_inicial:.4f} m")
    print(f"A = {A_inicial:.4f} m")
    print(f"ω = {omega_inicial:.4f} rad/s")
    print(f"Frecuencia estimada: {omega_inicial / (2 * np.pi):.3f} Hz")

    # --- 4. Ajuste No Lineal ---

    try:
        # Posición
        p0_x = [A0_inicial, A_inicial, omega_inicial, phi_inicial]
        params_x, cov_x = curve_fit(posicion_mas, t, x, p0=p0_x, maxfev=2000)

        # Usar parámetros consistentes para velocidad y aceleración
        # (sin A₀ que no aplica para derivadas)
        p0_va = [params_x[1], params_x[2], params_x[3]]  # A, ω, φ de posición

        # Velocidad
        params_v, cov_v = curve_fit(velocidad_mas, t, v, p0=p0_va, maxfev=2000)

        # Aceleración
        params_a, cov_a = curve_fit(aceleracion_mas, t, a, p0=p0_va, maxfev=2000)

    except RuntimeError as e:
        print(f"Error en el ajuste: {e}")
        return

    # --- 5. Mostrar resultados y validación ---

    print("\n=== RESULTADOS DEL AJUSTE ===")
    print(f"\nPosición [A₀, A, ω, φ]: {params_x}")
    print(f"Velocidad [A, ω, φ]: {params_v}")
    print(f"Aceleración [A, ω, φ]: {params_a}")

    # Calcular R² para cada ajuste
    x_pred = posicion_mas(t, *params_x)
    v_pred = velocidad_mas(t, *params_v)
    a_pred = aceleracion_mas(t, *params_a)

    r2_x = calcular_r_squared(x, x_pred)
    r2_v = calcular_r_squared(v, v_pred)
    r2_a = calcular_r_squared(a, a_pred)

    print(f"\nBondad del ajuste (R²):")
    print(f"Posición: {r2_x:.4f}")
    print(f"Velocidad: {r2_v:.4f}")
    print(f"Aceleración: {r2_a:.4f}")

    # Verificar consistencia entre parámetros
    print(f"\nVerificación de consistencia:")
    print(f"ω promedio: {np.mean([params_x[2], params_v[1], params_a[1]]):.4f} rad/s")
    print(f"A promedio: {np.mean([params_x[1], params_v[0], params_a[0]]):.4f} m")

    # --- 6. Generación de Gráficas ---

    os.makedirs('parte1/graficas_ajuste_mas', exist_ok=True)

    plt.style.use('default')  # Cambio para mayor compatibilidad
    fig, axs = plt.subplots(3, 1, figsize=(12, 16), sharex=True)
    fig.suptitle(f'Ajuste No Lineal MAS - Frecuencia {frecuencia}', fontsize=16)

    # Posición
    axs[0].plot(t, x, 'bo', label='Datos Experimentales', markersize=3, alpha=0.6)
    axs[0].plot(t, x_pred, 'r-', label=f'Ajuste MAS (R²={r2_x:.3f})', linewidth=2)
    axs[0].set_ylabel('Posición (m)')
    axs[0].legend()
    axs[0].set_title('Posición vs. Tiempo')
    axs[0].grid(True, alpha=0.3)

    # Velocidad
    axs[1].plot(t, v, 'go', label='Datos Experimentales', markersize=3, alpha=0.6)
    axs[1].plot(t, v_pred, 'r-', label=f'Ajuste MAS (R²={r2_v:.3f})', linewidth=2)
    axs[1].set_ylabel('Velocidad (m/s)')
    axs[1].legend()
    axs[1].set_title('Velocidad vs. Tiempo')
    axs[1].grid(True, alpha=0.3)

    # Aceleración
    axs[2].plot(t, a, 'mo', label='Datos Experimentales', markersize=3, alpha=0.6)
    axs[2].plot(t, a_pred, 'r-', label=f'Ajuste MAS (R²={r2_a:.3f})', linewidth=2)
    axs[2].set_ylabel('Aceleración (m/s²)')
    axs[2].set_xlabel('Tiempo (s)')
    axs[2].legend()
    axs[2].set_title('Aceleración vs. Tiempo')
    axs[2].grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    ruta_guardado = f'graficas_ajuste_mas/ajuste_completo_{frecuencia}.png'
    plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nGráfica guardada en: {ruta_guardado}")


def main():
    """
    Función principal para ejecutar el análisis en todos los archivos.
    """
    archivos = [
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-10Hz_promedio.csv",
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-20Hz_promedio.csv",
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-30Hz_promedio.csv"
    ]

    # Intervalo de tiempo donde la señal es estable y periódica
    tiempo_inicio_analisis = 5.0  # segundos
    tiempo_fin_analisis = 10.0  # segundos

    print("=== ANÁLISIS DE MOVIMIENTO ARMÓNICO SIMPLE ===")
    print("Guía de Laboratorio: Sistema Biela-Manivela")
    print(f"Intervalo de análisis: {tiempo_inicio_analisis} - {tiempo_fin_analisis} s")

    for archivo in archivos:
        analizar_movimiento(archivo, tiempo_inicio_analisis, tiempo_fin_analisis)

    print("\n=== ANÁLISIS COMPLETADO ===")


if __name__ == "__main__":
    main()