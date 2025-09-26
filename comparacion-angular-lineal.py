import pandas as pd
import matplotlib.pyplot as plt
import os


def graficar_posicion_vs_angulo(ruta_archivo, t_inicio=5.0, t_fin=15.0):
    """
    Carga datos de un experimento de biela-manivela y grafica la posición
    lineal del pistón (x) en función del ángulo de la manivela (θ).

    Args:
        ruta_archivo (str): La ruta al archivo CSV.
        t_inicio (float): Tiempo inicial para acotar los datos y obtener una
                          visualización clara de varios ciclos.
        t_fin (float): Tiempo final del intervalo de análisis.
    """
    # --- 1. Carga y preparación de datos ---
    try:
        df = pd.read_csv(ruta_archivo)
    except FileNotFoundError:
        print(f"Error: No se pudo encontrar el archivo: {ruta_archivo}")
        return

    # Extraer la frecuencia del nombre del archivo para el título
    try:
        frecuencia = ruta_archivo.split('/')[-1].split('-')[2]
    except IndexError:
        frecuencia = "desconocida"

    print(f"--- Generando gráfica para la frecuencia: {frecuencia} ---")

    # Acotar los datos a un intervalo donde el movimiento es estable
    df_intervalo = df[(df['tiempo'] >= t_inicio) & (df['tiempo'] <= t_fin)]

    # Extraer las columnas de interés
    angulo_rad = df_intervalo['angulo_unwrap']  # Ángulo contínuo
    posicion_m = df_intervalo['posicion']

    # --- 2. Generación de la Gráfica ---
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(12, 7))

    plt.plot(angulo_rad, posicion_m, linestyle='-', marker='.', markersize=4, alpha=0.6,
             label=f'Datos experimentales ({frecuencia})')

    plt.title('Posición del Pistón vs. Ángulo de la Manivela', fontsize=16)
    plt.xlabel('Ángulo de la manivela (θ) [rad]', fontsize=12)
    plt.ylabel('Posición lineal del pistón (x) [m]', fontsize=12)
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)

    # --- 3. Guardar la gráfica ---
    # Crear la carpeta si no existe
    if not os.path.exists('parte2/graficas_posicion_angulo'):
        os.makedirs('parte2/graficas_posicion_angulo')

    ruta_guardado = f'graficas_posicion_angulo/posicion_vs_angulo_{frecuencia}.png'
    plt.savefig(ruta_guardado)
    print(f"Gráfica guardada exitosamente en: {ruta_guardado}")
    plt.close()


def main():
    """
    Función principal que ejecuta el proceso para todos los archivos.
    """
    archivos = [
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-10Hz_promedio.csv",
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-20Hz_promedio.csv",
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-30Hz_promedio.csv"
    ]

    for archivo in archivos:
        graficar_posicion_vs_angulo(archivo)


if __name__ == "__main__":
    main()