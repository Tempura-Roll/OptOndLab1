import pandas as pd
import matplotlib.pyplot as plt
import os


def cargar_datos(ruta_archivo):
    """
    Carga los datos desde un archivo CSV.

    Args:
        ruta_archivo (str): La ruta al archivo CSV.

    Returns:
        pandas.DataFrame: Un DataFrame con los datos cargados.
    """
    try:
        return pd.read_csv(ruta_archivo)
    except FileNotFoundError:
        print(f"Error: El archivo {ruta_archivo} no fue encontrado.")
        return None


def generar_graficas(df, frecuencia):
    """
    Genera y guarda las gráficas de ángulo, velocidad angular y
    aceleración angular vs. tiempo.

    Args:
        df (pandas.DataFrame): DataFrame con los datos del experimento.
        frecuencia (str): Frecuencia de muestreo para títulos y nombres de archivo.
    """
    if df is None:
        return

    # Crear la carpeta 'graficas' si no existe
    if not os.path.exists('parte1/graficas'):
        os.makedirs('parte1/graficas')

    # Gráfica 1: Ángulo vs. Tiempo
    plt.figure(figsize=(10, 6))
    plt.plot(df['tiempo'], df['angulo'], label='Ángulo')
    plt.xlabel('Tiempo (s)')
    plt.ylabel('Ángulo (rad)')
    plt.title(f'Ángulo vs. Tiempo para {frecuencia}')
    plt.grid(True)
    plt.legend()
    plt.savefig(f'graficas/angulo_vs_tiempo_{frecuencia}.png')
    plt.close()
    print(f"Gráfica 'Ángulo vs. Tiempo' para {frecuencia} guardada.")

    # Gráfica 2: Velocidad Angular vs. Tiempo
    plt.figure(figsize=(10, 6))
    plt.plot(df['tiempo'], df['velocidad2'], label='Velocidad Angular', color='orange')
    plt.xlabel('Tiempo (s)')
    plt.ylabel('Velocidad Angular (rad/s)')
    plt.title(f'Velocidad Angular vs. Tiempo para {frecuencia}')
    plt.grid(True)
    plt.legend()
    plt.savefig(f'graficas/velocidad_angular_vs_tiempo_{frecuencia}.png')
    plt.close()
    print(f"Gráfica 'Velocidad Angular vs. Tiempo' para {frecuencia} guardada.")

    # Gráfica 3: Aceleración Angular vs. Tiempo
    plt.figure(figsize=(10, 6))
    plt.plot(df['tiempo'], df['aceleracion2'], label='Aceleración Angular', color='green')
    plt.xlabel('Tiempo (s)')
    plt.ylabel('Aceleración Angular (rad/s²)')
    plt.title(f'Aceleración Angular vs. Tiempo para {frecuencia}')
    plt.grid(True)
    plt.legend()
    plt.savefig(f'graficas/aceleracion_angular_vs_tiempo_{frecuencia}.png')
    plt.close()
    print(f"Gráfica 'Aceleración Angular vs. Tiempo' para {frecuencia} guardada.")


def main():
    """
    Función principal que orquesta la carga de datos y la generación de gráficas.
    """
    # Asegúrate de que los nombres en esta lista coincidan con tus archivos CSV
    archivos = [
        "biela-manivela-10Hz_promedio.csv",
        "biela-manivela-20Hz_promedio.csv",
        "biela-manivela-30Hz_promedio.csv"
    ]

    # Extrae los archivos del zip que subiste
    # y colócalos en el mismo directorio que este script.
    rutas_completas = [
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-10Hz_promedio.csv",
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-20Hz_promedio.csv",
        "prom_biela_manivela_csv.zip/prom_biela_manivela_csv/biela-manivela-30Hz_promedio.csv"
    ]

    for archivo in rutas_completas:
        # Extrae '10Hz', '20Hz', '30Hz' del nombre del archivo
        frecuencia = archivo.split('/')[-1].split('_')[0].split('-')[-1]
        print(f"--- Procesando archivo para la frecuencia: {frecuencia} ---")
        datos = cargar_datos(archivo)
        generar_graficas(datos, frecuencia)
        print("-" * (len(frecuencia) + 40))


if __name__ == "__main__":
    main()