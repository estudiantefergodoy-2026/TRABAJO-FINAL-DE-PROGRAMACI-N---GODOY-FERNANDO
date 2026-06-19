import numpy as np
import matplotlib.pyplot as plt

# Esta función calcula la serie de Fourier para aproximar la función salto.
# Recibe un array de valores x y el número de armónicos que queremos usar.
# La fórmula usa solo senos de armónicos impares: sen(x), sen(3x)/3, sen(5x)/5, etc.
def fourier_salto(x, n_armonicos):
    # Creamos un array de ceros del mismo tamaño que x para ir acumulando la suma
    resultado = np.zeros_like(x)
    # Recorremos desde k=1 hasta n_armonicos para generar los términos impares
    for k in range(1, n_armonicos + 1):
        # Cada término es sen((2k-1)x) dividido por (2k-1)
        # (2k-1) genera la secuencia 1, 3, 5, 7, ...
        resultado += np.sin((2*k - 1) * x) / (2*k - 1)
    # La teoría de Fourier dice que debemos multiplicar todo por 4/pi
    return (4 / np.pi) * resultado

# Esta función define la función salto original que queremos aproximar.
# Para x menor que 0 devuelve -1, para x mayor o igual a 0 devuelve 1.
def funcion_salto(x):
    # np.where evalúa una condición sobre todo el array a la vez
    return np.where(x < 0, -1.0, 1.0)

# Función principal que organiza todo el programa
def main():
    # Bucle para asegurar que el usuario ingresa un número válido
    while True:
        try:
            # Pedimos al usuario cuántos armónicos quiere usar e imponermos esa condición
            # porque es más que suficiente para observar el fenómeno, para valores
            # mayores a 46 el pico de Gibbs se vuelve muy estrecho y el muestreo
            # que seleccionamos (1000 puntos) podría no capturarlo correctamente
            n = int(input("Ingrese la cantidad de armónicos deseados (entero positivo menor o igual que 46): "))
            # Verificamos que sea un número positivo
            if n < 1:
                print("Por favor ingrese un número entero mayor o igual a 1.")
                continue
            # Si llegamos aquí, el dato es válido y salimos del bucle
            break
        except ValueError:
            # Si el usuario escribe algo que no es un número, mostramos este mensaje
            print("Entrada inválida. Ingrese un número entero.")

    # Generamos 1000 puntos entre -pi y pi para hacer una gráfica suave
    x = np.linspace(-np.pi, np.pi, 1000)

    # Calculamos los valores de la función original en esos puntos
    f_original = funcion_salto(x)

    # Calculamos la aproximación de Fourier con los armónicos elegidos
    f_fourier = fourier_salto(x, n)

    # Encontramos el punto donde la aproximación de Fourier alcanza su valor máximo
    idx_max = np.argmax(f_fourier)
    # Encontramos el punto donde alcanza su valor mínimo
    idx_min = np.argmin(f_fourier)
    # Guardamos las coordenadas de esos puntos
    x_max, y_max = x[idx_max], f_fourier[idx_max]
    x_min, y_min = x[idx_min], f_fourier[idx_min]

    # Configuramos el tamaño de la figura
    plt.figure(figsize=(10, 5))

    # Dibujamos la función salto original con línea discontinua azul
    plt.plot(x, f_original,
             color='steelblue',
             linewidth=2,
             linestyle='--',
             label='Función salto original',
             zorder=2)

    # Dibujamos la aproximación de Fourier con línea roja continua
    plt.plot(x, f_fourier,
             color='tomato',
             linewidth=1.8,
             label=f'Serie de Fourier ({n} armónico{"s" if n > 1 else ""})',
             zorder=3)

    # Dibujamos una línea horizontal verde en el valor del pico máximo
    plt.axhline(y_max,
                color='green',
                linewidth=1.2,
                linestyle=':',
                label=f'Pico máximo: {y_max:.4f}',
                zorder=4)

    # Dibujamos una línea horizontal morada en el valor del pico mínimo
    plt.axhline(y_min,
                color='purple',
                linewidth=1.2,
                linestyle=':',
                label=f'Pico mínimo: {y_min:.4f}',
                zorder=4)

    # Escribimos el valor del máximo cerca del punto correspondiente
    plt.annotate(f'  máx = {y_max:.4f}',
                 xy=(x_max, y_max),
                 xytext=(x_max + 0.15, y_max + 0.05),
                 fontsize=9,
                 color='green')

    # Escribimos el valor del mínimo cerca del punto correspondiente
    plt.annotate(f'  mín = {y_min:.4f}',
                 xy=(x_min, y_min),
                 xytext=(x_min + 0.15, y_min - 0.1),
                 fontsize=9,
                 color='purple')

    # Dibujamos el eje horizontal (y=0) con línea gris
    plt.axhline(0, color='gray', linewidth=0.7, linestyle='-')
    # Dibujamos el eje vertical (x=0) con línea gris
    plt.axvline(0, color='gray', linewidth=0.7, linestyle='-')

    # Colocamos el título del gráfico
    plt.title(f'Aproximación de Fourier de la función salto — {n} armónico{"s" if n > 1 else ""}',
              fontsize=13)
    # Etiqueta del eje x
    plt.xlabel('x', fontsize=11)
    # Etiqueta del eje y
    plt.ylabel('f(x)', fontsize=11)

    # Configuramos las marcas del eje x para que muestren fracciones de pi
    plt.xticks(
        [-np.pi, -np.pi/2, 0, np.pi/2, np.pi],
        [r'$-\pi$', r'$-\pi/2$', r'$0$', r'$\pi/2$', r'$\pi$']
    )

    # Fijamos los límites del eje y para que siempre se vea bien
    plt.ylim(-1.5, 1.5)

    # Mostramos la leyenda con los nombres de cada línea
    plt.legend(fontsize=10)

    # Activamos una cuadrícula de fondo muy suave
    plt.grid(True, alpha=0.3)

    # Ajustamos los márgenes para que nada se corte
    plt.tight_layout()

    # Finalmente mostramos el gráfico en pantalla
    plt.show()

# Esta línea verifica si el script se está ejecutando directamente
# y en ese caso llama a la función main
if __name__ == "__main__":
    main()