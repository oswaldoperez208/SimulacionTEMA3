import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom, poisson, norm, expon, chisquare, kstest

# ------------------- MÉTODOS DE GENERACIÓN ------------------- #

def generar_binomial_inversa(n, p, size):
    muestras = []
    for _ in range(size):
        u = np.random.rand()
        F = 0
        k = 0
        while True:
            F += binom.pmf(k, n, p)
            if u <= F:
                muestras.append(k)
                break
            k += 1
    return np.array(muestras)

def generar_poisson_inversa(lambd, size):
    muestras = []
    for _ in range(size):
        u = np.random.rand()
        F = 0
        k = 0
        while True:
            F += poisson.pmf(k, lambd)
            if u <= F:
                muestras.append(k)
                break
            k += 1
    return np.array(muestras)

def generar_exponencial_inversa(lambd, size):
    u = np.random.rand(size)
    return -np.log(1 - u) / lambd

def generar_normal_convolucion(size):
    # Método de convolución (Teorema del límite central)
    n = 12
    u = np.random.rand(size, n)
    return np.sum(u, axis=1) - (n / 2)

def generar_exponencial_convolucion(lambd, size):
    n = 10
    u = np.random.rand(size, n)
    return -np.sum(np.log(1 - u), axis=1) / (lambd * n)

# ------------------- PRUEBAS ESTADÍSTICAS ------------------- #

def prueba_chi_cuadrado(muestras, distribucion, args):
    obs, bins = np.histogram(muestras, bins='auto')
    prob_esp = distribucion.cdf(bins[1:], *args) - distribucion.cdf(bins[:-1], *args)
    esp = len(muestras) * prob_esp
    # Normalizamos para que sumen igual
    esp = esp * (np.sum(obs) / np.sum(esp))
    chi, p_valor = chisquare(obs, esp)
    return chi, p_valor

def prueba_kolmogorov(muestras, distribucion, args):
    ks, p_valor = kstest(muestras, distribucion.cdf, args=args)
    return ks, p_valor

# ------------------- VISUALIZACIÓN ------------------- #

def mostrar_resultados(nombre, muestras, distribucion, args):
    plt.figure(figsize=(7, 4))
    plt.hist(muestras, bins=20, density=True, alpha=0.6, color='skyblue', label='Muestras')

    if hasattr(distribucion, "pmf"):  # Discreta
        x = np.arange(min(muestras), max(muestras) + 1)
        plt.plot(x, distribucion.pmf(x, *args), 'ro-', lw=2, label='Distribución teórica')
    else:  # Continua
        x = np.linspace(min(muestras), max(muestras), 200)
        plt.plot(x, distribucion.pdf(x, *args), 'r-', lw=2, label='Distribución teórica')

    plt.title(f'Histograma - {nombre}')
    plt.xlabel('Valores')
    plt.ylabel('Densidad / Frecuencia')
    plt.legend()
    plt.grid(True)
    plt.show()

    chi, p_chi = prueba_chi_cuadrado(muestras, distribucion, args)
    ks, p_ks = prueba_kolmogorov(muestras, distribucion, args)

    print(f"\n🔹 Resultados ({nombre}):")
    print(f"   ➤ Chi-cuadrado = {chi:.4f}, p-valor = {p_chi:.4f}")
    print("     ✅ Ajuste aceptable." if p_chi > 0.05 else "     ⚠️ Se rechaza H0.")
    print(f"   ➤ Kolmogorov–Smirnov = {ks:.4f}, p-valor = {p_ks:.4f}")
    print("     ✅ Buena concordancia.\n" if p_ks > 0.05 else "     ⚠️ Diferencia significativa.\n")

# ------------------- MENÚ Y VALIDACIONES ------------------- #

def leer_entero(msg, minimo=None, maximo=None):
    while True:
        try:
            val = int(input(msg).strip())
            if minimo and val < minimo:
                print(f"⚠️ Valor mínimo {minimo}")
                continue
            if maximo and val > maximo:
                print(f"⚠️ Valor máximo {maximo}")
                continue
            return val
        except ValueError:
            print("⚠️ Ingrese un número entero válido.")

def leer_flotante(msg, minimo=None):
    while True:
        try:
            val = float(input(msg).strip())
            if minimo and val <= minimo:
                print(f"⚠️ Debe ser mayor que {minimo}")
                continue
            return val
        except ValueError:
            print("⚠️ Ingrese un número válido.")

# ------------------- PROGRAMA PRINCIPAL ------------------- #

def menu():
    print("\n=== SIMULACIÓN DE VARIABLES ALEATORIAS ===")
    print("1. Binomial")
    print("2. Poisson")
    print("3. Normal")
    print("4. Exponencial")
    dist = leer_entero("Seleccione una distribución (1-4): ", 1, 4)
    size = leer_entero("Ingrese cantidad de muestras a generar: ", 1)

    if dist == 1:
        n = leer_entero("Ingrese n (número de ensayos): ", 1)
        p = leer_flotante("Ingrese p (probabilidad de éxito): ", 0)
        muestras = generar_binomial_inversa(n, p, size)
        mostrar_resultados(f"Binomial (n={n}, p={p})", muestras, binom, (n, p))

    elif dist == 2:
        lambd = leer_flotante("Ingrese λ (media esperada): ", 0)
        muestras = generar_poisson_inversa(lambd, size)
        mostrar_resultados(f"Poisson (λ={lambd})", muestras, poisson, (lambd,))

    elif dist == 3:
        print("\nMétodos disponibles:")
        print("1. Transformada Inversa (usando función normal)")
        print("2. Convolución (Teorema del Límite Central)")
        metodo = leer_entero("Seleccione método (1-2): ", 1, 2)
        mu = leer_flotante("Ingrese la media (μ): ")
        sigma = leer_flotante("Ingrese la desviación estándar (σ): ", 0)

        if metodo == 1:
            muestras = norm.ppf(np.random.rand(size), mu, sigma)
            metodo_txt = "Transformada Inversa"
        else:
            muestras = generar_normal_convolucion(size) * sigma + mu
            metodo_txt = "Convolución"

        mostrar_resultados(f"Normal (μ={mu}, σ={sigma}) - {metodo_txt}", muestras, norm, (mu, sigma))

    elif dist == 4:
        lambd = leer_flotante("Ingrese λ (tasa o 1/media): ", 0)
        print("\nMétodos disponibles:")
        print("1. Transformada Inversa")
        print("2. Convolución")
        metodo = leer_entero("Seleccione método (1-2): ", 1, 2)
        if metodo == 1:
            muestras = generar_exponencial_inversa(lambd, size)
            metodo_txt = "Transformada Inversa"
        else:
            muestras = generar_exponencial_convolucion(lambd, size)
            metodo_txt = "Convolución"
        mostrar_resultados(f"Exponencial (λ={lambd}) - {metodo_txt}", muestras, expon, (0, 1 / lambd))

# ------------------- EJECUCIÓN ------------------- #
if __name__ == "__main__":
    menu()