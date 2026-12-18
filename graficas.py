"""
Genera las figuras y la tabla final a partir de los CSV de resultados/.
Uso: python graficas.py        (crea lo que pueda según los experimentos que existan)
"""
import os

import matplotlib
matplotlib.use("Agg")  # solo guardar ficheros, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CARPETA_FIGURAS = "figuras"
NOMBRES = {"aleatorio": "Aleatorio", "heuristico": "Heurístico",
           "qlearning": "Q-learning", "expected_sarsa": "Expected SARSA"}
COLORES = {"aleatorio": "tab:gray", "heuristico": "tab:green",
           "qlearning": "tab:blue", "expected_sarsa": "tab:orange"}
VENTANA = 100  # episodios para la media móvil de las curvas


def media_movil(x, ventana=VENTANA):
    return np.convolve(x, np.ones(ventana) / ventana, mode="valid")


# ---------------------------------------------------------------------------------------
def figura_curvas_aprendizaje():
    """Figura obligatoria 1: curvas de aprendizaje de los métodos y los baselines."""
    curvas = pd.read_csv("resultados/principal/curvas.csv.gz")
    plt.figure(figsize=(8, 4.5))
    for metodo, datos in curvas.groupby("metodo", sort=False):
        # una curva suavizada por semilla -> media y desviación típica entre semillas
        por_semilla = np.array([media_movil(d["retorno"].values) for _, d in datos.groupby("semilla")])
        media, std = por_semilla.mean(axis=0), por_semilla.std(axis=0)
        x = np.arange(len(media)) + VENTANA
        n = len(por_semilla)
        plt.plot(x, media, color=COLORES[metodo], label=f"{NOMBRES[metodo]} ({n} semillas)")
        plt.fill_between(x, media - std, media + std, color=COLORES[metodo], alpha=0.2)
    plt.xlabel("Episodio de entrenamiento")
    plt.ylabel(f"Retorno (media móvil de {VENTANA} episodios)")
    plt.title("Curvas de aprendizaje en MountainCar-v0 (media ± desv. típica entre semillas)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    guardar("curvas_aprendizaje.png")


def figura_barrido():
    """Figura obligatoria 2: mapa de calor del retorno de evaluación en el barrido."""
    resumen = pd.read_csv("resultados/barrido/resumen.csv")
    metodos = resumen["metodo"].unique()
    fig, ejes = plt.subplots(1, len(metodos), figsize=(6 * len(metodos), 4.8), layout="constrained")
    vmin, vmax = resumen.groupby(["metodo", "alpha", "n_casillas"])["retorno_eval_media"].mean().agg(["min", "max"])
    for eje, metodo in zip(np.atleast_1d(ejes), metodos):
        tabla = (resumen[resumen["metodo"] == metodo]
                 .pivot_table(index="alpha", columns="n_casillas", values="retorno_eval_media", aggfunc="mean"))
        imagen = eje.imshow(tabla.values, cmap="viridis", vmin=vmin, vmax=vmax)
        eje.set_xticks(range(len(tabla.columns)), labels=tabla.columns)
        eje.set_yticks(range(len(tabla.index)), labels=tabla.index)
        for i in range(tabla.shape[0]):
            for j in range(tabla.shape[1]):
                eje.text(j, i, f"{tabla.values[i, j]:.0f}", ha="center", va="center", color="w")
        eje.set_xlabel("Número de casillas por variable")
        eje.set_ylabel("α (tasa de aprendizaje)")
        n_semillas = resumen["semilla"].nunique()
        eje.set_title(f"{NOMBRES[metodo]}: retorno de evaluación\n(política voraz, media de {n_semillas} semillas)")
    fig.colorbar(imagen, ax=ejes, label="Retorno medio de evaluación")
    guardar("barrido_alpha_casillas.png")


def tabla_final():
    """Tabla obligatoria 3: todas las métricas de evaluación por método (media ± std entre semillas)."""
    resumen = pd.read_csv("resultados/principal/resumen.csv")
    filas = []
    for metodo, d in resumen.groupby("metodo", sort=False):
        alcanzado = d["episodios_hasta_umbral"].dropna()
        filas.append({
            "Método": NOMBRES[metodo],
            "Retorno evaluación": f"{d['retorno_eval_media'].mean():.1f} ± {d['retorno_eval_media'].std():.1f}",
            "Tasa de éxito (%)": f"{100 * d['tasa_exito_eval'].mean():.1f} ± {100 * d['tasa_exito_eval'].std():.1f}",
            "Episodios hasta umbral": (f"{alcanzado.mean():.0f} ± {alcanzado.std():.0f}" if len(alcanzado) else "—")
                                      + f" ({len(alcanzado)}/{len(d)} semillas)",
            "Tiempo entrenamiento (s)": f"{d['tiempo_s'].mean():.0f}",
        })
    tabla = pd.DataFrame(filas)
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)
    tabla.to_csv(os.path.join(CARPETA_FIGURAS, "tabla_final.csv"), index=False)
    print(tabla.to_string(index=False))


def figura_politica(semilla=6):
    """Figura obligatoria 4 (problema tabular): política aprendida y V(s) sobre la rejilla.
    Semilla 6: una ejecución representativa en la que ambos métodos llegan a la meta en evaluación."""
    modelos = [m for m in ["qlearning", "expected_sarsa"]
               if os.path.exists(f"resultados/principal/modelos/{m}_semilla{semilla}.npy")]
    fig, ejes = plt.subplots(2, len(modelos), figsize=(6 * len(modelos), 9), squeeze=False)
    for col, metodo in enumerate(modelos):
        Q = np.load(f"resultados/principal/modelos/{metodo}_semilla{semilla}.npy")
        no_visitado = np.all(Q == 0, axis=2)  # casillas que el agente nunca actualizó
        extension = [-0.07, 0.07, -1.2, 0.6]  # velocidad en x, posición en y

        V = np.ma.masked_where(no_visitado, Q.max(axis=2))
        im = ejes[0, col].imshow(V, origin="lower", extent=extension, aspect="auto", cmap="viridis")
        fig.colorbar(im, ax=ejes[0, col], label="V(s) = max_a Q(s, a)")
        ejes[0, col].set_title(f"{NOMBRES[metodo]}: V(s) (semilla {semilla})")

        politica = np.ma.masked_where(no_visitado, Q.argmax(axis=2))
        im = ejes[1, col].imshow(politica, origin="lower", extent=extension, aspect="auto",
                                 cmap=matplotlib.colors.ListedColormap(["tab:red", "lightgray", "tab:blue"]),
                                 vmin=-0.5, vmax=2.5)
        barra = fig.colorbar(im, ax=ejes[1, col], ticks=[0, 1, 2])
        barra.ax.set_yticklabels(["Izquierda", "Nada", "Derecha"])
        ejes[1, col].set_title(f"{NOMBRES[metodo]}: acción elegida (semilla {semilla})")
        for fila in range(2):
            ejes[fila, col].set_xlabel("Velocidad")
            ejes[fila, col].set_ylabel("Posición")
    guardar("politica_y_valor.png")


def figura_ablacion_truncado():
    """Ablación: tratar el truncamiento como fin de episodio (como en el código de clase) o no."""
    resumen = pd.read_csv("resultados/ablacion_truncado/resumen.csv")
    tabla = resumen.groupby(["metodo", "cortar_en_truncado"])["retorno_eval_media"].agg(["mean", "std"]).unstack()
    metodos = list(tabla.index)
    x = np.arange(len(metodos))
    plt.figure(figsize=(7, 4.5))
    for k, cortar in enumerate([False, True]):
        etiqueta = "Q(s')=0 al truncar (código de clase)" if cortar else "Bootstrap al truncar (correcto)"
        # Las barras salen de -200 (retorno del agente aleatorio): su altura es la mejora sobre él
        plt.bar(x + (k - 0.5) * 0.35, tabla["mean"][cortar] + 200, 0.35, bottom=-200,
                yerr=tabla["std"][cortar], capsize=4, label=etiqueta)
    plt.axhline(-200, color="gray", linestyle="--", linewidth=1)
    plt.ylim(-205, -120)
    plt.xticks(x, [NOMBRES[m] for m in metodos])
    plt.ylabel("Retorno medio de evaluación (−200 = aleatorio)")
    plt.title(f"Ablación: tratamiento del truncamiento ({resumen['semilla'].nunique()} semillas)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    guardar("ablacion_truncado.png")


def guardar(nombre):
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)
    ruta = os.path.join(CARPETA_FIGURAS, nombre)
    if not plt.gcf().get_constrained_layout():
        plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close("all")
    print(f"Guardada {ruta}")


if __name__ == "__main__":
    if os.path.exists("resultados/barrido/resumen.csv"):
        figura_barrido()
    if os.path.exists("resultados/principal/resumen.csv"):
        figura_curvas_aprendizaje()
        tabla_final()
        figura_politica()
    if os.path.exists("resultados/ablacion_truncado/resumen.csv"):
        figura_ablacion_truncado()
