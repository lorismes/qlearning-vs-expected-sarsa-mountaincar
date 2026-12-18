"""
Lanza un experimento descrito en un fichero YAML y guarda los resultados en crudo (CSV).

Uso:
    python experimento.py configs/barrido.yaml
    python experimento.py configs/principal.yaml

Si el YAML tiene un apartado 'barrido', se prueban todas las combinaciones de sus valores.
Cada combinación se ejecuta para cada método y cada semilla, en paralelo.
"""
import itertools
import os
import shutil
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import yaml

from entrenamiento import ejecutar


def crear_tareas(cfg):
    """Una tarea = (método, configuración concreta, semilla)."""
    barrido = cfg.get("barrido", {})
    nombres = list(barrido.keys())
    combinaciones = list(itertools.product(*barrido.values())) or [()]
    tareas = []
    for valores in combinaciones:
        cfg_tarea = dict(cfg)
        cfg_tarea.update(zip(nombres, valores))
        for metodo in cfg["metodos"]:
            for semilla in cfg["semillas"]:
                tareas.append((metodo, cfg_tarea, semilla))
    return tareas, nombres


def ejecutar_tarea(tarea):
    metodo, cfg_tarea, semilla = tarea
    resultado = ejecutar(metodo, cfg_tarea, semilla)
    resultado["cfg"] = cfg_tarea
    print(f"  hecho: {metodo:15s} semilla={semilla}  tiempo={resultado['tiempo_s']:.0f}s", flush=True)
    return resultado


def episodios_hasta_umbral(retornos, umbral, ventana=100):
    """Eficiencia de muestras: primer episodio en que la media móvil de 'ventana' episodios
    alcanza el umbral. NaN si no lo alcanza nunca."""
    if len(retornos) < ventana:
        return np.nan
    media_movil = np.convolve(retornos, np.ones(ventana) / ventana, mode="valid")
    indices = np.where(media_movil >= umbral)[0]
    return int(indices[0] + ventana) if len(indices) > 0 else np.nan


def main(ruta_config):
    with open(ruta_config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    carpeta = os.path.join("resultados", cfg["nombre"])
    os.makedirs(carpeta, exist_ok=True)
    shutil.copy(ruta_config, os.path.join(carpeta, "config_usada.yaml"))

    tareas, params_barrido = crear_tareas(cfg)
    print(f"Experimento '{cfg['nombre']}': {len(tareas)} ejecuciones con {cfg['procesos']} procesos")
    with Pool(cfg["procesos"]) as pool:
        resultados = pool.map(ejecutar_tarea, tareas)

    filas_resumen, curvas = [], []
    for r in resultados:
        columnas_id = {"metodo": r["metodo"], **{p: r["cfg"][p] for p in params_barrido}, "semilla": r["semilla"]}
        filas_resumen.append({
            **columnas_id,
            "retorno_eval_media": np.mean(r["retornos_eval"]),
            "retorno_eval_std": np.std(r["retornos_eval"]),
            "tasa_exito_eval": np.mean(r["exitos_eval"]),
            "retorno_train_ultimos_500": np.mean(r["retornos"][-500:]),
            "episodios_hasta_umbral": episodios_hasta_umbral(r["retornos"], cfg["umbral_retorno"]),
            "tiempo_s": r["tiempo_s"],
        })
        curvas.append(pd.DataFrame({
            **columnas_id,
            "episodio": np.arange(len(r["retornos"])),
            "retorno": r["retornos"],
            "exito": np.array(r["exitos"], dtype=int),
        }))
        # Guardamos la tabla Q final (ocupa muy poco) para hacer figuras y la demo
        if r["Q"] is not None and not params_barrido:
            os.makedirs(os.path.join(carpeta, "modelos"), exist_ok=True)
            np.save(os.path.join(carpeta, "modelos", f"{r['metodo']}_semilla{r['semilla']}.npy"), r["Q"])

    resumen = pd.DataFrame(filas_resumen)
    resumen.to_csv(os.path.join(carpeta, "resumen.csv"), index=False)
    pd.concat(curvas).to_csv(os.path.join(carpeta, "curvas.csv.gz"), index=False)

    # Tabla agregada por método (y parámetros del barrido): media entre semillas
    agrupar = ["metodo"] + params_barrido
    tabla = resumen.groupby(agrupar).agg(
        retorno_eval=("retorno_eval_media", "mean"),
        retorno_eval_std_semillas=("retorno_eval_media", "std"),
        tasa_exito=("tasa_exito_eval", "mean"),
        episodios_hasta_umbral=("episodios_hasta_umbral", "mean"),
        tiempo_s=("tiempo_s", "mean"),
    ).round(2)
    print(tabla.to_string())
    print(f"\nResultados guardados en {carpeta}/")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python experimento.py configs/<fichero>.yaml")
        sys.exit(1)
    main(sys.argv[1])
