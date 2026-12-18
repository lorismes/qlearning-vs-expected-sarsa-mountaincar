"""
Bucle de entrenamiento y evaluación. Sirve para todos los agentes:
los baselines simplemente juegan los episodios sin aprender nada.
"""
import time

import gymnasium as gym
import numpy as np

from agentes import (AgenteAleatorio, AgenteHeuristico, AgenteQLearning,
                     AgenteExpectedSarsa, Discretizador)

NOMBRE_ENTORNO = "MountainCar-v0"


def crear_agente(metodo, cfg, env, rng):
    n_acciones = env.action_space.n
    if metodo == "aleatorio":
        return AgenteAleatorio(n_acciones, rng)
    if metodo == "heuristico":
        return AgenteHeuristico()

    discretizador = Discretizador(cfg["n_casillas"], env.observation_space.low, env.observation_space.high)
    clase = {"qlearning": AgenteQLearning, "expected_sarsa": AgenteExpectedSarsa}[metodo]
    return clase(discretizador, cfg["n_casillas"], n_acciones, cfg["alpha"], cfg["gamma"], rng)


def calcular_epsilon(episodio, cfg):
    """Decaimiento geométrico (como EpsilonGreedyGeom de clase): llega a epsilon_min
    en el porcentaje_exploracion de los episodios y se queda ahí."""
    episodios_objetivo = cfg["porcentaje_exploracion"] * cfg["episodios"]
    delta = (cfg["epsilon_min"] / cfg["epsilon_max"]) ** (1.0 / episodios_objetivo)
    return max(cfg["epsilon_min"], cfg["epsilon_max"] * delta ** episodio)


def entrenar(agente, env, cfg):
    """Devuelve el retorno y si hubo éxito (llegó a la meta) en cada episodio de entrenamiento."""
    aprende = hasattr(agente, "actualizar")  # los baselines no tienen este método
    retornos, exitos = [], []

    for episodio in range(cfg["episodios"]):
        epsilon = calcular_epsilon(episodio, cfg)
        estado, _ = env.reset()
        retorno = 0.0
        while True:
            accion = agente.elegir_accion(estado, epsilon)
            estado_sig, recompensa, terminado, truncado, _ = env.step(accion)

            # terminado = el coche llegó a la meta (fin real del MDP)
            # truncado  = se acabaron los 200 pasos (corte artificial por tiempo)
            # Solo anulamos el futuro (Q(s')=0) si llegó a la meta. El código de clase
            # también lo anulaba al truncar: se puede reproducir con cortar_en_truncado: true
            fin = terminado or (truncado and cfg["cortar_en_truncado"])
            if aprende:
                agente.actualizar(estado, accion, recompensa, estado_sig, fin, epsilon)

            retorno += recompensa
            estado = estado_sig
            if terminado or truncado:
                break
        retornos.append(retorno)
        exitos.append(terminado)
    return retornos, exitos


def evaluar(agente, env, n_episodios):
    """Evaluación separada del entrenamiento: política voraz (epsilon = 0) y sin aprender."""
    retornos, exitos = [], []
    for _ in range(n_episodios):
        estado, _ = env.reset()
        retorno = 0.0
        while True:
            accion = agente.elegir_accion(estado, epsilon=0.0)
            estado, recompensa, terminado, truncado, _ = env.step(accion)
            retorno += recompensa
            if terminado or truncado:
                break
        retornos.append(retorno)
        exitos.append(terminado)
    return retornos, exitos


def ejecutar(metodo, cfg, semilla):
    """Una ejecución completa: crear entorno y agente, entrenar y evaluar con una semilla."""
    rng = np.random.default_rng(semilla)  # semilla del agente (exploración)

    env = gym.make(NOMBRE_ENTORNO)
    env.reset(seed=semilla)  # semilla del entorno (estados iniciales)
    agente = crear_agente(metodo, cfg, env, rng)

    inicio = time.time()
    retornos, exitos = entrenar(agente, env, cfg)
    tiempo = time.time() - inicio

    # Entorno de evaluación aparte, con otra semilla: episodios que el agente no ha visto
    env_eval = gym.make(NOMBRE_ENTORNO)
    env_eval.reset(seed=semilla + 100_000)
    retornos_eval, exitos_eval = evaluar(agente, env_eval, cfg["episodios_evaluacion"])

    return {
        "metodo": metodo,
        "semilla": semilla,
        "retornos": retornos,
        "exitos": exitos,
        "retornos_eval": retornos_eval,
        "exitos_eval": exitos_eval,
        "tiempo_s": tiempo,
        "Q": getattr(agente, "Q", None),
    }
