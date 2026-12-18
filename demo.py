"""
Demo del agente entrenado: abre una ventana con el coche, o guarda un GIF para las diapositivas.

Uso:
    python demo.py                                  (ventana, Expected SARSA semilla 6)
    python demo.py qlearning 6                      (otro método / semilla)
    python demo.py expected_sarsa 6 --gif           (guarda figuras/demo_expected_sarsa.gif)
"""
import os
import sys

import gymnasium as gym
import numpy as np
from PIL import Image

from agentes import AgenteExpectedSarsa, Discretizador


def main(metodo="expected_sarsa", semilla=6, gif=False):
    Q = np.load(f"resultados/principal/modelos/{metodo}_semilla{semilla}.npy")
    env = gym.make("MountainCar-v0", render_mode="rgb_array" if gif else "human")
    discretizador = Discretizador(Q.shape[0], env.observation_space.low, env.observation_space.high)
    # Para actuar solo hace falta la tabla Q y argmax: da igual la clase del agente
    agente = AgenteExpectedSarsa(discretizador, Q.shape[0], 3, alpha=0, gamma=0, rng=np.random.default_rng(0))
    agente.Q = Q

    fotogramas = []
    for episodio in range(1 if gif else 3):
        estado, _ = env.reset(seed=1000 + episodio)
        retorno = 0
        while True:
            if gif:
                fotogramas.append(Image.fromarray(env.render()))
            estado, recompensa, terminado, truncado, _ = env.step(agente.elegir_accion(estado, epsilon=0.0))
            retorno += recompensa
            if terminado or truncado:
                break
        print(f"Episodio {episodio}: retorno = {retorno:.0f}  ({'meta alcanzada' if terminado else 'sin llegar'})")
    env.close()

    if gif:
        os.makedirs("figuras", exist_ok=True)
        ruta = f"figuras/demo_{metodo}.gif"
        fotogramas[0].save(ruta, save_all=True, append_images=fotogramas[1:], duration=30, loop=0)
        print(f"Guardado {ruta}")


if __name__ == "__main__":
    argumentos = [a for a in sys.argv[1:] if a != "--gif"]
    metodo = argumentos[0] if len(argumentos) > 0 else "expected_sarsa"
    semilla = int(argumentos[1]) if len(argumentos) > 1 else 6
    main(metodo, semilla, gif="--gif" in sys.argv)
