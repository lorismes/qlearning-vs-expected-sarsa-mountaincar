"""
Agentes para MountainCar-v0.

- AgenteAleatorio y AgenteHeuristico: baselines (no aprenden).
- AgenteQLearning: Q-learning tabular sobre el estado discretizado (como en la práctica de LunarLander).
- AgenteExpectedSarsa: igual que Q-learning salvo en UNA cosa: cómo valora el estado siguiente.
"""
import numpy as np


class Discretizador:
    """Convierte el estado continuo (posición, velocidad) en una casilla (i, j) de una rejilla n x n."""

    def __init__(self, n_casillas, minimos, maximos):
        # n_casillas intervalos iguales por variable -> n_casillas - 1 cortes interiores
        self.cortes_pos = np.linspace(minimos[0], maximos[0], n_casillas + 1)[1:-1]
        self.cortes_vel = np.linspace(minimos[1], maximos[1], n_casillas + 1)[1:-1]

    def __call__(self, estado):
        posicion, velocidad = estado
        i = int(np.digitize(posicion, self.cortes_pos))
        j = int(np.digitize(velocidad, self.cortes_vel))
        return (i, j)


# ----------------------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------------------
class AgenteAleatorio:
    """Elige siempre una acción al azar. Es el peor resultado razonable."""
    nombre = "Aleatorio"

    def __init__(self, n_acciones, rng):
        self.n_acciones = n_acciones
        self.rng = rng

    def elegir_accion(self, estado, epsilon=0.0):
        return int(self.rng.integers(self.n_acciones))


class AgenteHeuristico:
    """Regla fija: empuja en la dirección en la que ya se mueve el coche (le da energía)."""
    nombre = "Heurístico"

    def elegir_accion(self, estado, epsilon=0.0):
        posicion, velocidad = estado
        # acciones de MountainCar: 0 = empujar izquierda, 1 = no empujar, 2 = empujar derecha
        return 2 if velocidad >= 0 else 0


# ----------------------------------------------------------------------------------------
# Métodos que aprenden
# ----------------------------------------------------------------------------------------
class AgenteQLearning:
    nombre = "Q-learning"

    def __init__(self, discretizador, n_casillas, n_acciones, alpha, gamma, rng):
        self.discretizar = discretizador
        self.n_acciones = n_acciones
        self.alpha = alpha
        self.gamma = gamma
        self.rng = rng
        # Tabla Q: una fila por casilla (i, j) y una columna por acción. Empieza a ceros.
        self.Q = np.zeros((n_casillas, n_casillas, n_acciones))

    def elegir_accion(self, estado, epsilon):
        """Política epsilon-voraz: con probabilidad epsilon explora, si no explota la tabla Q."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_acciones))
        s = self.discretizar(estado)
        return int(np.argmax(self.Q[s]))

    def valor_siguiente(self, s_sig, epsilon):
        """Q-learning: valora el estado siguiente con la MEJOR acción posible (el máximo)."""
        return np.max(self.Q[s_sig])

    def actualizar(self, estado, accion, recompensa, estado_sig, fin, epsilon):
        """Ecuación de Bellman: Q(s,a) <- Q(s,a) + alpha * (objetivo - Q(s,a))."""
        s = self.discretizar(estado)
        s_sig = self.discretizar(estado_sig)
        if fin:
            objetivo = recompensa  # no hay futuro después de llegar a la meta
        else:
            objetivo = recompensa + self.gamma * self.valor_siguiente(s_sig, epsilon)
        self.Q[s][accion] += self.alpha * (objetivo - self.Q[s][accion])


class AgenteExpectedSarsa(AgenteQLearning):
    """
    Expected SARSA (Sutton y Barto, 2018, sección 6.6; van Seijen et al., 2009).
    Hereda todo de Q-learning y solo cambia valor_siguiente: en vez del máximo, usa el
    valor ESPERADO de Q(s', a') según la política epsilon-voraz que realmente sigue el agente.
    """
    nombre = "Expected SARSA"

    def valor_siguiente(self, s_sig, epsilon):
        q_sig = self.Q[s_sig]
        # Probabilidad de cada acción con la política epsilon-voraz:
        #   todas reciben epsilon / n_acciones, y la mejor recibe además (1 - epsilon)
        probabilidades = np.full(self.n_acciones, epsilon / self.n_acciones)
        probabilidades[np.argmax(q_sig)] += 1.0 - epsilon
        return np.sum(probabilidades * q_sig)
