# Q-learning frente a Expected SARSA en MountainCar-v0

Trabajo de la asignatura **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, UMH, curso 2026/27).

Un coche sin potencia suficiente tiene que subir una colina: debe aprender a balancearse para ganar impulso.
El estado continuo (posición, velocidad) se discretiza en una rejilla y se resuelve con dos métodos tabulares
programados desde cero:

- **Q-learning** (visto en clase).
- **Expected SARSA** (no visto en clase; Sutton y Barto, 2018, sección 6.6). Se diferencia de Q-learning
  solo en cómo valora el estado siguiente: en lugar del máximo `max_a Q(s', a)`, usa el valor esperado
  `Σ_a π(a|s') Q(s', a)` según la política ε-voraz que sigue el agente.

Se comparan con dos baselines: un agente **aleatorio** y una **regla heurística** de una línea
("empuja en la dirección en la que ya se mueve el coche").

## Formulación como MDP

| Elemento | Definición |
|---|---|
| Estados | (posición ∈ [-1.2, 0.6], velocidad ∈ [-0.07, 0.07]), discretizados en `n_casillas × n_casillas` intervalos iguales |
| Acciones | 0 = empujar a la izquierda, 1 = no empujar, 2 = empujar a la derecha |
| Recompensa | -1 en cada paso |
| Fin (terminated) | el coche alcanza la meta (posición ≥ 0.5) |
| Truncamiento (truncated) | 200 pasos |
| Descuento | γ = 0.99 |

## Estructura

```
agentes.py          Discretizador, baselines, Q-learning y Expected SARSA
entrenamiento.py    Bucle de entrenamiento, decaimiento de ε y evaluación voraz (ε = 0)
experimento.py      Ejecuta un experimento descrito en un YAML (métodos × semillas, en paralelo)
graficas.py         Genera las figuras y la tabla final en figuras/
demo.py             Muestra el agente entrenado (ventana o GIF)
configs/            Configuración de cada experimento
resultados/         Resultados en crudo (CSV) y tablas Q entrenadas (.npy)
figuras/            Figuras de la memoria
```

## Instalación

Probado con Python 3.13 en Windows 10 (CPU Ryzen 5 3600; no se usa GPU).

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducir los experimentos

Cada experimento lee su configuración de `configs/` y guarda en `resultados/<nombre>/`:
`resumen.csv` (una fila por ejecución), `curvas.csv.gz` (retorno de cada episodio de entrenamiento)
y una copia de la configuración usada.

```bash
# 1. Barrido de hiperparámetros: α × número de casillas (5 × 5), 2 métodos, 3 semillas  (~35 min)
python experimento.py configs/barrido.yaml

# 2. Experimento principal: 4 métodos, 10 semillas, 10 000 episodios               (~15 min)
python experimento.py configs/principal.yaml

# 3. Ablación: tratar el truncamiento como fin de episodio o no, 5 semillas          (~10 min)
python experimento.py configs/ablacion_truncado.yaml

# 4. Figuras y tabla final
python graficas.py

# 5. Ver el agente (añade --gif para guardar figuras/demo_<método>.gif)
python demo.py expected_sarsa 6
```

Los tiempos son con 6 procesos en paralelo (`procesos` en el YAML).

### Semillas
Cada ejecución usa una semilla para el entorno (`env.reset(seed=s)`) y otra para el agente
(`np.random.default_rng(s)`). La evaluación se hace en un entorno aparte con semilla `s + 100000`,
durante 100 episodios con la política voraz y sin actualizar la tabla Q.

### Elección de hiperparámetros
α y `n_casillas` se eligieron con el barrido (`figuras/barrido_alpha_casillas.png`): la combinación con
mejor retorno medio de evaluación promediando ambos métodos (α = 0.1, 10 casillas). El resto se fija
como en las prácticas: ε geométrico de 1.0 a 0.01 en el 25 % de los episodios (regla 25/75).

### Criterio de eficiencia de muestras
Fijado antes de los experimentos: número de episodios hasta que la media móvil de 100 episodios de
entrenamiento alcanza un retorno de -150.

## Uso de IA
Se ha usado un asistente de IA (Claude) para ayudar a programar y depurar el código y a redactar.
Todo el código ha sido revisado y entendido por el autor.

## Referencias
- Sutton, R. S. y Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2.ª ed.). MIT Press. Sección 6.6 (Expected SARSA).
- van Seijen, H., van Hasselt, H., Whiteson, S. y Wiering, M. (2009). A theoretical and empirical analysis of Expected Sarsa. *IEEE ADPRL*.
- Moore, A. W. (1990). *Efficient Memory-based Learning for Robot Control*. PhD thesis, University of Cambridge (origen de MountainCar).
- Towers, M. et al. (2024). Gymnasium: A Standard Interface for Reinforcement Learning Environments. arXiv:2407.17032.
