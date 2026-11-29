"""Simulación de la pérdida del RL de LatentR3 (Eq. 8) frente al gradiente de política (L2j; solo CPU, ~1 min)

    python notebooks/latentr3/simulacion_perdida_rl.py

Pregunta: ¿la pérdida de los autores sube o baja la recompensa?

Cada prompt p tiene el log-prob medio del título objetivo l_p(r) = c_p - 0.5 (r - m_p)^T H_p (r - m_p), cóncavo en el
latente, con r_p = theta + b_p (theta compartido, como LatentRATT). Se parte del óptimo del "SFT" (el máximo de
sum_p l_p) o de un punto alejado. Cada paso toma 2 prompts (las 2 GPUs de los autores) y K = 8 muestras por prompt,
r^k = r_p + eps_k con eps_1 = 0 (Eq. 5). La recompensa es -PPL = -exp(-l) (Eq. 6) o -log PPL = l. La ventaja es por
batch (s - media de s^1 de los 2 prompts, Eq. 7) o centrada en el grupo del prompt (GRPO), normalizada por la norma.

Dos estimadores del gradiente, con el ruido fijo:
- "autores": grad de sum_k A_k * l_p(r_p + eps_k). Es la Eq. 8 con razón 1 (num_iterations = 1, sin KL): la ventaja
  multiplica el log-prob del título objetivo (autores/grpo_trainer.py, compute_loss).
- "score": grad de sum_k A_k * log N(r^k; r_p, sigma^2 I) = sum_k A_k * eps_k / sigma^2. Es el gradiente de
  política (REINFORCE) de la política gaussiana sobre el latente que describe la Eq. 5.

Simplificaciones: latente parametrizado directamente (sin LatentRATT ni LLM), l_p cuadrática y H_p diagonal. Muestra el
signo esperado del efecto, no su tamaño en el modelo real.
"""
import numpy as np
import pandas as pd

D, P, K, SIGMA, PASOS = 8, 40, 8, 0.5, 2000
_rng = np.random.default_rng(0)
H = [np.diag(_rng.uniform(0.5, 2.0, D)) for _ in range(P)]
M = _rng.normal(0, 1, (P, D))
B = _rng.normal(0, 1, (P, D))
C = _rng.uniform(-3.5, -0.05, P)   # dificultad del prompt (log-prob medio en el óptimo propio)
THETA_SFT = np.linalg.solve(sum(H), sum(H[p] @ (M[p] - B[p]) for p in range(P)))
THETA_LEJOS = THETA_SFT + np.random.default_rng(5).normal(0, 1.0, D)
PUNTOS = [("desde el óptimo", THETA_SFT), ("desde lejos", THETA_LEJOS)]
ESTIMADORES = [("autores", [1e-3, 5e-3]), ("score", [1e-3 * SIGMA ** 2, 5e-3 * SIGMA ** 2])]
VENTAJAS = ["batch", "grupo"]
RECOMPENSAS = ["ppl", "logppl"]


def logp(p, r):
    d = r - M[p]
    return C[p] - 0.5 * d @ H[p] @ d


def grad_logp(p, r):
    return -H[p] @ (r - M[p])


def logp_medio(theta):
    return np.mean([logp(p, theta + B[p]) for p in range(P)])


def _simular(estimador, ventaja, recompensa, lr, theta0, sigma, pasos, semilla, trayectoria):
    rng = np.random.default_rng(semilla)
    theta = theta0.copy()
    tray = [logp_medio(theta)] if trayectoria else None
    for _ in range(pasos):
        ps = rng.choice(P, 2, replace=False)
        eps = rng.normal(0, sigma, (2, K, D))
        eps[:, 0] = 0
        L = np.array([[logp(p, theta + B[p] + eps[i, k]) for k in range(K)] for i, p in enumerate(ps)])
        s = -np.exp(np.minimum(-L, 50)) if recompensa == "ppl" else L
        A = s - s[:, :1].mean() if ventaja == "batch" else s - s.mean(1, keepdims=True)
        A = A / (np.linalg.norm(A) + 1e-12)
        g = np.zeros(D)
        for i, p in enumerate(ps):
            for k in range(K):
                g += A[i, k] * (grad_logp(p, theta + B[p] + eps[i, k]) if estimador == "autores"
                                else eps[i, k] / sigma ** 2)
        theta = theta + lr * g / 2
        if trayectoria:
            tray.append(logp_medio(theta))
    return theta, tray


def correr(estimador, ventaja, recompensa, lr, theta0, sigma=SIGMA, pasos=PASOS, semilla=1):
    """Cambio del log-prob medio (sin ruido) tras `pasos` pasos."""
    theta, _ = _simular(estimador, ventaja, recompensa, lr, theta0, sigma, pasos, semilla, trayectoria=False)
    return logp_medio(theta) - logp_medio(theta0)


def correr_trayectoria(estimador, ventaja, recompensa, lr, theta0, sigma=SIGMA, pasos=PASOS, semilla=1):
    """Log-prob medio (sin ruido) en cada paso, desde el paso 0 (largo pasos + 1). Mismo cálculo que `correr`."""
    _, tray = _simular(estimador, ventaja, recompensa, lr, theta0, sigma, pasos, semilla, trayectoria=True)
    return np.array(tray)


def resultados():
    """Las 16 configuraciones desde los 2 puntos de partida, como DataFrame."""
    filas = []
    with np.errstate(over="ignore", invalid="ignore"):
        for nombre, theta0 in PUNTOS:
            for estimador, lrs in ESTIMADORES:
                for lr in lrs:
                    for ventaja in VENTAJAS:
                        for recompensa in RECOMPENSAS:
                            filas.append({"punto de partida": nombre, "estimador": estimador, "lr": lr,
                                          "ventaja": ventaja, "recompensa": recompensa,
                                          "cambio del log-prob medio": correr(estimador, ventaja, recompensa, lr,
                                                                              theta0)})
    return pd.DataFrame(filas)


def main():
    print(f"log-prob medio: óptimo del SFT {logp_medio(THETA_SFT):.3f}, punto lejano {logp_medio(THETA_LEJOS):.3f}")
    print("cambio del log-prob medio sin ruido tras", PASOS, "pasos (> 0 mejora, < 0 empeora)")
    for f in resultados().itertuples(index=False):
        print(f"{f[0]:15s} {f[1]:7s} lr {f[2]:.1e} {f[3]:5s} {f[4]:6s}: {f[5]:+.4f}")


if __name__ == "__main__":
    with np.errstate(over="ignore", invalid="ignore"):
        main()
