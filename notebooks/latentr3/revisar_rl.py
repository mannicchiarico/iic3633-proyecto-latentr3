"""Resumen de los checkpoints de un RL de LatentR3, para revisarlos mientras entrena (solo lee JSON; sin torch ni GPU).

    python notebooks/latentr3/revisar_rl.py checkpoints/latentr3/Toys_and_Games/rl_5e-5 [--bloque 50]

Lee el trainer_state.json del último checkpoint (trae el historial desde el paso 1) y muestra, por bloques de pasos,
la mediana de recompensa_s1 (−PPL de la muestra sin ruido) y de grad_norm, el lr y la suma acumulada del lr. Marca
los bloques que pasan los umbrales del vigilante usado con 1e-4 y 1e-5 (recompensa_s1 < −3,0 o grad_norm > 0,1).
Referencia en Toys: estable con recompensa_s1 entre −1,55 y −1,68 y grad_norm ~0,004; 5e-4 y 1e-4 se rompieron con
una suma acumulada de lr de ~0,013 (docs/context/latentr3_replicacion.md, L2b y L2c).
"""
import os
import sys
import glob
import json
import argparse
import statistics

UMBRAL_RECOMPENSA = -3.0
UMBRAL_GRAD_NORM = 0.1


def checkpoints(dir_rl):
    rutas = glob.glob(os.path.join(dir_rl, "trainer", "checkpoint-*", "trainer_state.json"))
    return sorted(rutas, key=lambda r: int(r.split("checkpoint-")[1].split(os.sep)[0]))


def resumen(dir_rl, bloque=50):
    rutas = checkpoints(dir_rl)
    if not rutas:
        print(f"Sin checkpoints en {dir_rl}/trainer (se guardan cada 200 pasos).")
        return
    print("Checkpoints:", ", ".join(r.split("checkpoint-")[1].split(os.sep)[0] for r in rutas))
    with open(rutas[-1]) as f:
        estado = json.load(f)
    pasos = [h for h in estado["log_history"] if "recompensa_s1" in h]
    print(f"Paso {estado['global_step']} de {estado['max_steps']}\n")
    print(f"{'pasos':>11} {'recompensa_s1':>14} {'grad_norm':>10} {'lr':>9} {'suma lr':>8}")
    suma = 0.0
    for i in range(0, len(pasos), bloque):
        grupo = pasos[i:i + bloque]
        suma += sum(h["learning_rate"] for h in grupo)
        recompensa = statistics.median(h["recompensa_s1"] for h in grupo)
        grad = statistics.median(h["grad_norm"] for h in grupo)
        alerta = "  <-- pasa el umbral" if recompensa < UMBRAL_RECOMPENSA or grad > UMBRAL_GRAD_NORM else ""
        print(f"{grupo[0]['step']:>5}-{grupo[-1]['step']:<5} {recompensa:>14.3f} {grad:>10.4g} "
              f"{grupo[-1]['learning_rate']:>9.2e} {suma:>8.4f}{alerta}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dir_rl", help="carpeta del RL, p. ej. checkpoints/latentr3/Toys_and_Games/rl_5e-5")
    parser.add_argument("--bloque", type=int, default=50, help="pasos por fila (50 por defecto)")
    args = parser.parse_args()
    if not os.path.isdir(args.dir_rl):
        sys.exit(f"No existe {args.dir_rl}")
    resumen(args.dir_rl, args.bloque)
