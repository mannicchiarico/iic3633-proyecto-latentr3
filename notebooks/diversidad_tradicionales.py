"""Diversidad de los baselines tradicionales: reentrenar la configuración elegida y guardar su top-10 por título
(lo usa diversidad_tradicionales.ipynb).

Plan y decisiones: docs/context/plan_significancia_diversidad.md (Parte B). Los tradicionales no guardaron su
top-10, así que se vuelven a entrenar las 24 configuraciones elegidas (GRU4Rec, SASRec y Caser; BCE (paper) y CE
sobre el catálogo; 4 datasets) con lr, wd y época de docs/context/informe_resultados_tradicionales.md:
- Se llama a `correr_combinacion` de cada modelo con `max_epocas` = la época elegida y `con_recs=True`. valid se
  sigue evaluando en cada época (no consume números aleatorios), así que si el entrenamiento es determinista la
  trayectoria es la original y la época devuelta es la elegida: es la verificación de reproducibilidad.
- El top-50 de ids se pasa a títulos normalizados como calc.py, sin repetir y cortados en 10 (D9), y se guarda con
  el formato de final_result.json de los LLM (input y output copiados de D3 en la misma fila) en
  resultados/diversidad/tradicionales/<categoría>/<Modelo>_<BCE|CE>/, junto a registro.json.
- MostPop (frecuencia del objetivo en las filas de train, como modelos_exploracion.ipynb) y Random (semilla 42)
  se guardan igual, como referencias.
- `calcular_diversidad` mide todo con diversidad.medir y escribe resultados/diversidad/tradicionales.json, con el
  HR y el NDCG de la corrida reentrenada en la misma fila (nunca los de la corrida original).

GPU o CPU: `reentrenar(..., dispositivo="gpu" | "cpu")`. Con "cpu" se oculta la GPU a los procesos hijos
(CUDA_VISIBLE_DEVICES="" al crearlos). No usar la GPU mientras corre el RL de LatentR3: `verificar_gpu_libre`
lo comprueba antes de lanzar.
"""
import os
import sys
import json
import math
import time

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
NOTEBOOKS = os.path.join(RAIZ, "notebooks")
for _p in (NOTEBOOKS, os.path.join(NOTEBOOKS, "gru4rec"), os.path.join(NOTEBOOKS, "sasrec"),
           os.path.join(NOTEBOOKS, "caser"), os.path.join(NOTEBOOKS, "bigrec")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BASE = os.path.join(RAIZ, "repo_latentr3", "data")
RES = os.path.join(RAIZ, "resultados")
SALIDA = os.path.join(RES, "diversidad", "tradicionales")
CRUDOS = os.path.join(RAIZ, "checkpoints", "diversidad_tradicionales")
CODIGOS = {"GRU4Rec": os.path.join(RAIZ, "GRU4Rec_PyTorch_Official"),
           "SASRec": os.path.join(RAIZ, "SASRec.pytorch"),
           "Caser": os.path.join(RAIZ, "caser_pytorch")}
CORTA = {"BCE (paper)": "BCE", "CE catálogo": "CE"}
CDS, INSTR, TOYS, GAMES = "CDs_and_Vinyl", "Musical_Instruments", "Toys_and_Games", "Video_Games"
SEMILLA_RANDOM = 42
TOP_IDS = 50   # como recomendar() de los tres modelos: 50 ids para que queden ≥ 10 títulos distintos

# (modelo, variante, dataset, lr, wd, época, [HR@5, HR@10, NDCG@5, NDCG@10] por título en test, NDCG@10 por id en
# valid), copiados de docs/context/informe_resultados_tradicionales.md (outputs gru4rec:11, sasrec:15/17/25,
# caser:15/19/23). SASRec CE en Instruments: empate en valid entre wd 1e-5 (época 84) y 1e-6 (época 83); se usa 1e-5,
# la elegida por el orden de la grilla.
CONFIGS = [
    ("GRU4Rec", "BCE (paper)", CDS, 1e-3, 1e-5, 195, [0.0797, 0.1095, 0.0580, 0.0676], 0.0638),
    ("GRU4Rec", "BCE (paper)", INSTR, 1e-3, 1e-5, 60, [0.0812, 0.1009, 0.0686, 0.0749], 0.0892),
    ("GRU4Rec", "BCE (paper)", TOYS, 1e-3, 1e-5, 131, [0.0499, 0.0703, 0.0331, 0.0396], 0.0526),
    ("GRU4Rec", "BCE (paper)", GAMES, 1e-3, 1e-5, 79, [0.0384, 0.0630, 0.0257, 0.0336], 0.0512),
    ("GRU4Rec", "CE catálogo", CDS, 1e-2, 1e-4, 7, [0.0940, 0.1200, 0.0753, 0.0836], 0.0755),
    ("GRU4Rec", "CE catálogo", INSTR, 1e-3, 1e-5, 5, [0.0949, 0.1137, 0.0826, 0.0886], 0.1093),
    ("GRU4Rec", "CE catálogo", TOYS, 1e-3, 1e-5, 11, [0.0699, 0.0853, 0.0541, 0.0590], 0.0740),
    ("GRU4Rec", "CE catálogo", GAMES, 1e-3, 1e-4, 17, [0.0597, 0.0897, 0.0413, 0.0510], 0.0760),
    ("SASRec", "BCE (paper)", CDS, 1e-3, 1e-6, 30, [0.0697, 0.0986, 0.0466, 0.0559], 0.0471),
    ("SASRec", "BCE (paper)", INSTR, 1e-3, 1e-6, 19, [0.0765, 0.1033, 0.0425, 0.0512], 0.0649),
    ("SASRec", "BCE (paper)", TOYS, 1e-4, 1e-6, 138, [0.0564, 0.0773, 0.0368, 0.0435], 0.0595),
    ("SASRec", "BCE (paper)", GAMES, 1e-3, 1e-5, 23, [0.0414, 0.0690, 0.0262, 0.0351], 0.0515),
    ("SASRec", "CE catálogo", CDS, 1e-4, 1e-4, 120, [0.1145, 0.1493, 0.0812, 0.0925], 0.0838),
    ("SASRec", "CE catálogo", INSTR, 1e-4, 1e-5, 84, [0.0994, 0.1209, 0.0840, 0.0909], 0.1092),
    ("SASRec", "CE catálogo", TOYS, 1e-4, 1e-5, 95, [0.0821, 0.1125, 0.0560, 0.0658], 0.0794),
    ("SASRec", "CE catálogo", GAMES, 1e-4, 1e-4, 122, [0.0636, 0.0985, 0.0411, 0.0523], 0.0754),
    ("Caser", "BCE (paper)", CDS, 1e-3, 1e-5, 163, [0.0328, 0.0465, 0.0250, 0.0294], 0.0260),
    ("Caser", "BCE (paper)", INSTR, 1e-2, 1e-5, 32, [0.0754, 0.0988, 0.0610, 0.0685], 0.0795),
    ("Caser", "BCE (paper)", TOYS, 1e-3, 1e-5, 151, [0.0324, 0.0435, 0.0228, 0.0264], 0.0350),
    ("Caser", "BCE (paper)", GAMES, 1e-2, 1e-5, 10, [0.0276, 0.0441, 0.0177, 0.0230], 0.0324),
    ("Caser", "CE catálogo", CDS, 1e-2, 1e-4, 21, [0.0823, 0.1013, 0.0661, 0.0721], 0.0652),
    ("Caser", "CE catálogo", INSTR, 1e-2, 1e-4, 6, [0.0956, 0.1175, 0.0826, 0.0896], 0.1056),
    ("Caser", "CE catálogo", TOYS, 1e-2, 1e-4, 26, [0.0603, 0.0761, 0.0466, 0.0517], 0.0669),
    ("Caser", "CE catálogo", GAMES, 1e-2, 1e-4, 13, [0.0566, 0.0827, 0.0393, 0.0477], 0.0685),
]
CAMPOS = ("modelo", "variante", "categoria", "lr", "wd", "epoca", "referencia_test", "referencia_valid_ndcg10")
METRICAS = ["HR@5", "HR@10", "NDCG@5", "NDCG@10"]
TOLERANCIA_COINCIDE = 0.0005   # nivel del redondeo a 4 decimales de los notebooks


def configs(modelos=None, variantes=None, categorias=None):
    """Las configuraciones como dicts, filtradas."""
    salida = []
    for fila in CONFIGS:
        c = dict(zip(CAMPOS, fila))
        if ((modelos is None or c["modelo"] in modelos) and (variantes is None or c["variante"] in variantes)
                and (categorias is None or c["categoria"] in categorias)):
            salida.append(c)
    return salida


def carpeta(modelo, categoria):
    """Carpeta de resultados de un modelo ("SASRec (CE)", "MostPop", ...) en un dataset."""
    import significancia as sig
    return os.path.join(RES, sig.MODELOS[modelo].format(c=categoria))


def nombre_modelo(cfg):
    return f"{cfg['modelo']} ({CORTA[cfg['variante']]})"


# ---------- Procesos hijos ----------

def inicializar_proceso(nice=0):
    """Importa los tres modelos oficiales (verificando su sha256) y deja un hilo de CPU por proceso."""
    if nice:
        os.nice(nice)
    import gru4rec_baseline as gb
    import sasrec_baseline as sb
    import caser_baseline as cb
    gb.inicializar_proceso(CODIGOS["GRU4Rec"])
    sb.inicializar_proceso(CODIGOS["SASRec"])
    cb.inicializar_proceso(CODIGOS["Caser"])


def correr_config(cfg, base=BASE):
    """Entrena una configuración hasta su época elegida y devuelve el resultado con el top-50 de test ("recs")."""
    import torch
    import gru4rec_baseline as gb
    import sasrec_baseline as sb
    import caser_baseline as cb
    modulo = {"GRU4Rec": gb, "SASRec": sb, "Caser": cb}[cfg["modelo"]]
    inicio = time.time()
    r = modulo.correr_combinacion(base, cfg["categoria"], cfg["variante"], cfg["lr"], cfg["wd"],
                                  max_epocas=cfg["epoca"], con_recs=True)
    r["segundos (reentrenamiento)"] = time.time() - inicio
    r["dispositivo"] = str(modulo.device)
    r["hilos de CPU"] = torch.get_num_threads()
    return r


# ---------- Comprobaciones antes de lanzar ----------

def verificar_gpu_libre(min_libre_gib=6.0, requerir_rl_cds=True):
    """Falla si la GPU tiene poca memoria libre o si las evaluaciones del RL de CDs aún no terminaron.

    `requerir_rl_cds=False` salta la segunda comprobación (por ejemplo, si se decide correr B antes del RL).
    """
    import torch
    if requerir_rl_cds:
        d3_cds = os.path.join(RES, "latentr3", CDS, "rl_1e-5", "predicciones", "test_d3", "final_result.json")
        if not os.path.isfile(d3_cds):
            raise RuntimeError(f"No existe {os.path.relpath(d3_cds, RAIZ)}: el RL de CDs o sus evaluaciones no han "
                               "terminado (o falta correr su celda de resultados). No se usa la GPU.")
    if not torch.cuda.is_available():
        raise RuntimeError("No hay GPU visible.")
    libre, total = torch.cuda.mem_get_info()
    if libre / 2**30 < min_libre_gib:
        raise RuntimeError(f"La GPU tiene {libre / 2**30:.2f} GiB libres de {total / 2**30:.2f}; se piden "
                           f"{min_libre_gib}. ¿Sigue corriendo otro proceso?")
    return {"libre_gib": libre / 2**30, "total_gib": total / 2**30}


# ---------- Reentrenamiento ----------

def reentrenar(lista=None, n_procesos=6, dispositivo="gpu", nice=0, base=BASE, guardar_cada_una=True):
    """Corre las configuraciones en paralelo (contexto spawn, como las grillas) y guarda cada una al terminar.

    dispositivo="cpu" oculta la GPU a los hijos con CUDA_VISIBLE_DEVICES="" (no se toca HIP_VISIBLE_DEVICES:
    combinar las dos variables hace caer el proceso, README.md). Devuelve la lista de resúmenes.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    lista = configs() if lista is None else lista
    # Las más largas primero, para que la última en terminar no sea una larga lanzada al final
    lista = sorted(lista, key=lambda c: -c["epoca"])
    anterior = os.environ.get("CUDA_VISIBLE_DEVICES")
    if dispositivo == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif anterior == "":
        del os.environ["CUDA_VISIBLE_DEVICES"]
    resumenes, inicio = [], time.time()
    try:
        contexto = multiprocessing.get_context("spawn")   # CUDA no admite procesos creados con fork
        with ProcessPoolExecutor(n_procesos, mp_context=contexto, initializer=inicializar_proceso,
                                 initargs=(nice,)) as pool:
            futuros = {pool.submit(correr_config, cfg, base): cfg for cfg in lista}
            for n, futuro in enumerate(as_completed(futuros), 1):
                cfg = futuros[futuro]
                r = futuro.result()
                guardar_crudo(cfg, r)   # antes de procesar: un error en la conversión no pierde el entrenamiento
                try:
                    resumen = procesar_resultado(cfg, r, base) if guardar_cada_una else {"resultado": r}
                except Exception as error:   # se informa y se sigue; se reprocesa con procesar_desde_disco
                    resumen = {"modelo": nombre_modelo(cfg), "dataset": cfg["categoria"], "error": repr(error)}
                    print(f"ERROR al procesar {nombre_modelo(cfg)} {cfg['categoria']}: {error!r}", flush=True)
                resumenes.append(resumen)
                print(f"[{n}/{len(lista)}] {nombre_modelo(cfg)} {cfg['categoria']}: época {r['época']} de "
                      f"{cfg['epoca']} elegida | HR@10 título {r['HR@10 título']:.4f} (ref. "
                      f"{cfg['referencia_test'][1]:.4f}) | {resumen.get('reproducción', '')} | "
                      f"{r['segundos (reentrenamiento)']:.0f} s en {r['dispositivo']} "
                      f"[{(time.time() - inicio) / 60:.1f} min]", flush=True)
    finally:
        if anterior is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = anterior
    return resumenes


def ruta_crudo(cfg):
    """checkpoints/diversidad_tradicionales/<categoría>/<Modelo>_<BCE|CE>.json (local, no versionado)."""
    return os.path.join(CRUDOS, cfg["categoria"], f"{cfg['modelo']}_{CORTA[cfg['variante']]}.json")


def guardar_crudo(cfg, r):
    """Resultado completo del entrenamiento, con el top-50 de ids (~2–3 MB), fuera de resultados/."""
    ruta = ruta_crudo(cfg)
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    _escribir_json({"configuración": cfg, "resultado": r}, ruta)


def procesar_desde_disco(cfg, base=BASE):
    """Repite procesar_resultado desde el resultado crudo (sin volver a entrenar)."""
    with open(ruta_crudo(cfg)) as f:
        r = json.load(f)["resultado"]
    return procesar_resultado(cfg, r, base)


def clasificar(cfg, r, n_filas):
    """'coincide' (época elegida y |Δ| ≤ 0,0005 en las 4 métricas), 'compatible' (|Δ HR@10| < 1 SE binomial) o
    'difiere' (plan §3.3)."""
    deltas = {m: r[f"{m} título"] - ref for m, ref in zip(METRICAS, cfg["referencia_test"])}
    p = cfg["referencia_test"][1]
    se = math.sqrt(p * (1 - p) / n_filas)
    if r["época"] == cfg["epoca"] and all(abs(d) <= TOLERANCIA_COINCIDE for d in deltas.values()):
        estado = "coincide"
    elif abs(deltas["HR@10"]) < se:
        estado = "compatible"
    else:
        estado = "difiere"
    return estado, deltas, se


def _escribir_json(obj, ruta):
    import significancia as sig
    with open(ruta + ".tmp", "w") as f:
        json.dump(sig.a_json(obj), f, indent=1, ensure_ascii=False)
    os.replace(ruta + ".tmp", ruta)


def guardar_listas(modelo, categoria, listas, registro, base=BASE):
    """Escribe final_result.json (formato de los LLM; input y output de D3 en la misma fila) y registro.json, y
    devuelve las métricas por título con el criterio de calc.py (bigrec_baseline.metricas)."""
    import pandas as pd
    import diversidad as dv
    import bigrec_baseline as bb
    import significancia as sig
    plantilla = sig.cargar("D3", categoria)
    test = pd.read_csv(bb.buscar_archivo(base, "test", categoria))
    assert len(plantilla) == len(test) == len(listas), (categoria, len(plantilla), len(test), len(listas))
    # Mismo orden de filas que los LLM (la misma comprobación de diversidad.calcular)
    assert all(dv.normalizar(f["output"]) == dv.normalizar(str(t)) for f, t in zip(plantilla, test["item_title"]))
    filas = []
    for f, lista in zip(plantilla, listas):
        predict = [f'"{t}"\n' for t in lista]   # como los LLM: título entre comillas y salto de línea
        assert [dv.normalizar(p) for p in predict] == lista, lista
        filas.append({"input": f["input"], "output": f["output"], "predict": predict})
    destino = carpeta(modelo, categoria)
    os.makedirs(destino, exist_ok=True)
    ruta = os.path.join(destino, "final_result.json")
    _escribir_json(filas, ruta)
    sig._CACHE.pop((modelo, categoria, sig.RES), None)
    metricas = bb.metricas(ruta, bb.buscar_archivo(base, "info", categoria))
    registro = {**registro, "métricas por título (calc.py)": metricas}
    _escribir_json(registro, os.path.join(destino, "registro.json"))
    return metricas


def procesar_resultado(cfg, r, base=BASE):
    """Verifica la reproducción, pasa el top-50 a títulos de calc.py y guarda final_result.json y registro.json."""
    import pandas as pd
    import diversidad as dv
    import bigrec_baseline as bb
    import baseline_comun as bc
    categoria = cfg["categoria"]
    titulos = dv.titulos_calc_por_id(categoria, base)
    listas = dv.listas_desde_ids(r["recs"], titulos)
    test = pd.read_csv(bb.buscar_archivo(base, "test", categoria))
    # Objetivo por id frente al título del CSV: solo pueden diferir los títulos con tabulador (calc.py los trunca)
    distintos = [i for i, (item, t) in enumerate(zip(test["item_id"], test["item_title"]))
                 if titulos[item] != dv.normalizar(str(t))]
    sin_tabulador = [i for i in distintos if "\t" not in str(test["item_title"].iloc[i])]
    estado, deltas, se = clasificar(cfg, r, len(test))
    sin_recs = {k: v for k, v in r.items() if k != "recs"}
    registro = {"configuración": {k: cfg[k] for k in ("modelo", "variante", "categoria", "lr", "wd", "epoca")},
                "referencia (informe_resultados_tradicionales.md)": dict(zip(METRICAS, cfg["referencia_test"])),
                "referencia NDCG@10 valid": cfg["referencia_valid_ndcg10"],
                "resultado del reentrenamiento": sin_recs, "reproducción": estado,
                "Δ título (reentrenada − informe)": deltas, "SE binomial de HR@10": se,
                "filas con objetivo de título truncado por calc.py": len(distintos) - len(sin_tabulador),
                "filas con título del id distinto del CSV sin tabulador (debería ser 0)": len(sin_tabulador),
                "entorno": bc.entorno(), "fecha": time.strftime("%Y-%m-%d %H:%M:%S")}
    metricas = guardar_listas(nombre_modelo(cfg), categoria, listas, registro, base)
    # Diferencia entre el criterio por título de baseline_comun (evaluar) y el de calc.py
    dif_calc = {m: metricas[m] - r[f"{m} título"] for m in METRICAS}
    return {"modelo": nombre_modelo(cfg), "dataset": categoria, "época elegida": cfg["epoca"],
            "época devuelta": r["época"], "reproducción": estado,
            **{f"Δ {m}": d for m, d in deltas.items()},
            **{f"{m} (calc.py)": metricas[m] for m in METRICAS},
            "máx |calc.py − evaluar|": max(abs(d) for d in dif_calc.values()),
            "segundos": r["segundos (reentrenamiento)"], "dispositivo": r["dispositivo"]}


# ---------- Referencias: MostPop y Random ----------

def referencias(categorias=(CDS, INSTR, TOYS, GAMES), base=BASE):
    """MostPop y Random como listas de 10 títulos de calc.py, guardadas como los demás. Solo CPU, segundos."""
    import numpy as np
    import pandas as pd
    import diversidad as dv
    import bigrec_baseline as bb
    resumenes = []
    for categoria in categorias:
        titulos = dv.titulos_calc_por_id(categoria, base)
        train = pd.read_csv(bb.buscar_archivo(base, "train", categoria))
        n_test = len(pd.read_csv(bb.buscar_archivo(base, "test", categoria)))
        # MostPop de modelos_exploracion.ipynb (celda 29): frecuencia del objetivo en las filas de train
        top = train["item_id"].value_counts().index[:TOP_IDS].tolist()
        mostpop = dv.listas_desde_ids([top], titulos)[0]
        rng = np.random.default_rng(SEMILLA_RANDOM)
        aleatorios = [rng.choice(len(titulos), size=TOP_IDS, replace=False).tolist() for _ in range(n_test)]
        for modelo, listas, nota in [
                ("MostPop", [mostpop] * n_test, "frecuencia del objetivo en las filas de train (modelos_exploracion:29), "
                                                f"top-{TOP_IDS} ids → 10 títulos sin repetir"),
                ("Random", dv.listas_desde_ids(aleatorios, titulos),
                 f"{TOP_IDS} ids sin reemplazo por fila, semilla {SEMILLA_RANDOM} → 10 títulos sin repetir; no es la "
                 "misma secuencia aleatoria que modelos_exploracion:27")]:
            registro = {"modelo": modelo, "categoria": categoria, "definición": nota,
                        "fecha": time.strftime("%Y-%m-%d %H:%M:%S")}
            metricas = guardar_listas(modelo, categoria, listas, registro, base)
            resumenes.append({"modelo": modelo, "dataset": categoria, **{m: metricas[m] for m in METRICAS}})
    return resumenes


# ---------- Diversidad ----------

def calcular_diversidad(nombre="tradicionales.json", base=BASE):
    """diversidad.medir de cada tradicional reentrenado, MostPop y Random, con el HR y el NDCG de esa misma corrida."""
    import pandas as pd
    import diversidad as dv
    import bigrec_baseline as bb
    import significancia as sig
    assert dv.verificar()
    modelos = [f"{m} ({v})" for m, v in sig.TRADICIONALES] + ["MostPop", "Random"]
    resultado = {"umbral cola larga": dv.UMBRAL_POPULARIDAD, "ks": list(dv.KS), "datasets": {}}
    for categoria in dv.CATEGORIAS:
        presentes = [m for m in modelos if sig.ruta(m, categoria) is not None]
        if not presentes:
            continue
        popularidad = dv.catalogo(categoria, base)
        test = pd.read_csv(bb.buscar_archivo(base, "test", categoria))
        objetivos = [[dv.normalizar(str(t).split("\t")[0])] for t in test["item_title"]]
        fila_cat = {"títulos del catálogo": len(popularidad),
                    "modelos": {"objetivos de test (referencia, K = 1)": dv.medir(objetivos, popularidad, ks=(1,))}}
        info = bb.buscar_archivo(base, "info", categoria)
        for m in presentes:
            datos = sig.cargar(m, categoria)
            fila = dv.medir([[dv.normalizar(p) for p in d["predict"]] for d in datos], popularidad)
            metricas = bb.metricas(sig.ruta(m, categoria), info)
            fila.update({f"{k} (esta corrida)": metricas[k] for k in METRICAS})
            fila["archivo"] = os.path.relpath(sig.ruta(m, categoria), RAIZ)
            fila_cat["modelos"][m] = fila
        resultado["datasets"][categoria] = fila_cat
    destino = os.path.join(RES, "diversidad", nombre)
    _escribir_json(resultado, destino)
    return resultado, destino


def tabla_diversidad(resultado, k=10):
    import pandas as pd
    filas = []
    for categoria, d in resultado["datasets"].items():
        for nombre, m in d["modelos"].items():
            kk = 1 if nombre.startswith("objetivos") else k
            filas.append({"dataset": categoria, "modelo": nombre, "HR@10 (esta corrida)": m.get("HR@10 (esta corrida)"),
                          "cobertura": m[f"cobertura@{kk}"], "Gini": m[f"Gini@{kk}"], "entropía": m[f"entropía@{kk}"],
                          "popularidad media": m[f"popularidad media@{kk}"], "cola larga": m[f"cola larga@{kk}"],
                          "top-1 distintos": m["top-1 distintos"]})
    return pd.DataFrame(filas).set_index(["dataset", "modelo"])
