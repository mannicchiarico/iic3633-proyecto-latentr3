"""Pruebas de significancia del póster (lo usan significancia.ipynb y diversidad_tradicionales.ipynb). Solo CPU.

Plan y decisiones: docs/context/plan_significancia_diversidad.md (Parte A). Lee los `final_result.json` de
resultados/ (los de los tradicionales los escribe diversidad_tradicionales.py) y calcula:
- A1, `intervalos`: IC95 bootstrap por filas de HR y NDCG @5/@10 de cada modelo, el error estándar binomial de HR y
  si la cifra del paper (Tabla 1; only SFT: Tabla 2) cae dentro. Mide solo el muestreo de filas de test: no la
  variación entre semillas ni entre entornos, y el paper evaluó sobre las mismas filas.
- A2, `pruebas_familia`: McNemar exacto de la familia de comparaciones que reporta el póster (FAMILIA_POSTER),
  recalculado desde las predicciones y comprobado contra los JSON ya guardados; p ajustados con Holm (familia del
  póster y por tabla), Benjamini–Hochberg y Benjamini–Yekutieli; IC de la diferencia de NDCG al 95 % y al nivel de
  Bonferroni.
- A3, `diversidad_pareada`: diferencias pareadas de diversidad. Cobertura, Gini y entropía (métricas de catálogo,
  donde el bootstrap con reemplazo está sesgado) con una prueba de aleatorización que intercambia, fila a fila, qué
  modelo aporta su lista; popularidad media y cola larga (promedios por fila) con bootstrap pareado y la misma
  aleatorización (cambio de signo).
- A3b, `diversidad_llm_completa`: diversidad.calcular() sobre todo lo que hay hoy en resultados/ (agrega COT fuera
  de Toys y el SFT alineado), a un JSON aparte; no sobrescribe resultados/diversidad/llm.json.

Las funciones de McNemar y de aciertos se importan de latentr3/analisis_pareado.py sin modificarlo (la celda de
resultados del RL de CDs lo ejecuta).

Importar este módulo importa diversidad.py → bigrec_baseline.py → baseline_comun.py, que llama a
torch.cuda.is_available(). Para no tocar la GPU, definir CUDA_VISIBLE_DEVICES="" antes de importarlo (lo hace la
primera celda de significancia.ipynb).
"""
import os
import sys
import json
import importlib.util
import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path[:0] = [p for p in (os.path.join(RAIZ, "notebooks"),) if p not in sys.path]
import diversidad as dv   # noqa: E402

_spec = importlib.util.spec_from_file_location("analisis_pareado_lr3",
                                               os.path.join(RAIZ, "notebooks", "latentr3", "analisis_pareado.py"))
ap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ap)   # solo define funciones y constantes; main() no corre al importar

RES = os.path.join(RAIZ, "resultados")
SALIDA = os.path.join(RES, "significancia")
CATEGORIAS = dv.CATEGORIAS
CDS, INSTR, TOYS, GAMES = CATEGORIAS
KS = (5, 10)
ALFA = 0.05
METRICAS = ["HR@5", "HR@10", "NDCG@5", "NDCG@10"]

# Modelo → carpeta (relativa a resultados/, con {c} = categoría) que contiene su final_result.json
MODELOS = {
    "Base": "base_cot/{c}/predicciones/base",
    "COT": "base_cot/{c}/predicciones/cot_256",
    "BIGRec": "bigrec/{c}/predicciones/bigrec",
    "D3": "bigrec/{c}/predicciones/d3",
    "only SFT": "latentr3/{c}/sft/predicciones/test",
    "BIGRec + LatentR3": "latentr3/{c}/rl_1e-5/predicciones/test",
    "D3 + LatentR3": "latentr3/{c}/rl_1e-5/predicciones/test_d3",
    "F_score": "latentr3/{c}/rl_variantes/F_score/predicciones/test",
    "E_grupo_centrada": "latentr3/{c}/rl_variantes/E_grupo_centrada/predicciones/test",
    "A_sigma": "latentr3/{c}/rl_variantes/A_sigma/predicciones/test",
    "SFT + SigLIP": "multimodal/{c}/latentr3_mm/predicciones/test",
    "SFT + SigLIP, sin imágenes": "multimodal/{c}/latentr3_mm/predicciones/test_sin_imagenes",
    "D3 + SFT + SigLIP": "multimodal/{c}/latentr3_mm/predicciones/test_d3",
    "SFT + SigLIP alineado": "multimodal/{c}/latentr3_mm_alineado/predicciones/test",
    "SFT + SigLIP alineado, sin imágenes": "multimodal/{c}/latentr3_mm_alineado/predicciones/test_sin_imagenes",
}
# Tradicionales reentrenados y referencias (los escribe diversidad_tradicionales.py)
TRADICIONALES = [(m, v) for m in ("GRU4Rec", "SASRec", "Caser") for v in ("BCE", "CE")]
for _m, _v in TRADICIONALES:
    MODELOS[f"{_m} ({_v})"] = f"diversidad/tradicionales/{{c}}/{_m}_{_v}"
MODELOS["MostPop"] = "diversidad/tradicionales/{c}/MostPop"
MODELOS["Random"] = "diversidad/tradicionales/{c}/Random"

# Cifras del paper (HR@5, HR@10, NDCG@5, NDCG@10), copiadas de docs/context/informe_resultados_llm.md y
# informe_resultados_tradicionales.md [PAPER Tabla 1; only SFT: Tabla 2]. Los tradicionales del paper son BCE.
PAPER = {
    "BIGRec": {CDS: [0.0757, 0.0929, 0.0616, 0.0672], INSTR: [0.0938, 0.1158, 0.0807, 0.0879],
               TOYS: [0.0701, 0.0931, 0.0508, 0.0582], GAMES: [0.0461, 0.0709, 0.0334, 0.0414]},
    "D3": {CDS: [0.1122, 0.1272, 0.0906, 0.0955], INSTR: [0.0984, 0.1167, 0.0848, 0.0907],
           TOYS: [0.0830, 0.1026, 0.0610, 0.0674], GAMES: [0.0608, 0.0860, 0.0423, 0.0505]},
    "BIGRec + LatentR3": {CDS: [0.0934, 0.1160, 0.0754, 0.0826], INSTR: [0.1029, 0.1214, 0.0882, 0.0941],
                          TOYS: [0.0821, 0.1107, 0.0600, 0.0693], GAMES: [0.0580, 0.0870, 0.0413, 0.0506]},
    "D3 + LatentR3": {CDS: [0.1137, 0.1327, 0.0915, 0.0977], INSTR: [0.1066, 0.1229, 0.0920, 0.0973],
                      TOYS: [0.0898, 0.1152, 0.0670, 0.0752], GAMES: [0.0716, 0.1006, 0.0507, 0.0601]},
    "only SFT": {TOYS: [0.0804, 0.1067, 0.0584, 0.0669], CDS: [0.0830, 0.1005, 0.0662, 0.0719]},
    "Base": {CDS: [0.0195, 0.0252, 0.0148, 0.0167], INSTR: [0.0154, 0.0192, 0.0296, 0.0411],
             TOYS: [0.0203, 0.0359, 0.0128, 0.0178], GAMES: [0.0236, 0.0311, 0.0190, 0.0214]},
    "COT": {CDS: [0.0302, 0.0406, 0.0213, 0.0246], INSTR: [0.0135, 0.0199, 0.0261, 0.0452],
            TOYS: [0.0261, 0.0496, 0.0153, 0.0229], GAMES: [0.0120, 0.0194, 0.0082, 0.0105]},
    "Caser (BCE)": {CDS: [0.0469, 0.0689, 0.0312, 0.0382], INSTR: [0.0781, 0.0977, 0.0564, 0.0627],
                    TOYS: [0.0251, 0.0384, 0.0170, 0.0214], GAMES: [0.0324, 0.0538, 0.0211, 0.0280]},
    "GRU4Rec (BCE)": {CDS: [0.0481, 0.0669, 0.0365, 0.0425], INSTR: [0.0766, 0.0960, 0.0630, 0.0692],
                      TOYS: [0.0417, 0.0564, 0.0305, 0.0352], GAMES: [0.0322, 0.0517, 0.0207, 0.0270]},
    "SASRec (BCE)": {CDS: [0.0841, 0.1054, 0.0622, 0.0691], INSTR: [0.0793, 0.0950, 0.0708, 0.0758],
                     TOYS: [0.0601, 0.0760, 0.0458, 0.0510], GAMES: [0.0416, 0.0633, 0.0280, 0.0350]},
}
# Filas del paper que no sirven de referencia: NDCG > HR, imposible con un solo relevante [PAPER Tabla 1]
PAPER_INVALIDO = {("Base", INSTR), ("COT", INSTR)}

# Familia de comparaciones que reporta el póster (docs/context/poster_resultados.md): (tabla, dataset, A, B, ks).
# "A4" es la comparación tradicional frente a LLM (Parte B). Los pares sin predicciones se listan como pendientes.
_T2 = [("BIGRec", "only SFT"), ("only SFT", "BIGRec + LatentR3"), ("D3", "D3 + LatentR3"),
       ("BIGRec + LatentR3", "D3 + LatentR3")]
FAMILIA_POSTER = (
    [("T1", c, "BIGRec", "D3", KS) for c in CATEGORIAS]
    + [("T2", c, a, b, KS) for c in (TOYS, CDS) for a, b in _T2]
    + [("T3", TOYS, "only SFT", v, (10,)) for v in ("F_score", "E_grupo_centrada", "A_sigma")]
    + [("T4c", TOYS, a, b, KS) for a, b in [("SFT + SigLIP, sin imágenes", "SFT + SigLIP"),
                                            ("SFT + SigLIP alineado, sin imágenes", "SFT + SigLIP alineado"),
                                            ("only SFT", "SFT + SigLIP"), ("only SFT", "SFT + SigLIP alineado"),
                                            ("SFT + SigLIP", "SFT + SigLIP alineado"), ("D3", "D3 + SFT + SigLIP")]]
    + [("T5", c, "Base", "COT", KS) for c in CATEGORIAS]
    + [("A4", c, "D3", "SASRec (CE)", KS) for c in CATEGORIAS]
)

# Pares de diversidad (A3): (dataset, A, B); la diferencia es B − A
PARES_DIVERSIDAD = (
    [(c, "BIGRec", "D3") for c in CATEGORIAS]
    + [(c, a, b) for c in (TOYS, CDS) for a, b in [("BIGRec", "only SFT"), ("only SFT", "BIGRec + LatentR3"),
                                                     ("D3", "D3 + LatentR3")]]
    + [(TOYS, "SFT + SigLIP, sin imágenes", "SFT + SigLIP"),
       (TOYS, "SFT + SigLIP alineado, sin imágenes", "SFT + SigLIP alineado")]
    + [(c, "Base", "COT") for c in CATEGORIAS]
    + [(c, "D3", "SASRec (CE)") for c in CATEGORIAS]
)


# ---------- Utilidades ----------

def ruta(modelo, categoria, res=RES):
    """final_result.json del modelo en el dataset, o None si no existe."""
    r = os.path.join(res, MODELOS[modelo].format(c=categoria), "final_result.json")
    return r if os.path.isfile(r) else None


_CACHE = {}


def cargar(modelo, categoria, res=RES):
    clave = (modelo, categoria, res)
    if clave not in _CACHE:
        with open(ruta(modelo, categoria, res)) as f:
            _CACHE[clave] = json.load(f)
    return _CACHE[clave]


def comprobar_mismas_filas(A, B, nombre):
    """Mismo número de filas y mismo objetivo en cada fila (normalizado como calc.py)."""
    assert len(A) == len(B), (nombre, len(A), len(B))
    assert all(dv.normalizar(x["output"]) == dv.normalizar(y["output"]) for x, y in zip(A, B)), nombre


def rng_para(semilla, *claves):
    """Generador que depende solo de la semilla y de las claves (no del orden en que se calculan las cosas)."""
    texto = "|".join(str(c) for c in claves).encode("utf-8")
    return np.random.default_rng(np.random.SeedSequence([semilla, *texto]))


def bootstrap_medias(valores, n_boot, rng, bloque=500):
    """Medias bootstrap de `valores` (n,) o (n, j), remuestreando filas. Devuelve (n_boot,) o (n_boot, j)."""
    valores = np.asarray(valores, dtype=np.float64)
    n = len(valores)
    salida = np.empty((n_boot,) + valores.shape[1:])
    for i in range(0, n_boot, bloque):
        m = min(bloque, n_boot - i)
        salida[i:i + m] = valores[rng.integers(0, n, (m, n))].mean(1)
    return salida


def percentiles(muestras, nivel=0.95):
    a = (1 - nivel) / 2
    return [float(np.percentile(muestras, 100 * a)), float(np.percentile(muestras, 100 * (1 - a)))]


def a_json(obj):
    if isinstance(obj, dict):
        return {str(k): a_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [a_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def guardar(obj, nombre, carpeta=SALIDA):
    """Escribe el JSON en un archivo temporal y lo renombra (no se abre para escribir un archivo que se lee)."""
    os.makedirs(carpeta, exist_ok=True)
    destino = os.path.join(carpeta, nombre)
    with open(destino + ".tmp", "w") as f:
        json.dump(a_json(obj), f, indent=1, ensure_ascii=False)
    os.replace(destino + ".tmp", destino)
    return destino


# ---------- A1: intervalos por filas ----------

def intervalos(modelos=None, categorias=CATEGORIAS, n_boot=10000, semilla=0, res=RES):
    """IC95 bootstrap de HR y NDCG @5/@10 por modelo y dataset, y si la cifra del paper cae dentro."""
    modelos = modelos or list(MODELOS)
    filas = []
    for c in categorias:
        for m in modelos:
            if ruta(m, c, res) is None:
                continue
            datos = cargar(m, c, res)
            rng = rng_para(semilla, "A1", c, m)
            n = len(datos)
            idx_cols, cols = [], []
            for k in KS:
                hr, nd = ap.aciertos(datos, k)
                cols += [hr, nd]
                idx_cols += [f"HR@{k}", f"NDCG@{k}"]
            valores = np.stack(cols, 1)
            muestras = bootstrap_medias(valores, n_boot, rng)   # mismas filas remuestreadas para las 4 métricas
            paper = PAPER.get(m, {}).get(c)
            for j, nombre in enumerate(idx_cols):
                media = float(valores[:, j].mean())
                ic = percentiles(muestras[:, j])
                fila = {"dataset": c, "modelo": m, "métrica": nombre, "filas": n, "valor": media,
                        "IC95 bootstrap": ic}
                if nombre.startswith("HR"):
                    fila["SE binomial"] = float(np.sqrt(media * (1 - media) / n))
                if paper is not None:
                    vp = paper[METRICAS.index(nombre)]
                    fila["paper"] = vp
                    fila["paper válido"] = (m, c) not in PAPER_INVALIDO
                    fila["paper dentro del IC95"] = bool(ic[0] <= vp <= ic[1])
                    fila["propio − paper"] = media - vp
                filas.append(fila)
    return {"bootstrap": {"muestras": n_boot, "semilla": semilla, "por": "filas de test"},
            "nota": "Mide solo el muestreo de filas de test; no la variación entre semillas ni entre entornos. "
                    "El paper evaluó sobre las mismas filas, así que 'fuera del IC' no prueba que la replicación "
                    "difiera.",
            "filas": filas}


def tabla_intervalos(resultado, metrica="HR@10"):
    df = pd.DataFrame([f for f in resultado["filas"] if f["métrica"] == metrica])
    df["IC95 bajo"] = df["IC95 bootstrap"].str[0]
    df["IC95 alto"] = df["IC95 bootstrap"].str[1]
    columnas = [c for c in ["dataset", "modelo", "valor", "IC95 bajo", "IC95 alto", "SE binomial", "paper",
                            "paper válido", "paper dentro del IC95", "propio − paper"] if c in df]
    return df[columnas].set_index(["dataset", "modelo"])


# ---------- A2: comparaciones múltiples ----------

def holm(p):
    p = np.asarray(p, dtype=np.float64)
    m = len(p)
    ajustado, acumulado = np.empty(m), 0.0
    for r, i in enumerate(np.argsort(p, kind="stable")):
        acumulado = max(acumulado, (m - r) * p[i])
        ajustado[i] = min(1.0, acumulado)
    return ajustado


def bh(p, factor=1.0):
    """Benjamini–Hochberg (factor 1) o Benjamini–Yekutieli (factor = suma de 1/i)."""
    p = np.asarray(p, dtype=np.float64)
    m = len(p)
    orden = np.argsort(p, kind="stable")
    escalado = p[orden] * m * factor / np.arange(1, m + 1)
    escalado = np.minimum.accumulate(escalado[::-1])[::-1]
    ajustado = np.empty(m)
    ajustado[orden] = np.minimum(1.0, escalado)
    return ajustado


def by(p):
    m = len(p)
    return bh(p, factor=float(np.sum(1.0 / np.arange(1, m + 1))))


def pruebas_guardadas(res=RES):
    """(gana, pierde) → lista de p de McNemar de todos los JSON de pruebas pareadas ya guardados en resultados/."""
    import glob
    archivos = (glob.glob(os.path.join(res, "**", "analisis_pareado.json"), recursive=True)
                + glob.glob(os.path.join(res, "**", "comparacion*.json"), recursive=True)
                + glob.glob(os.path.join(res, "multimodal", "**", "analisis*.json"), recursive=True))
    encontradas = {}

    def recorrer(o, archivo):
        if isinstance(o, dict):
            if "McNemar exacto p" in o and "filas que gana" in o:
                clave = (int(o["filas que gana"]), int(o["filas que pierde"]))
                encontradas.setdefault(clave, []).append((float(o["McNemar exacto p"]), os.path.relpath(archivo, RAIZ)))
            for v in o.values():
                recorrer(v, archivo)
        elif isinstance(o, list):
            for v in o:
                recorrer(v, archivo)

    for a in archivos:
        if os.path.relpath(a, res).startswith("significancia"):
            continue
        with open(a) as f:
            recorrer(json.load(f), a)
    return encontradas


def pruebas_familia(familia=FAMILIA_POSTER, n_boot=20000, semilla=0, alfa=ALFA, res=RES):
    """McNemar de cada comparación de la familia, p ajustados e IC de la diferencia de NDCG (95 % y Bonferroni)."""
    pruebas, pendientes = [], []
    for tabla, c, a, b, ks in familia:
        if ruta(a, c, res) is None or ruta(b, c, res) is None:
            pendientes.append({"tabla": tabla, "dataset": c, "A": a, "B": b,
                               "falta": [m for m in (a, b) if ruta(m, c, res) is None]})
            continue
        A, B = cargar(a, c, res), cargar(b, c, res)
        comprobar_mismas_filas(A, B, f"{c}: {a} -> {b}")
        for k in ks:
            ha, na = ap.aciertos(A, k)
            hb, nb = ap.aciertos(B, k)
            b01, b10 = int(((ha == 0) & (hb == 1)).sum()), int(((ha == 1) & (hb == 0)).sum())
            pruebas.append({"tabla": tabla, "dataset": c, "A": a, "B": b, "K": k, "filas": len(A),
                            f"HR A": float(ha.mean()), "HR B": float(hb.mean()),
                            "B gana": b01, "B pierde": b10, "p": ap.mcnemar_exacto(b01, b10),
                            "_dif": nb - na})
    m = len(pruebas)
    p = [t["p"] for t in pruebas]
    p_holm, p_bh, p_by = holm(p), bh(p), by(p)
    # Holm dentro de cada tabla (sensibilidad: familias más chicas)
    p_holm_tabla = np.empty(m)
    for tabla in {t["tabla"] for t in pruebas}:
        idx = [i for i, t in enumerate(pruebas) if t["tabla"] == tabla]
        p_holm_tabla[idx] = holm([p[i] for i in idx])
    guardadas = pruebas_guardadas(res)
    nivel_bonf = 1 - alfa / m if m else None
    for i, t in enumerate(pruebas):
        dif = t.pop("_dif")
        muestras = bootstrap_medias(dif, n_boot, rng_para(semilla, "A2", t["dataset"], t["A"], t["B"], t["K"]))
        en_json = guardadas.get((t["B gana"], t["B pierde"]), [])
        t.update({"dif. NDCG": float(dif.mean()), "IC95 dif. NDCG": percentiles(muestras),
                  f"IC dif. NDCG al nivel de Bonferroni": percentiles(muestras, nivel_bonf),
                  "p Holm (póster)": float(p_holm[i]), "p Holm (por tabla)": float(p_holm_tabla[i]),
                  "p BH": float(p_bh[i]), "p BY": float(p_by[i]),
                  "significativa sin corregir": t["p"] < alfa,
                  "significativa con Holm": bool(p_holm[i] < alfa), "significativa con BH": bool(p_bh[i] < alfa),
                  "deja de serlo con Holm": bool(t["p"] < alfa and p_holm[i] >= alfa),
                  "deja de serlo con BH": bool(t["p"] < alfa and p_bh[i] >= alfa),
                  "coincide con un JSON guardado": any(abs(pj - t["p"]) <= 1e-12 * max(1.0, t["p"]) for pj, _ in en_json),
                  "JSON": sorted({arch for _, arch in en_json})})
    return {"alfa": alfa, "pruebas en la familia": m, "nivel de Bonferroni de los IC": nivel_bonf,
            "bootstrap": {"muestras": n_boot, "semilla": semilla},
            "métodos": {"Holm (póster)": "Holm (1979), error de familia, cualquier dependencia",
                        "Holm (por tabla)": "Holm dentro de cada tabla del póster (sensibilidad)",
                        "BH": "Benjamini y Hochberg (1995), FDR, dependencia positiva (PRDS)",
                        "BY": "Benjamini y Yekutieli (2001), FDR, cualquier dependencia"},
            "pruebas": pruebas, "pendientes": pendientes}


def tabla_familia(resultado):
    df = pd.DataFrame(resultado["pruebas"])
    columnas = ["tabla", "dataset", "A", "B", "K", "B gana", "B pierde", "p", "p Holm (póster)", "p Holm (por tabla)",
                "p BH", "p BY", "deja de serlo con Holm", "deja de serlo con BH", "coincide con un JSON guardado"]
    return df[columnas]


# ---------- A3: diversidad pareada ----------

def _matriz(datos, indice, k):
    return np.array([[indice[dv.normalizar(p)] for p in fila["predict"][:k]] for fila in datos], dtype=np.int64)


def _catalogo_metricas(cuentas, n_cat):
    # Cobertura, Gini y entropía normalizada con las definiciones de diversidad.py (la entropía, vectorizada:
    # dv.entropia_normalizada recorre las cuentas en Python y se llama miles de veces por par)
    p = cuentas[cuentas > 0] / cuentas.sum()
    return np.array([(cuentas > 0).sum() / n_cat, dv.gini(cuentas), float(-(p * np.log(p)).sum() / np.log(n_cat))])


def diversidad_pareada(categoria, a, b, popularidad, k=10, n_perm=10000, n_boot=10000, semilla=0, res=RES):
    """Diferencias B − A de diversidad entre dos modelos en el mismo test, con su prueba pareada.

    Cobertura, Gini y entropía: prueba de aleatorización (en cada permutación, cada fila intercambia con
    probabilidad 1/2 qué modelo aporta su lista). Popularidad media y cola larga (promedios por fila): IC95
    bootstrap pareado y p por la misma aleatorización (cambio de signo de la diferencia de la fila).
    """
    A, B = cargar(a, categoria, res), cargar(b, categoria, res)
    comprobar_mismas_filas(A, B, f"{categoria}: {a} -> {b}")
    titulos = list(popularidad)
    indice = {t: i for i, t in enumerate(titulos)}
    n_cat = len(titulos)
    pop = np.array([popularidad[t] for t in titulos], dtype=np.float64)
    IA, IB = _matriz(A, indice, k), _matriz(B, indice, k)
    cA, cB = np.bincount(IA.ravel(), minlength=n_cat), np.bincount(IB.ravel(), minlength=n_cat)
    obs_cat = _catalogo_metricas(cB, n_cat) - _catalogo_metricas(cA, n_cat)
    por_fila_A = np.stack([pop[IA].mean(1), (pop[IA] <= dv.UMBRAL_POPULARIDAD).mean(1)], 1)
    por_fila_B = np.stack([pop[IB].mean(1), (pop[IB] <= dv.UMBRAL_POPULARIDAD).mean(1)], 1)
    dif_fila = por_fila_B - por_fila_A
    obs_fila = dif_fila.mean(0)

    rng = rng_para(semilla, "A3", categoria, a, b, k)
    mayores_cat, mayores_fila = np.zeros(3), np.zeros(2)
    for _ in range(n_perm):
        s = rng.random(len(IA)) < 0.5
        sa, sb = np.bincount(IA[s].ravel(), minlength=n_cat), np.bincount(IB[s].ravel(), minlength=n_cat)
        pA = cA - sa + sb
        pB = cA + cB - pA
        d = _catalogo_metricas(pB, n_cat) - _catalogo_metricas(pA, n_cat)
        mayores_cat += np.abs(d) >= np.abs(obs_cat) - 1e-12
        df = np.where(s[:, None], -dif_fila, dif_fila).mean(0)
        mayores_fila += np.abs(df) >= np.abs(obs_fila) - 1e-12
    p_cat = (1 + mayores_cat) / (1 + n_perm)
    p_fila = (1 + mayores_fila) / (1 + n_perm)
    muestras = bootstrap_medias(dif_fila, n_boot, rng_para(semilla, "A3 bootstrap", categoria, a, b, k))

    valores_A = dict(zip(["cobertura", "Gini", "entropía"], _catalogo_metricas(cA, n_cat)))
    valores_A.update(zip(["popularidad media", "cola larga"], por_fila_A.mean(0)))
    valores_B = dict(zip(["cobertura", "Gini", "entropía"], _catalogo_metricas(cB, n_cat)))
    valores_B.update(zip(["popularidad media", "cola larga"], por_fila_B.mean(0)))
    metricas = {}
    for j, nombre in enumerate(["cobertura", "Gini", "entropía"]):
        metricas[nombre] = {"A": valores_A[nombre], "B": valores_B[nombre], "B − A": float(obs_cat[j]),
                            "p aleatorización": float(p_cat[j])}
    for j, nombre in enumerate(["popularidad media", "cola larga"]):
        metricas[nombre] = {"A": valores_A[nombre], "B": valores_B[nombre], "B − A": float(obs_fila[j]),
                            "IC95 bootstrap pareado": percentiles(muestras[:, j]), "p aleatorización": float(p_fila[j])}
    return {"dataset": categoria, "A": a, "B": b, "K": k, "filas": len(A), "métricas": metricas}


def diversidad_pareadas(pares=PARES_DIVERSIDAD, k=10, n_perm=10000, n_boot=10000, semilla=0, res=RES,
                        imprimir=True):
    resultados, pendientes, catalogos = [], [], {}
    for c, a, b in pares:
        if ruta(a, c, res) is None or ruta(b, c, res) is None:
            pendientes.append({"dataset": c, "A": a, "B": b})
            continue
        if c not in catalogos:
            catalogos[c] = dv.catalogo(c)
        r = diversidad_pareada(c, a, b, catalogos[c], k, n_perm, n_boot, semilla, res)
        resultados.append(r)
        if imprimir:
            print(f"{c}: {a} -> {b} listo", flush=True)
    return {"K": k, "permutaciones": n_perm, "bootstrap": {"muestras": n_boot, "semilla": semilla},
            "métodos": {"cobertura, Gini, entropía": "prueba de aleatorización pareada (intercambio de listas por fila)",
                        "popularidad media, cola larga": "bootstrap pareado por filas e IC95 de percentil; p por "
                                                         "cambio de signo por fila"},
            "umbral cola larga": dv.UMBRAL_POPULARIDAD, "pares": resultados, "pendientes": pendientes}


def tabla_diversidad(resultado):
    filas = []
    for r in resultado["pares"]:
        fila = {"dataset": r["dataset"], "comparación": f"{r['A']} → {r['B']}"}
        for nombre, v in r["métricas"].items():
            fila[f"{nombre} B − A"] = v["B − A"]
            fila[f"{nombre} p"] = v["p aleatorización"]
        filas.append(fila)
    return pd.DataFrame(filas).set_index(["dataset", "comparación"])


# ---------- A3b: diversidad puntual de todo lo que hay ----------

def diversidad_llm_completa(nombre="llm_completo.json"):
    """diversidad.calcular() sobre las predicciones de hoy, en resultados/diversidad/<nombre> (no toca llm.json)."""
    assert dv.verificar()
    resultado = dv.calcular()
    destino = guardar(resultado, nombre, carpeta=os.path.join(RES, "diversidad"))
    return resultado, destino
