"""Métricas de diversidad y de sesgo de popularidad de los top-10 de los modelos LLM (solo CPU, ~1 min).

    python notebooks/diversidad.py            # desde la raíz del repo; escribe resultados/diversidad/llm.json

Lee los `final_result.json` versionados en resultados/ (Base, COT, BIGRec, D3, LatentR3 y LatentR3-SFT + SigLIP; los
que existan) y calcula, por dataset y modelo, con K = 5 y 10:
- cobertura@K: títulos distintos recomendados en todo test / títulos distintos del catálogo (Ge et al., RecSys 2010,
  "catalog coverage");
- Gini@K: coeficiente de Gini de cuántas veces se recomienda cada título del catálogo, contando los que nunca se
  recomiendan (0 = exposición pareja, 1 = todo en un título; Fleder y Hosanagar, Management Science 2009);
- entropía@K: entropía de Shannon de esa distribución dividida por log(n.º de títulos del catálogo) (diversidad
  agregada; Adomavicius y Kwon, IEEE TKDE 2012);
- popularidad media@K (ARP) y cola larga@K (APLT): popularidad media de los títulos recomendados y fracción de ellos
  en la cola larga, promediadas por fila (Abdollahpouri, Burke y Mobasher, FLAIRS 2019);
- top-1: títulos distintos en el primer lugar y fracción de filas con el título más repetido.
Las referencias están citadas de memoria; ver docs/context/informe_resultados_llm.md.

Decisiones del proyecto:
- Todo es por título (normalizado como calc.py, `bb.titulos_catalogo`), igual que HR y NDCG: un modelo generativo no
  distingue ítems con el mismo título.
- Popularidad de un ítem = usuarios distintos que lo tienen en algún historial u objetivo de train (igual que
  `multimodal/sasrec_mm.interacciones_train`). La de un título es la suma de la de sus ítems. Cola larga = título
  con popularidad ≤ 5 (`UMBRAL_POPULARIDAD` de `sasrec_mm.py`).
- Se agrega una fila de referencia, "objetivos de test": las mismas métricas con el objetivo de cada fila como lista
  de 1 elemento (K = 1), para comparar con lo que de verdad consumen los usuarios.
"""
import os
import sys
import ast
import glob
import json
import math
import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path[:0] = [os.path.join(RAIZ, "notebooks"), os.path.join(RAIZ, "notebooks", "bigrec")]
import bigrec_baseline as bb   # noqa: E402  (titulos_catalogo, buscar_archivo)

BASE = os.path.join(RAIZ, "repo_latentr3", "data")
RES = os.path.join(RAIZ, "resultados")
SALIDA = os.path.join(RES, "diversidad", "llm.json")
CATEGORIAS = ["CDs_and_Vinyl", "Musical_Instruments", "Toys_and_Games", "Video_Games"]
UMBRAL_POPULARIDAD = 5   # igual que notebooks/multimodal/sasrec_mm.py
KS = (5, 10)
# (patrón relativo a resultados/, con {c} = categoría) → nombre del modelo
PREDICCIONES = [
    ("base_cot/{c}/predicciones/base", "Base"),
    ("base_cot/{c}/predicciones/cot_256", "COT"),
    ("bigrec/{c}/predicciones/bigrec", "BIGRec"),
    ("bigrec/{c}/predicciones/d3", "D3"),
    ("latentr3/{c}/sft/predicciones/test", "LatentR3 only SFT"),
    ("latentr3/{c}/rl_1e-5/predicciones/test", "BIGRec + LatentR3 (RL)"),
    ("latentr3/{c}/rl_1e-5/predicciones/test_d3", "D3 + LatentR3 (RL)"),
    ("multimodal/{c}/latentr3_mm/predicciones/test", "LatentR3-SFT + SigLIP"),
    ("multimodal/{c}/latentr3_mm/predicciones/test_sin_imagenes", "LatentR3-SFT + SigLIP, sin imágenes"),
    ("multimodal/{c}/latentr3_mm_alineado/predicciones/test", "LatentR3-SFT + SigLIP alineado"),
    ("multimodal/{c}/latentr3_mm_alineado/predicciones/test_sin_imagenes", "LatentR3-SFT + SigLIP alineado, sin imágenes"),
]


def normalizar(titulo):
    return titulo.strip(" \n").strip("\"").strip(" ")   # calc.py L380 (= bb.metricas)


def interacciones_train(df_train):
    """Usuarios distintos que tienen cada ítem en algún historial u objetivo de train (= sasrec_mm.interacciones_train)."""
    por_usuario = {}
    for usuario, historial, objetivo in zip(df_train["user_id"], df_train["history_item_id"], df_train["item_id"]):
        por_usuario.setdefault(usuario, set()).update(historial)
        por_usuario[usuario].add(objetivo)
    conteo = {}
    for items in por_usuario.values():
        for item in items:
            conteo[item] = conteo.get(item, 0) + 1
    return conteo


def catalogo(categoria, base=BASE):
    """Títulos distintos del catálogo y popularidad de cada título (suma de la de sus ítems)."""
    info = bb.buscar_archivo(base, "info", categoria)
    titulos = bb.titulos_catalogo(info)
    with open(info, encoding="utf-8") as f:
        ids = [int(linea.rstrip("\n").rsplit("\t", 1)[1]) for linea in f]
    assert len(ids) == len(titulos)
    train = pd.read_csv(bb.buscar_archivo(base, "train", categoria))
    train = train.assign(history_item_id=train["history_item_id"].map(ast.literal_eval))
    conteo = interacciones_train(train)
    popularidad = {}
    for titulo, item in zip(titulos, ids):
        popularidad[titulo] = popularidad.get(titulo, 0) + conteo.get(item, 0)
    return popularidad


def titulos_calc_por_id(categoria, base=BASE):
    """Título de cada id normalizado como calc.py (lista indexada por id).

    Sirve para pasar el top de ids de los tradicionales al mismo espacio de títulos que los LLM. No es
    `baseline_comun.cargar_catalogo`, que corta en el último tabulador y usa strip() (ver
    docs/context/plan_significancia_diversidad.md §3.4).
    """
    info = bb.buscar_archivo(base, "info", categoria)
    titulos = bb.titulos_catalogo(info)
    with open(info, encoding="utf-8") as f:
        ids = [int(linea.rstrip("\n").rsplit("\t", 1)[1]) for linea in f]
    assert len(ids) == len(titulos) and sorted(ids) == list(range(len(ids))), info
    por_id = [None] * len(ids)
    for titulo, item in zip(titulos, ids):
        por_id[item] = titulo
    return por_id


def listas_desde_ids(recs, titulos_por_id, k=10):
    """Top de ids por fila → títulos sin repetir, en orden, cortados en k (D9). Falla si quedan menos de k."""
    listas = []
    for fila, r in enumerate(recs):
        lista = list(dict.fromkeys(titulos_por_id[i] for i in r))[:k]
        assert len(lista) == k, f"fila {fila}: solo {len(lista)} títulos distintos en un top de {len(r)} ids"
        listas.append(lista)
    return listas


def gini(cuentas):
    """Gini de un vector de cuentas no negativas (0 = parejo; con n elementos, máximo (n - 1) / n)."""
    x = np.sort(np.asarray(cuentas, dtype=np.float64))
    n, total = len(x), x.sum()
    if n == 0 or total == 0:
        return 0.0
    return float(((2 * np.arange(1, n + 1) - n - 1) * x).sum() / (n * total))


def entropia_normalizada(cuentas, n_catalogo):
    p = np.asarray([c for c in cuentas if c > 0], dtype=np.float64)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum() / math.log(n_catalogo))


def medir(listas, popularidad, ks=KS):
    """Métricas de diversidad de una lista de top-K por fila (títulos ya normalizados)."""
    n_cat = len(popularidad)
    resultado = {"filas": len(listas)}
    for k in ks:
        recs = [lista[:k] for lista in listas]
        cuentas = dict.fromkeys(popularidad, 0)
        for lista in recs:
            for t in lista:
                cuentas[t] += 1   # KeyError si un título no está en el catálogo
        distintos = sum(c > 0 for c in cuentas.values())
        resultado[f"títulos distintos@{k}"] = int(distintos)
        resultado[f"cobertura@{k}"] = distintos / n_cat
        resultado[f"Gini@{k}"] = gini(list(cuentas.values()))
        resultado[f"entropía@{k}"] = entropia_normalizada(list(cuentas.values()), n_cat)
        resultado[f"popularidad media@{k}"] = float(np.mean([np.mean([popularidad[t] for t in l]) for l in recs]))
        resultado[f"cola larga@{k}"] = float(np.mean([np.mean([popularidad[t] <= UMBRAL_POPULARIDAD for t in l])
                                                      for l in recs]))
    top1 = pd.Series([lista[0] for lista in listas]).value_counts()
    resultado["top-1 distintos"] = int(len(top1))
    resultado["top-1 más repetido"] = str(top1.index[0])
    resultado["top-1 más repetido, fracción de filas"] = float(top1.iloc[0] / len(listas))
    return resultado


def predicciones_disponibles(res=RES):
    encontradas = {}
    for categoria in CATEGORIAS:
        for patron, nombre in PREDICCIONES:
            ruta = os.path.join(res, patron.format(c=categoria), "final_result.json")
            if os.path.isfile(ruta):
                encontradas[(categoria, nombre)] = ruta
    return encontradas


def calcular(base=BASE, res=RES):
    resultado = {"umbral cola larga": UMBRAL_POPULARIDAD, "ks": list(KS), "datasets": {}}
    disponibles = predicciones_disponibles(res)
    for categoria in CATEGORIAS:
        modelos = {n: r for (c, n), r in disponibles.items() if c == categoria}
        if not modelos:
            continue
        popularidad = catalogo(categoria, base)
        test = pd.read_csv(bb.buscar_archivo(base, "test", categoria))
        completos = [normalizar(str(t)) for t in test["item_title"]]
        # El catálogo de calc.py corta cada línea de info en el primer tabulador, así que un título con tabulador
        # queda truncado (4 objetivos de Instruments; ningún modelo puede acertarlos). La referencia usa el truncado
        objetivos = [[normalizar(str(t).split("\t")[0])] for t in test["item_title"]]
        fila_cat = {"títulos del catálogo": len(popularidad),
                    "objetivos con tabulador (truncados)": int(sum("\t" in t for t in completos)),
                    "títulos en la cola larga": int(sum(p <= UMBRAL_POPULARIDAD for p in popularidad.values())),
                    "modelos": {"objetivos de test (referencia, K = 1)": medir(objetivos, popularidad, ks=(1,))}}
        for nombre, ruta in modelos.items():
            with open(ruta) as f:
                datos = json.load(f)
            assert len(datos) == len(test), (ruta, len(datos), len(test))
            assert all(normalizar(fila["output"]) == o for fila, o in zip(datos, completos)), ruta   # mismo orden
            fila = medir([[normalizar(p) for p in d["predict"]] for d in datos], popularidad)
            fila["archivo"] = os.path.relpath(ruta, RAIZ)
            fila_cat["modelos"][nombre] = fila
        resultado["datasets"][categoria] = fila_cat
    return resultado


def verificar():
    """Casos conocidos: Gini 0 si es parejo y (n - 1) / n si todo va a un título; entropía 1 si es parejo; cobertura,
    popularidad media y cola larga en un ejemplo a mano; interacciones_train igual que la de sasrec_mm en un ejemplo."""
    assert abs(gini([3, 3, 3, 3])) < 1e-12 and abs(gini([0, 0, 0, 8]) - 0.75) < 1e-12
    assert abs(entropia_normalizada([2, 2, 2, 2], 4) - 1) < 1e-12
    pop = {"a": 10, "b": 1, "c": 0, "d": 7}
    m = medir([["a", "b"], ["a", "c"]], pop, ks=(2,))
    assert m["títulos distintos@2"] == 3 and m["cobertura@2"] == 0.75
    assert abs(m["popularidad media@2"] - (5.5 + 5) / 2) < 1e-12 and abs(m["cola larga@2"] - 0.5) < 1e-12
    assert m["top-1 más repetido"] == "a" and m["top-1 más repetido, fracción de filas"] == 1.0
    df = pd.DataFrame({"user_id": [1, 1, 2], "history_item_id": [[1, 2], [2, 3], [3]], "item_id": [3, 4, 1]})
    assert interacciones_train(df) == {1: 2, 2: 1, 3: 2, 4: 1}
    return True


def tabla(resultado, k=10):
    filas = []
    for categoria, d in resultado["datasets"].items():
        for nombre, m in d["modelos"].items():
            kk = 1 if nombre.startswith("objetivos") else k
            filas.append({"dataset": categoria, "modelo": nombre, "cobertura": m[f"cobertura@{kk}"],
                          "Gini": m[f"Gini@{kk}"], "entropía": m[f"entropía@{kk}"],
                          "popularidad media": m[f"popularidad media@{kk}"], "cola larga": m[f"cola larga@{kk}"],
                          "top-1 distintos": m["top-1 distintos"],
                          "top-1 más repetido (fracción)": m["top-1 más repetido, fracción de filas"]})
    return pd.DataFrame(filas).set_index(["dataset", "modelo"])


def main():
    assert verificar()
    resultado = calcular()
    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    with open(SALIDA + ".tmp", "w") as f:
        json.dump(resultado, f, indent=1, ensure_ascii=False)
    os.replace(SALIDA + ".tmp", SALIDA)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 100):
        print(tabla(resultado).round(4))
    print("escrito en", os.path.relpath(SALIDA, RAIZ))


if __name__ == "__main__":
    main()
