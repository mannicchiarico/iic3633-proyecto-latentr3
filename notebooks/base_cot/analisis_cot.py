"""Análisis de por qué COT no mejora sobre Base (lo usa analisis_cot.ipynb; solo CPU, segundos).

Lee los `final_result.json` versionados en resultados/base_cot/ y los CSV de test de repo_latentr3/data/. No genera
nada con el modelo. Todo es por título, normalizado como calc.py (`p.strip(" \\n").strip('"').strip(" ")`), igual
que HR y NDCG.

- `ya_vistos`: cuántas recomendaciones son ítems del historial (top-1 y top-10), en Base y en COT, frente a cuántos
  objetivos están en el historial (recompras).
- `uso_razonamiento`: si el razonamiento cita títulos del historial y si propone títulos nuevos que existan en el
  catálogo (y si alguno es el objetivo o queda primero en la etapa 2).
- `hr_por_fin`: HR@10 de COT y de Base en las mismas filas, según cómo terminó el razonamiento (marca, EOS o tope).
- `lotes_reducidos`: filas cuyo título (etapa 2) se generó con lote 6 en vez de 12, leídas del output de la celda
  de evaluación de «COT en CDs, Instruments y Games» de base_cot.ipynb (registro.json no guarda la parte).
- `prompt_base_igual_latentr3`: el prompt de Base es el de LatentRDataset de los autores sin <|Thought|>, en todo el
  test (solo tokeniza).
"""
import os
import re
import ast
import json
import glob
import sys
import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [os.path.join(RAIZ, "notebooks"), os.path.join(RAIZ, "notebooks", "bigrec")]
import bigrec_baseline as bb   # noqa: E402  (titulos_catalogo, buscar_archivo)

DATOS = os.path.join(RAIZ, "repo_latentr3", "data")
RESULTADOS = os.path.join(RAIZ, "resultados", "base_cot")
CATEGORIAS = ["CDs_and_Vinyl", "Musical_Instruments", "Toys_and_Games", "Video_Games"]
FILAS_POR_PARTE = 256


def norm(titulo):
    # Como calc.py L380 y L387
    return str(titulo).strip(" \n").strip("\"").strip(" ")


def cargar(categoria):
    test = pd.read_csv(bb.buscar_archivo(DATOS, "test", categoria))
    historial = [[norm(t) for t in ast.literal_eval(h)] for h in test["history_item_title"]]
    ratings = np.concatenate([ast.literal_eval(r) for r in test["history_rating"]]).astype(float)
    preds = {}
    for metodo, carpeta in [("Base", "base"), ("COT", "cot_256")]:
        with open(os.path.join(RESULTADOS, categoria, "predicciones", carpeta, "final_result.json")) as f:
            preds[metodo] = json.load(f)
        assert len(preds[metodo]) == len(test)
    # Mismo orden de filas que el CSV (sample=-1): el objetivo coincide fila a fila
    assert all(norm(d["output"]) == norm(t) for d, t in zip(preds["COT"], test["item_title"]))
    return test, historial, ratings, preds


def acierto(fila, k=10):
    return norm(fila["output"]) in [norm(p) for p in fila["predict"][:k]]


def ya_vistos(categoria):
    test, historial, ratings, preds = cargar(categoria)
    vistos = [set(h) for h in historial]
    r = {"filas": len(test),
         "objetivo en el historial": np.mean([norm(d["output"]) in v for d, v in zip(preds["COT"], vistos)]),
         "ratings del historial = 5": np.mean(ratings == 5)}
    for metodo, datos in preds.items():
        r[f"top-1 ya visto ({metodo})"] = np.mean([norm(d["predict"][0]) in v for d, v in zip(datos, vistos)])
        r[f"top-10 ya vistos ({metodo})"] = np.mean([np.mean([norm(p) in v for p in d["predict"]])
                                                    for d, v in zip(datos, vistos)])
    return r


def uso_razonamiento(categoria):
    test, historial, _, preds = cargar(categoria)
    catalogo = set(bb.titulos_catalogo(bb.buscar_archivo(DATOS, "info", categoria)))
    cita = propone = en_catalogo = es_objetivo = es_top1 = 0
    for d, h in zip(preds["COT"], historial):
        razon = d["reasoning"].lower()
        if any(t.lower() in razon for t in h if t):
            cita += 1
        vistos = set(h)
        citados = [norm(q) for q in re.findall(r"\"([^\"]{4,300})\"", d["reasoning"])]
        nuevos = [q for q in citados if q not in vistos]
        if nuevos:
            propone += 1
        nuevos_cat = [q for q in nuevos if q in catalogo]
        if nuevos_cat:
            en_catalogo += 1
            es_objetivo += norm(d["output"]) in nuevos_cat
            es_top1 += norm(d["predict"][0]) in nuevos_cat
    n = len(test)
    return {"cita un título del historial": cita / n,
            "propone un título nuevo (entre comillas)": propone / n,
            "propone un título nuevo del catálogo": en_catalogo / n,
            "filas con título nuevo del catálogo": en_catalogo,
            "  de ellas, es el objetivo": es_objetivo,
            "  de ellas, queda top-1 en la etapa 2": es_top1}


def hr_por_fin(categoria):
    _, _, _, preds = cargar(categoria)
    filas = []
    for fin in ["marca", "eos", "tope"]:
        idx = [i for i, d in enumerate(preds["COT"]) if d["fin"] == fin]
        filas.append({"dataset": categoria, "fin": fin, "filas": len(idx),
                      "HR@10 COT": np.mean([acierto(preds["COT"][i]) for i in idx]),
                      "HR@10 Base (mismas filas)": np.mean([acierto(preds["Base"][i]) for i in idx])})
    return filas


def lotes_reducidos(notebook=os.path.join(RAIZ, "notebooks", "base_cot", "base_cot.ipynb")):
    """Por dataset: partes y filas cuyo título se generó con lote reducido, según el output de la evaluación.

    `por_lotes` reduce el lote dentro de una parte y lo mantiene hasta el final de esa parte; la parte siguiente
    vuelve a empezar con 12. La línea "lote reducido ... desde la fila i" se imprime antes de "parte p/M".
    """
    with open(notebook) as f:
        nb = json.load(f)
    celda = next(c for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith("COT_RESTANTES"))
    texto = "".join("".join(o.get("text", "")) for o in celda.get("outputs", []) if o.get("output_type") == "stream")
    filas_test = {c: len(pd.read_csv(bb.buscar_archivo(DATOS, "test", c))) for c in CATEGORIAS}
    resultado, pendiente = {}, None
    for linea in texto.splitlines():
        m = re.match(r"titulo: sin memoria; lote reducido a (\d+) desde la fila (\d+)", linea)
        if m:
            pendiente = (int(m.group(1)), int(m.group(2)))
            continue
        m = re.match(r"(\w+) \(cot_256\): parte (\d+)/(\d+)", linea)
        if m:
            categoria, p, total = m.group(1), int(m.group(2)), int(m.group(3))
            r = resultado.setdefault(categoria, {"partes": total, "partes con lote reducido": 0,
                                                 "filas con lote reducido": 0, "lote reducido a": set()})
            if pendiente:
                filas_parte = FILAS_POR_PARTE if p < total else filas_test[categoria] - FILAS_POR_PARTE * (total - 1)
                r["partes con lote reducido"] += 1
                r["filas con lote reducido"] += filas_parte - pendiente[1]
                r["lote reducido a"].add(pendiente[0])
                pendiente = None
    for categoria, r in resultado.items():
        r["filas de test"] = filas_test[categoria]
        r["fracción de filas"] = r["filas con lote reducido"] / filas_test[categoria]
        r["lote reducido a"] = ", ".join(map(str, sorted(r["lote reducido a"]))) or "—"
    return resultado


def prompt_base_igual_latentr3(categoria):
    """Compara, en todo el test, los input_ids de Base (D3Dataset, como en base_cot.ipynb) con los de LatentRDataset
    del repo de los autores (repo_latentr3/src/latent/reasoning_dataset.py) sin el token <|Thought|>.

    Solo CPU: tokeniza los prompts, no carga el modelo. El tokenizer de LatentR3 es una copia con <|Thought|> agregado,
    como en latent_attention_eval.py.
    """
    import base_cot_baseline as bc
    bb.cargar_d3(os.path.join(RAIZ, "DecodingMatters"))
    lr3 = bb.cargar_modulo("latentr3_dataset", os.path.join(RAIZ, "repo_latentr3", "src", "latent",
                                                            "reasoning_dataset.py")).LatentRDataset
    tokenizer = bc.preparar_tokenizer()
    latente = bb.cargar_tokenizer()
    latente.add_special_tokens({"additional_special_tokens": latente.additional_special_tokens + ["<|Thought|>"]})
    id_latente = latente.convert_tokens_to_ids("<|Thought|>")
    archivo = bb.buscar_archivo(DATOS, "test", categoria)
    base, _ = bc.construir_base(tokenizer, archivo, categoria, sample=-1)
    lat = lr3(train_file=archivo, tokenizer=latente, max_len=2560, test=True, sample=-1, seed=0,
              category=bb.CATEGORY_DICT[categoria])
    iguales = sum(base[i]["input_ids"] == [t for t in lat[i]["input_ids"] if t != id_latente] for i in range(len(base)))
    return {"filas": len(base), "iguales sin <|Thought|>": iguales,
            "LatentR3 termina en <|Thought|>": all(lat[i]["input_ids"][-1] == id_latente for i in range(len(lat))),
            "ejemplo LatentR3 (final)": latente.decode(lat[0]["input_ids"])[-60:]}
