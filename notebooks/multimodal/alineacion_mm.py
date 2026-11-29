"""Alineación del proyector antes del SFT de LatentR3-SFT + SigLIP en Toys (M6, diseño A1; lo usa
latentr3_mm_alineado.ipynb). Extensión propia, no es parte del paper.

Etapa 1 de LLaVA (arXiv 2304.08485, §4.2 y App. C): con el LLM congelado se entrena solo el proyector, para que el
LLM genere el título del ítem a partir de su token de imagen (el "caption"). Después va el SFT de latentr3_mm.py sin
cambios, con el proyector inicializado desde esta etapa (M6c).
- Datos (M6a): ítems con imagen que aparecen en `train` (en el historial o como objetivo), divididos por ítem 90/10
  en alineación-train y alineación-valid. No usa interacciones ni los 30 ítems que solo aparecen en valid/test.
- Modelo: LatentModelMM con una sola pasada (los prompts no tienen token latente), Qwen2.5-1.5B base congelado;
  solo se entrena el proyector lineal (1152 → 1536). `sin_imagen` no participa: se aprende en el SFT, como en M5a.
- Hiperparámetros: los de la etapa 1 de LLaVA (lr 2e-3, batch 128, coseno, warmup 3 %, wd 0), con hasta 20 épocas y
  parada temprana por época, porque hay ~5100 pares en vez de 595K.
- Criterios fijados antes de correr (M6d): C1 (la imagen real explica el título mejor que una barajada y que
  ninguna, en ítems no vistos), C2 (el proyector sale del rango de Marchenko-Pastur), C3 (después del SFT, quitar
  las imágenes empeora la pérdida de valid y las métricas de test); C4 (mejora frente al texto) solo se reporta.
- C3b (agregado el 2026-11-28, después de C1/C2 y antes del SFT; no estaba fijado antes de la alineación): en valid,
  la imagen de cada ítem del historial se cambia por la de otro ítem con imagen (desarreglo fijo por ítem). La salida
  del proyector alineado es en un 93 % un vector común a todas las imágenes, así que "sin imágenes" (C3) quita a la
  vez ese vector y la parte propia de cada ítem. "barajada − normal" mide solo el uso de la parte propia.

Decisiones, fuentes y verificaciones: README.md (sección "Alineación del proyector") y
docs/context/multimodal.md §7.
"""
import os
import json
import numpy as np
import pandas as pd
import torch

import latentr3 as lr3
import latentr3_mm as mm
from bigrec_baseline import CATEGORY_DICT, buscar_archivo

SALIDA = os.path.join(mm.RAIZ, "checkpoints", "latentr3_mm_alineado", mm.CATEGORIA)
RESULTADOS = os.path.join(mm.RAIZ, "resultados", "multimodal", mm.CATEGORIA, "latentr3_mm_alineado")
FRACCION_VALID = 0.1
LR_ALINEACION = 2e-3         # LLaVA, App. C: etapa 1 con proyector lineal
EPOCAS_MAX = 20              # LLaVA hace 1 época sobre 595K pares; aquí ~40 pasos por época
MICRO_ALINEACION = 16        # acumulación 8: batch 128, como la etapa 1 de LLaVA. Con 32 (acumulación 4) la
                             # alineación completa se quedó sin memoria en el backward (12,03 GB asignados + 1,59 GB
                             # de logits sobre el vocabulario; la prueba rápida ya llegó a 11,71 / 15,14 GB), 2026-11-28
CONFIG_ALINEACION = {
    "micro_batch": MICRO_ALINEACION, "checkpointing": False,
    "optim_cpu": False,      # solo 1,77 M parámetros entrenables: AdamW de torch en la GPU
    "args_extra": {"learning_rate": LR_ALINEACION, "num_train_epochs": EPOCAS_MAX, "warmup_steps": 0,
                   "warmup_ratio": 0.03, "lr_scheduler_type": "cosine", "weight_decay": 0.0},
}
N_RECUPERACION = 200         # ítems de alineación-valid en la prueba de recuperación (200 × 200 títulos)
# C5, ablación por pasadas: (pasada 1, que calcula el token latente; pasada 2, que genera). True = imágenes reales,
# False = `sin_imagen` en todos los marcadores
PASADAS = {"normal": (True, True), "solo vía latente": (True, False), "sin vía latente": (False, True),
           "sin imágenes": (False, False)}
N_BOOTSTRAP = 2000           # como analisis_pareado.py

_CLASE = None


# ---------- Datos ----------

def titulos(base):
    """{item_id: título} del catálogo (info/*.txt: "título<TAB>item_id")."""
    with open(buscar_archivo(base, "info", mm.CATEGORIA), encoding="utf-8") as f:
        pares = [linea.rstrip("\n").rsplit("\t", 1) for linea in f]
    t = {int(i): titulo for titulo, i in pares}
    assert sorted(t) == list(range(len(t)))
    return t


def items_train(base):
    """Ítems que aparecen en `train`, en el historial o como objetivo."""
    train = pd.read_csv(buscar_archivo(base, "train", mm.CATEGORIA))
    return set(int(i) for i in train["item_id"]) | {int(i) for h in train["history_item_id"] for i in eval(h)}


def items_alineacion(base, semilla=lr3.SEED):
    """DataFrame (item_id, item_title, split): ítems con imagen de `train`, 90/10 por ítem (M6a)."""
    _, tiene = mm.cargar_features()
    ids = np.array(sorted(i for i in items_train(base) if tiene[i]))
    orden = np.random.default_rng(semilla).permutation(ids)
    n_valid = int(round(len(orden) * FRACCION_VALID))
    t = titulos(base)
    return pd.DataFrame({"item_id": orden, "item_title": [t[int(i)] for i in orden],
                         "split": ["valid"] * n_valid + ["train"] * (len(orden) - n_valid)})


def escribir_items(base, carpeta, semilla=lr3.SEED):
    """Escribe alineacion_{train,valid}.csv en `carpeta` y devuelve (train, valid)."""
    df = items_alineacion(base, semilla)
    os.makedirs(carpeta, exist_ok=True)
    rutas = []
    for split in ["train", "valid"]:
        ruta = os.path.join(carpeta, f"alineacion_{split}.csv")
        df[df["split"] == split][["item_id", "item_title"]].to_csv(ruta + ".tmp", index=False)
        os.replace(ruta + ".tmp", ruta)
        rutas.append(ruta)
    return tuple(rutas)


def prompt(categoria, con_marcador=True):
    marca = " " + mm.TOKEN_IMAGEN if con_marcador else ""
    return f"Here is a photo of one of the {CATEGORY_DICT[categoria]}:{marca}\nIts title is: "


class DatasetAlineacion(torch.utils.data.Dataset):
    """Pares imagen → título, como la etapa 1 de LLaVA. El título va con el formato de la salida del SFT: entre
    comillas, con salto de línea y EOS (reasoning_dataset.py `pre`). La pérdida es solo sobre el título.
    Con con_marcador=False, el prompt no lleva el token de imagen (prior del LLM, para C1)."""

    def __init__(self, tokenizer, archivo, categoria, sample=-1, seed=0, con_marcador=True):
        df = pd.read_csv(archivo, dtype={"item_title": str}, keep_default_na=False)
        if sample > 0:
            df = df.sample(n=min(sample, len(df)), random_state=seed)
        self.data = df.reset_index(drop=True)
        self.tokenizer, self.con_marcador = tokenizer, con_marcador
        self.prompt_ids = tokenizer.encode(prompt(categoria, con_marcador), add_special_tokens=False)
        assert sum(t == mm.ID_IMAGEN for t in self.prompt_ids) == int(con_marcador)
        assert tokenizer.convert_tokens_to_ids(lr3.TOKEN_LATENTE) not in self.prompt_ids
        self.inputs = [self.fila(int(r.item_id), r.item_title) for r in self.data.itertuples()]

    def ids_titulo(self, titulo):
        return self.tokenizer.encode(f"\"{titulo}\"\n", add_special_tokens=False) + [self.tokenizer.eos_token_id]

    def fila(self, item_id, titulo, titulo_ids=None):
        t = titulo_ids if titulo_ids is not None else self.ids_titulo(titulo)
        ids = self.prompt_ids + t
        n = int(self.con_marcador)
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(self.prompt_ids) + t,
                "item_ids": [item_id] * n + [-1] * (mm.MAX_HISTORIA - n)}

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx]


# ---------- Modelo ----------

def clase_alineacion():
    """LatentModelMM con una sola pasada: embeddings con las imágenes y Qwen2, sin token latente ni LatentRATT."""
    global _CLASE
    padre = mm.clase_mm()
    if _CLASE is not None and _CLASE.__bases__[0] is padre:
        return _CLASE
    from transformers import Qwen2ForCausalLM

    class _ModeloAlineacionMM(padre):
        def forward(self, input_ids=None, attention_mask=None, labels=None, item_ids=None, inputs_embeds=None,
                    **kwargs):
            if inputs_embeds is None:
                if (input_ids == self.model.embed_tokens.num_embeddings - 1).any():
                    raise ValueError("Los prompts de la alineación no llevan el token latente.")
                inputs_embeds = self.embeddings_con_imagenes(input_ids, item_ids)
            return Qwen2ForCausalLM.forward(self, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                            labels=labels, **kwargs)

    _ModeloAlineacionMM.__name__ = _ModeloAlineacionMM.__qualname__ = "ModeloAlineacionMM"
    _CLASE = _ModeloAlineacionMM
    return _CLASE


def congelar_alineacion(modelo):
    """Solo el proyector es entrenable (LLaVA etapa 1: LLM congelado)."""
    for nombre, p in modelo.named_parameters():
        p.requires_grad = nombre.startswith("proyector.")
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def modelo_alineacion(tokenizer, ruta=lr3.BASE_MODEL, ruta_npz=mm.RUTA_NPZ):
    """Qwen2.5-1.5B base congelado + proyector recién inicializado (el mismo armado que modelo_base_mm)."""
    modelo = mm.modelo_base_mm(tokenizer, ruta, ruta_npz, clase=clase_alineacion())
    n = congelar_alineacion(modelo)
    assert n == (mm.DIM_SIGLIP + 1) * modelo.config.hidden_size, n
    return modelo


def cargar_alineacion(dir_modelo, ruta_npz=mm.RUTA_NPZ, dispositivo=None):
    modelo = clase_alineacion().from_pretrained(dir_modelo, torch_dtype=torch.bfloat16)
    mm._revisar_buffer(modelo, ruta_npz)
    mm.asignar_features(modelo, ruta_npz)
    return modelo.to(dispositivo or lr3.device).eval()


def copiar_proyector(modelo, dir_alineacion):
    """Copia proyector.weight y proyector.bias del modelo de la alineación (`modelo/model.safetensors`)."""
    from safetensors import safe_open
    archivo = os.path.join(dir_alineacion, "model.safetensors")
    if not os.path.isfile(archivo):
        raise FileNotFoundError(f"Falta {archivo} (¿terminó la alineación?).")
    with safe_open(archivo, "pt") as f:
        for nombre in ["proyector.weight", "proyector.bias"]:
            p, t = modelo.get_parameter(nombre), f.get_tensor(nombre)
            assert t.shape == p.shape, (nombre, t.shape, p.shape)
            with torch.no_grad():
                p.copy_(t.to(p.dtype))
    return modelo


def modelo_sft_alineado(tokenizer, ruta, dir_alineacion, ruta_npz=mm.RUTA_NPZ):
    """El modelo inicial del SFT de M5 (modelo_base_mm), con el proyector de la alineación."""
    return copiar_proyector(mm.modelo_base_mm(tokenizer, ruta, ruta_npz), dir_alineacion)


# ---------- Etapas ----------

def rutas(salida=SALIDA):
    r = mm.rutas(salida)
    r["alineacion"] = os.path.join(salida, "alineacion")
    r["modelo_alineacion"] = os.path.join(r["alineacion"], "modelo")
    return r


def entrenar_alineacion(base, salida, sample_train=-1, sample_valid=-1, config=CONFIG_ALINEACION, args_extra=None):
    """Etapa A1 con lr3.entrenar_sft (mismo Trainer, parada temprana por época con paciencia 1 y la mejor época en
    `modelo/`). Escribe en `salida` los CSV de ítems, `modelo/` y `entrenamiento.json`."""
    archivos = escribir_items(base, salida)
    cfg = dict(config)
    extra = dict(cfg.pop("args_extra", {}))
    extra.update(args_extra or {})
    registro = lr3.entrenar_sft(mm.CATEGORIA, base, salida, sample_train=sample_train, sample_valid=sample_valid,
                                crear_dataset=DatasetAlineacion, crear_modelo=modelo_alineacion, archivos=archivos,
                                args_extra=extra, **cfg)
    if registro.get("etapa") != "alineacion":
        registro.update({"etapa": "alineacion", "archivos": [os.path.basename(a) for a in archivos],
                         "args_extra": extra})
        lr3._escribir(os.path.join(salida, "entrenamiento.json"), registro)
    return registro


def entrenar_sft(base, salida_sft, dir_alineacion, **kwargs):
    """SFT de M5 (mm.entrenar_sft, sin cambios) con el proyector inicializado desde la alineación."""
    return mm.entrenar_sft(base, salida_sft,
                           crear_modelo=lambda tok, ruta: modelo_sft_alineado(tok, ruta, dir_alineacion), **kwargs)


# ---------- Criterios ----------

def _lote(filas, pad_id):
    largo = max(len(f["input_ids"]) for f in filas)

    def rellenar(clave, valor):   # a la derecha: no cambia las posiciones de los tokens reales
        return torch.tensor([f[clave] + [valor] * (largo - len(f[clave])) for f in filas])
    return {"input_ids": rellenar("input_ids", pad_id), "attention_mask": rellenar("attention_mask", 0),
            "labels": rellenar("labels", -100), "item_ids": torch.tensor([f["item_ids"] for f in filas])}


def _logp_tokens(logits, labels):
    """Suma de log p de los tokens con etiqueta y cantidad de tokens, por fila."""
    etiquetas = labels[:, 1:]
    mascara = etiquetas != -100
    lp = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, etiquetas.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mascara).sum(1), mascara.sum(1)


@torch.no_grad()
def _logp_filas(modelo, filas, pad_id, lote):
    disp = modelo.proyector.weight.device
    sumas, cuentas = [], []
    for i in range(0, len(filas), lote):
        b = {k: v.to(disp) for k, v in _lote(filas[i:i + lote], pad_id).items()}
        logits = modelo(input_ids=b["input_ids"], attention_mask=b["attention_mask"], item_ids=b["item_ids"]).logits
        s, n = _logp_tokens(logits, b["labels"])
        sumas.append(s.double().cpu())
        cuentas.append(n.cpu())
    return torch.cat(sumas).numpy(), torch.cat(cuentas).numpy()


def _desarreglo(n, rng):
    """Permutación sin puntos fijos: ningún ítem conserva su propia imagen."""
    while True:
        p = rng.permutation(n)
        if n < 2 or not (p == np.arange(n)).any():
            return p


def _diferencia(a, b, rng, n_bootstrap=N_BOOTSTRAP):
    """Media de a − b (pareado por fila) con IC95 bootstrap percentil."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    medias = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_bootstrap)])
    return {"filas": int(len(d)), "media": float(d.mean()),
            "IC95": [float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))],
            "fracción de filas > 0": float((d > 0).mean())}


def perdidas_alineacion(modelo, tokenizer, archivo, categoria=mm.CATEGORIA, sample=-1, lote=32, semilla=0):
    """C1: pérdida media por token del título de cada ítem con su imagen, con la imagen de otro ítem (desarreglo) y
    sin token de imagen (solo el prior del LLM)."""
    con = DatasetAlineacion(tokenizer, archivo, categoria, sample=sample, seed=semilla)
    sin = DatasetAlineacion(tokenizer, archivo, categoria, sample=sample, seed=semilla, con_marcador=False)
    assert con.data["item_id"].equals(sin.data["item_id"])
    filas = [con[i] for i in range(len(con))]
    perm = _desarreglo(len(filas), np.random.default_rng(semilla))
    barajadas = [dict(f, item_ids=filas[j]["item_ids"]) for f, j in zip(filas, perm)]
    perdidas, cuentas = {}, None
    for nombre, fs in [("imagen", filas), ("barajada", barajadas), ("sin marcador", [sin[i] for i in range(len(sin))])]:
        s, n = _logp_filas(modelo, fs, tokenizer.eos_token_id, lote)
        assert cuentas is None or np.array_equal(n, cuentas)
        cuentas = n
        perdidas[nombre] = -s / n
    return perdidas, con.data


def _matriz_recuperacion(modelo, tokenizer, archivo, categoria, n, semilla, lote):
    con = DatasetAlineacion(tokenizer, archivo, categoria, sample=n, seed=semilla)
    sin = DatasetAlineacion(tokenizer, archivo, categoria, sample=n, seed=semilla, con_marcador=False)
    p = len(con.prompt_ids)
    titulos_ids = [con[i]["input_ids"][p:] for i in range(len(con))]
    ids = con.data["item_id"].astype(int).tolist()
    logp = np.zeros((len(ids), len(ids)))
    for i, item in enumerate(ids):
        candidatos = [con.fila(item, None, t) for t in titulos_ids]
        logp[i], _ = _logp_filas(modelo, candidatos, tokenizer.eos_token_id, lote)
    prior, _ = _logp_filas(modelo, [sin[j] for j in range(len(sin))], tokenizer.eos_token_id, lote)
    return logp, prior


def recuperacion(modelo, tokenizer, archivo, categoria=mm.CATEGORIA, n=N_RECUPERACION, semilla=0, lote=50):
    """C1: para n ítems de alineación-valid, ordena sus n títulos por log p(título | imagen) y por PMI
    (log p(título | imagen) − log p(título | sin imagen), que descuenta el prior de cada título)."""
    logp, prior = _matriz_recuperacion(modelo, tokenizer, archivo, categoria, n, semilla, lote)
    m = len(prior)
    resultado = {"ítems": m, "azar top-1": 1 / m, "azar top-10": min(10, m) / m}
    for nombre, puntaje in [("log p", logp), ("PMI", logp - prior[None, :])]:
        rango = (puntaje > np.diag(puntaje)[:, None]).sum(1)   # 0 = el título propio es el mejor
        resultado[nombre] = {"top-1": float((rango < 1).mean()), "top-10": float((rango < 10).mean()),
                             "rango medio": float(rango.mean())}
    return resultado


def criterios_alineacion(modelo, tokenizer, archivo_valid, sample=-1, n_recuperacion=N_RECUPERACION, semilla=0):
    """C1 sobre alineación-valid: pérdidas (imagen / barajada / sin marcador), diferencias pareadas y recuperación.
    Pasa si los IC95 de "barajada − imagen" y de "sin marcador − imagen" están sobre 0."""
    perdidas, _ = perdidas_alineacion(modelo, tokenizer, archivo_valid, sample=sample, semilla=semilla)
    rng = np.random.default_rng(semilla)
    comparaciones = {"barajada − imagen": _diferencia(perdidas["barajada"], perdidas["imagen"], rng),
                     "sin marcador − imagen": _diferencia(perdidas["sin marcador"], perdidas["imagen"], rng)}
    return {"pérdida media por token": {k: float(v.mean()) for k, v in perdidas.items()},
            "comparaciones": comparaciones,
            "recuperación": recuperacion(modelo, tokenizer, archivo_valid, n=n_recuperacion, semilla=semilla),
            "C1": bool(all(c["IC95"][0] > 0 for c in comparaciones.values()))}


def criterio_c2(dir_modelo):
    """C2: el proyector tiene al menos un valor singular sobre el borde de Marchenko-Pastur."""
    diag = mm.diagnosticar_proyector(dir_modelo)
    return {"diagnóstico": diag,
            "C2": diag["capas nuevas"]["proyector.weight"]["valores singulares sobre el borde"] >= 1}


# C1 con los pesos del SFT: diagnóstico agregado el 2026-11-28, después de C3/C5 en valid (no estaba fijado antes de
# correr). El SFT conservó el proyector alineado (3 % de cambio relativo) y aun así quitar las imágenes no cambia la
# pérdida de valid. Aquí se pregunta si el LLM del SFT todavía sabe leer la imagen (prompt imagen → título de la
# alineación) o si el SFT le quitó esa capacidad.

def modelos_c1_sft(dir_sft_alineado, dir_sft_m5):
    """Variantes de C1-SFT, {nombre: crear(tokenizer) → modelo de una pasada en la GPU}:
    - SFT alineado completo: separa "puede leer la imagen y no la usa" (C1 pasa) de "el SFT le quitó la capacidad";
    - Qwen base + proyector del SFT alineado: el proyector del SFT con el LLM con que se alineó (aísla el LLM);
    - M5 completo: control, el SFT con el proyector sin alinear.
    Las referencias "aleatorio" y "alineado" (Qwen base) ya están en alineacion.json y no se recalculan."""
    return {
        "SFT alineado (LLM y proyector del SFT)": lambda tok: cargar_alineacion(dir_sft_alineado),
        "Qwen base + proyector del SFT alineado":
            lambda tok: copiar_proyector(modelo_alineacion(tok), dir_sft_alineado).to(lr3.device).eval(),
        "M5 (LLM y proyector del SFT sin alinear)": lambda tok: cargar_alineacion(dir_sft_m5),
    }


def criterio_c1_sft(tokenizer, archivo_valid, dir_sft_alineado, dir_sft_m5, destino, n_recuperacion=N_RECUPERACION):
    """criterios_alineacion (C1, sin cambios) para cada variante de modelos_c1_sft, sobre alineación-valid. Agrega
    "lee lo propio de cada imagen" (IC95 de "barajada − imagen" sobre 0), que es lo que importa aquí: "sin marcador"
    también cambia la forma del prompt, que el LLM del SFT no vio. Guarda tras cada variante y se retoma desde
    `destino`."""
    resultados = {}
    if os.path.isfile(destino):
        with open(destino) as f:
            resultados = json.load(f)
    for nombre, crear in modelos_c1_sft(dir_sft_alineado, dir_sft_m5).items():
        if nombre in resultados:
            continue
        modelo = crear(tokenizer)
        r = criterios_alineacion(modelo, tokenizer, archivo_valid, n_recuperacion=n_recuperacion)
        r["lee lo propio de cada imagen"] = r["comparaciones"]["barajada − imagen"]["IC95"][0] > 0
        resultados[nombre] = r
        del modelo
        torch.cuda.empty_cache()
        guardar_json(destino, resultados)
    return resultados


def mapa_barajado(tiene, semilla=0):
    """C3b: tabla ítem → ítem cuya imagen se usa. Los ítems con imagen reciben la de otro ítem con imagen (desarreglo:
    ninguno conserva la suya; el mismo ítem recibe siempre la misma imagen ajena). Los ítems sin imagen no cambian."""
    tiene = torch.as_tensor(tiene, dtype=torch.bool).cpu()
    mapa = torch.arange(len(tiene))
    con = torch.nonzero(tiene).squeeze(1)
    mapa[con] = con[torch.from_numpy(_desarreglo(len(con), np.random.default_rng(semilla)))]
    return mapa


def _barajar_ids(item_ids, mapa):
    """Aplica mapa_barajado a los item_ids de un lote; el relleno (−1) se conserva."""
    mapa = mapa.to(item_ids.device)
    return torch.where(item_ids >= 0, mapa[item_ids.clamp(min=0)], item_ids)


@torch.no_grad()
def perdida_valid(base, dir_modelo, sin_imagenes=False, sample=-1, lote=4, ruta_npz=mm.RUTA_NPZ, dispositivo=None,
                  pasadas=(True, True), barajar=None):
    """C3 y C5: pérdida de `valid` del SFT multimodal con las imágenes, con todas en `sin_imagen`
    (sin_imagenes=True) o con una variante de PASADAS (`pasadas`). Con barajar=<semilla> (C3b), cada ítem del
    historial lleva la imagen de otro ítem (mapa_barajado); los títulos no cambian.

    "eval_loss" es la que calcula Trainer en entrenar_sft: la media de las pérdidas de lotes de 4 con el mismo
    collator. "por fila" es la pérdida media por token de cada fila, para la comparación pareada.
    """
    from transformers import DataCollatorForSeq2Seq
    tokenizer = lr3.tokenizer_con_latente(dir_modelo)
    valid = mm.dataset_mm(tokenizer, buscar_archivo(base, "valid", mm.CATEGORIA), mm.CATEGORIA, sample)
    collator = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True)
    modelo = mm.cargar_modelo_mm(dir_modelo, tokenizer, sin_imagenes, ruta_npz, dispositivo)
    modelo.imagenes_pasada = tuple(pasadas)
    modelo.config.use_cache = False
    disp = modelo.proyector.weight.device
    mapa = None if barajar is None else mapa_barajado(modelo.tiene, barajar)
    perdidas_lote, por_fila = [], []
    for i in range(0, len(valid), lote):
        b = {k: v.to(disp) for k, v in collator([valid[j] for j in range(i, min(i + lote, len(valid)))]).items()}
        if mapa is not None:
            b["item_ids"] = _barajar_ids(b["item_ids"], mapa)
        salida = modelo(**b, use_cache=False)
        s, n = _logp_tokens(salida.logits, b["labels"])
        # la pérdida del modelo es la media por token del lote: debe coincidir con la suma de las filas
        assert abs(salida.loss.item() - (-s.sum() / n.sum()).item()) < 1e-2 * max(1.0, salida.loss.item())
        perdidas_lote.append(salida.loss.item())
        por_fila.append((-s / n).double().cpu())
    del modelo
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"eval_loss": float(np.mean(perdidas_lote)), "filas": len(valid),
            "por fila": torch.cat(por_fila).numpy()}


def criterio_c3_valid(con, sin, semilla=0):
    """C3 en valid: pérdida sin imágenes − con imágenes, pareada por fila; pasa si el IC95 está sobre 0."""
    d = _diferencia(sin["por fila"], con["por fila"], np.random.default_rng(semilla))
    return {"eval_loss con imágenes": con["eval_loss"], "eval_loss sin imágenes": sin["eval_loss"],
            "sin − con (por fila)": d, "C3 valid": bool(d["IC95"][0] > 0)}


def criterio_c3b(base, dir_modelo, semilla_barajado=0, semilla=0, sample=-1, dispositivo=None):
    """C3b en valid: pérdida normal, con imágenes barajadas y sin imágenes, con las diferencias pareadas por fila.
    - "barajada − normal" > 0: el modelo usa la información propia de cada imagen (pasa si el IC95 está sobre 0).
    - "sin imágenes − barajada": efecto de que el marcador tenga un vector de imagen cualquiera (el vector común).
    - "sin imágenes − normal": lo que mide C3 (las dos cosas juntas)."""
    p = {"normal": perdida_valid(base, dir_modelo, sample=sample, dispositivo=dispositivo),
         "barajada": perdida_valid(base, dir_modelo, sample=sample, dispositivo=dispositivo, barajar=semilla_barajado),
         "sin imágenes": perdida_valid(base, dir_modelo, sin_imagenes=True, sample=sample, dispositivo=dispositivo)}
    rng = np.random.default_rng(semilla)
    f = {k: v["por fila"] for k, v in p.items()}
    d = {"barajada − normal (propia de cada ítem)": _diferencia(f["barajada"], f["normal"], rng),
         "sin imágenes − barajada (vector común)": _diferencia(f["sin imágenes"], f["barajada"], rng),
         "sin imágenes − normal (total, C3)": _diferencia(f["sin imágenes"], f["normal"], rng)}
    return {"eval_loss": {k: v["eval_loss"] for k, v in p.items()}, "filas": p["normal"]["filas"], "diferencias": d,
            "C3b": bool(d["barajada − normal (propia de cada ítem)"]["IC95"][0] > 0)}


def criterio_c5(perdidas, semilla=0):
    """C5: ¿el token latente lleva información visual que el modelo usa? `perdidas` = {variante de PASADAS:
    salida de perdida_valid}. Diferencias pareadas por fila de `valid` (pérdida mayor = peor):
    - C5a, "sin imágenes − solo vía latente" > 0: con las imágenes solo en la pasada 1 (solo llegan a la respuesta a
      través del latente), la pérdida baja respecto de no tener imágenes.
    - C5b, "sin vía latente − normal" > 0: si el latente no ve las imágenes, la pérdida sube aunque la pasada 2 sí las
      tenga (la información visual del latente no es redundante con la vía directa).
    Se reportan también la vía directa ("sin imágenes − sin vía latente") y el total ("sin imágenes − normal" = C3).
    """
    rng = np.random.default_rng(semilla)
    fila = {k: v["por fila"] for k, v in perdidas.items()}
    d = {"sin imágenes − solo vía latente (C5a)": _diferencia(fila["sin imágenes"], fila["solo vía latente"], rng),
         "sin vía latente − normal (C5b)": _diferencia(fila["sin vía latente"], fila["normal"], rng),
         "sin imágenes − sin vía latente (vía directa)": _diferencia(fila["sin imágenes"], fila["sin vía latente"], rng),
         "sin imágenes − normal (total, C3)": _diferencia(fila["sin imágenes"], fila["normal"], rng)}
    return {"eval_loss": {k: v["eval_loss"] for k, v in perdidas.items()}, "diferencias": d,
            "C5a": bool(d["sin imágenes − solo vía latente (C5a)"]["IC95"][0] > 0),
            "C5b": bool(d["sin vía latente − normal (C5b)"]["IC95"][0] > 0)}


def cargar_modelo_pasadas(dir_modelo, tokenizer, pasadas, ruta_npz=mm.RUTA_NPZ):
    """Modelo multimodal entrenado, listo para generar, con una variante de PASADAS (C5 en test)."""
    modelo = mm.cargar_modelo_mm(dir_modelo, tokenizer, ruta_npz=ruta_npz)
    modelo.imagenes_pasada = tuple(pasadas)
    return modelo


def evaluar_pasadas(base, dir_modelo, dir_pred, pasadas, batch_size=lr3.BATCH_GEN_SFT,
                    length_penalty=lr3.LENGTH_PENALTY["latentr3"], **kwargs):
    """C5 en test: la evaluación de mm.evaluar (misma función lr3.evaluar_categoria) con una variante de PASADAS."""
    return lr3.evaluar_categoria(mm.CATEGORIA, base, dir_modelo, dir_pred, batch_size, length_penalty,
                                 crear_dataset=mm.dataset_mm,
                                 cargar_modelo=lambda d, tok: cargar_modelo_pasadas(d, tok, pasadas), **kwargs)


def criterio_c3_test(comparacion, k=10, alfa=0.05):
    """C3 en test, sobre analizar()["pareado"]["<sin imágenes> → <con imágenes>"]: con imágenes gana más filas de
    las que pierde con McNemar p < alfa, o el IC95 de la dif. de NDCG@k queda sobre 0."""
    c = comparacion[f"@{k}"]
    mcnemar = c["filas que gana"] > c["filas que pierde"] and c["McNemar exacto p"] < alfa
    return {"filas que gana / pierde": (c["filas que gana"], c["filas que pierde"]), "McNemar p": c["McNemar exacto p"],
            f"dif. NDCG@{k} IC95": c["dif. NDCG IC95 bootstrap"],
            "C3 test": bool(mcnemar or c["dif. NDCG IC95 bootstrap"][0] > 0)}


def guardar_json(ruta, datos):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    lr3._escribir(ruta, json.loads(json.dumps(datos, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))))


# ---------- Verificaciones (CPU, modelos diminutos) ----------

def verificar_items(base, tokenizer, carpeta_tmp, filas=50):
    """VA1: ítems con imagen y vistos en `train`, deterministas, sin los objetivos de test que no están en `train`;
    el dataset tiene un marcador por fila, sin token latente, y la pérdida cubre solo el título."""
    import shutil
    df = items_alineacion(base)
    assert df.equals(items_alineacion(base)) and df["item_id"].is_unique
    _, tiene = mm.cargar_features()
    en_train = items_train(base)
    assert tiene[df["item_id"].to_numpy()].all() and set(df["item_id"]) <= en_train
    test = pd.read_csv(buscar_archivo(base, "test", mm.CATEGORIA))
    solo_test = set(int(i) for i in test["item_id"]) - en_train
    assert not set(df["item_id"]) & solo_test
    try:
        tr, va = escribir_items(base, carpeta_tmp)
        assert set(pd.read_csv(tr)["item_id"]).isdisjoint(pd.read_csv(va)["item_id"])
        con = DatasetAlineacion(tokenizer, va, mm.CATEGORIA, sample=filas)
        sin = DatasetAlineacion(tokenizer, va, mm.CATEGORIA, sample=filas, con_marcador=False)
        latente = tokenizer.convert_tokens_to_ids(lr3.TOKEN_LATENTE)
        for i in range(len(con)):
            a, b = con[i], sin[i]
            assert sum(t == mm.ID_IMAGEN for t in a["input_ids"]) == 1 and latente not in a["input_ids"]
            assert a["item_ids"] == [int(con.data["item_id"][i])] + [-1] * (mm.MAX_HISTORIA - 1)
            objetivo = [t for t in a["labels"] if t != -100]
            assert tokenizer.decode(objetivo) == f"\"{con.data['item_title'][i]}\"\n" + tokenizer.eos_token
            assert a["labels"][:len(con.prompt_ids)] == [-100] * len(con.prompt_ids)
            assert tokenizer.decode(a["input_ids"]).replace(" " + mm.TOKEN_IMAGEN, "") == tokenizer.decode(b["input_ids"])
        largos = [len(con[i]["input_ids"]) for i in range(len(con))]
    finally:
        shutil.rmtree(carpeta_tmp, ignore_errors=True)
    return {"ítems": len(df), "alineación-train": int((df["split"] == "train").sum()),
            "alineación-valid": int((df["split"] == "valid").sum()), "objetivos solo en test (excluidos)": len(solo_test),
            "tokens por fila (media, máx.)": (float(np.mean(largos)), int(max(largos))), "prompt": prompt(mm.CATEGORIA)}


def _diminuto_alineacion(vocab, d=64, n_items=50, dim=16, token=7):
    """ModeloAlineacionMM con los pesos de mm._diminuto_mm (Qwen2 de 2 capas, fp32, CPU)."""
    origen = mm._diminuto_mm(vocab, d, n_items, dim, token)
    modelo = clase_alineacion()(origen.config).float().eval()
    modelo.load_state_dict(origen.state_dict())
    modelo.attention.end_k = -1
    return modelo, origen


def verificar_modelo_alineacion(vocab=1000, d=64):
    """VA2: (a) la pasada única es Qwen2 con el embedding del marcador reemplazado por la imagen; (b) un prompt con
    token latente da error; (c) tras congelar_alineacion solo el proyector recibe gradiente y cambia con un paso."""
    from transformers import Qwen2ForCausalLM
    modelo, _ = _diminuto_alineacion(vocab, d)
    token, n_items = modelo.config.mm_token_id, modelo.config.mm_items
    g = torch.Generator().manual_seed(2)
    ids = torch.randint(10, vocab - 2, (3, 20), generator=g)
    ids[:, 3] = token
    item_ids = torch.full((3, mm.MAX_HISTORIA), -1)
    con_imagen = torch.nonzero(modelo.tiene).flatten()[:2]
    item_ids[:, 0] = torch.tensor([con_imagen[0], con_imagen[1], 0])   # el ítem 0 no tiene imagen (sin_imagen)
    mascara = torch.ones_like(ids)
    with torch.no_grad():
        a = modelo(input_ids=ids, attention_mask=mascara, item_ids=item_ids).logits
        embs = modelo.model.embed_tokens(ids).clone()
        embs[:, 3] = modelo.vectores_imagen(item_ids[:, 0])
        b = Qwen2ForCausalLM.forward(modelo, inputs_embeds=embs, attention_mask=mascara).logits
    dif = (a - b).abs().max().item()
    assert dif < 1e-6, dif
    con_latente = ids.clone()
    con_latente[0, 10] = vocab - 1
    try:
        modelo(input_ids=con_latente, attention_mask=mascara, item_ids=item_ids)
        raise AssertionError("debió fallar con el token latente")
    except ValueError:
        pass
    entrenables = congelar_alineacion(modelo)
    modelo.train()
    antes = {n: p.detach().clone() for n, p in modelo.named_parameters()}
    perdida = modelo(input_ids=ids, attention_mask=mascara, item_ids=item_ids, labels=ids).loss
    perdida.backward()
    con_grad = [n for n, p in modelo.named_parameters() if p.grad is not None]
    assert con_grad == ["proyector.weight", "proyector.bias"], con_grad
    torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=1e-2).step()
    cambiados = [n for n, p in modelo.named_parameters() if not torch.equal(p, antes[n])]
    assert cambiados == ["proyector.weight", "proyector.bias"], cambiados
    return {"pasada única = Qwen2 con la imagen (dif. máx.)": dif, "parámetros entrenables": entrenables,
            "tensores cambiados tras un paso": cambiados}


def verificar_transferencia(dir_tmp, vocab=1000, d=64):
    """VA3: copiar_proyector lleva exactamente el proyector guardado por la alineación al modelo del SFT y no toca
    ningún otro tensor."""
    import shutil
    alineado, origen = _diminuto_alineacion(vocab, d)
    with torch.no_grad():
        alineado.proyector.weight.add_(torch.randn_like(alineado.proyector.weight))
        alineado.proyector.bias.add_(1.0)
    shutil.rmtree(dir_tmp, ignore_errors=True)
    try:
        alineado.save_pretrained(dir_tmp)
        destino = copiar_proyector(mm._diminuto_mm(vocab, d), dir_tmp)
    finally:
        shutil.rmtree(dir_tmp, ignore_errors=True)
    otros = [n for n, t in destino.state_dict().items() if not n.startswith("proyector.")]
    assert all(torch.equal(destino.state_dict()[n], origen.state_dict()[n]) for n in otros)
    assert torch.equal(destino.proyector.weight, alineado.proyector.weight)
    assert torch.equal(destino.proyector.bias, alineado.proyector.bias)
    return {"proyector copiado": True, "otros tensores sin cambio": len(otros)}


def verificar_c1_sft(dir_tmp, vocab=1000, d=64):
    """VA8 (C1-SFT): (a) un checkpoint de LatentModelMM (como el del SFT, con LatentRATT y el LLM cambiados) carga en
    ModeloAlineacionMM sin perder ni inventar tensores (lm_head está atado a los embeddings) y da los mismos logits que
    el modelo de origen con su pasada única; (b) copiar_proyector desde ese checkpoint a un modelo base lleva solo el
    proyector y deja el LLM base intacto."""
    import shutil
    from transformers import Qwen2ForCausalLM
    sft = mm._diminuto_mm(vocab, d)
    base_ref = {n: t.clone() for n, t in mm._diminuto_mm(vocab, d).state_dict().items()}
    with torch.no_grad():   # el "SFT" cambia todo: LLM, LatentRATT, proyector y sin_imagen
        for p in sft.parameters():
            p.add_(0.01 * torch.randn_like(p))
    shutil.rmtree(dir_tmp, ignore_errors=True)
    try:
        sft.save_pretrained(dir_tmp)
        cargado, info = clase_alineacion().from_pretrained(dir_tmp, output_loading_info=True)
        cargado = cargado.float().eval()
        base, _ = _diminuto_alineacion(vocab, d)
        copiar_proyector(base, dir_tmp)
    finally:
        shutil.rmtree(dir_tmp, ignore_errors=True)
    faltan = [k for k in info["missing_keys"] if k != "lm_head.weight"]
    assert not faltan and not info["unexpected_keys"], info
    distintos = [n for n, t in sft.state_dict().items() if not torch.equal(cargado.state_dict()[n], t)]
    assert not distintos, distintos
    token, n_items = sft.config.mm_token_id, sft.config.mm_items
    ids = torch.randint(10, vocab - 2, (2, 16), generator=torch.Generator().manual_seed(3))
    ids[:, 4] = token
    item_ids = torch.full((2, mm.MAX_HISTORIA), -1)
    item_ids[:, 0] = torch.nonzero(sft.tiene).flatten()[:2]
    mascara = torch.ones_like(ids)
    with torch.no_grad():
        a = cargado(input_ids=ids, attention_mask=mascara, item_ids=item_ids).logits
        b = Qwen2ForCausalLM.forward(sft, inputs_embeds=sft.embeddings_con_imagenes(ids, item_ids),
                                     attention_mask=mascara).logits
    dif = (a - b).abs().max().item()
    assert dif < 1e-5, dif
    estado = base.state_dict()
    assert torch.equal(estado["proyector.weight"], sft.proyector.weight)
    assert torch.equal(estado["proyector.bias"], sft.proyector.bias)
    otros = [n for n in estado if not n.startswith("proyector.")]
    assert all(torch.equal(estado[n], base_ref[n]) for n in otros)
    return {"carga sin tensores perdidos ni nuevos": True, "logits vs. origen (dif. máx.)": dif,
            "base + proyector del SFT: otros tensores sin cambio": len(otros)}


def verificar_criterios(base, tokenizer, carpeta_tmp, filas=20):
    """VA4: las pérdidas por ítem coinciden con la pérdida del modelo, la diagonal de la recuperación con la
    condición "imagen" y el prior con "sin marcador"; el desarreglo no deja puntos fijos; el bootstrap es exacto
    cuando la diferencia es constante."""
    import shutil
    imagen, _ = mm.cargar_features()
    modelo, _ = _diminuto_alineacion(len(tokenizer), n_items=imagen.shape[0], token=mm.ID_IMAGEN)
    try:
        _, va = escribir_items(base, carpeta_tmp)
        perdidas, datos = perdidas_alineacion(modelo, tokenizer, va, sample=filas, lote=7)
        ds = DatasetAlineacion(tokenizer, va, mm.CATEGORIA, sample=filas)
        with torch.no_grad():
            for i in range(3):
                b = _lote([ds[i]], tokenizer.eos_token_id)
                loss = modelo(**b).loss.item()
                assert abs(loss - perdidas["imagen"][i]) < 1e-4, (loss, perdidas["imagen"][i])
        logp, prior = _matriz_recuperacion(modelo, tokenizer, va, mm.CATEGORIA, filas, 0, 6)
        n = np.array([sum(t != -100 for t in ds[i]["labels"]) for i in range(len(ds))])
        assert np.allclose(np.diag(logp), -perdidas["imagen"] * n, atol=1e-3)
        assert np.allclose(prior, -perdidas["sin marcador"] * n, atol=1e-3)
        resumen = recuperacion(modelo, tokenizer, va, n=filas, lote=6)
    finally:
        shutil.rmtree(carpeta_tmp, ignore_errors=True)
    rng = np.random.default_rng(0)
    assert all(not (_desarreglo(k, rng) == np.arange(k)).any() for k in [2, 3, 10, 567])
    d = _diferencia(np.ones(30) + 1.0, np.ones(30), rng)
    assert d["media"] == 1.0 and d["IC95"] == [1.0, 1.0]
    return {"filas": len(datos), "pérdidas (diminuto)": {k: float(v.mean()) for k, v in perdidas.items()},
            "recuperación (diminuto)": resumen}


def verificar_perdida_valid(base, dir_tmp, filas=8):
    """VA5: perdida_valid carga un modelo multimodal guardado, la pérdida por lote coincide con la suma de las filas
    y, sin imágenes, la pérdida cambia (modelo diminuto con las features SigLIP reales, CPU)."""
    import shutil
    tokenizer = lr3.tokenizer_con_latente()
    imagen, _ = mm.cargar_features()
    modelo = mm._diminuto_mm(len(tokenizer), n_items=imagen.shape[0], dim=mm.DIM_SIGLIP, token=mm.ID_IMAGEN)
    mm.asignar_features(modelo)
    shutil.rmtree(dir_tmp, ignore_errors=True)
    try:
        modelo.save_pretrained(dir_tmp)
        tokenizer.save_pretrained(dir_tmp)
        con = perdida_valid(base, dir_tmp, sample=filas, dispositivo="cpu")
        sin = perdida_valid(base, dir_tmp, sin_imagenes=True, sample=filas, dispositivo="cpu")
        sin_pasadas = perdida_valid(base, dir_tmp, sample=filas, dispositivo="cpu", pasadas=PASADAS["sin imágenes"])
        barajada = perdida_valid(base, dir_tmp, sample=filas, dispositivo="cpu", barajar=0)
        c3b = criterio_c3b(base, dir_tmp, sample=filas, dispositivo="cpu")
    finally:
        shutil.rmtree(dir_tmp, ignore_errors=True)
    assert len(con["por fila"]) == filas and con["eval_loss"] != sin["eval_loss"]
    # la variante "sin imágenes" de C5 es exactamente la ablación de C3
    assert np.array_equal(sin["por fila"], sin_pasadas["por fila"])
    # C3b: el mapa es un desarreglo de los ítems con imagen, deja igual a los demás y conserva el relleno
    _, tiene = mm.cargar_features()
    mapa = mapa_barajado(tiene)
    con_img = torch.from_numpy(tiene)
    assert torch.all(mapa[con_img] != torch.nonzero(con_img).squeeze(1)) and torch.all(con_img[mapa[con_img]])
    assert torch.equal(mapa[~con_img], torch.nonzero(~con_img).squeeze(1))
    assert torch.equal(torch.sort(mapa[con_img]).values, torch.nonzero(con_img).squeeze(1))   # permutación
    ids = torch.tensor([[int(torch.nonzero(con_img)[0]), int(torch.nonzero(~con_img)[0]), -1]])
    assert _barajar_ids(ids, mapa)[0, 1:].tolist() == ids[0, 1:].tolist() and _barajar_ids(ids, mapa)[0, 0] != ids[0, 0]
    assert barajada["eval_loss"] != con["eval_loss"]
    assert c3b["filas"] == filas and abs(c3b["eval_loss"]["normal"] - con["eval_loss"]) < 1e-9
    assert abs(c3b["eval_loss"]["barajada"] - barajada["eval_loss"]) < 1e-9
    return {"eval_loss con / sin imágenes (diminuto)": (con["eval_loss"], sin["eval_loss"]),
            "C5 'sin imágenes' = ablación de C3": True,
            "C3b: desarreglo de ítems con imagen, sin imagen y relleno sin cambio": True,
            "eval_loss barajada (diminuto)": barajada["eval_loss"]}


def verificar_pasadas(vocab=1000, d=64):
    """VA6: la ablación por pasadas (C5) hace lo que dice. El token latente de "solo vía latente" es el de "normal" y
    el resto de los embeddings, los de "sin imágenes"; en "sin vía latente", al revés. "sin imágenes" es igual a
    poner todos los ítems sin imagen (asignar_features(sin_imagenes=True)), y "normal" es el valor por defecto."""
    modelo = mm._diminuto_mm(vocab, d)
    token, n_items = modelo.config.mm_token_id, modelo.config.mm_items
    ids, mascara, item_ids = mm._lote_diminuto(vocab, token, n_items)
    lat = ids == vocab - 1
    embs, logits = {}, {}
    assert modelo.imagenes_pasada == PASADAS["normal"]
    with torch.no_grad():
        for nombre, pasadas in PASADAS.items():
            modelo.imagenes_pasada = pasadas
            embs[nombre] = modelo.generate_embs(ids, mascara, item_ids)
            logits[nombre] = modelo(input_ids=ids, attention_mask=mascara, item_ids=item_ids).logits
        modelo.imagenes_pasada = PASADAS["normal"]
        tiene = modelo.tiene.clone()
        modelo.tiene = torch.zeros_like(tiene)
        sin_todo = modelo(input_ids=ids, attention_mask=mascara, item_ids=item_ids).logits
        modelo.tiene = tiene
    e = embs
    assert torch.equal(e["solo vía latente"][lat], e["normal"][lat])
    assert torch.equal(e["solo vía latente"][~lat], e["sin imágenes"][~lat])
    assert torch.equal(e["sin vía latente"][lat], e["sin imágenes"][lat])
    assert torch.equal(e["sin vía latente"][~lat], e["normal"][~lat])
    assert torch.equal(logits["sin imágenes"], sin_todo)
    distintos = all((logits[a] - logits[b]).abs().max() > 1e-6 for a in PASADAS for b in PASADAS if a < b)
    assert distintos
    return {"latente y resto de los embeddings según la pasada": True, "'sin imágenes' = todos sin imagen": True,
            "las 4 variantes dan logits distintos (diminuto)": distintos}
