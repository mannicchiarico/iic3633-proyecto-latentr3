# Multimodal (`multimodal.ipynb`, `latentr3_mm.ipynb`, `latentr3_mm_alineado.ipynb`, `proyector_tras_sft.ipynb`)

Extensión propia del proyecto: no es parte del paper de LatentR3 y se reporta aparte de la replicación. Mide qué ítems tienen imagen, representa las imágenes de Toys con el codificador visual SigLIP y prueba si esas imágenes mejoran un baseline secuencial (SASRec) y LatentR3.

Hay cuatro notebooks, todos corridos:

- **`multimodal.ipynb`:** cobertura de imágenes en los 4 datasets; descarga, embeddings SigLIP y SASRec + SigLIP en Toys. Lo corrió otro integrante del equipo en Colab gratis (GPU T4). La copia versionada no guarda los outputs de Colab (ver la sección *Celdas sin output* del [README de `notebooks/`](../README.md)); sus resultados están importados en `resultados/multimodal/`.
- **`latentr3_mm.ipynb`:** LatentR3-SFT + SigLIP en Toys, con el proyector de imágenes entrenado junto con el modelo (sin alinear). SFT, evaluación en test, ablación sin imágenes y D3 + SFT + SigLIP. El modelo no usa las imágenes. El RL multimodal es opcional y no se corrió.
- **`latentr3_mm_alineado.ipynb`:** agrega una etapa de alineación del proyector antes del mismo SFT. La alineación funciona, pero el modelo del SFT tampoco usa las imágenes, ni en `valid` ni en test.
- **`proyector_tras_sft.ipynb`:** mide en CPU cuánto cambió el proyector alineado durante el SFT.

## Cómo correrlo

Entorno `.venv-rocm` o `.venv-cuda` (ver el [README raíz](../../README.md)) y `notebooks/multimodal/` como directorio de trabajo. Cada notebook se puede retomar: volver a correr la celda salta lo que ya está hecho. La GPU es una sola: no correr un entrenamiento o una evaluación al mismo tiempo que otro.

Las tablas de abajo sirven también de índice: la columna «Qué respalda» dice qué cifra o JSON sale de cada celda.

### [`multimodal.ipynb`](multimodal.ipynb): cobertura, embeddings y SASRec + SigLIP

- **Colab:** ver [`../../colab/README.md`](../../colab/README.md). La primera sesión va con `PRUEBA = True` (100 ítems por paso, 1 combinación de 2 épocas, carpetas `*_prueba`); después, `PRUEBA = False`.
- **Local:** hacen falta `sentencepiece` (`pip install sentencepiece`), `SASRec.pytorch/` en la raíz (ver el README raíz) y acceso a internet para la cobertura, la descarga y bajar SigLIP.

| Sección (celda) | Qué hace | Qué respalda | Tiempo | Memoria GPU |
|---|---|---|---|---|
| Celdas 1–3 (preparación, parámetros, importaciones) | Prepara la sesión de Colab o local | — | — | — |
| *1. Cobertura de imágenes (4 datasets)* (celda 5) | Pide la URL de imagen de cada ítem y guarda la respuesta | `resultados/multimodal/cobertura/` | sin medición clara | no usa |
| *2. Descarga de las imágenes de Toys* (celda 7) | Baja una imagen por ítem y arma el manifiesto | `manifiesto_imagenes.csv` | sin medición clara | no usa |
| *3. Embeddings SigLIP de Toys* (celda 9) | Embeddings de imagen y de título | `manifiesto_embeddings.json` | 1450,2 s en la T4 | pico 4,483 GiB |
| *4. SASRec + SigLIP (Toys)* (celda 11) | Grilla de las 3 variantes multimodales y "solo id" (28 combinaciones) | `sasrec_mm/` | 7429,5 s en la T4 | 0,008 GiB registrado |
| *Resultados* (celda 13) | Mejor combinación por variante, total y por popularidad del objetivo | `sasrec_mm.json` | — | — |
| *Exportar (solo Colab)* (celda 15) | Arma el zip para importar los resultados | — | — | — |

Ninguna celda tiene output guardado. Los tiempos y la memoria salen de `resultados/colab/multimodal/etapas.json`.

### [`latentr3_mm.ipynb`](latentr3_mm.ipynb): LatentR3-SFT + SigLIP sin alinear

Hacen falta `checkpoints/multimodal/Toys_and_Games/siglip.npz` (se verifica su sha256), `repo_latentr3/` en el commit `c558b44` y Qwen2.5-1.5B en la caché de Hugging Face.

| Sección (celda) | Qué hace | Qué respalda | Tiempo | Memoria GPU |
|---|---|---|---|---|
| *Entorno y configuración* (celdas 2–3) | Verifica el código de los autores y `siglip.npz` | — | — | — |
| *Verificaciones sin GPU* (celda 5) | Pruebas del marcador, el prompt, el modelo, la generación y el RL en CPU | Tabla de [Verificaciones](#verificaciones) | segundos | no usa |
| *Prueba rápida* (celda 7) | SFT con 1024 filas, 3 evaluaciones de 100 filas y 2 pasos de RL (opcional; se borra al final) | Tabla de la prueba rápida en [Verificaciones](#verificaciones) | sin medir en total | 9,08 GB máx. |
| *Entrenamiento (SFT)* (celda 9) | SFT completo | Loss de `valid` 0.7228 / 0.5729 / 0.6195; `entrenamiento.json` | 6,78 h | 9,05 GB asignados (14,59 reservados) |
| *Evaluación* (celdas 11 y 12) | Evaluación en test, normal y sin imágenes | `predicciones/test/` y `predicciones/test_sin_imagenes/` | 2505 y 2517 s | 9,64 GB |
| *Métricas y comparación* (celda 14) | Métricas verificadas con `calc.py`, comparación pareada y grupos; copia los resultados a `resultados/` | Tabla de [Resultados](#latentr3-sft--siglip-sin-alinear); `analisis.json` | — | no usa |
| *Diagnóstico del proyector y decodificación de D3* (celda 16) | Diagnóstico del proyector (CPU) y evaluación de D3 + SFT + SigLIP | Fila D3 + SFT + SigLIP; `analisis_d3.json`, `predicciones/test_d3/` | 2527,8 s | 9,56 GB |
| *RL multimodal (opcional)* (celda 18) | RL desde el SFT multimodal, con `CORRER_RL = True` | No se corrió (sin output) | estimado ~7,5–11 h más ~1,5 h de evaluación | — |

El RAM del SFT es ~11 GB (estimado). El tiempo del RL es incierto, porque solo se midieron 2 pasos: el extremo bajo es 1684 pasos × 16,1 s; el alto escala las 6,77 h del RL de texto por la razón entre las pruebas rápidas (16,1 frente a 9,8 s por paso).

### [`latentr3_mm_alineado.ipynb`](latentr3_mm_alineado.ipynb): alineación del proyector antes del SFT

Necesita lo mismo que `latentr3_mm.ipynb` y, para las comparaciones, su SFT y sus predicciones.

| Sección (celda) | Qué hace | Qué respalda | Tiempo | Memoria GPU |
|---|---|---|---|---|
| *Entorno y configuración* (celdas 2–3) | Igual que en `latentr3_mm.ipynb` | — | — | — |
| *Verificaciones sin GPU* (celda 5) | Pruebas de la alineación y regresión de las de `latentr3_mm.ipynb` y `latentr3.ipynb` | Lista de [Verificaciones](#verificaciones) | ~30 s | no usa |
| *Prueba rápida en la GPU* (celda 7) | Todo el camino con pocos datos (se borra al final) | — | sin medir en total | 11,71 GB asignados con micro-batch 32 |
| *Alineación del proyector* (celda 9) | Entrena solo el proyector con el LLM congelado | `entrenamiento_alineacion.json` | 7,8 min | 8,35 GB asignados (13,01 reservados) |
| *C1 y C2: ¿funcionó la alineación?* (celda 11) | Prueba de lectura de la imagen y de estructura del proyector | `alineacion.json`, `alineacion_valid.csv` | ~5 min (estimado) | — |
| *C3b: imágenes barajadas (sin alinear antes del SFT, alineado después)* (celda 13) | Pérdida de `valid` con imágenes barajadas; se corre antes y después del SFT | `c3b_valid_m5.json`, `c3b_valid_alineado.json` | sin registro | ~9–10 GB (estimado) |
| *SFT con el proyector alineado* (celda 15) | El SFT de `latentr3_mm.ipynb`, con el proyector alineado como punto de partida | Loss de `valid` 0.7136 / 0.5747 / 0.6222; `entrenamiento.json` | 6,59 h | 9,05 GB asignados (14,61 reservados) |
| *C3 y C5 en `valid`: ¿usa las imágenes, y las usa el token latente?* (celda 17) | Pérdida de `valid` sin imágenes y con imágenes en una sola pasada | `c3_valid.json`, `c5_valid.json` | ~26 min (aproximado) | — |
| *C1 con los pesos del SFT: ¿el LLM todavía lee la imagen?* (celda 19) | Repite la prueba de lectura de la imagen con los pesos del SFT | `c1_sft.json` | ~6–7 min (aproximado) | — |
| *Evaluación en test* (celdas 21 y 22) | Evaluación en test, normal y sin imágenes | `predicciones/test/` y `predicciones/test_sin_imagenes/` | 2572,6 y 2562,2 s | 9,56 GB |
| *C5 en test (opcional)* (celda 24) | Las variantes de una sola pasada en test, con `EVALUAR_C5_TEST = True` | No se corrió (sin output); con los resultados en `valid` no se recomienda | ~42 min por variante (estimado) | — |
| *C3 en test, C4 y diagnóstico* (celda 26) | Métricas, comparación pareada y diagnóstico del proyector después del SFT | Tablas de test de [Resultados](#proyector-alineado-antes-del-sft); `analisis.json` | ~1 min (CPU) | no usa |

El SFT solo corre si pasan las pruebas de la celda 11 (o con `FORZAR_SFT = True`). La celda 13 se corre dos veces: antes del SFT mide el modelo sin alinear y, después del SFT, el alineado. "Aproximado" quiere decir estimado con las marcas de tiempo de los avisos y de los JSON, sin registro.

### [`proyector_tras_sft.ipynb`](proyector_tras_sft.ipynb): el proyector antes y después del SFT

Solo CPU (~1–2 min y < 4 GB de RAM, estimado). Lee tensores sueltos de los `model.safetensors` de los tres modelos en `checkpoints/` y no escribe archivos.

| Sección (celda) | Qué hace | Qué respalda |
|---|---|---|
| *1. Entorno* (celda 2) | Rutas y lectura de tensores | — |
| *2. Buffers* (celda 4) | Comprueba que los checkpoints guardan las features de `siglip.npz` | 5698 ítems con imagen en los tres modelos |
| *3. Cuánto cambió el proyector en el SFT* (celdas 6 y 7) | Distancia, valores singulares y diagnóstico del proyector | Distancia relativa 0.0297; 59 valores singulares sobre el borde |
| *4. Tamaño de los vectores de imagen* (celda 9) | Norma de los vectores de imagen, parte común y parte propia | Norma media 10.859 en el SFT alineado |
| *5. Embeddings de texto como referencia* (celda 11) | Norma de los embeddings de texto del SFT alineado | Media 1.032 |
| *Lectura* (celda 12) | Conclusiones | Sección [El proyector antes y después del SFT](#el-proyector-antes-y-después-del-sft) |

## Qué produce

**`multimodal.ipynb`**, en `checkpoints/multimodal/` (en Colab, `MyDrive/IIC3633/checkpoints/multimodal/`; ignorado por git):

- `cobertura/cobertura_<categoría>.csv` (un ítem por fila: campo, URL, estado, tipo, bytes, error y fecha) y `cobertura/resumen.json`;
- `Toys_and_Games/manifiesto_imagenes.csv`, `imagenes.zip` (solo Colab), `siglip.npz` (`imagen`, `tiene_imagen`, `titulo`) y `manifiesto_embeddings.json`;
- `Toys_and_Games/sasrec_mm/<variante>__lr<lr>_wd<wd>.json` (una combinación) y `Toys_and_Games/sasrec_mm.json` (la mejor de cada variante, con popularidad).

Las copias versionadas las importa `colab/importar_resultados.py`: `resultados/multimodal/cobertura/` y `resultados/multimodal/Toys_and_Games/` (manifiestos y SASRec + SigLIP). No se versionan las imágenes, `imagenes.zip` ni `siglip.npz`.

**`latentr3_mm.ipynb`:**

- Local: `checkpoints/latentr3_mm/Toys_and_Games/`, con `sft/modelo/`, `sft/entrenamiento.json` y `sft/predicciones/{test,test_sin_imagenes,test_d3}/` (y `rl_1e-5/` si se corre el RL).
- Versionado (celdas 14 y 16): `resultados/multimodal/Toys_and_Games/latentr3_mm/`, con `entrenamiento.json`, `predicciones/{test,test_sin_imagenes,test_d3}/` (`final_result.json` y `registro.json`), `analisis.json` y `analisis_d3.json`.

**`latentr3_mm_alineado.ipynb`:**

- Local: `checkpoints/latentr3_mm_alineado/Toys_and_Games/`, con `alineacion/` (CSV de ítems, `modelo/`, `entrenamiento.json`) y `sft/` (como en `latentr3_mm`).
- Versionado: `resultados/multimodal/Toys_and_Games/latentr3_mm_alineado/`, con `alineacion.json`, `alineacion_valid.csv`, `c3b_valid_m5.json`, `c3b_valid_alineado.json`, `c3_valid.json`, `c5_valid.json`, `c1_sft.json`, `analisis.json`, `entrenamiento_alineacion.json`, `entrenamiento.json` y `predicciones/{test,test_sin_imagenes}/`.

**`proyector_tras_sft.ipynb`** no escribe archivos.

## Fuente y versión

- **Imágenes:** campos `imageURLHighRes` e `imageURL` de la metadata de Amazon Reviews 2018 (`raw/meta_<categoría>.json.gz`, descargada por `../datos.ipynb`). El sha256 de cada archivo está en `items/fuente.json`.
- **Codificador:** SigLIP `google/siglip-so400m-patch14-384` (Zhai et al., ICCV 2023), en fp32, con `transformers==4.51.3`, revisión `9fdffc58afc957d1a03a25b10dba0329ab15c2a3` (`manifiesto_embeddings.json`). El tokenizer necesita `sentencepiece`.
- **Baseline:** SASRec del port de pmixer ([SASRec.pytorch](https://github.com/pmixer/SASRec.pytorch), commit `9f6a02b`, sin modificar; `../sasrec/sasrec_baseline.py` verifica su sha256), con el protocolo común de `../baseline_comun.py`.
- **LatentR3:** `../latentr3/latentr3.py` y su copia parcheada del código de los autores. `latentr3_mm.py` y `alineacion_mm.py` la reutilizan.

## Datos

`extraer_items.py` (se corre una vez en local, donde está `raw/`) escribe `items/<categoría>.csv` con `item_id`, `asin`, título y las listas de URLs. El cruce asin → id sale de los CSV de `train`, `valid` y `test` (`item_asin`/`item_id`, `item_asins`/`history_item_id`) y cubre todos los ids de `info/`. Si un asin aparece repetido en la metadata, queda la última línea, como hace `gao()` con los títulos.

Ítems con al menos una URL de imagen en la metadata (`items/fuente.json`):

| Dataset | Ítems | Con URL | Sin URL | Líneas de metadata | asin repetidos |
|---|---|---|---|---|---|
| CDs | 5841 | 2991 (51,2 %) | 2850 (48,8 %) | 516 914 | 755 |
| Instruments | 5030 | 3926 (78,1 %) | 1104 (21,9 %) | 120 310 | 819 |
| Toys | 6299 | 5698 (90,5 %) | 601 (9,5 %) | 633 883 | 137 |
| Games | 5308 | 4781 (90,1 %) | 527 (9,9 %) | 84 819 | 539 |

En los 4 datasets, los ítems con `imageURLHighRes` son exactamente los que tienen `imageURL`.

## Configuración de `multimodal.ipynb`

| Paso | Valor | Origen |
|---|---|---|
| URL elegida | La primera de `imageURLHighRes`; si no hay, la primera de `imageURL` (el campo queda registrado) | decisión del proyecto |
| Cobertura | GET con cabecera de navegador genérica, 16 hilos, timeout de 10 s, 2 reintentos ante errores 5xx o de red. "Responde con imagen" = estado 200 y `Content-Type` `image/*`; solo se leen las cabeceras | decisión del proyecto |
| Descarga | La misma URL; la imagen se guarda solo si PIL la abre; manifiesto con sha256, tamaño y dimensiones | decisión del proyecto |
| Embeddings | Imagen: `get_image_features` sobre la imagen en RGB (las PNG con transparencia o en paleta pasan a RGB). Título: `get_text_features` con `padding="max_length"` y 64 tokens, como se entrenó SigLIP. Ambos normalizados a norma 1; 1152 dimensiones; fp32 | decisión del usuario; uso del procesador según la ficha del modelo |
| Ítems sin imagen | Embedding de imagen en cero y `tiene_imagen = False` | decisión del proyecto |
| Ítem en SASRec | `e(i) = id(i) + W·f(i)`, con `f(i)` el embedding SigLIP congelado y `W` una proyección lineal 1152→50 entrenable (inicialización xavier, como el resto del port) | decisión del usuario |
| Variantes | **id + imagen** (los ítems sin imagen suman un vector aprendido); **id + imagen (título de respaldo)** (sin imagen: embedding del título); **id + título** (control: separa el aporte de la imagen del de la proyección extra); **solo id** (SASRec de siempre, con la combinación ganadora local lr 1e-4, wd 1e-6, vuelto a entrenar en la misma GPU) | decisión del proyecto |
| Entrenamiento | BCE (paper) con 1 negativo uniforme, Adam (0,9, 0,98), batch 128, d = 50, 2 bloques, dropout 0,5, ≤ 200 épocas, early stopping con paciencia 10 por NDCG@10 por id en `valid`; grilla lr {1e-2, 1e-3, 1e-4} × wd {1e-4, 1e-5, 1e-6} por variante (28 combinaciones en total); semilla 42 | protocolo común del [README de `notebooks/`](../README.md) |
| Métricas | HR y NDCG @5 y @10 por id y por título sobre todo el catálogo (`evaluar`), y separadas por popularidad del objetivo: cola larga (≤ 5 interacciones en `train`) frente al resto | protocolo común; separación: decisión del proyecto |
| Interacciones en `train` | Usuarios distintos que tienen el ítem en algún historial u objetivo de `train` | decisión del proyecto |

## LatentR3-SFT + SigLIP

LatentR3 con una imagen por ítem del historial, en Toys. Es el mismo SFT y la misma evaluación de [`../latentr3/latentr3.ipynb`](../latentr3/latentr3.ipynb); el RL es opcional. El código está en `latentr3_mm.py`, que reutiliza `../latentr3/latentr3.py`.

- **Prompt:** el de LatentR3, con el marcador `<|image_pad|>` después de cada título del historial: `"título 1" <|image_pad|>, "título 2" <|image_pad|>, ...`.
- **Por qué ese token:** `<|image_pad|>` ya existe en el vocabulario de Qwen2.5 (id 151655; viene de Qwen2-VL y el modelo de texto no lo usa). No se agrega un token nuevo, porque el código de los autores reconoce el token latente como el último del vocabulario (`autores/model.py`, `generate_embs`; `LogitProcesser.py`, `get_prefix_data`).
- **Imágenes:** el embedding de cada marcador se reemplaza por `proyector(SigLIP(imagen))`, con un proyector lineal de 1152 a 1536. Los ítems sin imagen (9,5 % de Toys) usan un vector aprendido `sin_imagen`, compartido, así que lo único propio de cada ítem que entra por esos tokens es visual. Los embeddings son los de `siglip.npz`, congelados; sus filas coinciden con `item_id`.
- **Las dos pasadas:** el reemplazo se hace en las dos pasadas del modelo, así que LatentRATT calcula el token latente viendo las imágenes. Es el mismo mecanismo que usan los autores para `<|Thought|>` (sobrescribir la fila de un marcador) y el que usa Qwen2-VL con `<|image_pad|>` (`masked_scatter` en `transformers/models/qwen2_vl/modeling_qwen2_vl.py`).
- **Entrenamiento:** el SFT de LatentR3 sin cambios (lr 3e-4, batch 128, hasta 3 épocas, paciencia 1, AdamW con los estados en la RAM, bf16), con el proyector y `sin_imagen` entrenados junto con el modelo.
- **Evaluación:** 10 beams con decodificación restringida por el trie, `length_penalty` 1,0 y lotes de 12. D3 + SFT + SigLIP es el mismo modelo con `length_penalty` 0, como D3.
- **Ablación sin imágenes:** se evalúa también con todas las imágenes reemplazadas por `sin_imagen`, para saber si el modelo usa las imágenes.
- **RL (opcional, `CORRER_RL`):** el de LatentR3 con lr 1e-5; solo entrena LatentRATT y deja congelados el proyector y `sin_imagen`.

Inspiración:

- el token del ítem junto a su título viene del "hybrid prompt" de LLaRA ([arXiv 2312.02445](https://arxiv.org/abs/2312.02445));
- el proyector lineal, de LLaVA ([arXiv 2304.08485](https://arxiv.org/abs/2304.08485)). LLaVA-1.5 ([arXiv 2310.03744](https://arxiv.org/abs/2310.03744)) y Honeybee ([arXiv 2312.06742](https://arxiv.org/abs/2312.06742)) reportan que un MLP mejora poco;
- un token por imagen desde el embedding global, de ClipCap ([arXiv 2111.09734](https://arxiv.org/abs/2111.09734));
- la ablación, de NoteLLM-2 ([arXiv 2405.16789](https://arxiv.org/abs/2405.16789)), que reporta que los modelos multimodales ajustados de punta a punta tienden a ignorar lo visual.

Largos de los splits completos con los marcadores (sin output guardado): media / p99 / máximo de 167,33 / 311 / 396 tokens en `train` (sin marcadores, la media es 155,92), 180,38 / 316 / 363 en `valid` y 175,45 / 299 / 370 en `test`. Ninguna fila llega a 512 (`CUTOFF_LEN`). Si alguna llegara, el dataset falla en vez de truncar.

## Alineación del proyector antes del SFT

En `latentr3_mm.ipynb` el proyector quedó con pesos aleatorios y el modelo no usa las imágenes. `latentr3_mm_alineado.ipynb` agrega una etapa antes del SFT, como la etapa 1 de LLaVA: con el LLM congelado, se entrena solo el proyector para que el LLM escriba el título de un ítem a partir de su imagen. Después va el mismo SFT, sin cambios, con el proyector inicializado desde esa etapa. El código está en `alineacion_mm.py`.

- **Datos:** los 5669 ítems con imagen que aparecen en `train`, en el historial o como objetivo. Se dividen por ítem en 5102 para entrenar y 567 para validar (alineación-valid), con semilla 42. No se usan interacciones ni los 29 ítems con imagen que solo aparecen en `valid` o `test` (5698 − 5669). Es otro conteo que los 30 «objetivos solo en test (excluidos)» que imprime la verificación de la celda 5: esos son objetivos únicos de test que no aparecen en `train`.
- **Tarea:** `Here is a photo of one of the toys and games: <|image_pad|>\nIts title is: ` → `"título"\n` + EOS, con la pérdida solo sobre el título.
- **Qué se entrena:** solo el proyector lineal (1152 → 1536; 1,77 M parámetros). Qwen2.5-1.5B base queda congelado, sin token latente ni LatentRATT. `sin_imagen` se aprende después, en el SFT.
- **Hiperparámetros:** los de la etapa 1 de LLaVA (lr 2e-3, batch 128, coseno, warmup 3 %, wd 0), con hasta 20 épocas y early stopping por época (paciencia 1), porque hay ~5100 pares en vez de 595K. Micro-batch 16 con acumulación 8.
- **SFT y evaluación:** los de `latentr3_mm.ipynb`, sin cambios.
- **Descartados:** un proyector MLP de 2 capas, entrenar el proyector sobre el SFT de texto congelado y una alineación contrastiva.

Fuentes: LLaVA, §4.2 y App. C (https://arxiv.org/abs/2304.08485); LLaVA-1.5, Tabla 9 (https://arxiv.org/abs/2310.03744); LLaRA, §4.3 y Tabla 3 (https://arxiv.org/abs/2312.02445); CoLLM, §4.2 y Tabla 5 (https://arxiv.org/abs/2310.19488).

### Cómo saber si funcionó

Criterios fijados antes de correr. Los códigos entre paréntesis son los de los títulos de las celdas:

- **Prueba de que el LLM lee la imagen alineada (C1):** en los 567 ítems de alineación-valid, el título se predice mejor con su imagen que con la de otro ítem y que sin imagen, con IC95 (intervalo de confianza al 95 %, bootstrap pareado) sobre 0. Además se mide una recuperación de 200 × 200 títulos. Se mide también con el proyector aleatorio, como control.
- **Prueba de que el proyector dejó de ser aleatorio (C2):** el proyector tiene valores singulares fuera del rango de una matriz aleatoria (borde de Marchenko-Pastur, `diagnosticar_proyector`).
- **Prueba de si el modelo usa las imágenes (C3):** después del SFT, quitar las imágenes empeora la pérdida de `valid` y las métricas de test (McNemar p < 0,05 en HR@10, o IC95 de NDCG@10 sobre 0).
- **Comparación con texto y sin alinear (C4):** la mejora frente al only SFT de texto y frente al SFT + SigLIP sin alinear solo se reporta.
- **Prueba de si el token latente usa las imágenes (C5):** la imagen llega a la respuesta por dos vías: a través del token latente (la pasada 1 lo calcula con LatentRATT) y directamente (la pasada 2 atiende a los tokens de imagen). La prueba quita las imágenes de una sola pasada y mide la pérdida de `valid`:
  - con imágenes solo en la pasada 1, la pérdida baja frente a no tener imágenes (C5a);
  - si el token latente no ve las imágenes, la pérdida sube frente a lo normal (C5b).

Hay una sola semilla. El SFT no corre si C1 o C2 fallan.

Pruebas agregadas después de ver los primeros resultados, que no estaban fijadas antes de correr:

- **Prueba con imágenes barajadas (C3b),** después de C1 y C2 y antes del SFT: en `valid`, cada ítem del historial lleva la imagen de otro ítem. Separa el uso de lo que muestra cada imagen ("barajada − normal") del efecto del vector común que comparten todas las imágenes proyectadas, que "sin imágenes" también quita.
- **Prueba de lectura de la imagen tras el SFT (C1 con los pesos del SFT),** después de C3, C3b y C5: repite C1 con el LLM y el proyector del SFT, con Qwen base más el proyector del SFT y con el SFT sin alinear. Dice si el LLM del SFT todavía sabe leer la imagen.

## Resultados

Toys, una semilla. En LatentR3 las métricas son por título en las 6738 filas de test, con 0 títulos fuera del catálogo y verificadas con `calc.py`.

### Cobertura y embeddings

Sin output guardado en `multimodal.ipynb`; las cifras salen de los JSON importados.

- **Cobertura** (`resultados/multimodal/cobertura/resumen.json`, revisada el 2026-11-25): todas las URLs responden con imagen (0,0 % caídas en los 4 datasets). Ítems con imagen: CDs 2991 de 5841 (51,2 %), Instruments 3926 de 5030 (78,1 %), Toys 5698 de 6299 (90,5 %) y Games 4781 de 5308 (90,1 %).
- **Descarga y embeddings de Toys** (`manifiesto_embeddings.json`): 5698 imágenes descargadas y 0 fallidas; 6299 ítems con embedding de título, 5698 con embedding de imagen.

### SASRec + SigLIP

`resultados/multimodal/Toys_and_Games/sasrec_mm.json` (celda *Resultados* de `multimodal.ipynb`, sin output guardado). Mejor combinación por variante según el NDCG@10 por id en `valid`; métricas de test por id, con 4 decimales. La cola larga son los objetivos con ≤ 5 interacciones en `train` (2079 filas; el resto, 4659).

| Variante | lr / wd / época | HR@5 | HR@10 | NDCG@5 | NDCG@10 | HR@10 cola larga | HR@10 resto |
|---|---|---|---|---|---|---|---|
| solo id (T4) | 1e-4 / 1e-6 / 127 | 0.0524 | 0.0720 | 0.0349 | 0.0413 | 0.0168 | 0.0966 |
| id + imagen | 1e-4 / 1e-5 / 95 | 0.0540 | 0.0862 | 0.0345 | 0.0448 | 0.0197 | 0.1159 |
| id + imagen (título de respaldo) | 1e-4 / 1e-6 / 95 | 0.0557 | 0.0877 | 0.0356 | 0.0459 | 0.0255 | 0.1155 |
| id + título (control) | 1e-4 / 1e-6 / 87 | 0.0539 | 0.0865 | 0.0354 | 0.0459 | 0.0221 | 0.1153 |
| SASRec BCE (paper), corrida local | 1e-4 / 1e-6 / 138 | 0.0561 | 0.0772 | 0.0364 | 0.0432 | — | — |

La última fila es la referencia de `../sasrec/baseline_sasrec.ipynb`, sección *Comparación con la Tabla 1 del paper* (celda 25); por título da 0.0564 / 0.0773 / 0.0368 / 0.0435.

- Las features SigLIP suben el HR@10 de 0.0720 a 0.0862–0.0877 frente a "solo id" en la misma GPU.
- La imagen sola rinde igual que el título (id + título, 0.0865): la ganancia viene del contenido, no de lo visual en particular.
- En la cola larga, la mejor es la imagen con título de respaldo (0.0255 frente a 0.0168).
- "Solo id" en la T4 queda bajo el SASRec local con los mismos lr y wd (HR@10 0.0720 frente a 0.0772). Por eso la comparación se hace en la misma GPU.
- Sin prueba de significancia.

### LatentR3-SFT + SigLIP sin alinear

`latentr3_mm.ipynb`, secciones *Métricas y comparación* (celda 14) y *Diagnóstico del proyector y decodificación de D3* (celda 16). "Sin imágenes" es el mismo modelo con todas las imágenes reemplazadas por `sin_imagen`.

| Modelo | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|
| SFT + SigLIP | 0.0797 | 0.1075 | 0.0584 | 0.0674 |
| SFT + SigLIP, sin imágenes | 0.0800 | 0.1077 | 0.0587 | 0.0677 |
| LatentR3 only SFT (texto) | 0.0760 | 0.1067 | 0.0561 | 0.0660 |
| BIGRec | 0.0770 | 0.1060 | 0.0563 | 0.0657 |
| D3 | 0.0873 | 0.1153 | 0.0649 | 0.0740 |
| D3 + SFT + SigLIP (`length_penalty` 0) | 0.0895 | 0.1138 | 0.0661 | 0.0741 |
| D3 + LatentR3 (texto) | 0.0901 | 0.1141 | 0.0662 | 0.0740 |

- **El modelo no usa las imágenes.** Con y sin imágenes, el HR@10 difiere en 18 filas (8 a favor y 10 en contra; McNemar p = 0,81), y el IC95 de la diferencia de NDCG@10 incluye el 0. Tampoco cambia ningún grupo (cola larga, historial con o sin imagen). La loss de `valid` es la del SFT de texto hasta el cuarto decimal (0,5729).
- **Frente al SFT de texto**, la ventaja es chica: solo es significativa en @5 (p = 0,057 con imágenes y 0,040 sin ellas) y no en @10. Como la ablación la tiene igual, no viene de lo visual. Puede venir de los marcadores extra del prompt, del vector `sin_imagen` o de la variación entre corridas; con una semilla no se puede separar.
- **No supera a D3,** que gana de forma significativa (HR@10: 164 filas a favor y 111 en contra, p = 0,0017). Esa ventaja viene de la decodificación de D3 (`length_penalty` 0), no del modelo: con la misma decodificación (D3 + SFT + SigLIP), el modelo multimodal queda igual que D3 (HR@10 109 / 119 filas, p = 0,55) y que D3 + LatentR3 de texto (105 / 107, p = 0,95). Tampoco le gana a D3 en las filas con todo el historial con imagen (HR@10 0,1198 frente a 0,1233).
- **Por qué el modelo ignora las imágenes:** el proyector quedó con pesos estadísticamente iguales a los de su inicialización aleatoria. Su std es 0,02005, la curtosis es la de una gaussiana y los valores singulares quedan dentro del rango de una matriz aleatoria. El bias sí se movió, así que recibió gradiente, pero muy poco. Las imágenes entran como una proyección al azar de SigLIP, y el modelo usa los títulos.

El detalle (comparación pareada, grupos) está en `analisis.json`; el de D3 + SFT + SigLIP y el diagnóstico del proyector (`mm.diagnosticar_proyector`), en `analisis_d3.json`.

### Proyector alineado antes del SFT

`latentr3_mm_alineado.ipynb`. JSON en `resultados/multimodal/Toys_and_Games/latentr3_mm_alineado/`.

**Alineación** (sección *C1 y C2: ¿funcionó la alineación?*, celda 11; `alineacion.json`): funciona. En los 567 ítems de alineación-valid, la pérdida del título por token es 3,233 con la imagen del ítem, 4,022 con la de otro ítem y 6,534 sin imagen. La imagen propia gana en el 94,9 % de los ítems. En la recuperación de 200 × 200 títulos por PMI (información mutua puntual), el título correcto queda entre los 10 primeros en el 50,5 % de los casos (azar: 5 %). El proyector tiene 59 valores singulares sobre el borde de una matriz aleatoria.

**SFT con el proyector alineado** (celda 15): mejor loss de `valid` 0,5747 (época 2), frente a 0,5729 del SFT + SigLIP sin alinear. Con una semilla, la diferencia no permite concluir nada.

**¿Usa las imágenes en `valid`?** No. Diferencia en la pérdida de `valid` (secciones *C3b: imágenes barajadas…*, celda 13, y *C3 y C5 en `valid`…*, celda 17):

| Prueba | SFT alineado | Sin alinear |
|---|---|---|
| Quitar las imágenes (C3) | +0,0001, IC95 incluye 0 | −0,00004, IC95 incluye 0 |
| Barajar las imágenes (C3b) | +0,00002, IC95 incluye 0 | −0,00004, IC95 incluye 0 |
| Imágenes solo en el token latente o solo en la vía directa (C5) | sin efecto | sin efecto |

**¿Por qué?** Prueba de lectura de la imagen tras el SFT (sección *C1 con los pesos del SFT…*, celda 19; `c1_sft.json`):

| Modelo | Pérdida: imagen propia / de otro ítem | Recuperación top-10 (PMI) | ¿Lee la imagen? |
|---|---|---|---|
| Qwen base + proyector alineado | 3,233 / 4,022 | 50,5 % | sí |
| Qwen base + proyector del SFT | 3,234 / 3,993 | 48,0 % | sí |
| LLM y proyector del SFT | 1,684 / 1,685 | 5,0 % (azar) | no |
| SFT sin alinear (control) | 1,394 / 1,395 | 5,5 % | no |

El proyector del SFT sigue funcionando con Qwen base, pero el LLM después del SFT ya no distingue la imagen de un ítem de la de otro: el SFT le quitó la capacidad de leer la imagen. Nuestra lectura, sin medirla: en el SFT nada obliga a conservarla, porque el título de cada ítem ya está en el prompt justo antes de su imagen. Para que el modelo use las imágenes haría falta presión durante el SFT, por ejemplo quitar el título de una parte de los ítems del historial.

**Test** (sección *C3 en test, C4 y diagnóstico*, celda 26; `analisis.json`):

| Modelo | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|
| SFT alineado | 0.0795 | 0.1061 | 0.0587 | 0.0673 |
| SFT alineado, sin imágenes | 0.0800 | 0.1066 | 0.0589 | 0.0675 |
| SFT + SigLIP sin alinear | 0.0797 | 0.1075 | 0.0584 | 0.0674 |
| only SFT (texto) | 0.0760 | 0.1067 | 0.0561 | 0.0660 |

Comparación pareada (McNemar exacto y bootstrap de NDCG):

| Comparación (A → B) | HR@10 gana / pierde (p) | Dif. NDCG@10 (IC95) |
|---|---|---|
| sin imágenes → SFT alineado (C3 en test) | 10 / 13 (0.6776) | −0.00018 (−0.00083; +0.00043) |
| only SFT de texto → SFT alineado (C4) | 99 / 103 (0.8329) | +0.00123 (−0.00111; +0.00361) |
| SFT + SigLIP sin alinear → SFT alineado (C4) | 91 / 100 (0.5628) | −0.00012 (−0.00224; +0.00217) |
| only SFT de texto → SFT alineado, sin imágenes | 98 / 99 (1.0) | +0.00141 (−0.00084; +0.00383) |

- **La prueba de si el modelo usa las imágenes (C3) no pasa en test:** la ablación sin imágenes da lo mismo (23 filas distintas en HR@10).
- **SFT alineado ≈ sin alinear ≈ only SFT de texto** en HR@10. Frente al only SFT, el NDCG@5 sube +0,00256 (IC95 +0,00022; +0,00501), pero la ablación sin imágenes tiene la misma ventaja: no viene de lo visual.
- **La alineación no cambió el resultado en test** respecto del SFT sin alinear: ninguna diferencia es significativa.
- **El proyector sigue alineado después del SFT** (C2 después del SFT pasa): 59 valores singulares sobre el borde de Marchenko-Pastur.

### El proyector antes y después del SFT

[`proyector_tras_sft.ipynb`](proyector_tras_sft.ipynb), sección *Lectura* (celda 12):

- El proyector cambió solo un 3 % en el SFT (distancia relativa 0,0297, celda 6) y sigue alineado: el coseno entre la proyección de cada imagen antes y después del SFT es 0,9999 en promedio (celda 9).
- El vector de imagen tiene una norma media de 10,86, unas 10 veces la de un embedding de texto (1,032; celdas 9 y 11). La parte propia de cada imagen, lo que la distingue de las demás, es unas 2,7 veces la norma de un embedding de texto.
- Así, la señal visual llega a la entrada del LLM, y es el LLM del SFT el que no la usa.

## Desviaciones que afectan la lectura de los resultados

- **Una sola semilla** en todo, sin prueba de significancia en SASRec + SigLIP.
- **Solo Toys** tiene embeddings, SASRec + SigLIP y LatentR3 multimodal; los otros 3 datasets solo tienen cobertura.
- **"Solo id" se vuelve a entrenar solo con la combinación ganadora local**, no con la grilla completa.
- **La cobertura vale para su fecha** (2026-11-25): los enlaces de Amazon se caen con el tiempo. Además solo lee las cabeceras; la descarga verifica con PIL que el archivo sea una imagen.
- **El prompt multimodal tiene ~11–15 tokens más por fila** que el de texto. La ablación sin imágenes separa ese efecto del de las imágenes.
- **Las pruebas con imágenes barajadas y la de lectura de la imagen tras el SFT se agregaron después de ver los primeros resultados;** no estaban fijadas antes de correr.
- **El RL multimodal no se corrió,** ni las variantes de una sola pasada en test.
- **Las imágenes no se versionan;** el manifiesto (URL + sha256) permite verificar una nueva descarga, pero no garantiza volver a obtenerla.

## Adaptaciones respecto de la fuente

- **`EmbItemMM`** (`sasrec_mm.py`) reemplaza `modelo.item_emb` después de crear el modelo con `sasrec_baseline.nuevo_modelo`. Se comporta como `nn.Embedding` (llamada con índices, `weight` y `embedding_dim`), así que `log2feats` y `forward` del port, y `perdida_bce` y `puntajes` del baseline, funcionan sin cambios. La fila 0 (padding) vale siempre cero.
- **`sasrec_baseline.entrenar` y `correr_combinacion`** aceptan `crear_modelo` (por defecto, el modelo de siempre) y `con_recs`. Con los valores por defecto, las métricas son idénticas bit a bit (comprobado en CPU con Toys, BCE, lr 1e-3, wd 1e-5, 2 épocas; sin output guardado).
- **`../latentr3/latentr3.py`:** `entrenar_sft`, `evaluar_categoria` y `entrenar_rl` aceptan funciones alternativas para el tokenizer, el dataset, el modelo, el congelamiento y la clase del trainer. `generar` pasa `item_ids` a `generate` si los encodings los traen. Con los valores por defecto, el comportamiento no cambia: las pruebas de LatentRATT en un modelo diminuto y del congelamiento del LLM en el RL (V5 y V6 de `latentr3.ipynb`) dan lo mismo (sin output guardado).
- **Para la alineación**, `alineacion_mm.py` usa argumentos nuevos con un valor por defecto que no cambia el comportamiento: `archivos` en `lr3.entrenar_sft`, `clase` en `mm.modelo_base_mm`, `crear_modelo` en `mm.entrenar_sft`, `dispositivo` en `mm.cargar_modelo_mm`, el atributo `imagenes_pasada` de `LatentModelMM` y `con_imagenes` en `embeddings_con_imagenes`.

## Verificaciones

**`latentr3_mm.ipynb`, sección *Verificaciones sin GPU* (celda 5), solo CPU:**

| Prueba | Qué comprueba | Corrida guardada |
|---|---|---|
| Marcador de imagen (VM1) | `<|image_pad|>` = 151655, un solo token; `<|Thought|>` = 151665, el último; ningún título contiene un token especial; ningún prefijo del trie usa 151655 | pasa; 6299 títulos, 69615 prefijos |
| Prompt multimodal igual al de texto (VM2) | En 200 filas por split, sin los marcadores, el prompt es el de `LatentRDataset` y el de `D3Dataset`; marcadores = ítems del historial | pasa; 11.015–15.500 tokens extra por fila |
| Equivalencia con el modelo de texto (VM3) | Con el embedding del propio marcador en lugar de la imagen, los logits son los de `LatentModel`; el gradiente llega al proyector y a `sin_imagen` | dif. máx. 0.0 |
| `item_ids` en la generación y al guardar (VM4) | `generate` con 3 beams recibe `item_ids` una sola vez, con forma [B·3, 10]; guardar y cargar el modelo | forma (6, 10); dif. de logits 2.384185791015625e-07 |
| `item_ids` y congelamiento en el RL (VM6) | El trainer del RL pasa los `item_ids` de cada grupo (8 filas iguales); tras un paso solo cambia `attention.*` | pasa; 6 tensores de `attention` |

**`latentr3_mm.ipynb`, sección *Prueba rápida* (celda 7):** pasa. El SFT con 1024 filas corrió, así que el collator convierte `item_ids` en tensor. Las tres evaluaciones de 100 filas (SFT + SigLIP, la misma sin imágenes y tras 2 pasos de RL) dan 0 títulos fuera del catálogo y coinciden con `calc.py`. El RL solo cambió los 6 tensores de LatentRATT; los otros 343 quedaron iguales, incluidos el proyector, `sin_imagen` y los buffers. Las métricas de la prueba (HR@10 de 0,02–0,03) no dicen nada: son 8 pasos de entrenamiento.

| Medido en la celda 7 | Valor | Referencia de texto |
|---|---|---|
| SFT, s por paso (mediana) | 19,665309 | 19,366606 en `latentr3.ipynb`, sección *Prueba rápida* (celda 16) |
| SFT, memoria máx. asignada / reservada | 9,017417 / 13,705078 GB | — |
| `valid`, s por fila | 0,023859 | 0,0221203125 |
| Evaluación, s por fila (lotes de 12): normal / sin imágenes / RL | 0,402 / 0,383 / 0,387 | — |
| Evaluación, memoria máx. | 8,87 GB | — |
| RL, s por paso (mediana de 2 pasos) / memoria máx. | 16,117339 / 9,084062 GB | 9,7963 s |

**`latentr3_mm_alineado.ipynb`, sección *Verificaciones sin GPU* (celda 5), solo CPU:**

- **Datos de la alineación (VA1):** los de arriba, y la pérdida cubre solo el título.
- **Modelo de la alineación (VA2):** solo el proyector recibe gradiente.
- **Copia del proyector (VA3):** el proyector alineado llega intacto al SFT; los otros 36 tensores no cambian.
- **Cálculo de la lectura de la imagen y pérdida de `valid` (VA4 y VA5):** las pérdidas de C1 y C3 coinciden con la del modelo.
- **Ablación por pasadas (VA6):** las variantes de C5 cambian solo la pasada indicada.
- **Regresión:** las pruebas de `latentr3_mm.ipynb` (VM1–VM4, VM6) y de `latentr3.ipynb` (V5, V6) dan lo mismo que antes de agregar la alineación.

La **carga del SFT para la prueba de lectura tras el SFT (VA8)** corre al inicio de la celda 19: un checkpoint del SFT carga en el modelo de una sola pasada sin perder tensores y da los mismos logits (diferencia 4,8e-7); copiar el proyector del SFT a un modelo base no toca ningún otro tensor.

## Costos medidos

Equipo local: RX 9070 XT (16 GB). Colab: T4.

| Etapa | Memoria GPU | Tiempo | Fuente |
|---|---|---|---|
| `extraer_items.py`, 4 datasets | no usa (282 MB de RAM, 1 núcleo) | 34 s | medido con `/usr/bin/time -v` (sin output guardado) |
| SASRec + SigLIP, 2 épocas en CPU (1 hilo, features aleatorias) | no usa | 15,8 s | sin output guardado |
| Embeddings SigLIP en la T4 | pico 4,483 GiB | 1450,2 s | `resultados/colab/multimodal/etapas.json` |
| SASRec + SigLIP en la T4 (28 combinaciones) | 0,008 GiB registrado | 7429,5 s | `etapas.json` |
| Cobertura y descarga | no usa | sin medición de la corrida completa (`etapas.json` registra ≤ 47 s por etapa, que parecen retomas) | `etapas.json` |
| LatentR3-SFT + SigLIP, SFT | 9,053813 GB asignados (14,58984375 reservados) | 24399 s (6,78 h), 1263 pasos, 18,94 s por paso | `latentr3_mm.ipynb` celda 9; `entrenamiento.json` |
| LatentR3-SFT + SigLIP, evaluaciones normal / sin imágenes | 9,64 GB | 2505 / 2517 s | celdas 11 y 12; `registro.json` |
| D3 + SFT + SigLIP | 9,56 GB | 2527,8 s | celda 16; `predicciones/test_d3/registro.json` |
| Alineación del proyector | 8,350231 GB asignados (13,009766 reservados) | 470,4 s (7,8 min), 468 pasos, 0,862 s por paso | `latentr3_mm_alineado.ipynb` celda 9 |
| SFT con el proyector alineado | 9,052938 GB asignados (14,613281 reservados) | 23708,7 s (6,59 h), 1263 pasos, 18,620 s por paso | celda 15; `entrenamiento.json` |
| Pruebas en `valid` (C3 y C5; C1 con los pesos del SFT) | no registrada | ~26 min; ~6–7 min | aproximado por marcas de tiempo |
| Evaluaciones del SFT alineado, normal / sin imágenes | 9,56 GB | 2572,6 / 2562,2 s | celdas 21 y 22; `registro.json` |

## Problemas conocidos

| Problema | Solución o estado | Efecto en los resultados |
|---|---|---|
| La alineación completa con micro-batch 32 se quedó sin memoria en el backward (12,03 GB asignados, faltaron 1,59 GB); la prueba rápida había llegado a 11,709471 GB asignados | Micro-batch 16 con acumulación 8 (el mismo batch de 128) | Ninguno: mismo gradiente salvo redondeo |
| Avisos `HIPCachingAllocator ... memory allocation failed with OOM` (falta de memoria del asignador de HIP) en el SFT, las evaluaciones y las pruebas de lectura de la imagen | Sin acción: el asignador libera su caché y reintenta | Ninguno observado: las celdas terminan |
| `multimodal.ipynb` no tiene outputs guardados (corrió en Colab) | Los resultados están importados en `resultados/multimodal/` | Las cifras de SASRec + SigLIP salen de los JSON, no de un output |
