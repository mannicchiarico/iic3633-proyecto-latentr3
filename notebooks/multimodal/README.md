# Multimodal (`multimodal.ipynb`)

Primer paso de la versión multimodal del proyecto: medir qué ítems tienen imagen, representar las imágenes de Toys con un codificador visual preentrenado y comparar un baseline secuencial con y sin esas features. Es la base sobre la que se mediría el aporte de las imágenes a LatentR3.

**Estado:** `multimodal.ipynb` corrido en Colab por el compañero M (2026-11-25; resultados importados a `resultados/multimodal/` el 2026-11-27; la copia versionada del notebook no guarda los outputs de Colab, ver [Celdas sin output](../README.md#celdas-sin-output)). Corre en Colab ([`../../colab/README.md`](../../colab/README.md)) o en local. **LatentR3-SFT + SigLIP** (`latentr3_mm.ipynb`, al final de este README): SFT, evaluación y ablación sin imágenes corridos en la GPU el 2026-11-28. El modelo no usa las imágenes (ver [Resultados](#resultados-1)). El RL multimodal no se corrió. **Alineación del proyector** (`latentr3_mm_alineado.ipynb`, al final): corrida el 2026-11-28 hasta las pruebas en `valid`. La alineación funciona, pero el modelo del SFT tampoco usa las imágenes; faltan las evaluaciones en test.

## Fuente y versión

- **Imágenes:** campos `imageURLHighRes` e `imageURL` de la metadata de Amazon Reviews 2018 (`raw/meta_<categoría>.json.gz`, descargada por `../datos.ipynb`). sha256 de cada archivo en `items/fuente.json`.
- **Codificador:** SigLIP `google/siglip-so400m-patch14-384` (Zhai et al., ICCV 2023), en fp32, con `transformers==4.51.3`. La revisión de Hugging Face que se usó queda en `manifiesto_embeddings.json`. El tokenizer necesita `sentencepiece`.
- **Baseline:** SASRec del port de pmixer ([SASRec.pytorch](https://github.com/pmixer/SASRec.pytorch), commit `9f6a02b`, sin modificar; sha256 verificado por `../sasrec/sasrec_baseline.py`), con el protocolo común de `../baseline_comun.py`.

## Datos

`extraer_items.py` (se corre una vez en local, donde está `raw/`) escribe `items/<categoría>.csv` con `item_id`, `asin`, título y las listas de URLs. El cruce asin → id sale de los CSV de `train`, `valid` y `test` (`item_asin`/`item_id`, `item_asins`/`history_item_id`) y cubre todos los ids de `info/`. Si un asin aparece repetido en la metadata, queda la última línea, como hace `gao()` con los títulos.

Ítems con al menos una URL de imagen en la metadata (2026-11-24; `items/fuente.json`):

| Dataset | Ítems | Con URL | Sin URL | Líneas de metadata | asin repetidos |
|---|---|---|---|---|---|
| CDs | 5841 | 2991 (51,2 %) | 2850 (48,8 %) | 516 914 | 755 |
| Instruments | 5030 | 3926 (78,1 %) | 1104 (21,9 %) | 120 310 | 819 |
| Toys | 6299 | 5698 (90,5 %) | 601 (9,5 %) | 633 883 | 137 |
| Games | 5308 | 4781 (90,1 %) | 527 (9,9 %) | 84 819 | 539 |

En los 4 datasets, los ítems con `imageURLHighRes` son exactamente los que tienen `imageURL`. Que la URL exista no significa que responda: eso lo mide el paso de cobertura, con fecha.

## Configuración

| Paso | Valor | Fuente |
|---|---|---|
| URL elegida | La primera de `imageURLHighRes`; si no hay, la primera de `imageURL` (el campo queda registrado) | decisión del proyecto |
| Cobertura | GET con cabecera de navegador genérica, 16 hilos, timeout de 10 s, 2 reintentos ante errores 5xx o de red. "Responde con imagen" = estado 200 y `Content-Type` `image/*`; solo se leen las cabeceras | decisión del proyecto |
| Descarga | La misma URL; la imagen se guarda solo si PIL la abre; manifiesto con sha256, tamaño y dimensiones | decisión del proyecto |
| Embeddings | Imagen: `get_image_features` sobre la imagen en RGB (las PNG con transparencia o en paleta pasan a RGB). Título: `get_text_features` con `padding="max_length"` y 64 tokens, como se entrenó SigLIP. Ambos normalizados a norma 1; 1152 dimensiones; fp32 | decisión del usuario (SigLIP so400m-384, 2026-11-24); uso del procesador según la ficha del modelo |
| Ítems sin imagen | Embedding de imagen en cero y `tiene_imagen = False` | decisión del proyecto |
| Representación de un ítem en SASRec | `e(i) = id(i) + W·f(i)`, con `f(i)` el embedding SigLIP congelado y `W` una proyección lineal 1152→50 entrenable (inicialización xavier, como el resto del port) | decisión del usuario (SASRec + features SigLIP, 2026-11-24) |
| Variantes | **id + imagen** (los ítems sin imagen suman un vector aprendido); **id + imagen (título de respaldo)** (sin imagen: embedding del título); **id + título** (control: separa el aporte de la imagen del de la proyección extra); **solo id** (SASRec de siempre, combinación ganadora lr 1e-4, wd 1e-6, vuelto a entrenar en la misma GPU) | decisión del proyecto |
| Entrenamiento | BCE (paper) con 1 negativo uniforme, Adam (0,9, 0,98), batch 128, d = 50, 2 bloques, dropout 0,5, ≤ 200 épocas, paciencia 10 por NDCG@10 por id en `valid`; grilla lr {1e-2, 1e-3, 1e-4} × wd {1e-4, 1e-5, 1e-6} por variante (28 combinaciones en total); semilla 42 | protocolo común (`../README.md`, D1–D17) |
| Métricas | HR y NDCG @5 y @10 por id y por título sobre todo el catálogo (`evaluar`), y separadas por popularidad del objetivo: ≤ 5 interacciones en `train` frente al resto | protocolo común; separación: decisión del proyecto |
| Interacciones en `train` | Usuarios distintos que tienen el ítem en algún historial u objetivo de `train` | decisión del proyecto |

## Adaptaciones respecto de la fuente

- `EmbItemMM` (`sasrec_mm.py`) reemplaza `modelo.item_emb` después de crear el modelo con `sasrec_baseline.nuevo_modelo`. Se comporta como `nn.Embedding` (llamada con índices, `weight` y `embedding_dim`), así que `log2feats` y `forward` del port, y `perdida_bce` y `puntajes` del baseline, funcionan sin cambios. La fila 0 (padding) vale siempre cero.
- `sasrec_baseline.entrenar` y `correr_combinacion` aceptan `crear_modelo` (por defecto el modelo de siempre) y `con_recs`. Con los valores por defecto, las métricas son idénticas bit a bit a las de antes del cambio (comprobado en CPU con Toys, BCE, lr 1e-3, wd 1e-5, 2 épocas, 2026-11-24).

## Limitaciones

- La cobertura vale para la fecha de la revisión: los enlaces de Amazon se caen con el tiempo.
- La cobertura solo lee las cabeceras: un archivo que dice ser imagen pero no lo es cuenta como "responde"; la descarga lo detecta con PIL.
- Solo Toys tiene embeddings y SASRec + SigLIP (decisión del usuario: cobertura en los 4 datasets, embeddings en Toys).
- "Solo id" se vuelve a entrenar solo con la combinación ganadora de la corrida local, no con la grilla completa.
- Las imágenes no se versionan; el manifiesto (URL + sha256) permite verificar una nueva descarga, pero no garantiza volver a obtenerla.

## Cómo correrlo

- **Colab (compañero M):** ver [`../../colab/README.md`](../../colab/README.md). Primera sesión con `PRUEBA = True` (100 ítems por paso, 1 combinación de 2 épocas, carpetas `*_prueba`); después, `PRUEBA = False`.
- **Local:** desde `notebooks/multimodal/`, con `.venv-rocm` o `.venv-cuda` más `sentencepiece` (`pip install sentencepiece`), `SASRec.pytorch/` en la raíz (ver el README de la raíz) y acceso a internet para la cobertura, la descarga y bajar SigLIP. Escribe en `checkpoints/multimodal/` (ignorado por git).
- **Retomar:** volver a correr todo. Cada paso se salta lo ya hecho: ítems revisados o descargados (CSV), embeddings (`siglip.npz`, verificado contra su manifiesto) y combinaciones de SASRec (un JSON por combinación).

Archivos que escribe, en `checkpoints/multimodal/` (Colab: `MyDrive/IIC3633/checkpoints/multimodal/`):
- `cobertura/cobertura_<categoría>.csv` (un ítem por fila: campo, URL, estado, tipo, bytes, error, fecha) y `cobertura/resumen.json`;
- `Toys_and_Games/manifiesto_imagenes.csv`, `imagenes.zip` (solo Colab), `siglip.npz` (`imagen`, `tiene_imagen`, `titulo`) y `manifiesto_embeddings.json`;
- `Toys_and_Games/sasrec_mm/<variante>__lr<lr>_wd<wd>.json` (una combinación) y `Toys_and_Games/sasrec_mm.json` (la mejor de cada variante, con popularidad).

## Costos

| Paso | Medido o estimado |
|---|---|
| `extraer_items.py`, 4 datasets | Medido en local: 34 s, 282 MB de RAM, 1 núcleo (2026-11-24) |
| SASRec + SigLIP, 2 épocas en CPU (1 hilo) | Medido en local: 15,8 s (prueba con features aleatorias, 2026-11-24) |
| Cobertura, descarga, embeddings y grilla en una T4 | Sin medir; estimaciones en `../../colab/README.md` |

## Resultados

Sin resultados propios: el notebook no se ha corrido. La referencia es el SASRec BCE (paper) de Toys de la corrida local (`../sasrec/baseline_sasrec.ipynb`, celda 25): HR@5 / HR@10 / NDCG@5 / NDCG@10 por id 0.0561 / 0.0772 / 0.0364 / 0.0432; por título 0.0564 / 0.0773 / 0.0368 / 0.0435 (lr 1e-4, wd 1e-6, época 138).

## Dónde quedan los resultados

Copias versionadas (las importa `colab/importar_resultados.py`): `resultados/multimodal/cobertura/` y `resultados/multimodal/Toys_and_Games/` (manifiestos y resultados de SASRec + SigLIP). No se versionan las imágenes, `imagenes.zip` ni `siglip.npz`.

## LatentR3-SFT + SigLIP (`latentr3_mm.ipynb`)

Extensión propia: no es parte del paper y se reporta aparte de la replicación. Es LatentR3 con una imagen por ítem del historial, en Toys. Es el mismo SFT y la misma evaluación de [`../latentr3/latentr3.ipynb`](../latentr3/README.md); el RL es opcional. El código está en `latentr3_mm.py`, que reutiliza `../latentr3/latentr3.py`.

### Método

- **Prompt:** el de LatentR3, con el marcador `<|image_pad|>` después de cada título del historial: `"título 1" <|image_pad|>, "título 2" <|image_pad|>, ...`.
- **Por qué ese token:** `<|image_pad|>` ya existe en el vocabulario de Qwen2.5 (id 151655; viene de Qwen2-VL y el modelo de texto no lo usa). No se agrega un token nuevo, porque el código de los autores reconoce el token latente como el último del vocabulario (`autores/model.py`, `generate_embs`; `LogitProcesser.py`, `get_prefix_data`).
- **Imágenes:** el embedding de cada marcador se reemplaza por `proyector(SigLIP(imagen))`, con un proyector lineal de 1152 a 1536. Los ítems sin imagen (9,5 % de Toys) usan un vector aprendido `sin_imagen`, compartido, así que lo único propio de cada ítem que entra por esos tokens es visual. Los embeddings son los de `siglip.npz`, congelados; sus filas coinciden con `item_id`.
- **Las dos pasadas:** el reemplazo se hace en las dos pasadas del modelo, así que LatentRATT calcula el token latente viendo las imágenes. Es el mismo mecanismo que los autores usan para `<|Thought|>` (sobrescribir la fila de un marcador) y el que usa Qwen2-VL con `<|image_pad|>` (`masked_scatter` en `transformers/models/qwen2_vl/modeling_qwen2_vl.py`).
- **Entrenamiento:** el SFT de LatentR3 sin cambios (lr 3e-4, batch 128, hasta 3 épocas, paciencia 1, F3, bf16), con el proyector y `sin_imagen` entrenados junto con el modelo.
- **Evaluación:** 10 beams restringidos por el trie, `length_penalty` 1,0, lotes de 12.
- **Ablación:** se evalúa también con todas las imágenes reemplazadas por `sin_imagen`, para saber si el modelo usa las imágenes.
- **RL (opcional, `CORRER_RL`):** el de LatentR3 con lr 1e-5; solo entrena LatentRATT y deja congelados el proyector y `sin_imagen`.

Inspiración (decisiones del proyecto del 2026-11-28):
- el token del ítem junto a su título viene del "hybrid prompt" de LLaRA ([arXiv 2312.02445](https://arxiv.org/abs/2312.02445));
- el proyector lineal, de LLaVA ([arXiv 2304.08485](https://arxiv.org/abs/2304.08485)). LLaVA-1.5 ([arXiv 2310.03744](https://arxiv.org/abs/2310.03744)) y Honeybee ([arXiv 2312.06742](https://arxiv.org/abs/2312.06742)) reportan que un MLP mejora poco;
- un token por imagen desde el embedding global, de ClipCap ([arXiv 2111.09734](https://arxiv.org/abs/2111.09734));
- la ablación, de NoteLLM-2 ([arXiv 2405.16789](https://arxiv.org/abs/2405.16789)), que reporta que los modelos multimodales ajustados de punta a punta tienden a ignorar lo visual.

### Cambios en `../latentr3/latentr3.py`

`entrenar_sft`, `evaluar_categoria` y `entrenar_rl` aceptan funciones alternativas para el tokenizer, el dataset, el modelo, el congelamiento y la clase del trainer. `generar` pasa `item_ids` a `generate` si los encodings los traen. Con los valores por defecto, el comportamiento es el de siempre: V5 y V6 dan lo mismo que antes (medido fuera del notebook el 2026-11-28, sin output guardado).

### Verificaciones (celda 5, solo CPU)

Medidas fuera del notebook el 2026-11-28, en CPU (sin output guardado; la celda 5 las repite):

| | Qué comprueba | Resultado |
|---|---|---|
| VM1 | `<|image_pad|>` = 151655, un solo token; `<|Thought|>` = 151665, el último; ningún título contiene un token especial; ningún prefijo del trie usa 151655 | pasa |
| VM2 | En 200 filas por split, sin los marcadores, el prompt es el de `LatentRDataset` y el de `D3Dataset`; marcadores = ítems del historial | pasa; ~11–15 tokens extra por fila |
| VM3 | Con el embedding del propio marcador en lugar de la imagen, los logits son los de `LatentModel`; el gradiente llega al proyector y a `sin_imagen` | dif. máx. 0.0 |
| VM4 | `generate` con 3 beams recibe `item_ids` una sola vez, con forma [B·3, 10]; guardar y cargar el modelo | forma (6, 10); dif. de logits 2,4e-7 |
| VM6 | El trainer del RL pasa los `item_ids` de cada grupo (8 filas iguales) en `_puntuar_grupo` y `compute_loss`; tras un paso solo cambia `attention.*` | pasa |

**VM5, prueba rápida en la GPU (celda 7, 2026-11-28/29):** pasa. El SFT con 1024 filas corrió, así que el collator convierte `item_ids` en tensor. Las tres evaluaciones de 100 filas (SFT + SigLIP, la misma sin imágenes y tras 2 pasos de RL) dan 0 títulos fuera del catálogo y coinciden con `calc.py`. El RL solo cambió los 6 tensores de LatentRATT; los otros 343 quedaron iguales, incluidos el proyector, `sin_imagen` y los buffers. Las métricas de la prueba (HR@10 de 0,02–0,03) no dicen nada: son 8 pasos de entrenamiento.

| Medido en la celda 7 | Valor | Referencia de texto |
|---|---|---|
| SFT, s por paso (mediana) | 19,665309 | 19,366606 en la prueba rápida de `latentr3.ipynb` (celda 16) |
| SFT, memoria máx. asignada / reservada | 9,017417 / 13,705078 GB | — |
| `valid`, s por fila | 0,023859 | 0,0221203125 |
| Evaluación, s por fila (lotes de 12): normal / sin imágenes / RL | 0,402 / 0,383 / 0,387 | — |
| Evaluación, memoria máx. | 8,87 GB | — |
| RL, s por paso (mediana de 2 pasos) / memoria máx. | 16,117339 / 9,084062 GB | 9,7963 s en la prueba rápida de texto |

Largos de los splits completos con los marcadores (medidos fuera del notebook): media / p99 / máximo de 167,33 / 311 / 396 tokens en `train` (sin marcadores, la media es 155,92), 180,38 / 316 / 363 en `valid` y 175,45 / 299 / 370 en `test`. Ninguna fila llega a 512 (`CUTOFF_LEN`). Si alguna llegara, el dataset falla en vez de truncar.

### Cómo correrlo

1. Entorno `.venv-rocm` o `.venv-cuda`. Directorio de trabajo: `notebooks/multimodal/`. Hacen falta `checkpoints/multimodal/Toys_and_Games/siglip.npz` (se verifica su sha256), `repo_latentr3/` en el commit `c558b44` y Qwen2.5-1.5B en la caché de Hugging Face.
2. Correr las celdas 2–3 (entorno) y 5 (verificaciones, segundos).
3. Celda 7 (opcional): prueba rápida con 1024 filas, evaluación de 100 filas normal y sin imágenes, y 2 pasos de RL; ya corrida (VM5). Escribe en `checkpoints/latentr3_mm/Toys_and_Games/_prueba/` y lo borra al final.
4. Celda 9: SFT, 6,78 h medidas (24399 s; 18,94 s por paso). GPU 9,05 GB asignados (14,59 reservados); RAM ~11 GB.
5. Celdas 11 y 12: evaluación normal y ablación, 2505 y 2517 s medidos (~0,37 s por fila), 9,64 GB.
6. Celda 14: métricas verificadas con `calc.py`, comparación pareada con el only SFT de texto, BIGRec y D3, y grupos por popularidad y por imagen en el historial. También copia los resultados a `resultados/`.
7. Celda 16: diagnóstico del proyector (~1 s en CPU) y evaluación de D3 + SFT + SigLIP (el mismo modelo con `length_penalty` 0), ~42 min y ~9,6 GB de GPU (estimado con las celdas 11 y 12). Solo necesita las celdas 2–3. Escribe `sft/predicciones/test_d3/` y `analisis_d3.json`.
8. Celda 18 (opcional): RL con `CORRER_RL = True`, ~7,5–11 h más ~1,5 h de evaluación (estimado e incierto: solo se midieron 2 pasos). El extremo bajo es 1684 pasos × 16,1 s; el alto escala las 6,77 h del RL de texto por la razón entre las pruebas rápidas (16,1 frente a 9,8 s por paso).

Retomar: volver a correr la celda. El SFT y el RL continúan desde su último checkpoint, y las evaluaciones se saltan las partes ya escritas.

### Resultados

Test de Toys (6738 filas, 0 títulos fuera del catálogo), celda 14. "Sin imágenes" es el mismo modelo con todas las imágenes reemplazadas por `sin_imagen`.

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
- **No supera a D3,** que gana de forma significativa (HR@10: 164 filas a favor y 111 en contra, p = 0,0017). Esa ventaja viene de la decodificación de D3 (`length_penalty` 0), no del modelo: con la misma decodificación (D3 + SFT + SigLIP, celda 16), el modelo multimodal queda igual que D3 (HR@10 109 / 119 filas, p = 0,55) y que D3 + LatentR3 de texto (105 / 107, p = 0,95). Tampoco le gana a D3 en las filas con todo el historial con imagen (HR@10 0,1198 frente a 0,1233).
- **Por qué el modelo ignora las imágenes:** el proyector quedó con pesos estadísticamente iguales a los de su inicialización aleatoria. Su std es 0,02005, la curtosis es la de una gaussiana y los valores singulares quedan dentro del rango de una matriz aleatoria. El bias sí se movió, así que recibió gradiente, pero muy poco. Las imágenes entran como una proyección al azar de SigLIP, y el modelo usa los títulos.

El detalle (pareado, grupos) está en `analisis.json`; el de D3 + SFT + SigLIP y el diagnóstico del proyector (`mm.diagnosticar_proyector`), en `analisis_d3.json`.

### Dónde quedan los resultados

- **Local (no versionado):** `checkpoints/latentr3_mm/Toys_and_Games/`, con `sft/modelo/`, `sft/entrenamiento.json`, `sft/predicciones/test/`, `sft/predicciones/test_sin_imagenes/` y `sft/predicciones/test_d3/` (y, si se corre el RL, `rl_1e-5/`).
- **Versionado** (lo copian las celdas 14 y 16): `resultados/multimodal/Toys_and_Games/latentr3_mm/`, con `entrenamiento.json`, `predicciones/{test,test_sin_imagenes,test_d3}/` (`final_result.json` y `registro.json`), `analisis.json` y `analisis_d3.json`.

## Alineación del proyector (`latentr3_mm_alineado.ipynb`)

En `latentr3_mm.ipynb` el proyector quedó con pesos aleatorios y el modelo no usa las imágenes. Este notebook agrega una etapa antes del SFT, como la etapa 1 de LLaVA: con el LLM congelado, se entrena solo el proyector para que el LLM escriba el título de un ítem a partir de su imagen. Después va el mismo SFT, sin cambios, con el proyector inicializado desde esa etapa. Es una extensión propia, no es parte del paper.

**Estado:** corrido el 2026-11-28 hasta las pruebas en `valid` (ver [Resultados](#resultados-2)). Faltan las evaluaciones en test y el análisis final.

### Método

- **Datos:** los 5669 ítems con imagen que aparecen en `train`, en el historial o como objetivo. Se dividen por ítem en 5102 para entrenar y 567 para validar, con semilla 42. No se usan interacciones ni los 29 ítems con imagen que solo aparecen en `valid` o `test`.
- **Tarea:** `Here is a photo of one of the toys and games: <|image_pad|>\nIts title is: ` → `"título"\n` + EOS, con la pérdida solo sobre el título.
- **Qué se entrena:** solo el proyector lineal (1152 → 1536; 1,77 M parámetros). Qwen2.5-1.5B base queda congelado, sin token latente ni LatentRATT. `sin_imagen` se sigue aprendiendo en el SFT.
- **Hiperparámetros:** los de la etapa 1 de LLaVA (lr 2e-3, batch 128, coseno, warmup 3 %, wd 0), con hasta 20 épocas y parada temprana por época, porque hay ~5100 pares en vez de 595K.
- **SFT y evaluación:** los de `latentr3_mm.ipynb`, sin cambios.

**Fuentes:**
- LLaVA, §4.2 y App. C: https://arxiv.org/abs/2304.08485
- LLaVA-1.5, Tabla 9: https://arxiv.org/abs/2310.03744
- LLaRA, §4.3 y Tabla 3: https://arxiv.org/abs/2312.02445
- CoLLM, §4.2 y Tabla 5: https://arxiv.org/abs/2310.19488

Las decisiones, las cifras y las alternativas descartadas están en `docs/context/multimodal.md` §7.

### Cómo saber si funcionó (fijado antes de correr)

- **C1:** en los 567 ítems de validación, el título se predice mejor con su imagen que con la de otro ítem y que sin imagen, con IC95 pareado sobre 0. Además se mide una recuperación de 200 × 200 títulos. Se mide también para el proyector aleatorio, como control.
- **C2:** el proyector tiene valores singulares fuera del rango de una matriz aleatoria (`diagnosticar_proyector`).
- **C3:** después del SFT, quitar las imágenes empeora la pérdida de `valid` y las métricas de test (McNemar p < 0,05 en HR@10, o IC95 de NDCG@10 sobre 0).
- **C4:** la mejora frente al texto y frente al SFT + SigLIP sin alinear solo se reporta.
- **C5:** ¿la información visual pasa por el **token latente**? La imagen llega a la respuesta por dos vías: a través del latente (la pasada 1 calcula el latente con LatentRATT) y directamente (la pasada 2 atiende a los tokens de imagen). C5 quita las imágenes de una sola pasada y mide la pérdida de `valid`:
  - C5a: con imágenes solo en la pasada 1, la pérdida baja frente a no tener imágenes;
  - C5b: si el latente no ve las imágenes, la pérdida sube frente a lo normal.
  - Se mide también en el modelo sin alinear, para ver cuánto aporta la alineación. En test es opcional.

Hay una sola semilla. El SFT no corre si C1 o C2 fallan.

Pruebas agregadas después, que no estaban fijadas antes de correr (2026-11-28):
- **C3b** (después de C1 y C2, antes del SFT): en `valid`, cada ítem del historial lleva la imagen de otro ítem. Separa el uso de lo que muestra cada imagen ("barajada − normal") del efecto del vector común que comparten todas las imágenes proyectadas, que "sin imágenes" también quita.
- **C1 con los pesos del SFT** (después de C3, C3b y C5): repite C1 con el LLM y el proyector del SFT, con Qwen base más el proyector del SFT y con M5. Dice si el LLM del SFT todavía sabe leer la imagen.

### Verificaciones (celda 5, solo CPU)

- **VA1:** los datos son los de arriba y la pérdida cubre solo el título.
- **VA2:** solo el proyector recibe gradiente.
- **VA3:** el proyector alineado llega intacto al SFT.
- **VA4 y VA5:** las pérdidas de C1 y C3 coinciden con la del modelo.
- **VA6:** la ablación por pasadas de C5 cambia solo la pasada indicada.
- **Regresión:** VM1–VM4, VM6, V5 y V6 dan lo mismo que antes.

Todas pasaron fuera del notebook el 2026-11-28 (22,3 s).

- **VA8** (al inicio de la celda de C1 con los pesos del SFT): un checkpoint del SFT carga en el modelo de una sola pasada sin perder tensores y da los mismos logits (diferencia 4,8e-7); copiar el proyector del SFT a un modelo base no toca ningún otro tensor. Pasó el 2026-11-28.

### Cómo correrlo

Desde `notebooks/multimodal/`. La GPU tiene que estar libre: no correrlo junto con otro entrenamiento o evaluación. Las duraciones medidas lo dicen; las demás son estimadas:
1. «Entorno y configuración» y «Verificaciones sin GPU» (~30 s).
2. «Prueba rápida en la GPU (VA7)» (~10–15 min). Mide tiempo y memoria, comprueba que `perdida_valid` reproduce la `eval_loss` de Trainer y prueba las variantes de C5.
3. «Alineación (A1)»: medido, 7,8 min. Con micro-batch 32 se quedó sin memoria; ahora usa 16 con acumulación 8 (mismo batch de 128), con 8,35 GB asignados.
4. «C1 y C2: ¿funcionó la alineación?» (~5 min). Escribe `alineacion.json`.
5. «C3b: imágenes barajadas». Antes del SFT mide M5 (~10 min); después del SFT, volver a correrla para medir el modelo alineado.
6. «SFT con el proyector alineado»: medido, 6,59 h. Solo corre si pasan C1 y C2 (o con `FORZAR_SFT = True`).
7. «C3 y C5 en `valid`»: ~26 min, también para el modelo sin alinear como referencia.
8. «C1 con los pesos del SFT»: ~6–7 min (3 modelos). Escribe `c1_sft.json`.
9. «Evaluación en test»: normal y sin imágenes (~42 min cada una).
10. «C5 en test (opcional)», con `EVALUAR_C5_TEST = True` (~42 min por variante). Por los resultados en `valid`, ya no se recomienda.
11. «C3 en test, C4 y diagnóstico»: C3 en test, C4, C5 en test (si se corrió) y diagnóstico del proyector después del SFT (CPU, ~1 min).

### Resultados

Toys, una semilla, 2026-11-28. Las cifras completas están en `docs/context/multimodal.md` §7.7–§7.9.

**Alineación:** funciona. En los 567 ítems de validación, la pérdida del título por token es 3,233 con la imagen del ítem, 4,022 con la de otro ítem y 6,534 sin imagen. La imagen propia gana en el 94,9 % de los ítems. En la recuperación de 200 × 200 títulos, el título correcto queda entre los 10 primeros en el 50,5 % de los casos (azar: 5 %). El proyector tiene 59 valores singulares sobre el borde de una matriz aleatoria.

**SFT con el proyector alineado:** mejor `eval_loss` 0,5747 (época 2), frente a 0,5729 del SFT + SigLIP sin alinear. Con una semilla, la diferencia no permite concluir nada. El proyector cambió solo un 3 % en el SFT y sigue alineado: el coseno entre la proyección de cada imagen antes y después del SFT es 0,9999 en promedio. El vector de imagen tiene una norma ~10 veces la de un embedding de texto. Está en [`proyector_tras_sft.ipynb`](proyector_tras_sft.ipynb) (solo CPU, segundos).

**¿Usa las imágenes?** No. En `valid`:

| Prueba | SFT alineado | Sin alinear |
|---|---|---|
| Quitar las imágenes (C3) | +0,0001, IC95 incluye 0 | −0,00004, IC95 incluye 0 |
| Barajar las imágenes (C3b) | +0,00002, IC95 incluye 0 | −0,00004, IC95 incluye 0 |
| Imágenes solo en el token latente o solo en la vía directa (C5) | sin efecto | sin efecto |

**¿Por qué?** C1 con los pesos del SFT:

| Modelo | Pérdida: imagen propia / de otro ítem | Recuperación top-10 | ¿Lee la imagen? |
|---|---|---|---|
| Qwen base + proyector alineado | 3,233 / 4,022 | 50,5 % | sí |
| Qwen base + proyector del SFT | 3,234 / 3,993 | 48,0 % | sí |
| LLM y proyector del SFT | 1,684 / 1,685 | 5,0 % (azar) | no |
| SFT sin alinear (control) | 1,394 / 1,395 | 5,5 % | no |

El proyector del SFT sigue funcionando con Qwen base, pero el LLM después del SFT ya no distingue la imagen de un ítem de la de otro: el SFT le quitó la capacidad de leer la imagen. Nuestra lectura, sin medirla: en el SFT nada obliga a conservarla, porque el título de cada ítem ya está en el prompt justo antes de su imagen. Para que el modelo use las imágenes haría falta presión durante el SFT, por ejemplo quitar el título de una parte de los ítems del historial.

Faltan las evaluaciones en test (C3 en test y C4).

### Dónde quedan los resultados

- **Local (no versionado):** `checkpoints/latentr3_mm_alineado/Toys_and_Games/`, con `alineacion/` (CSV de ítems, `modelo/`, `entrenamiento.json`) y `sft/` (igual que en `latentr3_mm`).
- **Versionado:** `resultados/multimodal/Toys_and_Games/latentr3_mm_alineado/`, con `alineacion.json`, `alineacion_valid.csv`, `c3b_valid_m5.json`, `c3b_valid_alineado.json`, `c3_valid.json`, `c5_valid.json`, `c1_sft.json`, `analisis.json`, `entrenamiento_alineacion.json`, `entrenamiento.json` y `predicciones/{test,test_sin_imagenes}/`.

