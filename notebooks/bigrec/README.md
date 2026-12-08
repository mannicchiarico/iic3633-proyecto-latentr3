# BIGRec (`baseline_bigrec.ipynb`)

BIGRec es el baseline de LatentR3 sin razonamiento: Qwen2.5-1.5B con ajuste completo, entrenado para escribir el título del siguiente ítem y evaluado con decodificación restringida al catálogo. Corresponde a la fila BIGRec de la Tabla 1 del paper; según la Tabla 2 ("w/o Reasoning"), da los mismos números que LatentR3 sin el token latente. Mide HR (tasa de acierto) y NDCG @5 y @10 por título.

El notebook entrena un modelo por dataset con SFT (ajuste fino supervisado) en la GPU local. Toys_and_Games se evalúa en el mismo notebook. Video_Games, Musical_Instruments y CDs_and_Vinyl se evaluaron en una T4 de Colab en fp16 con [`../../colab/evaluar_bigrec_t4.ipynb`](../../colab/evaluar_bigrec_t4.ipynb), y sus resultados están en `resultados/bigrec/`. El análisis de los 4 datasets está en [`../d3/bigrec_d3_cuatro_datasets.ipynb`](../d3/bigrec_d3_cuatro_datasets.ipynb).

`bigrec_baseline.py` también implementa la variante D3 (`LENGTH_PENALTY["d3"] = 0.0`), que usa el [notebook de D3](../d3/README.md) sobre el mismo modelo entrenado aquí.

## Cómo correrlo

1. Activar el entorno (`.venv-rocm` o `.venv-cuda`, ver el [README raíz](../../README.md)), con `transformers==4.51.3`, `accelerate==1.6.0` y `fire`.
2. Clonar el código de D3 en la raíz del repositorio. El notebook verifica el sha256 de los dos archivos antes de importarlos (celda 4):

   ```bash
   git clone https://github.com/SAI990323/DecodingMatters DecodingMatters
   git -C DecodingMatters checkout 585c8427dd327a33155b5566f32bc22e21b5236c
   sha256sum DecodingMatters/code/dataset.py DecodingMatters/code/LogitProcesser.py
   # 2b0ea46ef8cab6f9f97516e050c219a009405a4698c1e5da0ffef8aaf9f8b706  DecodingMatters/code/dataset.py
   # f0b52d7accfca944641274bd67ad4e3b52ce4cd36224659cd2a94ed5ad73bae6  DecodingMatters/code/LogitProcesser.py
   ```

3. Tener `Qwen/Qwen2.5-1.5B` en la caché de Hugging Face (ver el README raíz). En local, el notebook trabaja sin conexión (`HF_HUB_OFFLINE=1`).
4. Abrir el notebook con `notebooks/bigrec/` como directorio de trabajo (el default de Jupyter y VS Code).
5. Elegir los datasets en `DATASETS` (celda 3). Está en `['toys_data']`; los nombres válidos son `cd_data`, `music_data`, `toys_data` y `games_data`. Cada dataset entrena su propio modelo desde el modelo base.
6. Ejecutar las secciones en orden:

| Sección (celda con output) | Qué hace | Tiempo | Memoria GPU |
|---|---|---|---|
| *Entorno y configuración* (celdas 2–4) | Deja visible solo la GPU 0, fija `DATASETS` y `CONFIG_MEMORIA`, verifica el código de D3 y muestra las versiones | — | — |
| *Datos* (celda 6) | Cuenta filas e ítems y los compara con la Tabla 3 del paper | — | — |
| *Verificaciones sin GPU* (celdas 8–9) | Comprueba el prompt, el trie y los largos en tokens | — | — |
| *Prueba rápida* (celdas 11–13) | Opcional. Elige la configuración de memoria, mide tiempos y estima la duración por dataset (sin output completo guardado) | — | — |
| *Entrenamiento* (celda 15) | SFT de los datasets de `DATASETS` (Toys en la corrida guardada) | 2,82 h | 13,00 GB asignados, 15,30 GB reservados |
| *Evaluación* (celda 17) | Genera el top-10 de cada fila de `test` | 1724,18 s | 9,54 GB |
| *Métricas* (celda 19) y *Comparación con el paper* (celda 21) | Verifica contra `calc.py` y compara con la Tabla 1 | — | — |
| *Entrenamiento de Video_Games y Musical_Instruments (para evaluar en Colab)* (celdas 23–25) | SFT de Games (celda 23) e Instruments (celda 24: sin memoria; celda 25: reintento) | 4,01 h / 4,25 h | 12,98 / 13,23 GB asignados |
| *BIGRec y D3 en CDs_and_Vinyl* (celdas 27–28) | SFT de CDs (celda 27) y evaluación local de BIGRec y D3 (celda 28, no corrida: CDs se evaluó en Colab) | 2,45 h | 12,96 GB asignados |

- `CONFIG_MEMORIA` ya está fijada en la celda 3 (micro-batch 2, gradient checkpointing, `adamw_torch_fused`). Si se corre la prueba rápida, la sobrescribe.
- Las celdas 23–28 no dependen de `DATASETS` ni reemplazan los outputs de Toys. Basta con correr antes las celdas 2–4.
- Con una GPU integrada, la celda 2 deja visible solo la GPU 0 antes de importar `torch`. Si el kernel ya importó `torch`, hay que reiniciarlo.
- Para retomar, se vuelve a correr la celda. El entrenamiento continúa desde el último checkpoint y se salta si `entrenamiento.json` dice que terminó; la evaluación se salta las partes ya escritas.
- Colab: el SFT necesita una GPU con bf16 (A100 o L4). En Colab gratis (T4) solo se evalúa, con [`../../colab/evaluar_bigrec_t4.ipynb`](../../colab/evaluar_bigrec_t4.ipynb), después de subir `modelo/` y `entrenamiento.json` a `bigrec_compartido/<categoría>/` en Drive. Ese notebook valida antes la GPU con BIGRec en Toys (`predicciones/bigrec_t4/`). Guía: [`../../colab/README.md`](../../colab/README.md).
- La prueba rápida entrena 8 pasos en CDs con 1024 filas, evalúa 100 filas de test con lotes de 24 y de 1 y verifica contra `calc.py`. Escribe en `checkpoints/bigrec/_prueba/` y lo borra al final.

## Qué produce

A diferencia de los baselines tradicionales, este notebook escribe archivos, en `checkpoints/bigrec/<categoría>/` (local, ignorado por git):

- `trainer/`: checkpoints por época de ~9 GB, como máximo 2; se borran al terminar.
- `modelo/`: la mejor época, ~3,1 GB. Se conserva porque la evaluación y D3 lo usan.
- `entrenamiento.json`: loss de `valid` por época, tiempos, memoria y versiones.
- `predicciones/bigrec/`: partes de 256 filas, `registro.json` y `final_result.json` (el formato que lee `calc.py`). La celda 28 escribe también `predicciones/d3/`, donde lo lee `../d3/baseline_d3.ipynb`.

Copia versionada en `resultados/bigrec/<categoría>/`, para los 4 datasets: `entrenamiento.json`, `predicciones/bigrec/` y `predicciones/d3/` (cada una con `registro.json` y `final_result.json`). Toys tiene además `predicciones/bigrec_t4/` (validación de la T4). El uso de la GPU de Colab está en `resultados/colab/evaluaciones/` (`etapas.json`, `gpu_log.csv`, `validacion_t4.json`).

## Configuración

| Parámetro | Valor | Origen |
|---|---|---|
| Modelo | `Qwen/Qwen2.5-1.5B` (base), ajuste completo, bf16, sin tokens nuevos | paper, App. B |
| Prompt | El de LatentR3 sin `<\|Thought\|>`: iguales tokens, etiquetas y máscara en 200 filas de cada split (celda 8) | deducción del proyecto: el paper no publica el prompt de BIGRec, pero el código de LatentR3 deriva del de D3, los papers comparten autores y "w/o Reasoning" = BIGRec |
| Loss | Entropía cruzada solo sobre el título y EOS; el prompt lleva -100 | paper, Eq. 4; `D3Dataset` |
| lr | 3e-4 en todos los datasets, sin grilla (la grilla del paper es {3e-3, 3e-4, 3e-5}) | decisión del proyecto; lo confirma el autor en el issue #2 del repo de LatentR3 |
| Batch | 128 efectivo | issue #2 y código de los autores; el paper no lo especifica |
| Micro-batch usado | 2, acumulación 64, gradient checkpointing, `adamw_torch_fused` (`CONFIG_MEMORIA`, celda 3) | `resultados/bigrec/<categoría>/entrenamiento.json` |
| Micro-batch base del `.py` | 4 con `adamw_torch`; la prueba rápida lo elegía en CDs, pero en Toys no cupo | `bigrec_baseline.py` (`MICRO_BATCH`); ver [Problemas conocidos](#problemas-conocidos) |
| Épocas y parada | Hasta 3 épocas; loss de `valid` por época; paciencia 1; se queda la época de menor loss | paper, App. B (paciencia 1); código de los autores |
| Warmup y scheduler | 20 pasos y bajada lineal (default de Hugging Face) | código de los autores |
| Semilla | 42 (default del Trainer); una corrida | repo de los autores; paper, App. E (corrida determinista) |
| Datos | CSV de `repo_latentr3/data/`, una muestra por fila. Toys: 53898 train, 6737 valid, 6738 test, 6299 ítems | celda 6 (coincide con la Tabla 3 del paper) |
| Candidatos | Trie con todos los títulos de `info/` (Toys: 6271 títulos únicos, 6271 caminos); no se excluye el historial | celda 9; `latent_attention_eval.py` |
| Decodificación | 10 beams, 10 secuencias, `length_penalty` 1.0, `max_new_tokens` 128, lotes de 24 | `latent_attention_eval.py` y `latent_train.sh` de LatentR3 |
| Criterio de acierto | Por título, normalizado igual que `repo_latentr3/src/utils/calc.py`; se verifica contra `calc.py` sobre la misma salida | decisión del proyecto |
| Hardware y entorno | AMD Radeon RX 9070 XT (16 GB, solo la GPU dedicada visible), torch 2.14.1+rocm7.14, transformers 4.51.3, bf16 | celda 4 y `entrenamiento.json` |

Los autores usaron 2 A100 con torch 2.6 y CUDA (paper, App. B).

## Resultados

### Toys_and_Games

Una corrida, semilla 42 (sección *Métricas*, celda 19, y *Comparación con el paper*, celda 21).

| Fuente | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|
| Nuestro BIGRec | 0.0770 | 0.1060 | 0.0563 | 0.0657 |
| Paper, Tabla 1 (BIGRec = Tabla 2 "w/o Reasoning") | 0.0701 | 0.0931 | 0.0508 | 0.0582 |

Nuestro resultado queda por encima del paper en las cuatro métricas.

Otras métricas de la celda 19: HR@1 0.0352, HR@3 0.0591, NDCG@1 0.0352, NDCG@3 0.049; HR@20 0.106 y NDCG@20 0.0657 (iguales a las @10: solo hay 10 predicciones).

Verificaciones de Toys (celdas 9, 15 y 19, y `entrenamiento.json`):
- 0 títulos fuera del catálogo, 0 repetidos y 6738 filas.
- `eval_loss` de `valid` por época: 0,731 (época 1), 0,5748 (época 2) y 0,6258 (época 3). La mejor es la época 2 (`checkpoint-844`, 0,574830174446106). Hubo 1263 pasos en total.
- 6299 ítems, 6271 títulos únicos y 6271 caminos del trie. El título más largo ocupa 69 tokens; 1 título supera los 64 tokens del corte de D3 y ninguno los 128 usados; 0 títulos con "Response:".
- Largo de las filas en tokens: train media 154,9, p99 280, máximo 365; test media 159,2, p99 268,6, máximo 339.

Las verificaciones equivalentes de CDs no tienen output en este notebook, pero sus cifras aparecen en otros: 5841 ítems (`../caser/baseline_caser.ipynb` y `../gru4rec/baseline_gru4rec.ipynb`, celda 7), 5377 títulos únicos y 95 tokens en el título más largo (`../base_cot/base_cot.ipynb`, celda 9). La prueba rápida (ver [Costos medidos](#costos-medidos); incluye 82 de 100 filas con top-10 distinto entre lotes de 24 y de 1) salió de una corrida fuera del notebook, sin output guardado.

### Los 4 datasets

Una corrida, semilla 42, época 2 elegida en los 4. CDs, Instruments y Games se evaluaron en una T4 de Colab (fp16). Las métricas, la comparación con el paper, la comparación pareada, la decodificación, los títulos HTML de CDs y los tiempos de la T4 están en [`../d3/bigrec_d3_cuatro_datasets.ipynb`](../d3/bigrec_d3_cuatro_datasets.ipynb) (solo CPU, segundos): las métricas, en la sección *2. Métricas y verificación con `calc.py`* (celda 4), y la comparación con el paper, en la sección *3. Comparación con la Tabla 1 del paper* (celda 6). Coinciden con `calc.py`, con 0 títulos fuera del catálogo y 0 repetidos.

| Dataset | Filas | Nuestro BIGRec (HR@5 / HR@10 / NDCG@5 / NDCG@10) | Paper, Tabla 1 | Diferencia en HR@10 |
|---|---|---|---|---|
| CDs | 6157 | 0.0822 / 0.1025 / 0.0664 / 0.0730 | 0.0757 / 0.0929 / 0.0616 / 0.0672 | +10,3 % |
| Instruments | 8313 | 0.1014 / 0.1232 / 0.0877 / 0.0947 | 0.0938 / 0.1158 / 0.0807 / 0.0879 | +6,4 % |
| Toys | 6738 | 0.0770 / 0.1060 / 0.0563 / 0.0657 | 0.0701 / 0.0931 / 0.0508 / 0.0582 | +13,8 % |
| Games | 9397 | 0.0578 / 0.0889 / 0.0413 / 0.0513 | 0.0461 / 0.0709 / 0.0334 / 0.0414 | +25,3 % |

Nuestro BIGRec queda sobre el paper en las 4 métricas de los 4 datasets. No sabemos por qué; con una semilla y otro entorno no se puede leer como una mejora.

`eval_loss` de `valid` por época (celdas 23, 25 y 27): Games 0,6876 / 0,6383 / 0,7237; Instruments 0,4550 / 0,3867 / 0,4071; CDs 1,2005 / 1,0304 / 1,2348.

**Títulos con HTML en CDs:** sin las 87 filas cuyo objetivo es un título HTML (ver [Desviaciones](#desviaciones-que-afectan-la-lectura-de-los-resultados)), BIGRec en CDs da 0.0718 / 0.0924 / 0.0560 / 0.0627. Afecta igual a todos los modelos LLM de CDs; se reporta con todas las filas, como el paper.

**Frente a LatentR3 only SFT en CDs** (LatentR3 solo con la etapa de SFT: 0.0791 / 0.0966 / 0.0642 / 0.0698): nuestro BIGRec es mejor en HR@10 (gana 122 filas y pierde 86; prueba de McNemar, p = 0,015), al revés que en el paper. Parte puede venir de la plataforma (T4 en fp16 frente a la GPU local en bf16), aunque en Toys la T4 movió HR@10 solo −0,00045. Detalle en el [README de LatentR3](../latentr3/README.md) y en `resultados/latentr3/CDs_and_Vinyl/analisis_pareado.json`.

## Desviaciones que afectan la lectura de los resultados

- **Entorno distinto:** torch 2.14 con ROCm en vez de 2.6 con CUDA. El autor advierte que el resultado cambia con el entorno (issue #2).
- **1 GPU de 16 GB en vez de 2 A100:** el SFT solo cambia en la acumulación, pero cambian el orden de los datos y el redondeo.
- **Una semilla (42)** y kernels de GPU no deterministas.
- **lr por dataset no especificado en el paper:** se usa 3e-4 en todos, sin grilla.
- **Prompt deducido:** que la Tabla 1 use el prompt de D3 es una deducción del proyecto.
- **Evaluación en fp16 en tres datasets:** CDs, Instruments y Games se evaluaron en una T4 de Colab en fp16, no en bf16. La validación con Toys en la T4 cambió HR@10 en −0,00045 y NDCG@10 en +0,00017 frente a la corrida local (`resultados/colab/evaluaciones/validacion_t4.json`).
- **El top-10 depende del tamaño del lote:** con lotes de 24 y de 1, el top-10 de una misma fila puede diferir. En la prueba rápida en CDs cambiaron 82 de 100 filas (medido fuera del notebook, sin output guardado).
- **Solo criterio por título:** un modelo generativo no distingue ítems con el mismo título, así que no hay métricas por id.
- **Solo 10 predicciones por fila:** HR@20 y NDCG@20 son iguales a HR@10 y NDCG@10.
- **Títulos HTML en CDs:** 29 ítems del catálogo tienen como título un fragmento de HTML (`<span class="a-size-medium a-color-secondary a-text-normal`), porque el filtro de los autores (`repo_latentr3/data/process.py:52`) solo quita `<span id`. Son 87 objetivos de test, y el modelo acierta ~80 % de ellos por título: suman ~0,010 de HR@10 en CDs.

## Adaptaciones respecto de la fuente

**Fuente.** [SAI990323/DecodingMatters](https://github.com/SAI990323/DecodingMatters) (D3, la reimplementación con Qwen de BIGRec hecha por sus autores), commit `585c8427dd327a33155b5566f32bc22e21b5236c`. Se cargan sin modificar `code/dataset.py` (`D3Dataset`: prompt y etiquetas) y `code/LogitProcesser.py` (`CFEnhancedLogitsProcessor`: decodificación restringida). El repo de origen no tiene licencia, así que el código se usa sin modificarlo ni redistribuirlo. El código propio está en `bigrec_baseline.py` (sha256 `e9fc8dc8a366930c3780b3cf25087f8dccffc2c25ac7a08a99d638bd585eafb3`), que importa de [`../baseline_comun.py`](../baseline_comun.py) la semilla, la búsqueda de archivos y la carga verificada del código de D3.

**Por qué D3 y no LatentR3.** El código de LatentR3 no permite quitar el token latente sin modificarlo: su dataset siempre agrega `<|Thought|>`, el modelo hace dos pases y el trie inserta el token. Su código deriva de D3: `D3Dataset` es igual a `LatentRDataset` salvo la línea que agrega `<|Thought|>`, y `CFEnhancedLogitsProcessor` es igual al de LatentR3 salvo que lee los últimos 4 tokens del prompt en vez de 5. Los argumentos de entrenamiento son los de `latent_attention_train.py` de LatentR3, que coinciden con los de `code/train.py` de D3. El BIGRec original ([SAI990323/BIGRec](https://github.com/SAI990323/BIGRec): LLaMA-7B, LoRA en 8 bits, otro prompt, grounding por embeddings) no es lo que mide la Tabla 1 y solo sirve de referencia.

| Cambio | Motivo | Efecto esperado en los resultados |
|---|---|---|
| Qwen2.5-1.5B con ajuste completo en vez de LLaMA-7B con LoRA | Es lo que mide la Tabla 1 | Ninguno respecto de LatentR3 |
| Prompt `D3Dataset` en vez del Alpaca de BIGRec | Es lo que queda de LatentR3 al quitar el token latente | Ninguno respecto de LatentR3 sin token |
| Paciencia 1 (BIGRec original: 5) | Paper y código de LatentR3 | Puede parar en la época 2 |
| `entrenar` en `bigrec_baseline.py` con los `TrainingArguments` de LatentR3 | `code/train.py` de D3 no corre tal cual (ver [Problemas conocidos](#problemas-conocidos)) | Ninguno; los argumentos son los mismos |
| 1 GPU de 16 GB con gradient checkpointing, AdamW fused y micro-batch 2 (autores: ~25 GB por GPU, 2 GPUs, issue #2) | No cabe de otro modo | Mismo batch efectivo y mismo algoritmo; cambia el orden de los datos y el redondeo |
| `valid` del SFT se evalúa por partes de `micro_batch` filas dentro de cada lote de 4 (`TrainerEvalPorPartes`), en Instruments y CDs; Toys y Games se entrenaron sin esto | Con lotes de 4, los logits en fp32 de Instruments (valid hasta 416 tokens) agotaron la memoria | Ninguno: misma `eval_loss` que con el lote entero (media sobre los tokens del lote), salvo redondeo |
| Generación como LatentR3 (10 beams, lotes de 24 con `attention_mask`, `max_new_tokens` 128); D3 usa 64 y lote de 1 | Es la evaluación de la Tabla 1 | Los lotes con padding pueden cambiar el top-10 por redondeo en bf16 (ver [Desviaciones](#desviaciones-que-afectan-la-lectura-de-los-resultados)) |
| Trie con raíz de 4 tokens (`### Response: \n`); `construir_trie` copia la lógica de D3, que está dentro de su `main` | No hay token latente | Ninguno |
| No se piden `output_scores` | Solo ocupan memoria (unos 146 MB por paso con lotes de 24) | Ninguno; el orden de los beams es el mismo |
| Se decodifican solo los tokens generados | No depender de que un título contenga "Response:" | Mismo título tras la normalización de `calc.py` |
| Salida en partes de 256 filas y `final_result.json` | Permite retomar; el formato es el que lee `calc.py` | Ninguno |

## Costos medidos

| Etapa | GPU | Memoria GPU | RAM | Tiempo | Medido o estimado | Fuente |
|---|---|---|---|---|---|---|
| SFT Toys (1263 pasos, 53898 filas) | RX 9070 XT | 12,996098 GB asignados (máx.), 15,296875 GB reservados (máx.) | no medido | 10166,66 s (2,824073 h); mediana de 7,86 s por paso de 128 filas | medido | `resultados/bigrec/Toys_and_Games/entrenamiento.json`; celda 15 |
| Evaluación de `valid` en el SFT | RX 9070 XT | incluida en el SFT | no medido | ~73,5 s por evaluación (6737 filas, 0,0109 s por fila) | medido | `entrenamiento.json` |
| Evaluación Toys (BIGRec, 6738 filas, lotes de 24) | RX 9070 XT | 9,54 GB (máx.) | no medido | 1724,18 s (~0,256 s por fila) | medido | `resultados/bigrec/Toys_and_Games/predicciones/bigrec/registro.json`; celda 17 |
| Evaluación Toys (D3, mismo modelo, `length_penalty` 0.0) | RX 9070 XT | 9,47 GB (máx.) | no medido | 1756,83 s | medido | `resultados/bigrec/Toys_and_Games/predicciones/d3/registro.json` |
| SFT Games (1761 pasos, 75175 filas) | RX 9070 XT | 12,98 GB asignados, 15,32 GB reservados | no medido | 14434,7 s (4,01 h); 7,99 s por paso | medido | `resultados/bigrec/Video_Games/entrenamiento.json`; celda 23 |
| SFT Instruments (1557 pasos, 66500 filas) | RX 9070 XT | 13,23 GB asignados, 15,13 GB reservados | no medido | 15283,5 s (4,25 h); 9,06 s por paso. El primer intento (celda 24) perdió 1,42 h por falta de memoria | medido | `resultados/bigrec/Musical_Instruments/entrenamiento.json`; celda 25 |
| SFT CDs (1152 pasos, 49251 filas) | RX 9070 XT | 12,96 GB asignados, 14,14 GB reservados | no medido | 8831,5 s (2,45 h); 7,39 s por paso | medido | `resultados/bigrec/CDs_and_Vinyl/entrenamiento.json`; celda 27 |
| Evaluación BIGRec / D3 en la T4 (fp16, lotes de 24): Games, Instruments, CDs | Tesla T4 (Colab) | 9,25 / 11,15 / 8,48 GB | no medido | BIGRec 7349,9 / 9687,9 / 3476,9 s; D3 7077,2 / 9684,7 / 3355,4 s | medido | `registro.json` de cada `predicciones/{bigrec,d3}/` |

Prueba rápida en CDs (micro-batch 4, `adamw_torch`; medida fuera del notebook, sin output guardado): 6,85 s por paso, 14,54 GB asignados y 15,17 GB reservados, 0,0110 s por fila de `valid`, 0,175 s por fila de test con lotes de 24 (7,58 GB) y 0,356 s con lotes de 1 (3,26 GB). Las horas por dataset que estimaba la prueba tampoco tienen output guardado.

## Problemas conocidos

| Problema | Causa | Solución o estado | Efecto en los resultados |
|---|---|---|---|
| Sin memoria con micro-batch 4 y `adamw_torch` en Toys | Los prompts de Toys llegan a 365 tokens (en CDs, 296); la prueba rápida eligió esa configuración en CDs | Micro-batch 2 con `adamw_torch_fused` y gradient checkpointing (`CONFIG_MEMORIA`). El mensaje exacto del fallo no tiene output guardado | Ninguno: mismo batch efectivo y algoritmo |
| Avisos de OOM (falta de memoria) del asignador de HIP durante el SFT y la evaluación | La GPU opera cerca del límite de 16 GB (reservada 15,30 GB) | El asignador reintenta y el proceso termina (avisos de 662700032 y 778043392 bytes en la celda 15; otros en las celdas 17, 23 y 25) | Ninguno observado |
| Sin memoria al evaluar `valid` al final de la época 1 en Musical_Instruments (celda 24: paso 520 de 1557, lote 390 de 2078; pedía 928 MiB con 13,02 GiB asignados y 1,84 GiB reservados sin usar) | Los prompts de Instruments son más largos (valid: media 215 y máximo 415 tokens; Toys 166 y 332; Games 162 y 359), y la evaluación usa lotes de 4 con los logits de todo el vocabulario en fp32, encima de los pesos y los estados de AdamW | `TrainerEvalPorPartes` pasa cada lote en partes de 2 filas; el reintento está en la celda 25, que parte desde cero. Se perdieron 1,42 h: el checkpoint de la época se guarda después de la evaluación | Ninguno: misma `eval_loss` |
| La evaluación de Games en Colab se cortó en la primera sesión ("error" tras 278 s en `etapas.json`; el export no trae el mensaje) | Probablemente una desconexión de Colab gratis (sin confirmar) | Se retomó por partes desde la parte 16, en el mismo entorno (`registro.json`, `entornos`) | Ninguno en las predicciones. `etapas.json` no cubre todo el tiempo; el tiempo válido es el de `registro.json` |
| Con una GPU integrada, el Trainer usa `DataParallel` y agota la memoria | PyTorch ve dos GPUs | La celda 2 deja visible solo la GPU 0 | Ninguno |
| Aviso "missing keys: `lm_head.weight`" al cargar la mejor época | Qwen2.5-1.5B tiene `tie_word_embeddings: true` | Sin acción | Ninguno |
| Aviso "Sliding Window Attention is enabled but not implemented for `sdpa`" | El modelo tiene `use_sliding_window: false` | Sin acción | Ninguno |
| `code/train.py` de D3 no corre tal cual | Pasa `candidate_file` a `D3Dataset`, que no lo acepta, e importa `code.dataset`, que choca con el módulo `code` de Python | Se reimplementa `entrenar` con los mismos argumentos | Ninguno |
