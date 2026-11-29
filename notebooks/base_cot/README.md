# Base y COT (`base_cot.ipynb`)

Baselines **Base** y **COT** de la Tabla 1 de LatentR3: Qwen2.5-1.5B sin ajustar, que escribe el título del siguiente ítem con decodificación restringida al catálogo. Base usa el prompt directo; COT genera primero un razonamiento zero-shot al estilo Rec-SAVER y después el título. Corresponden a las columnas Base y COT de la Tabla 1 del paper (y a la Tabla 6 en CDs, que agrega COT-RL).

**Estado:** Base y COT (con tope de 256 tokens) corridos en las 4 categorías, con el test completo. COT de Toys corrió el 2026-11-06 (celda 17) y COT de CDs, Instruments y Games el 2026-11-29 (sección «COT en CDs, Instruments y Games»). COT no mejora sobre Base en ningún dataset. La causa se analiza en `analisis_cot.ipynb`: el modelo sin ajustar recomienda sobre todo ítems del historial, con o sin razonamiento. En Instruments y Games, parte de la etapa 2 de COT corrió con lote 6 en vez de 12 por falta de memoria (ver «Limitaciones»).

## Fuente y versión

- **Paper:** Sección 4.1 ("Base (direct LLM recommendation), COT (Tsai et al., 2024)"; "for explicit reasoning, we only include the direct CoT baseline"), Apéndice B, Sección 4.2, Apéndice D (Tabla 6) y Apéndice G.
  - Base: "directly prompts the backbone LLM to perform the recommendation task" (App. B).
  - COT: "the zero-shot version of Rec-SAVER, which uses CoT reasoning to prompt the LLM for recommendation, i.e., instructing the LLM to produce a reasoning process before generating the final results" (App. B). Backbone: Qwen2.5-1.5B.
  - El paper no publica los prompts ni el tope del razonamiento, no dice cómo se obtiene el top-10 de COT ni si usa decodificación restringida. El repo de los autores no tiene código para Base ni COT.
- **Rec-SAVER:** Tsai et al., *Leveraging LLM reasoning enhances personalized recommender systems*, Findings of ACL 2024 (https://aclanthology.org/2024.findings-acl.780/). Predice el rating (1–5) de un ítem dado con PaLM 2-M zero-shot sobre Amazon Beauty y Movies/TV, no el siguiente ítem. Su prompt (Tabla 12) lleva por ítem del historial título, brand, categories, description, price, rating y reseña, más la metadata del ítem nuevo, y pide `### Reason ###` y después `### Rating ###`. No especifica la decodificación del zero-shot.
- **Código de D3** (`D3Dataset` y `CFEnhancedLogitsProcessor`), reutilizado sin modificar mediante `../bigrec/bigrec_baseline.py` (ver [`../bigrec/README.md`](../bigrec/README.md#cómo-correrlo)). Repo https://github.com/SAI990323/DecodingMatters, commit `585c8427dd327a33155b5566f32bc22e21b5236c`:

  ```bash
  git clone https://github.com/SAI990323/DecodingMatters DecodingMatters
  git -C DecodingMatters checkout 585c8427dd327a33155b5566f32bc22e21b5236c
  sha256sum DecodingMatters/code/dataset.py DecodingMatters/code/LogitProcesser.py
  # 2b0ea46ef8cab6f9f97516e050c219a009405a4698c1e5da0ffef8aaf9f8b706  DecodingMatters/code/dataset.py
  # f0b52d7accfca944641274bd67ad4e3b52ce4cd36224659cd2a94ed5ad73bae6  DecodingMatters/code/LogitProcesser.py
  ```

  El notebook verifica los sha256 antes de importar (`bb.cargar_d3`, celda 4).
- **Métricas:** `repo_latentr3/src/utils/calc.py` (repo de los autores). Cada resultado se verifica corriendo `gao` de `calc.py` sobre el mismo `final_result.json`.
- **Modelo:** `Qwen/Qwen2.5-1.5B` (base, no Instruct), en bf16 y sin entrenamiento: el mismo modelo sirve para los 4 datasets.

## Configuración

| Parámetro | Valor | Fuente |
|---|---|---|
| Modelo | `Qwen/Qwen2.5-1.5B`, bf16, sin ajuste | paper, App. B |
| Datos | Mismos CSV `test` y catálogo `info/` de `repo_latentr3/data/` que los demás baselines; no se usa `train` ni `valid` | decisión del proyecto |
| Filas de test | CDs 6157, Instruments 8313, Toys 6738, Games 9397 | medido, celda 9 |
| Prompt de Base | `D3Dataset` sin modificar, con sus erratas ("recetenly", "palyed"). Es el prompt de LatentR3 sin `<\|Thought\|>`: idéntico token a token en el test completo de los 4 datasets (`analisis_cot.ipynb`, sección 5) | decisión del proyecto |
| Prompt de COT | Prompt de Base más el rating de cada ítem, las frases de razonamiento de la Tabla 12 de Rec-SAVER (adaptadas) y la sección `### Reason: ` (ver "Prompts") | decisión del proyecto |
| Historial | Títulos (Base y COT) y ratings (COT); sin metadata ni reseñas | decisión del proyecto |
| Etapa 1 de COT (razonamiento) | Greedy (beam 1), hasta `###`, EOS o 256 tokens (`MAX_TOKENS_RAZON`), lotes fijos de 64 | beam 1: paper, App. G; tope y lote: decisión del proyecto |
| Top-10 (Base y etapa 2 de COT) | 10 beams restringidos al catálogo con el trie, `length_penalty` 1.0, `max_new_tokens` 128 | igual que BIGRec; repo de los autores, `latent_attention_eval.py:32` (`length_penalty`) |
| Lote del top-10 | 24 en Base, 12 en COT. Al quedarse sin memoria, el lote de COT bajó a 6 en 7941 filas de Instruments y 3001 de Games (`analisis_cot.ipynb`, sección 4) | Base: igual que BIGRec; COT: decisión del proyecto (ver "Adaptaciones") |
| Criterio de acierto | Por título, normalizado como `calc.py` | paper (criterio de la Tabla 1); verificado contra `calc.py` |
| Corridas | Una por configuración, sin muestreo | paper, App. E (determinista) |
| `SAMPLE_TEST` | -1 (test completo) | celda 3 |
| Hardware | AMD Radeon RX 9070 XT (16 GB), ROCm | medido, celda 4 |
| Entorno | `torch 2.14.1+rocm7.14`, `transformers 4.51.3` (la versión de los autores) | medido, celda 4 |

### Prompts

Base es el prompt de D3 sin modificar. En COT, todo lo que no es el rating, la segunda línea de la instrucción ni la sección `### Reason: ` es idéntico al de Base:

```text
Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
Given a list of {categoría} the user recetenly enjoy, please write a new {categoría} that the user may bought
User ratings range from 1 to 5, where 1 is the lowest and 5 is the highest. What information can you infer about the user's preferences? Your reasoning explanation should be based on any commonalities in the user history items and inferred user tastes or preferences. After your reasoning, write the title of the new item.
### User Input: 
The user has palyed the following {categoría}s before: "A" (rating: 4), "B" (rating: 5)

### Reason: 
```

- **Etapa 1:** el modelo continúa desde `### Reason: \n` con greedy.
- **Etapa 2:** prompt, más el razonamiento recortado antes del primer `###`, más `\n\n### Response: \n`, y desde ahí el título restringido al catálogo. La sección de respuesta se agrega como tokens aparte, así que los últimos 4 tokens son siempre la raíz del trie de BIGRec y se reutilizan sin cambios el trie y el procesador de logits de D3.

## Adaptaciones respecto de la fuente

Respecto de Rec-SAVER (Tabla 12):

| Cambio | Motivo | Efecto esperado en los resultados |
|---|---|---|
| Se quita la metadata del ítem nuevo | En recomendación del siguiente ítem sería el objetivo: fuga | Evita una fuga que inflaría COT |
| La pregunta pasa de "how they will rate the new product?" a "write the title of the new item" | Otra tarea | Razonamiento orientado al título, no al rating |
| Salida `### Reason: ` y `### Response: ` con el título entre comillas, en vez de `### Reason ###` y `### Rating ###` | Estilo de encabezados de D3; `### Response: \n` es la raíz del trie | Permite reutilizar el trie de BIGRec |
| Historial con títulos entre comillas y `(rating: N)`, en vez de un bloque con título, brand, categories, description, price, rating y reseña por ítem | Alineado con D3 y con lo que ven los demás LLM del proyecto | Menos información que Rec-SAVER; su propia ablación indica que sin reseñas el razonamiento casi no ayuda |
| Preámbulo de D3 en vez del de Rec-SAVER | Alineado con el repo de los autores | Sin efecto medido |
| El prompt termina en `### Reason: \n` | Un modelo base completa texto; no sigue instrucciones de formato | Sin efecto medido |
| Lote del top-10 de COT de 12, no de 24 | Los prompts de la etapa 2 miden unos 410 tokens con el razonamiento (celda 12); en la prueba rápida la celda 11 registra avisos de OOM del asignador con lotes de 24. La configuración probada con lote 24 no está guardada en el output | El top-10 depende del tamaño del lote por el padding en bf16 (ver "Limitaciones"); el lote queda fijo y se anota en `registro.json` |
| Se descarta el catálogo de ratings de Rec-SAVER | Es otra tarea y otro modelo | Ninguno sobre la tarea de este proyecto |
| Tope del razonamiento de 256 tokens | Decisión del proyecto, revisada con la prueba rápida (celda 12): con 512 se cortaba el 18 % y con 256 el 23 % | Un razonamiento cortado puede cambiar el título; ver V6 |

## Limitaciones y desviaciones respecto del paper

- **Prompts propios:** los de Base y COT son del proyecto, no los de los autores. La comparación con la Tabla 1 mide qué tan cerca queda el resultado, no si es el mismo método.
- **Rec-SAVER es otra tarea:** predice ratings con PaLM 2-M y reseñas; aquí se usa un modelo de 1,5B sin reseñas ni metadata.
- **Modelo base sin instrucciones:** puede no seguir el formato, repetirse o copiar títulos del historial en el razonamiento. Se mide cómo terminan los razonamientos (ver "Resultados"). No se usa penalización por repetición, que el paper no especifica.
- **Tope de 256 tokens:** termina en el tope el 14,9 % de los razonamientos en CDs, el 14,5 % en Instruments, el 24,2 % en Toys y el 11,0 % en Games (celda 29).
- **El top-10 depende del tamaño del lote**, por el padding en bf16. En BIGRec cambiaron 82 de 100 filas entre lotes de 24 y de 1 (ver [`../bigrec/README.md`](../bigrec/README.md)). Por eso los lotes quedan fijos.
- **Lote reducido en COT de Instruments y Games:** en la etapa 2 (título), `por_lotes` bajó el lote de 12 a 6 al quedarse sin memoria. El lote reducido se mantiene hasta el final de la parte de 256 filas, y la parte siguiente vuelve a empezar con 12. Afectó a 33 de 33 partes y 7941 de 8313 filas (95,5 %) en Instruments, y a 19 de 37 partes y 3001 de 9397 filas (31,9 %) en Games. En Toys y CDs no hubo lotes reducidos (`analisis_cot.ipynb`, sección 4; log en la celda 27). El efecto sobre el top-10 no se midió. En esos dos datasets COT no corrió con la misma configuración que en Toys y CDs, y son justo los dos donde la diferencia con Base es significativa. El razonamiento (etapa 1, lote 64) no se redujo en ningún dataset.
- **Recompras:** el objetivo entre comillas aparece en el prompt en el 3,1 % (CDs), 0,9 % (Instruments), 1,5 % (Toys) y 2,1 % (Games) de las filas de test (celda 9). Es parte de los datos y también afecta a los demás baselines.
- **Medición de tiempo distinta a la del paper:** el paper mide con 100 muestras, 1 A100 y lotes de 4 (App. G); aquí se usan lotes de 24 (Base), 64 (razonamiento) y 12 (título) en una RX 9070 XT.
- **Decodificación de la Tabla 1 no publicada:** el paper no dice cómo decodifica Base ni COT. Nuestro Base usa el prompt de LatentR3 sin el token latente (idéntico token a token en los 4 test) y decodificación restringida con 10 beams. Si los autores generaron texto libre y buscaron después el título más parecido del catálogo ("grounding"), eso podría explicar que su Base rinda menos que el nuestro y que su COT sí mejore sobre su Base en CDs y Toys. Es una hipótesis sin verificar.
- **Entorno distinto:** ROCm y torch 2.14 en vez de A100 y torch 2.6.

## Cómo correrlo

- **Entorno:** `.venv-rocm` o `.venv-cuda` (ver el README de la raíz). Requiere GPU con bf16.
- **Directorio de trabajo:** `notebooks/base_cot/`. En local el notebook trabaja sin conexión (`HF_HUB_OFFLINE=1`) y deja visible solo la GPU 0.
- **Fuentes externas:** `DecodingMatters/` en el commit `585c842` en la raíz del repositorio (ver "Fuente y versión"), `Qwen/Qwen2.5-1.5B` en la caché de Hugging Face y `repo_latentr3/src/utils/calc.py`. `base_cot_baseline.py` agrega a `sys.path` `notebooks/` (por `baseline_comun.py`) y `notebooks/bigrec/` (por `bigrec_baseline.py`).
- **Variables que se editan (celda 3):**
  - `DATASETS_BASE` (por defecto los 4) y `DATASETS_COT` (por defecto `['toys_data']`) son independientes. Agregar un dataset después no repite los ya evaluados. COT de CDs, Instruments y Games no se corre aquí, sino en la sección «COT en CDs, Instruments y Games».
  - `MAX_TOKENS_RAZON` (256) y `SAMPLE_TEST` (-1 = test completo). El nombre de la carpeta de salida lleva ambos (`base`, `cot_256`, `cot_256_n1000`...), así que cambiarlos no mezcla corridas.
- **Orden:** ejecutar las celdas en orden. Las celdas 6 a 9 (conteos, ejemplos de prompts y verificaciones V1 a V4) no usan GPU. Las celdas 10 a 15 son la prueba rápida (100 filas de Toys; escribe en `checkpoints/base_cot/_prueba/` y lo borra al final). La celda 17 es la evaluación completa y la 19 calcula las métricas.
- **Retomar:** volver a correr la celda de evaluación, que se salta las partes ya escritas. Si una carpeta tiene partes de otra configuración, la evaluación falla en vez de mezclarlas.
- **COT en CDs, Instruments y Games (2026-11-29):** sección «COT en CDs, Instruments y Games» al final del notebook. No depende de las celdas anteriores: con el kernel reiniciado, ir a la celda «Entorno de esta sección» y ejecutar esa celda y las de abajo. Muestra un prompt de Base y uno de COT por dataset (en markdown y como output de respaldo), repite V2 y V3, evalúa COT en los 3 datasets (~4,6 h estimadas, ~10–12 GB de GPU; si un dataset falla con una excepción, sigue con el siguiente), copia a `resultados/base_cot/` lo que falte y calcula las métricas de los 4 datasets, con la comparación pareada COT frente a Base (`resultados/base_cot/comparacion_cot_base.json`). Pensada para dejarla corriendo de noche, con la GPU libre y sin suspensión. Corrida el 2026-11-29 (4,52 h, sin fallos).
- **Análisis de COT frente a Base (`analisis_cot.ipynb`, 2026-11-29):** solo CPU, unos segundos. Lee los `final_result.json` de `resultados/base_cot/` y el log de la celda 27 de `base_cot.ipynb`, sin usar el modelo. La lógica está en `analisis_cot.py`. Se puede volver a ejecutar completo.
- **Archivos que escribe** (excepción a la convención de que los notebooks no escriben archivos). En `checkpoints/base_cot/<categoría>/predicciones/<carpeta>/`, ignorado por git: partes de 256 filas, `registro.json` y `final_result.json` con el formato de `calc.py`. En COT, cada fila guarda además `reasoning`, `tokens_generados`, `fin` (`marca`, `eos` o `tope`) y `tokens_etapa2`.

### Verificaciones

| Código | Qué comprueba | Resultado |
|---|---|---|
| V1 | Trie de Base: todos los prompts terminan en la raíz y los títulos generables son exactamente los del catálogo | Correcta en los 4 datasets (celda 9) |
| V2 | Alineación: sin ratings ni razonamiento, COT da los mismos tokens que `D3Dataset` en 200 filas de cada split | Correcta en los 4 datasets (celda 9) |
| V3 | Etapa 2 termina en la raíz del trie con razonamientos de distintas formas | Correcta en los 4 datasets (celda 9) |
| V4 | Fuga: el objetivo entre comillas no aparece en ningún prompt salvo las recompras | Correcta; recompras 1,5 % (Toys), 3,1 % (CDs), 2,1 % (Games), 0,9 % (Instruments) (celda 9) |
| V5 | Las métricas coinciden con `calc.py` y no hay títulos fuera del catálogo | Correcta: 0 títulos fuera del catálogo en la prueba rápida (celda 11) y en las corridas completas (celdas 19 y 29) |
| V6 | El razonamiento con tope 256 es el prefijo del de 512 (solo en la prueba rápida) | 77 idénticos y 23 cortados en 256 que son prefijo del de 512 (celda 12) |

## Costos medidos

GPU: AMD Radeon RX 9070 XT (16 GB). RAM: no medida. Los tiempos por fila de cada corrida completa salen de `registro.json` (celda 19).

| Etapa | Memoria GPU | Tiempo | Medido o estimado | Fuente |
|---|---|---|---|---|
| Prueba rápida, Base (100 filas de Toys) | 8,63 GB | 0,309 s por fila | medido | celda 11 |
| Prueba rápida, COT-256 | 10,02 GB | 0,750 s por fila (0,2045 razonamiento + 0,545 título) | medido | celda 11 |
| Prueba rápida, COT-512 | 12,8 GB | 1,617 s por fila (0,440 razonamiento + 1,177 título) | medido | celda 11 |
| Base, CDs (6157 filas) | 8,54 GB | 0,306 h (0,179 s por fila) | medido | celda 19, `resultados/base_cot/CDs_and_Vinyl/predicciones/base/registro.json` |
| Base, Instruments (8313 filas) | 11,22 GB | 0,790 h (0,342 s por fila) | medido | celda 19, `resultados/base_cot/Musical_Instruments/predicciones/base/registro.json` |
| Base, Toys (6738 filas) | 9,47 GB | 0,486 h (0,260 s por fila) | medido | celda 19, `resultados/base_cot/Toys_and_Games/predicciones/base/registro.json` |
| Base, Games (9397 filas) | 9,32 GB | 0,579 h (0,222 s por fila) | medido | celda 19, `resultados/base_cot/Video_Games/predicciones/base/registro.json` |
| COT-256, Toys (6738 filas) | 10,44 GB | 1,322 h = 4757 s (1292 de razonamiento y 3465 de título; 0,706 s por fila) | medido | celdas 17 y 19, `resultados/base_cot/Toys_and_Games/predicciones/cot_256/registro.json` |
| COT-256, CDs (6157 filas) | 9,68 GB | 0,968 h (0,566 s por fila; 0,169 de razonamiento) | medido | celda 29, `resultados/base_cot/CDs_and_Vinyl/predicciones/cot_256/registro.json` |
| COT-256, Instruments (8313 filas) | 10,51 GB | 1,889 h (0,818 s por fila; 0,205 de razonamiento); título con lote 6 en el 95,5 % de las filas | medido | celda 29, `resultados/base_cot/Musical_Instruments/predicciones/cot_256/registro.json` |
| COT-256, Games (9397 filas) | 10,00 GB | 1,660 h (0,636 s por fila; 0,187 de razonamiento); título con lote 6 en el 31,9 % de las filas | medido | celda 29, `resultados/base_cot/Video_Games/predicciones/cot_256/registro.json` |

- **COT frente a Base:** 2,4× en la prueba rápida (celda 14); el paper reporta ~25× en Toys y ~30× en Games, con lotes de 4 (Sec. 4.2 y App. G). En las corridas completas (s por fila, celda 29): CDs 0,566 frente a 0,179 (3,2×), Instruments 0,818 frente a 0,342 (2,4×), Toys 0,706 frente a 0,260 (2,7×) y Games 0,636 frente a 0,222 (2,9×).
- **Estimación previa de COT en CDs, Instruments y Games:** ~0,9 / 2,0 / 1,6 h (4,6 h en total, sección «COT en CDs, Instruments y Games»). Medido: 0,968 / 1,889 / 1,660 h (4,52 h en total).
- **Referencia:** BIGRec en Toys tardó 0,256 s por fila (1724 s para 6738 filas, lotes de 24) (celda 14).
- **Estimación previa a la corrida (celda 14):** Base 0,53 / 0,71 / 0,58 / 0,81 h (CDs / Instruments / Toys / Games), 2,63 h en total; COT-256 1,28 / 1,73 / 1,40 / 1,96 h, 6,37 h en total. La corrida completa de Toys midió 1,322 h frente a 1,40 h estimadas.

## Resultados

### Resultados propios (test completo, medido, celdas 19 y 29)

HR@K y NDCG@K por título. Base y COT de Toys salen de la celda 19; la celda 29 repite las 8 filas con los mismos valores.

| Categoría | Método | Filas | HR@1 | HR@3 | HR@5 | HR@10 | NDCG@1 | NDCG@3 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| CDs | Base | 6157 | 0.0102 | 0.0185 | 0.0258 | 0.0372 | 0.0102 | 0.0148 | 0.0178 | 0.0216 |
| CDs | COT (tope 256) | 6157 | 0.0097 | 0.0171 | 0.0237 | 0.0346 | 0.0097 | 0.0139 | 0.0166 | 0.0201 |
| Instruments | Base | 8313 | 0.0023 | 0.0207 | 0.0396 | 0.0635 | 0.0023 | 0.0124 | 0.0200 | 0.0279 |
| Instruments | COT (tope 256) | 8313 | 0.0020 | 0.0190 | 0.0338 | 0.0607 | 0.0020 | 0.0114 | 0.0174 | 0.0263 |
| Toys | Base | 6738 | 0.0080 | 0.0217 | 0.0380 | 0.0650 | 0.0080 | 0.0155 | 0.0223 | 0.0310 |
| Toys | COT (tope 256) | 6738 | 0.0085 | 0.0203 | 0.0373 | 0.0644 | 0.0085 | 0.0151 | 0.0221 | 0.0308 |
| Games | Base | 9397 | 0.0161 | 0.0220 | 0.0278 | 0.0399 | 0.0161 | 0.0195 | 0.0218 | 0.0257 |
| Games | COT (tope 256) | 9397 | 0.0164 | 0.0230 | 0.0271 | 0.0354 | 0.0164 | 0.0202 | 0.0219 | 0.0246 |

HR@20 y NDCG@20 son iguales a HR@10 y NDCG@10 en todas las filas, porque el top-10 solo genera 10 títulos. Títulos fuera del catálogo y repetidos: 0 en todas las filas.

### COT frente a Base, fila a fila (celda 29, `resultados/base_cot/comparacion_cot_base.json`)

McNemar exacto sobre el acierto por fila e intervalo bootstrap al 95 % de la diferencia de NDCG (COT − Base), con `analisis_pareado.py` de LatentR3.

| Categoría | Mismo top-1 | Listas idénticas | Gana / pierde COT @5 | McNemar p @5 | Gana / pierde COT @10 | McNemar p @10 | Dif. NDCG@10 | IC95 |
|---|---|---|---|---|---|---|---|---|
| CDs | 3119 / 6157 | 2 | 27 / 40 | 0.142 | 45 / 61 | 0.145 | −0.00148 | [−0.00301, 0.00006] |
| Instruments | 6252 / 8313 | 243 | 29 / 77 | 3.5e-06 | 52 / 75 | 0.050 | −0.00159 | [−0.00258, −0.00053] |
| Toys | 5124 / 6738 | 102 | 45 / 50 | 0.682 | 68 / 72 | 0.800 | −0.00018 | [−0.00175, 0.00132] |
| Games | 5010 / 9397 | 13 | 57 / 63 | 0.648 | 79 / 121 | 0.0036 | −0.00112 | [−0.00264, 0.00043] |

- COT no mejora sobre Base en ningún dataset. En Toys y CDs la diferencia no es significativa. En Instruments COT empeora en HR@5 (p = 3.5e-06) y en NDCG@10 (el IC95 no incluye el 0), y queda en el borde en HR@10 (p = 0.050). En Games empeora en HR@10 (p = 0.0036), pero no en HR@5 ni en NDCG@10.
- Instruments y Games son los dos datasets donde parte de la etapa 2 corrió con lote 6 (ver «Limitaciones»).

### Por qué COT no mejora (`analisis_cot.ipynb`)

| Categoría | Objetivo en el historial | Top-1 ya visto: Base / COT | Top-10 ya vistos: Base / COT | El razonamiento cita el historial | Propone un título nuevo del catálogo (filas; de ellas, el objetivo) | Ratings = 5 en el historial |
|---|---|---|---|---|---|---|
| CDs | 3,1 % | 78,1 % / 70,6 % | 27,1 % / 23,2 % | 62,2 % | 98; 1 | 78,9 % |
| Instruments | 0,9 % | 99,8 % / 99,2 % | 41,5 % / 39,3 % | 73,2 % | 0; 0 | 70,0 % |
| Toys | 1,5 % | 99,1 % / 98,3 % | 33,9 % / 36,0 % | 69,1 % | 13; 3 | 72,4 % |
| Games | 2,1 % | 87,9 % / 69,4 % | 24,5 % / 19,7 % | 45,3 % | 286; 1 | 69,1 % |

- **El modelo sin ajustar casi siempre recomienda primero un ítem del historial**, con o sin razonamiento, aunque el objetivo está en el historial solo en el 1–3 % de las filas. Por eso HR@1 queda cerca de 0 y los aciertos vienen de los lugares 2 a 10.
- **El razonamiento no cambia ese patrón.** Entre el 45 % y el 73 % de los razonamientos cita títulos del historial, que la etapa 2 vuelve a escribir. Cuando propone un título nuevo (12–30 % de las filas), casi nunca existe en el catálogo, y entre los 397 que sí existen el objetivo aparece 5 veces.
- **Los ratings dan poca señal:** entre el 69 % y el 79 % son 5.
- **HR@10 según cómo termina el razonamiento** (sección 3 del notebook): en los razonamientos que cierran con `###` o con EOS, COT queda un poco por debajo de Base en las mismas filas, en los 4 datasets. En los cortados en el tope no hay un patrón común: COT queda por encima en Instruments y Toys, igual en CDs y por debajo en Games.

### Estadísticas del razonamiento de COT

| Corrida | Termina en `###` | Termina en EOS | Termina en el tope | Vacíos | Tokens generados (media / mediana / p90) | Fuente |
|---|---|---|---|---|---|---|
| Prueba rápida, tope 512 (100 filas de Toys) | 70 % | 12 % | 18 % | 0 | 203,46 / 128,5 / 512 | medido, celda 12 |
| Prueba rápida, tope 256 (100 filas de Toys) | 67 % | 10 % | 23 % | 0 | 150,19 / 128,5 / 256 | medido, celda 12 |
| Corrida completa, CDs (6157 filas) | 74,4 % | 10,7 % | 14,9 % | 0 | 115,518 / 90 / 256 | medido, celda 29 |
| Corrida completa, Instruments (8313 filas) | 75,3 % | 10,3 % | 14,5 % | 0 | 147,136 / 133 / 256 | medido, celda 29 |
| Corrida completa, Toys (6738 filas) | 67,3 % | 8,5 % | 24,2 % | 0 | 145,986 / 124 / 256 | medido, celdas 19 y 29 |
| Corrida completa, Games (9397 filas) | 68,6 % | 20,4 % | 11,0 % | 0 | 117,461 / 97 / 256 | medido, celda 29 |

Tokens de la etapa 2 (media): 410,58 con tope 256 y 463,77 con tope 512 en la prueba rápida (celda 12). En las corridas completas: 349,804 (CDs), 453,350 (Instruments), 407,877 (Toys) y 373,464 (Games) (celda 29).

### Tabla 1 del paper y comparación (celdas 21 y 29)

Valores del paper copiados de la Tabla 1; la fila de Tabla 6 es COT-RL en CDs. La celda 29 tiene la tabla completa de los 4 datasets, con nuestro BIGRec de referencia.

| Categoría | Fuente | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|
| CDs | paper, Tabla 1: Base | 0.0195 | 0.0252 | 0.0148 | 0.0167 |
| CDs | nuestro Base | 0.0258 | 0.0372 | 0.0178 | 0.0216 |
| CDs | paper, Tabla 1: COT | 0.0302 | 0.0406 | 0.0213 | 0.0246 |
| CDs | nuestro COT | 0.0237 | 0.0346 | 0.0166 | 0.0201 |
| CDs | paper, Tabla 6: COT-RL | 0.0297 | 0.0390 | 0.0202 | 0.0232 |
| CDs | nuestro BIGRec (referencia) | 0.0822 | 0.1025 | 0.0664 | 0.0730 |
| Instruments | paper, Tabla 1: Base | 0.0154 | 0.0192 | 0.0296 | 0.0411 |
| Instruments | nuestro Base | 0.0396 | 0.0635 | 0.0200 | 0.0279 |
| Instruments | paper, Tabla 1: COT | 0.0135 | 0.0199 | 0.0261 | 0.0452 |
| Instruments | nuestro COT | 0.0338 | 0.0607 | 0.0174 | 0.0263 |
| Instruments | nuestro BIGRec (referencia) | 0.1014 | 0.1232 | 0.0877 | 0.0947 |
| Toys | paper, Tabla 1: Base | 0.0203 | 0.0359 | 0.0128 | 0.0178 |
| Toys | nuestro Base | 0.0380 | 0.0650 | 0.0223 | 0.0310 |
| Toys | paper, Tabla 1: COT | 0.0261 | 0.0496 | 0.0153 | 0.0229 |
| Toys | nuestro COT | 0.0373 | 0.0644 | 0.0221 | 0.0308 |
| Toys | nuestro BIGRec (referencia) | 0.0770 | 0.1060 | 0.0563 | 0.0657 |
| Games | paper, Tabla 1: Base | 0.0236 | 0.0311 | 0.0190 | 0.0214 |
| Games | nuestro Base | 0.0278 | 0.0399 | 0.0218 | 0.0257 |
| Games | paper, Tabla 1: COT | 0.0120 | 0.0194 | 0.0082 | 0.0105 |
| Games | nuestro COT | 0.0271 | 0.0354 | 0.0219 | 0.0246 |
| Games | nuestro BIGRec (referencia) | 0.0578 | 0.0889 | 0.0413 | 0.0513 |

- **Anomalía de Instruments en el paper:** las filas Base y COT de Instruments tienen NDCG > HR (NDCG@10 de 0.0411 y 0.0452 frente a HR@10 de 0.0192 y 0.0199), imposible con un solo ítem relevante. No sirven como referencia.
- **Nuestro Base supera al del paper** en las 3 categorías con referencia válida (CDs, Toys, Games). El paper reporta Base muy por debajo de los modelos tradicionales; nuestro Base queda en HR@10 de 0.0372 a 0.0650.
- **COT frente a Base:** en el paper, COT mejora sobre Base en CDs (HR@10 0.0252 → 0.0406) y en Toys (0.0359 → 0.0496), y empeora en Games (0.0311 → 0.0194). El texto del paper dice que "CoT provides slight improvements", lo que no se cumple en Games. En nuestra replicación COT no mejora en ningún dataset (ver «COT frente a Base, fila a fila»).
- **Nuestro COT frente al del paper:** el nuestro supera al del paper en Toys (HR@10 0.0644 frente a 0.0496) y en Games (0.0354 frente a 0.0194), y queda por debajo en CDs (0.0346 frente a 0.0406). En Instruments la referencia no es válida.
- **Tabla 6 (CDs):** COT-RL del paper (HR@10 0.0390) queda por encima de nuestro COT (0.0346) y de nuestro Base (0.0372). COT-RL no se replicó.
- **Posible causa de las diferencias:** el paper no publica los prompts ni cómo decodifica Base y COT (ver «Limitaciones»).

### Cifras sin output guardado

- "~35 % de ítems ya vistos en el top-10 (34 % en Base)" de la prueba rápida (100 filas): medido fuera del notebook, sin output guardado. En el test completo de Toys, `analisis_cot.ipynb` (sección 1) mide 36,0 % en COT y 33,9 % en Base.
- El ejemplo de lote de 24 que no cupo en 16 GB en la etapa 2 de COT: medido fuera del notebook, sin output guardado (la celda 11 solo muestra los avisos de OOM del asignador, sin lotes reducidos).

## Dónde quedan los resultados

Las celdas se numeran desde 0 (posición en el JSON del notebook).

- **Local, no versionado:** `checkpoints/base_cot/<categoría>/predicciones/<base|cot_256>/` con las partes, `registro.json` y `final_result.json`.
- **Copias versionadas:** `resultados/base_cot/<categoría>/predicciones/<base|cot_256>/` (`registro.json` y `final_result.json`; los `final_result.json` incluyen en COT el razonamiento por fila). Existen `base` y `cot_256` en las 4 categorías (las de COT de CDs, Instruments y Games las copió la celda 27 el 2026-11-29). `resultados/base_cot/comparacion_cot_base.json` tiene la comparación fila a fila COT frente a Base (celda 29).
- **Celdas que respaldan cada cifra:**

| Celdas | Respaldan |
|---|---|
| 9 | Conteos de filas y verificaciones V1 a V4 (incluye recompras y tokens por prompt) |
| 11 | Prueba rápida: tiempos por fila, memoria y V5 |
| 12 | Estadísticas del razonamiento y V6 |
| 14 | Horas estimadas y referencia de BIGRec en Toys |
| 17 | Evaluación completa (log por parte) |
| 19 | Métricas, horas, memoria y estadísticas del razonamiento de la corrida completa |
| 21 | Comparación con la Tabla 1 y la Tabla 6 del paper y con BIGRec |
| 25 | Prompt de Base y de COT de una fila por dataset (respaldo de los ejemplos de la celda 24), V2 y V3 |
| 27 | Evaluación de COT en CDs, Games e Instruments (log por parte, con los lotes reducidos) |
| 29 | Métricas, tiempos y razonamiento de Base y COT en los 4 datasets, comparación con la Tabla 1 y la Tabla 6, BIGRec de `resultados/bigrec/` y COT frente a Base fila a fila |
| `analisis_cot.ipynb`, secciones 1 a 5 | Ítems ya vistos, uso del razonamiento, HR@10 según cómo termina el razonamiento, filas con lote reducido y prompt de Base idéntico al de LatentR3 sin `<\|Thought\|>` en todo el test |

## Problemas conocidos

| Problema | Causa | Solución o estado | Efecto en los resultados |
|---|---|---|---|
| Avisos `HIPCachingAllocator ... memory allocation failed with OOM` en las celdas 11, 17 y 27 | El pico de memoria se acerca a los 16 GB (total del dispositivo 17095983104 bytes) | En las celdas 11 y 17 y en COT de CDs no hubo lotes reducidos (celdas 19 y 29). En COT de Instruments y Games, la etapa 2 bajó de lote 12 a 6 (33 y 19 partes; 7941 y 3001 filas, `analisis_cot.ipynb`, sección 4) | Esas filas no corrieron con la configuración de Toys y CDs; el top-10 depende del lote. Efecto no medido |
| Top-10 sensible al tamaño del lote | Padding en bf16 | Lotes fijos (24, 64 y 12) anotados en `registro.json` | Cambiar el lote puede cambiar el top-10 |
| NDCG > HR en el paper (Instruments, Base y COT) | Imposible con un solo ítem relevante; error del paper | No se usa como referencia | La comparación en Instruments no es válida |
| 11,0–24,2 % de los razonamientos cortados en el tope de 256 tokens (24,2 % en Toys) | Modelo base sin instrucciones que no cierra el razonamiento | Decisión del proyecto de dejar el tope en 256 | Posible subestimación de COT respecto de un tope mayor |
