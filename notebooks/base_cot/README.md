# Base y COT (`base_cot.ipynb`, `analisis_cot.ipynb`)

Base y COT son los baselines de razonamiento explícito de la Tabla 1 del paper de LatentR3: Qwen2.5-1.5B sin ajustar, que escribe el título del siguiente ítem con decodificación restringida al catálogo. Base usa el prompt directo. COT (*chain of thought*) genera primero un razonamiento zero-shot al estilo Rec-SAVER y después el título.

`base_cot.ipynb` evalúa Base y COT (con tope de 256 tokens de razonamiento) en el test completo de los 4 datasets. `analisis_cot.ipynb` busca, con las predicciones guardadas, por qué COT no mejora sobre Base. Los outputs están guardados. COT no mejora sobre Base en ningún dataset. En Instruments y Games, parte de los títulos de COT se generó con lotes de 6 en vez de 12 por falta de memoria (ver [Desviaciones](#desviaciones-que-afectan-la-lectura-de-los-resultados)).

## Cómo correrlo

1. Activar el entorno (`.venv-rocm` o `.venv-cuda`, ver el [README raíz](../../README.md)). Requiere una GPU con bf16.
2. Clonar el código de D3 en la raíz del repositorio. El notebook verifica el sha256 de los dos archivos antes de importarlos (`bb.cargar_d3`, celda 4):

   ```bash
   git clone https://github.com/SAI990323/DecodingMatters DecodingMatters
   git -C DecodingMatters checkout 585c8427dd327a33155b5566f32bc22e21b5236c
   sha256sum DecodingMatters/code/dataset.py DecodingMatters/code/LogitProcesser.py
   # 2b0ea46ef8cab6f9f97516e050c219a009405a4698c1e5da0ffef8aaf9f8b706  DecodingMatters/code/dataset.py
   # f0b52d7accfca944641274bd67ad4e3b52ce4cd36224659cd2a94ed5ad73bae6  DecodingMatters/code/LogitProcesser.py
   ```

3. Tener `Qwen/Qwen2.5-1.5B` en la caché de Hugging Face: en local el notebook trabaja sin conexión (`HF_HUB_OFFLINE=1`) y deja visible solo la GPU 0. También usa `repo_latentr3/src/utils/calc.py`.
4. Abrir los notebooks con `notebooks/base_cot/` como directorio de trabajo. `base_cot_baseline.py` agrega a `sys.path` `notebooks/` (por `baseline_comun.py`) y `notebooks/bigrec/` (por `bigrec_baseline.py`).
5. Ejecutar las secciones en orden.

### `base_cot.ipynb`

| Sección (celda con output) | Qué hace | Tiempo | Memoria GPU | Qué cifra o JSON respalda |
|---|---|---|---|---|
| *Entorno y configuración* (celdas 2–4) | Fija los datasets, el tope y la muestra; verifica el código de D3 | — | — | GPU y versiones de la [Configuración](#configuración) |
| *Datos y prompts* (celdas 6–7) | Cuenta las filas de test y los ítems; imprime un prompt de Base y uno de COT de Toys | — | — | Filas de test por dataset |
| *Verificaciones sin GPU* (celda 9) | Comprueba el trie, la alineación con D3 y la fuga, solo con el tokenizer | — | — | [Verificaciones](#verificaciones) 1 a 4, recompras y tokens por prompt |
| *Prueba rápida* (celdas 11–14; la 15 borra la carpeta de prueba) | 100 filas de Toys con Base y con COT de tope 256 y 512; estima las horas | 0,309 / 0,750 / 1,617 s por fila | 8,63 / 10,02 / 12,84 GB | Prueba rápida en [Costos](#costos-medidos) y en las estadísticas del razonamiento; tope de 256 como prefijo del de 512 (celda 12); estimación de horas (celda 14) |
| *Evaluación* (celda 17) | Base en los 4 datasets y COT en Toys, test completo (log por parte) | Base 0,306–0,790 h por dataset; COT de Toys 1,322 h (celda 19) | 8,54–11,22 GB (celda 19) | Tiempos por parte |
| *Métricas* (celda 19) | Métricas por título verificadas contra `calc.py`, horas, memoria y razonamiento de Toys | — | — | Base en los 4 datasets y COT de Toys |
| *Comparación con el paper* (celda 21) | Base y COT frente a las Tablas 1 y 6 del paper, con BIGRec de Toys de referencia | — | — | Filas de Toys de la comparación con el paper |
| *COT en CDs, Instruments y Games* (celda 23) | Entorno propio de la sección: no depende de las celdas anteriores | — | — | — |
| *Prompts de ejemplo por dataset* (celda 25) | Imprime un prompt de Base y uno de COT por dataset y repite las verificaciones 2 y 3 | — | — | Los prompts de la celda markdown 24 |
| *Evaluación de COT (para dejar corriendo)* (celda 27) | COT en CDs, Games e Instruments; copia a `resultados/base_cot/` lo que falte | 0,97 / 1,66 / 1,89 h (4,52 h) | 9,68 / 10,00 / 10,51 GB (celda 29) | Log por parte, con los lotes reducidos |
| *Métricas de Base y COT en los 4 datasets* (celda 29) | Métricas, tiempos y razonamiento de los 4 datasets, comparación con el paper y comparación pareada COT frente a Base. Solo CPU | — | — | Tablas de [Resultados](#resultados); `resultados/base_cot/comparacion_cot_base.json` |

- **Variables (celda 3):** `DATASETS_BASE` (por defecto los 4) y `DATASETS_COT` (por defecto `['toys_data']`) son independientes; agregar un dataset no repite los ya evaluados. `MAX_TOKENS_RAZON` (256) y `SAMPLE_TEST` (-1 = test completo) van en el nombre de la carpeta de salida (`base`, `cot_256`, `cot_256_n1000`…), así que cambiarlos no mezcla corridas.
- **Retomar:** volver a correr la celda de evaluación, que se salta las partes ya escritas. Si una carpeta tiene partes de otra configuración, la evaluación falla en vez de mezclarlas.
- **COT en CDs, Instruments y Games:** con el kernel reiniciado, ejecutar la celda de entorno de esa sección (celda 23) y las de abajo. Si un dataset falla con una excepción, la celda sigue con el siguiente. Conviene dejarla corriendo con la GPU libre y sin suspensión del equipo.

### `analisis_cot.ipynb`

Solo CPU y sin el modelo: lee los `final_result.json` de `resultados/base_cot/`. La lógica está en `analisis_cot.py`. Se puede ejecutar completo.

| Sección (celda con output) | Qué muestra | Qué cifra respalda |
|---|---|---|
| *1. Ítems ya vistos* (celda 3) | Recomendaciones que son ítems del historial, frente a objetivos que lo son | Columnas de ítems ya vistos y ratings en [Por qué COT no mejora](#por-qué-cot-no-mejora) |
| *2. Uso del razonamiento de COT* (celda 5) | Si el razonamiento cita el historial o propone títulos nuevos del catálogo | Columnas del razonamiento en la misma tabla |
| *3. HR@10 según cómo termina el razonamiento* (celda 7) | HR@10 de COT y de Base en las mismas filas, según si el razonamiento cerró con `###`, EOS o el tope | Último punto de [Por qué COT no mejora](#por-qué-cot-no-mejora) |
| *4. Filas de COT con lote reducido en la etapa 2* (celda 9) | Partes y filas cuyo título se generó con lote 6 | Lote reducido en [Desviaciones](#desviaciones-que-afectan-la-lectura-de-los-resultados) |
| *5. Prompt de Base frente al de LatentR3* (celda 11) | Compara, fila a fila en todo el test, el prompt de Base con el de LatentR3 sin `<\|Thought\|>` | Prompt de Base en la [Configuración](#configuración) |

## Qué produce

- **Local, no versionado:** `checkpoints/base_cot/<categoría>/predicciones/<base|cot_256>/`, con partes de 256 filas, `registro.json` (configuración, tiempos, memoria y lotes reducidos) y `final_result.json` con el formato de `calc.py`. En COT, cada fila guarda además `reasoning`, `tokens_generados`, `fin` (`marca`, `eos` o `tope`) y `tokens_etapa2`. La prueba rápida escribe en `checkpoints/base_cot/_prueba/` y lo borra al final.
- **Copias versionadas:** `resultados/base_cot/<categoría>/predicciones/<base|cot_256>/` (`registro.json` y `final_result.json`, con el razonamiento por fila en COT), para las 4 categorías. `resultados/base_cot/comparacion_cot_base.json` tiene la comparación pareada COT frente a Base (celda 29).
- `analisis_cot.ipynb` no escribe archivos.

## Configuración

| Parámetro | Valor | Origen |
|---|---|---|
| Modelo | `Qwen/Qwen2.5-1.5B` (base, no Instruct), bf16, sin ajuste; el mismo para los 4 datasets | paper, App. B |
| Datos | Los CSV de `test` y el catálogo `info/` de `repo_latentr3/data/`, como los demás baselines; no se usan `train` ni `valid` | decisión del proyecto |
| Filas de test | CDs 6157, Instruments 8313, Toys 6738, Games 9397 | celda 6 |
| Prompt de Base | `D3Dataset` sin modificar, con sus erratas ("recetenly", "palyed"). Es el prompt de LatentR3 sin `<\|Thought\|>`: idéntico token a token en el test completo de los 4 datasets (`analisis_cot.ipynb`, sección 5) | decisión del proyecto |
| Prompt de COT | Prompt de Base más el rating de cada ítem, las frases de razonamiento de la Tabla 12 de Rec-SAVER (adaptadas) y la sección `### Reason: ` (ver [Prompts](#prompts)) | decisión del proyecto |
| Historial | Títulos (Base y COT) y ratings (COT); sin metadata ni reseñas | decisión del proyecto |
| Etapa 1 de COT (razonamiento) | Greedy (beam 1), hasta `###`, EOS o 256 tokens (`MAX_TOKENS_RAZON`), en lotes fijos de 64 | beam 1: paper, App. G; tope y lote: decisión del proyecto |
| Top-10 (Base y etapa 2 de COT) | 10 beams restringidos al catálogo con el trie, `length_penalty` 1.0, `max_new_tokens` 128 | igual que BIGRec; `latent_attention_eval.py:32` de los autores (`length_penalty`) |
| Lote del top-10 | 24 en Base y 12 en COT. Si un lote no cabe en la GPU, se divide a la mitad y se anota en `registro.json` | Base: igual que BIGRec; COT: decisión del proyecto |
| Criterio de acierto | Por título, normalizado como `calc.py`; cada resultado se verifica corriendo `gao` de `calc.py` sobre el mismo `final_result.json` | criterio de la Tabla 1 del paper |
| Corridas | Una por configuración, sin muestreo | paper, App. E (determinista) |
| Hardware y entorno | AMD Radeon RX 9070 XT (16 GB), `torch 2.14.1+rocm7.14`, `transformers 4.51.3` (la versión de los autores) | celda 4 |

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
- **Etapa 2:** prompt, más el razonamiento recortado antes del primer `###`, más `\n\n### Response: \n`, y desde ahí el título restringido al catálogo. La sección de respuesta se agrega como tokens aparte, así que los últimos 4 tokens son siempre la raíz del trie de BIGRec. Así se reutilizan sin cambios el trie y el procesador de logits de D3.
- La palabra de cada categoría es la de `CATEGORY_DICT` de los autores, por eso CDs dice "musics". La sección *Prompts de ejemplo por dataset* (celdas 24–25) muestra un prompt completo de cada dataset.

## Resultados

### Base y COT en el test completo

Sección *Métricas* (celda 19) para Base y COT de Toys; sección *Métricas de Base y COT en los 4 datasets* (celda 29) para el resto, que repite las 5 filas de la celda 19 con los mismos valores. HR@K y NDCG@K por título.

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

### COT frente a Base, fila a fila

Sección *Métricas de Base y COT en los 4 datasets* (celda 29) y `resultados/base_cot/comparacion_cot_base.json` (las columnas @5 están solo en el JSON). Prueba de McNemar exacta sobre el acierto por fila e intervalo de confianza al 95 % (IC95) por bootstrap de la diferencia de NDCG@10 (COT − Base), con `../latentr3/analisis_pareado.py`.

| Categoría | Mismo top-1 | Listas idénticas | Gana / pierde COT @5 | McNemar p @5 | Gana / pierde COT @10 | McNemar p @10 | Dif. NDCG@10 | IC95 |
|---|---|---|---|---|---|---|---|---|
| CDs | 3119 / 6157 | 2 | 27 / 40 | 0.142 | 45 / 61 | 0.145 | −0.00148 | [−0.00301, 0.00006] |
| Instruments | 6252 / 8313 | 243 | 29 / 77 | 3.5e-06 | 52 / 75 | 0.050 | −0.00159 | [−0.00258, −0.00053] |
| Toys | 5124 / 6738 | 102 | 45 / 50 | 0.682 | 68 / 72 | 0.800 | −0.00018 | [−0.00175, 0.00132] |
| Games | 5010 / 9397 | 13 | 57 / 63 | 0.648 | 79 / 121 | 0.0036 | −0.00112 | [−0.00264, 0.00043] |

- COT no mejora sobre Base en ningún dataset. En Toys y CDs la diferencia no es significativa.
- En Instruments COT empeora en HR@5 (p = 3.5e-06) y en NDCG@10 (el IC95 no incluye el 0), y queda en el borde en HR@10 (p = 0.050).
- En Games COT empeora en HR@10 (p = 0.0036), pero no en HR@5 ni en NDCG@10.
- Instruments y Games son los dos datasets donde parte de la etapa 2 corrió con lote 6.

### Por qué COT no mejora

`analisis_cot.ipynb`, secciones *1. Ítems ya vistos* (celda 3) y *2. Uso del razonamiento de COT* (celda 5).

| Categoría | Objetivo en el historial | Top-1 ya visto: Base / COT | Top-10 ya vistos: Base / COT | El razonamiento cita el historial | Propone un título nuevo del catálogo (filas; de ellas, el objetivo) | Ratings = 5 en el historial |
|---|---|---|---|---|---|---|
| CDs | 3,1 % | 78,1 % / 70,6 % | 27,1 % / 23,2 % | 62,2 % | 98; 1 | 78,9 % |
| Instruments | 0,9 % | 99,8 % / 99,2 % | 41,5 % / 39,3 % | 73,2 % | 0; 0 | 70,0 % |
| Toys | 1,5 % | 99,1 % / 98,3 % | 33,9 % / 36,0 % | 69,1 % | 13; 3 | 72,4 % |
| Games | 2,1 % | 87,9 % / 69,4 % | 24,5 % / 19,7 % | 45,3 % | 286; 1 | 69,1 % |

- **El modelo sin ajustar casi siempre recomienda primero un ítem del historial**, con o sin razonamiento, aunque el objetivo está en el historial solo en el 1–3 % de las filas. Por eso HR@1 queda cerca de 0 y los aciertos vienen de los lugares 2 a 10.
- **El razonamiento no cambia ese patrón.** Entre el 45 % y el 73 % de los razonamientos cita títulos del historial, que la etapa 2 vuelve a escribir. Cuando propone un título nuevo (12–30 % de las filas), casi nunca existe en el catálogo, y entre los 397 que sí existen el objetivo aparece 5 veces.
- **Los ratings dan poca señal:** entre el 69 % y el 79 % son 5.
- **HR@10 según cómo termina el razonamiento** (sección *3. HR@10 según cómo termina el razonamiento*, celda 7): en los razonamientos que cierran con `###` o con EOS, COT queda un poco por debajo de Base en las mismas filas, en los 4 datasets. En los cortados en el tope no hay un patrón común: COT queda por encima en Instruments y Toys, igual en CDs y por debajo en Games.

### Estadísticas del razonamiento de COT

| Corrida | Termina en `###` | Termina en EOS | Termina en el tope | Vacíos | Tokens generados (media / mediana / p90) | Fuente |
|---|---|---|---|---|---|---|
| Prueba rápida, tope 512 (100 filas de Toys) | 70 % | 12 % | 18 % | 0 | 203,46 / 128,5 / 512 | celda 12 |
| Prueba rápida, tope 256 (100 filas de Toys) | 67 % | 10 % | 23 % | 0 | 150,19 / 128,5 / 256 | celda 12 |
| Test completo, CDs (6157 filas) | 74,4 % | 10,7 % | 14,9 % | 0 | 115,518 / 90 / 256 | celda 29 |
| Test completo, Instruments (8313 filas) | 75,3 % | 10,3 % | 14,5 % | 0 | 147,136 / 133 / 256 | celda 29 |
| Test completo, Toys (6738 filas) | 67,3 % | 8,5 % | 24,2 % | 0 | 145,986 / 124 / 256 | celdas 19 y 29 |
| Test completo, Games (9397 filas) | 68,6 % | 20,4 % | 11,0 % | 0 | 117,461 / 97 / 256 | celda 29 |

Tokens de la etapa 2 (media): 410,58 con tope 256 y 463,77 con tope 512 en la prueba rápida (celda 12). En el test completo: 349,804 (CDs), 453,350 (Instruments), 407,877 (Toys) y 373,464 (Games) (celda 29).

### Comparación con las Tablas 1 y 6 del paper

Sección *Comparación con el paper* (celda 21) para Toys; sección *Métricas de Base y COT en los 4 datasets* (celda 29) para los 4 datasets. Los valores del paper son de la Tabla 1; la fila de la Tabla 6 es COT-RL (CoT aprendido con RL) en CDs. Nuestro BIGRec va de referencia.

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

- **Instruments en el paper no sirve de referencia:** las filas Base y COT tienen NDCG > HR (NDCG@10 de 0.0411 y 0.0452 frente a HR@10 de 0.0192 y 0.0199), imposible con un solo ítem relevante.
- **Nuestro Base supera al del paper** en las 3 categorías con referencia válida (CDs, Toys, Games). El paper reporta Base muy por debajo de los modelos tradicionales; nuestro Base queda en HR@10 de 0.0372 a 0.0650.
- **COT frente a Base:** en el paper, COT mejora sobre Base en CDs (HR@10 0.0252 → 0.0406) y en Toys (0.0359 → 0.0496), y empeora en Games (0.0311 → 0.0194). El texto del paper dice que "CoT provides slight improvements", lo que no se cumple en Games. En nuestra replicación COT no mejora en ningún dataset.
- **Nuestro COT frente al del paper:** el nuestro supera al del paper en Toys (HR@10 0.0644 frente a 0.0496) y en Games (0.0354 frente a 0.0194), y queda por debajo en CDs (0.0346 frente a 0.0406).
- **Tabla 6 (CDs):** COT-RL del paper (HR@10 0.0390) queda por encima de nuestro COT (0.0346) y de nuestro Base (0.0372). COT-RL no se replicó.

## Desviaciones que afectan la lectura de los resultados

- **Prompts propios:** el paper no publica los prompts de Base ni de COT, y el repositorio de los autores no tiene código para ellos. La comparación con la Tabla 1 mide qué tan cerca queda el resultado, no si es el mismo método.
- **Decodificación de la Tabla 1 no publicada:** el paper no dice cómo decodifica Base ni COT, ni cómo obtiene el top-10 de COT. Aquí es restringida al catálogo con 10 beams. Hipótesis sin verificar: si los autores generaron texto libre y buscaron después el título más parecido del catálogo, eso podría explicar que su Base rinda menos que el nuestro y que su COT sí mejore sobre su Base en CDs y Toys.
- **Rec-SAVER es otra tarea:** predice ratings con PaLM 2-M y reseñas. Aquí se usa un modelo de 1,5B sin reseñas ni metadata.
- **Modelo base sin instrucciones:** puede no seguir el formato, repetirse o copiar títulos del historial en el razonamiento. No se usa penalización por repetición, que el paper no especifica.
- **Tope de 256 tokens:** termina en el tope el 14,9 % de los razonamientos en CDs, el 14,5 % en Instruments, el 24,2 % en Toys y el 11,0 % en Games (celda 29). Un razonamiento cortado puede cambiar el título.
- **Lote reducido en COT de Instruments y Games:** en la etapa 2 (título), el lote bajó de 12 a 6 por falta de memoria y se mantuvo así hasta el final de la parte de 256 filas. Afectó a 33 de 33 partes y 7941 de 8313 filas (95,5 %) en Instruments, y a 19 de 37 partes y 3001 de 9397 filas (31,9 %) en Games. En Toys y CDs no hubo lotes reducidos (`analisis_cot.ipynb`, sección 4; log en la celda 27). El razonamiento (etapa 1, lote 64) no se redujo en ningún dataset. El efecto sobre el top-10 no se midió, y son justo los dos datasets donde la diferencia con Base es significativa.
- **El top-10 depende del tamaño del lote**, por el padding en bf16. En BIGRec cambiaron 82 de 100 filas entre lotes de 24 y de 1 (sin output guardado; ver el README de `../bigrec/`). Por eso los lotes quedan fijos.
- **Recompras:** el objetivo entre comillas aparece en el prompt en el 3,1 % (CDs), 0,9 % (Instruments), 1,5 % (Toys) y 2,1 % (Games) de las filas de test (celda 9). Es parte de los datos y también afecta a los demás baselines.
- **Medición de tiempo distinta a la del paper:** el paper mide con 100 muestras, 1 A100 y lotes de 4 (App. G). Aquí se usan lotes de 24 (Base), 64 (razonamiento) y 12 (título) en una RX 9070 XT.
- **Entorno distinto:** ROCm y torch 2.14 en vez de A100 y torch 2.6.

## Adaptaciones respecto de la fuente

**Fuentes.** El paper define Base como "directly prompts the backbone LLM to perform the recommendation task" y COT como "the zero-shot version of Rec-SAVER, which uses CoT reasoning to prompt the LLM for recommendation, i.e., instructing the LLM to produce a reasoning process before generating the final results" (App. B), con Qwen2.5-1.5B. Rec-SAVER (Tsai et al., *Leveraging LLM reasoning enhances personalized recommender systems*, Findings of ACL 2024, https://aclanthology.org/2024.findings-acl.780/) predice el rating (1–5) de un ítem dado con PaLM 2-M zero-shot sobre Amazon Beauty y Movies/TV, no el siguiente ítem. Su prompt (Tabla 12) lleva por ítem del historial título, brand, categories, description, price, rating y reseña, más la metadata del ítem nuevo, y pide `### Reason ###` y después `### Rating ###`. No especifica la decodificación del zero-shot.

Del código de D3 ([DecodingMatters](https://github.com/SAI990323/DecodingMatters) `585c842`) se reutilizan sin modificar `D3Dataset` y `CFEnhancedLogitsProcessor`, mediante `../bigrec/bigrec_baseline.py`.

Cambios respecto de Rec-SAVER (Tabla 12):

| Cambio | Motivo | Efecto esperado en los resultados |
|---|---|---|
| Se quita la metadata del ítem nuevo | En recomendación del siguiente ítem sería el objetivo: fuga | Evita una fuga que inflaría COT |
| La pregunta pasa de "how they will rate the new product?" a "write the title of the new item" | Otra tarea | Razonamiento orientado al título, no al rating |
| Salida `### Reason: ` y `### Response: ` con el título entre comillas, en vez de `### Reason ###` y `### Rating ###` | Estilo de encabezados de D3; `### Response: \n` es la raíz del trie | Permite reutilizar el trie de BIGRec |
| Historial con títulos entre comillas y `(rating: N)`, en vez de un bloque con título, brand, categories, description, price, rating y reseña por ítem | Alineado con D3 y con lo que ven los demás LLM del proyecto | Menos información que Rec-SAVER; su propia ablación indica que sin reseñas el razonamiento casi no ayuda |
| Preámbulo de D3 en vez del de Rec-SAVER | Alineado con el repositorio de los autores | Sin efecto medido |
| El prompt termina en `### Reason: \n` | Un modelo base completa texto; no sigue instrucciones de formato | Sin efecto medido |
| Lote del top-10 de COT de 12, no de 24 | Los prompts de la etapa 2 miden unos 410 tokens con el razonamiento (celda 12); con lote 24 no cupieron en 16 GB en la prueba rápida (sin output guardado: la celda 11 ya corre con lote 12) | El top-10 depende del tamaño del lote; el lote queda fijo y se anota en `registro.json` |
| Se descarta el catálogo de ratings de Rec-SAVER | Es otra tarea y otro modelo | Ninguno sobre la tarea de este proyecto |
| Tope del razonamiento de 256 tokens | Decisión del proyecto, revisada con la prueba rápida (celda 12): con 512 se cortaba el 18 % y con 256 el 23 % | Un razonamiento cortado puede cambiar el título |

## Verificaciones

| Verificación | Qué comprueba | Resultado |
|---|---|---|
| 1. Prompts de Base alineados con el trie | Todos los prompts terminan en la raíz del trie y los títulos generables son exactamente los del catálogo | Correcta en los 4 datasets (celda 9) |
| 2. Prompt de COT reducido igual al de D3 | Sin ratings ni razonamiento, COT da los mismos tokens que `D3Dataset` en 200 filas de cada split | Correcta en los 4 datasets (celdas 9 y 25) |
| 3. Etapa 2 de COT alineada con el trie | La etapa 2 termina en la raíz del trie con razonamientos de distintas formas | Correcta en los 4 datasets (celdas 9 y 25) |
| 4. Sin fuga del título objetivo en el prompt | El objetivo entre comillas no aparece en ningún prompt salvo las recompras | Correcta; recompras 3,1 % (CDs), 0,9 % (Instruments), 1,5 % (Toys), 2,1 % (Games) (celda 9) |
| 5. Métricas iguales a `calc.py` | Las métricas coinciden con `calc.py` y no hay títulos fuera del catálogo | Correcta: 0 títulos fuera del catálogo en la prueba rápida (celda 11) y en el test completo (celdas 19 y 29) |
| 6. Tope de 256 como prefijo del de 512 | Con greedy y los mismos lotes, el razonamiento con tope 256 es el comienzo del de 512 (solo en la prueba rápida) | 77 idénticos y 23 cortados en 256 que son prefijo del de 512 (celda 12) |

## Costos medidos

GPU: AMD Radeon RX 9070 XT (16 GB). RAM: no medida. Los tiempos y la memoria de cada corrida completa salen de su `registro.json` (celdas 19 y 29).

| Etapa | Memoria GPU | Tiempo | Fuente |
|---|---|---|---|
| Prueba rápida, Base (100 filas de Toys) | 8,63 GB | 0,309 s por fila | celda 11 |
| Prueba rápida, COT-256 | 10,02 GB | 0,750 s por fila (0,2045 razonamiento + 0,545 título) | celda 11 |
| Prueba rápida, COT-512 | 12,84 GB | 1,617 s por fila (0,440 razonamiento + 1,177 título) | celda 11 |
| Base, CDs (6157 filas) | 8,54 GB | 0,306 h (0,179 s por fila) | celda 19 |
| Base, Instruments (8313 filas) | 11,22 GB | 0,790 h (0,342 s por fila) | celda 19 |
| Base, Toys (6738 filas) | 9,47 GB | 0,486 h (0,260 s por fila) | celda 19 |
| Base, Games (9397 filas) | 9,32 GB | 0,579 h (0,222 s por fila) | celda 19 |
| COT-256, Toys (6738 filas) | 10,44 GB | 1,322 h (0,706 s por fila; 0,192 de razonamiento) | celdas 19 y 29 |
| COT-256, CDs (6157 filas) | 9,68 GB | 0,968 h (0,566 s por fila; 0,169 de razonamiento) | celda 29 |
| COT-256, Instruments (8313 filas) | 10,51 GB | 1,889 h (0,818 s por fila; 0,205 de razonamiento); título con lote 6 en el 95,5 % de las filas | celda 29 |
| COT-256, Games (9397 filas) | 10,00 GB | 1,660 h (0,636 s por fila; 0,187 de razonamiento); título con lote 6 en el 31,9 % de las filas | celda 29 |

- **COT frente a Base:** 2,4× en la prueba rápida (celda 14); el paper reporta ~25× en Toys y ~30× en Games, con lotes de 4 (Sec. 4.2 y App. G). En el test completo (s por fila, celda 29): CDs 0,566 frente a 0,179 (3,2×), Instruments 0,818 frente a 0,342 (2,4×), Toys 0,706 frente a 0,260 (2,7×) y Games 0,636 frente a 0,222 (2,9×).
- **Referencia:** BIGRec en Toys tardó 0,256 s por fila (1724 s para 6738 filas, lotes de 24) (celda 14).

## Problemas conocidos

| Problema | Causa | Solución o estado | Efecto en los resultados |
|---|---|---|---|
| Avisos `HIPCachingAllocator ... memory allocation failed with OOM` en las celdas 11, 17 y 27 | El pico de memoria se acerca a los 16 GB (total del dispositivo 17095983104 bytes) | El asignador se recupera solo. En las celdas 11 y 17 y en COT de CDs no hubo lotes reducidos (celdas 19 y 29). En COT de Instruments y Games, la etapa 2 bajó de lote 12 a 6 | Esas filas no corrieron con la configuración de Toys y CDs; efecto no medido |
| Top-10 sensible al tamaño del lote | Padding en bf16 | Lotes fijos (24, 64 y 12) anotados en `registro.json` | Cambiar el lote puede cambiar el top-10 |
| NDCG > HR en el paper (Instruments, Base y COT) | Imposible con un solo ítem relevante; error del paper | No se usa como referencia | La comparación en Instruments no es válida |
| 11,0–24,2 % de los razonamientos cortados en el tope de 256 tokens | Modelo base sin instrucciones que no cierra el razonamiento | Se deja el tope en 256 (decisión del proyecto) | Posible subestimación de COT respecto de un tope mayor |
| Aviso `rocSHMEM Could not open libnuma` (celda 2 y celda 1 de `analisis_cot.ipynb`) | Falta `libnuma` | Sin acción; `sudo apt install libnuma1` lo quita (README raíz) | Ninguno observado |
