# LatentR3 (`latentr3.ipynb`, `rl_variantes.ipynb`, `simulacion_perdida_rl.ipynb`)

LatentR3 (Xu et al., 2025) agrega a Qwen2.5-1.5B una capa de atención, **LatentRATT**, que produce un token latente de razonamiento (`<|Thought|>`) a partir de los estados ocultos del prompt. Se entrena en dos etapas: un SFT de todo el modelo y un RL (LR-GRPO) que solo ajusta LatentRATT. Se evalúa con decodificación restringida al catálogo, como BIGRec.

Por dataset se evalúan tres variantes: "only SFT" (LatentR3 solo con el SFT, sin RL; Tabla 2 del paper), LatentR3 (BIGRec + LatentR3, Tabla 1) y D3 + LatentR3 (Tabla 1). Cada dataset tiene su propio modelo, entrenado desde Qwen2.5-1.5B base.

**Estado:** corrido completo en Toys y en CDs (SFT, RL y las tres evaluaciones). Games e Instruments quedan fuera de alcance. En ninguno de los dos datasets el RL cambia el acierto respecto del SFT (ver [Resultados](#resultados)). La exploración del RL en Toys (`rl_variantes.ipynb`, desviaciones del paper) tampoco mejora sobre el SFT. Los JSON están en [`../../resultados/latentr3/`](../../resultados/latentr3/).

## Cómo correrlo

1. **Entorno:** `.venv-rocm` o `.venv-cuda` (ver el [README raíz](../../README.md)), con `transformers==4.51.3` y `trl==0.16.1`. El trainer parcheado depende de esa versión de TRL. El modelo base `Qwen/Qwen2.5-1.5B` debe estar en la caché de Hugging Face. En local, el notebook trabaja sin conexión (`HF_HUB_OFFLINE=1`) y deja visible solo la GPU 0.
2. **Código de los autores:** `repo_latentr3/` clonado en el commit `c558b44` (ver [Fuente y versión](#fuente-y-versión)). Opcional, para la verificación del prompt: `DecodingMatters/` en la raíz, como para BIGRec.
3. **Directorio de trabajo:** `notebooks/latentr3/`. Los datos se leen desde `../../repo_latentr3/data`. El notebook importa `../baseline_comun.py` y `../bigrec/bigrec_baseline.py`.
4. **Otros procesos:** conviene cerrar los kernels de otros notebooks antes de entrenar. El escritorio y otros procesos ocupan ~1,4-1,9 GB de la GPU (sin output guardado).
5. Ejecutar las secciones de cada notebook según las tablas de abajo. Las celdas se numeran desde 0.

### [`latentr3.ipynb`](latentr3.ipynb)

`DATASETS = ['toys_data']` (celda 3) define qué datasets se entrenan y evalúan; agregar uno no toca los demás. CDs tiene sus propias secciones al final, para no reemplazar los outputs de Toys: se lanzan reiniciando el kernel, corriendo *Entorno y configuración* (celdas 2–4) y luego las celdas de CDs.

| Sección (celda con output) | Qué hace | Qué cifra o JSON respalda | Tiempo | Memoria GPU |
|---|---|---|---|---|
| *Entorno y configuración* (celdas 2–4) | Importa, verifica los sha256 del código de los autores y muestra las versiones | torch 2.14.1+rocm7.14, transformers 4.51.3, trl 0.16.1 (celda 4) | — | — |
| *Datos* (celda 6) | Compara los conteos con la Tabla 3 del paper | Filas de Toys iguales a la Tabla 3 | — | — |
| *Verificaciones sin GPU* (celdas 8–10) | Comprueba el código parcheado en la CPU, con modelos diminutos (ver [Verificaciones](#verificaciones-sin-gpu)) | Largos de Toys: máximo 366 tokens (celda 9) | — | CPU |
| *Prueba rápida* (celdas 12–16) | SFT, evaluación y RL en pocas filas de Toys; vuelve a estimar las horas (opcional) | 0 títulos fuera del catálogo; solo cambia LatentRATT en el RL (celda 14) | sin medir | 9,73 GB (SFT), 13,46 GB (evaluación con lotes de 24), 8,52 GB (RL) |
| *Etapa 1: SFT* (celda 18) | SFT de Toys | Loss de `valid` por época 0.7311 / 0.5729 / 0.6205; `sft/entrenamiento.json` | 6,73 h | 9,76 GB |
| *Evaluación del SFT (fila "w/o RL (only SFT)" de la Tabla 2)* (celda 20) | Evalúa el only SFT de Toys | `sft/predicciones/test/` | 2334 s | 8,94 GB |
| *Etapa 2: LR-GRPO* (celda 22) | RL de Toys con lr 1e-5 | 1684 pasos; recompensa −1.608303 (primeros 50 pasos) y −1.558906 (últimos 50); `rl_1e-5/entrenamiento.json` | 6,77 h | 9,62 GB |
| *RL con lr 5e-5 en Toys (segunda corrida)* (celda 24) | RL de Toys con lr 5e-5, que colapsa | Recompensa de los últimos 50 pasos −1.490870e+06; `rl_5e-5/entrenamiento.json` | 1,86 h (sesión que terminó la época) | 9,61 GB |
| *Evaluación del RL y de D3 + LatentR3* (celda 27) | Evalúa el modelo del RL de Toys dos veces | `rl_1e-5/predicciones/test/` y `test_d3/` | 2503 s y 2325 s | 12,05 y 9,01 GB |
| *Evaluación del RL con 5e-5* (celdas 29–30, sin output) | No se corrió: la corrida colapsó | — | — | — |
| *Métricas* (celda 32) | Métricas de Toys, verificadas con `calc.py` | Tabla de Toys de [Resultados](#resultados) | — | — |
| *Comparación con el paper* (celda 34; la 35 no tiene output) | Toys frente a las Tablas 1 y 2 y a nuestro BIGRec y D3 | Mejora relativa media | — | — |
| *Diagnóstico del RL: ¿el ruido del token latente cambia la recompensa?* (celda 37) | Mide el efecto del ruido y del token latente, sin entrenar | `diagnostico_ruido.json`; tabla de [Diagnóstico del RL](#diagnóstico-del-rl) | 23 s | 3,40 GB |
| *LatentR3 en CDs_and_Vinyl: SFT y su evaluación* (celdas 39–41) | Verificaciones, SFT y evaluación del only SFT en CDs | Loss de `valid` 1.1998 / 1.0248 / 1.2496 (celda 40); métricas del only SFT (celda 41); `CDs_and_Vinyl/sft/` | SFT 5,76 h; evaluación 0,42 h | 9,74 GB; 8,09 GB |
| *LatentR3 en CDs_and_Vinyl: RL y su evaluación* (celdas 43–45) | RL de CDs, sus dos evaluaciones y la comparación pareada (la 45 solo usa CPU) | 1539 pasos (celda 43); métricas (celda 44); `CDs_and_Vinyl/analisis_pareado.json` (celda 45) | RL 3,25 h (sesión que retomó desde el paso 200); evaluaciones 1485 y 1414 s | 8,82 GB; 11,18 y 8,17 GB |
| *LatentR3 en Toys_and_Games: comparación pareada* (celda 47) | Recalcula la comparación pareada de Toys y comprueba que coincide con el JSON | `Toys_and_Games/analisis_pareado.json` | segundos (CPU) | — |

- Los tiempos y la memoria de las evaluaciones salen del `registro.json` de cada carpeta de predicciones; los del entrenamiento, del output de la celda.
- **Prueba rápida:** en Toys, con 1024 filas de `train` (8 pasos por época), 256 de `valid`, 100 de `test` y 64 prompts para el RL (2 pasos). Escribe en `checkpoints/latentr3/_prueba/` y lo borra al final (`BORRAR_PRUEBA`).
- **Retomar:** volver a correr la celda. Cada etapa continúa desde su último checkpoint y se salta si `entrenamiento.json` dice que terminó. La evaluación se salta las partes de 256 filas ya escritas. Se pierde hasta 1 época del SFT o 200 pasos del RL.
- **Revisar el RL mientras corre**, desde la raíz del repositorio (solo lee los `trainer_state.json`): `python notebooks/latentr3/revisar_rl.py checkpoints/latentr3/<categoría>/rl_1e-5`. Resume `recompensa_s1`, `grad_norm` y la suma acumulada del lr por bloques de 50 pasos.
- **Funciones alternativas:** `entrenar_sft`, `evaluar_categoria` y `entrenar_rl` aceptan un dataset, un modelo, un congelamiento y un trainer alternativos; `entrenar_rl` acepta además `config_extra` y `callbacks`, y `entrenar_sft`, `args_extra`. Los usan LatentR3-SFT + SigLIP ([`../multimodal/README.md`](../multimodal/README.md)) y `rl_variantes.py`. Con los valores por defecto, el comportamiento no cambia.

### [`rl_variantes.ipynb`](rl_variantes.ipynb): exploración del RL

Prueba en Toys variantes del RL dirigidas a cada causa del [Diagnóstico del RL](#diagnóstico-del-rl). **Todas son desviaciones del paper.** Parten del SFT de Toys, con LatentRATT en fp32, lr 1e-5 y un monitor de la recompensa sin ruido en 256 prompts fijos de `valid` cada 100 pasos. El código está en `rl_variantes.py`. Escribe en `checkpoints/latentr3/Toys_and_Games/rl_variantes/` y copia los resultados a `resultados/latentr3/Toys_and_Games/rl_variantes/`.

| Sección (celda con output) | Qué hace | Qué cifra o JSON respalda | Tiempo | Memoria GPU |
|---|---|---|---|---|
| *Entorno* (celdas 2–3) | Importa y ubica los datos | — | — | — |
| *Verificaciones sin GPU* (celda 5) | Comprueba el código de las variantes en la CPU | Solo las 5 primeras tienen output | segundos | CPU |
| *0. Barrido de σ* (celda 7) | Mide cuánto varía la recompensa con cada σ y elige σ | σ elegido: 8.0; `barrido_sigma.json` | — | — |
| *Prueba rápida* (celda 9) | 2 pasos de cada configuración nueva | Solo cambia LatentRATT | — | 11,50 GB (ventaja contra la muestra sin ruido), 10,72 GB (recorte de PPO activo), 9,02 GB (control) |
| *1. Corridas cortas* (celda 11) | RL con ventaja contra la muestra sin ruido (`B_grupo`), 400 pasos | Monitor por paso; `B_grupo/` | 9,82 s por paso (~67 min) | 12,43 GB |
| *1b. Escalera: ¿el problema está en la comparación por batch, en la PPL o en la Eq. 8?* (celda 13) | `F_score`, `E_grupo_centrada` y `A_sigma`, con corte temprano | Monitor por paso; `<variante>/monitor.json` | 5,50 / 9,76 / 9,72 s por paso | 3,92 / 9,14 / 9,13 GB |
| *2. Control: 1 época más del SFT, solo en LatentRATT* (celda 15) | Control con la pérdida del SFT | 421 pasos; `eval_loss` 0.5741 | 6,67 s por paso (49 min) | 4,97 GB |
| *3. Resumen en `valid`* (celda 17) | Resumen de `B_grupo` en `valid` | Recompensa final de `B_grupo` | — | — |
| *3b. Resumen tras la escalera* (celda 19) | Mide todas las variantes en los mismos 256 prompts de `valid` | `resumen_valid.json`; tabla de [Exploración del RL](#exploración-del-rl) | — | — |
| *4. Evaluación en `test` de las variantes de la escalera* (celda 21) | Evalúa en `test` las tres de la escalera y las compara fila a fila con el only SFT | `resumen_test.json` y `<variante>/comparacion_test.json` | 4002,8 / 3718 / 2405 s | 9,03 GB |

Los tiempos de la sección 4 salen de los `registro.json`. Cada corrida se salta si ya terminó y, si se corta, se retoma desde su último checkpoint (cada 200 pasos). `CORRER`, `CORRER_ESCALERA` y `EVALUAR_TEST` definen qué se lanza.

### [`simulacion_perdida_rl.ipynb`](simulacion_perdida_rl.ipynb)

Simula en la CPU, con un modelo simplificado, si la pérdida de la Eq. 8 sube o baja la recompensa, frente al gradiente de política de la gaussiana del latente. El código está en `simulacion_perdida_rl.py`. No escribe archivos.

| Sección (celda con output) | Qué hace | Qué cifra respalda | Tiempo |
|---|---|---|---|
| *Resultados* (celdas 3–4) | 32 configuraciones de 2000 pasos | Cambio del log-prob medio por configuración | 5,84 s |
| *Resumen* (celda 6) | Cuenta las configuraciones que mejoran y empeoran | Pérdida de los autores: 0 de 16 mejoran; gradiente de política: 8 de 8 desde el punto alejado | — |
| *Trayectoria desde el punto alejado* (celda 8) | Gráfico del log-prob por paso en 4 configuraciones | — | 1,96 s |

## Qué produce

En `checkpoints/latentr3/<categoría>/` (ignorado por git):

- `sft/trainer/`: checkpoints por época (~9 GB cada uno, como máximo 2); se borran al terminar. `sft/modelo/`: la mejor época (~3,1 GB). `sft/entrenamiento.json` y `sft/predicciones/test/`.
- `rl_1e-5/trainer/`: un checkpoint cada 200 pasos, como máximo 2; se borran al terminar. `rl_1e-5/modelo/`, `rl_1e-5/entrenamiento.json`, `rl_1e-5/predicciones/test/` (LatentR3) y `rl_1e-5/predicciones/test_d3/` (D3 + LatentR3).
- `rl_5e-5/` (solo Toys): guarda todos los checkpoints y no borra `trainer/`.

Copias versionadas en [`../../resultados/latentr3/`](../../resultados/latentr3/), una carpeta por dataset (`Toys_and_Games/`, `CDs_and_Vinyl/`):

- `sft/` y `rl_1e-5/`: `entrenamiento.json` (loss o recompensa por paso, tiempos y memoria) y `predicciones/` (`final_result.json` y `registro.json` de cada evaluación). En CDs, la celda 45 hace la copia.
- `analisis_pareado.json`: comparación pareada, recompensa por tramos y cambio de pesos del SFT al RL. El de Toys lo escribió `analisis_pareado.py` desde la terminal, y la celda 47 lo comprueba sin reescribirlo; el de CDs lo escribe la celda 45, que guarda la versión sin el RL en `analisis_pareado_sin_rl.json`.
- Solo Toys: `rl_5e-5/entrenamiento.json` (celda 24), `diagnostico_ruido.json` (celda 37) y `rl_variantes/` (exploración del RL: `barrido_sigma.json`, `resumen_valid.json`, `resumen_test.json` y una carpeta por variante).
- [`_tiempo/`](../../resultados/latentr3/_tiempo/) y [`_tiempo_rl/`](../../resultados/latentr3/_tiempo_rl/): prueba de tiempo previa en Toys, hecha con scripts que no están en el repositorio.

Los pesos (`modelo/`) y los estados del entrenador (`trainer/`) no se versionan.

## Fuente y versión

- Repositorio de origen: [xuwenxinedu/R3](https://github.com/xuwenxinedu/R3), commit `c558b44`, copia local en `repo_latentr3/`. Para clonarlo desde la raíz: `git clone https://github.com/xuwenxinedu/R3 repo_latentr3 && git -C repo_latentr3 checkout c558b44`.
- `cargar_autores` (en `latentr3.py`) verifica los sha256 de los originales y de las copias parcheadas antes de importar. Si alguno no coincide, el notebook falla.
- Dos archivos se usan desde una **copia parcheada** en [`autores/`](autores/), con el diff contra el original en [`autores/cambios.diff`](autores/cambios.diff). El resto se carga sin modificar.
- Los argumentos de los scripts de los autores están copiados en `latentr3.py` con su línea de origen. Los hiperparámetros del SFT son los de BIGRec.

| Archivo de `repo_latentr3/` | sha256 (original) | Uso |
|---|---|---|
| `src/latent/reasoning_dataset.py` | `304eb670ae6a07e7a9107ea6c63d6e98834fcee82ab754a6dd7978927d1821cf` | Dataset del SFT, sin modificar |
| `src/latent/LogitProcesser.py` | `b55afbf044b8439fd4104df9810a69c37f094545581b7a0a5664118e6f236fdf` | Trie y procesador de logits, sin modificar |
| `src/latent/layers.py` | `0f25b70259ad4e83cc2d15096b5a742a76e255300b9286d6f0cf67a528dfa890` | Referencia de LatentRATT para las verificaciones, sin modificar |
| `src/grpo_attention_tuning/latent_grpo_dataset.py` | `da22298274630b4caadff9bad14c40291f39d4195a8b91f5aa9a09222996efa3` | Dataset del RL, sin modificar |
| `src/grpo_attention_tuning/latent_grpo_processor.py` | `12b66dc81bbfeaae2173cde70a853a02961e6a6929b7f1d063331552e0fa6862` | Sin modificar |
| `src/utils/calc.py` | `da8236af2ae792a2adaf2055cb10879baa1b67adc1e09721750cff3be2853e14` | Métricas de verificación, sin modificar |
| `src/grpo_attention_tuning/model.py` | `df344ddda8c0ea369791c8aee0d5b7072596ae2806f2674524b5fbd82bc8b46b` | Original de la copia parcheada |
| `src/grpo_attention_tuning/grpo_trainer.py` | `13ad92b83222bccdb44caf1ba481229ef63d646afbdcc1c9c6c401ab31cc0193` | Original de la copia parcheada |

| Copia parcheada | sha256 |
|---|---|
| `autores/model.py` | `fcff9e4d2e6a6e9b6cd21ca3133ec4d720360e574d5cfd98c44d7cc04d106081` |
| `autores/grpo_trainer.py` | `fb60ebcb62a8064f13feee2cbe47da04c377b36bc631b454b382ce695678aee6` |

## Configuración

"Paper" cita sección o apéndice; "repo" es el código de los autores (`latent_attention_train.py`, `train_noise_grpo.py`, `attention_grpo.sh`, `latent_train.sh`).

| Parámetro | Valor | Fuente |
|---|---|---|
| Modelo base | `Qwen/Qwen2.5-1.5B` (base, no Instruct), bf16 | paper, App. B |
| Token latente | 1 token `<\|Thought\|>`, id `len(tokenizer)-1` | paper, Sec. 4.2 (N = 1); repo `reasoning_dataset.py:122` |
| LatentRATT | Una cabeza d×d con Q, K y V con bias, RoPE base 1000; query = último token del prompt; 3(d²+d) parámetros | el paper no la especifica; repo `layers.py:32-120`; el autor la confirma en el issue #1 |
| Datos | Los mismos CSV de `repo_latentr3/data/` que los baselines, sin re-split | decisión del proyecto |
| Prompt | `LatentRDataset` (SFT) = `D3Dataset` (RL), con sus erratas; `cutoff_len` 512 | el paper no lo especifica; repo |
| **SFT** | | |
| Pérdida | Entropía cruzada sobre `"título"\n` + EOS, modelo completo; el gradiente pasa por los dos pases | paper, Sec. 3.2.1 (Eq. 4); repo `layers.py:145-158` |
| lr | 3e-4, sin grilla | decisión del proyecto; el autor lo confirma en el issue #2 (grilla del paper: {3e-3, 3e-4, 3e-5}, App. B) |
| Batch | 128 filas efectivas; micro-batch 2 con acumulación 64 | batch: repo, issue #2; micro-batch: decisión del proyecto por memoria |
| Épocas | ≤ 3 épocas, loss de `valid` por época, paciencia 1, se queda con la mejor época | paper, App. B (paciencia 1); repo (3 épocas) |
| Scheduler | Lineal con warmup de 20 pasos | repo (default de HF) |
| Optimizador | AdamW con los estados en la RAM (`AdamWEnCPU`) | paper, App. B (AdamW); estados en la RAM: decisión del proyecto por memoria |
| Memoria | Gradient checkpointing no reentrante; `valid` en lotes de 4, como los autores | decisión del proyecto; repo |
| **RL (LR-GRPO)** | | |
| Parámetros entrenables | Solo LatentRATT (`model.model`, embeddings y `lm_head` congelados); 7 082 496 parámetros | paper, Sec. 3.2.2; repo `train_noise_grpo.py:73-76`; prueba rápida (celda 14) |
| Muestreo | K = 8 muestras del token latente; la primera sin ruido; σ = 1,5 | el paper no especifica K ni σ (Eq. 5); repo `grpo_trainer.py:129-133` |
| Recompensa | Menos la perplejidad (−PPL) del título objetivo con la política actual, sin generar | paper, Eq. 6; repo `grpo_trainer.py:156` |
| Ventaja | Recompensa menos la media de las muestras sin ruido de los grupos del micro-paso, dividida por la norma (ventaja por batch) | paper, Eq. 7 ("batch" sin tamaño); repo |
| KL y clip | β = 0; clip 0,2 / 0,28, inactivo con `num_iterations` 1 | paper (KL cero); repo, script |
| lr | 1e-5, sin grilla | decisión del proyecto. En Toys colapsaron 5e-4 (el que el autor sugiere para CDs en el issue #2), 1e-4 y 5e-5 (ver [Problemas conocidos](#problemas-conocidos)). Grilla del paper: {1e-5, 1e-4, 5e-4}, App. B |
| Batch | 256 filas por paso (32 prompts × 8); micro-batch 16 (2 grupos) con acumulación 16 | el paper no lo especifica; repo; micro-batch: 2 GPUs simuladas |
| Scheduler y épocas | Coseno con warmup 200, 1 época, modelo final; checkpoint cada 200 pasos | el paper no lo especifica; repo `train_noise_grpo.py:128,151` |
| Validación | Ninguna (`eval_strategy="no"`) | decisión del proyecto, como los autores |
| Longitudes | `max_prompt_length` 512, `max_completion_length` 256, temperatura 1,0 | el paper no lo especifica; repo |
| Gradient checkpointing | No | decisión del proyecto: cabe en 16 GB (ver [Costos medidos](#costos-medidos)) |
| **Evaluación** | | |
| Decodificación | Beam search de 10 beams restringido al catálogo con un trie de 5 tokens, `max_new_tokens` 128 | paper, App. B (restringida); repo `latent_attention_eval.py`, `noise_eval.py` |
| Lotes | 12 en las dos evaluaciones (SFT y RL) | RL: repo `attention_grpo.sh`. SFT: `latent_train.sh` usa 24, que no cabe en 16 GB (decisión del proyecto) |
| LatentR3 | `length_penalty` 1,0 | repo `latent_attention_eval.py:32`, `noise_eval.py` |
| D3 + LatentR3 | `length_penalty` 0,0 sobre el modelo del RL, sin ensemble con un modelo tradicional | paper, App. B (D3 sin ensemble); el valor 0,0 es una deducción del proyecto (base: `evaluate2.sh` de D3, sin `guidance_scale`) |
| Criterio de acierto | Por título; cada `final_result.json` se verifica con `gao` de `calc.py` | criterio de la Tabla 1; decisión del proyecto |
| **General** | | |
| Semilla | 42; una sola corrida, no determinista (kernels de GPU) | decisión del proyecto; el paper reporta una corrida determinista (App. E) |
| Hardware | 1 AMD Radeon RX 9070 XT de 16 GB (el paper usa 2 A100) | celda 4; paper, App. B |
| Entorno | torch 2.14.1+rocm7.14, `transformers==4.51.3`, `trl==0.16.1` | celda 4; versiones: repo `environment.yaml` |

El paper no especifica σ, K, el batch, las épocas, el scheduler, la arquitectura interna de LatentRATT ni el lr elegido de la grilla.

## Resultados

Criterio por título. Toys: 6738 filas de `test`; CDs: 6157. En las tres variantes de los dos datasets hay 0 títulos fuera del catálogo y 0 repetidos, y las métricas coinciden con `calc.py`. Toys: secciones *Métricas* (celda 32) y *Comparación con el paper* (celda 34). CDs: celdas 41 (only SFT), 44 (RL) y 45 (comparación).

| Dataset | Variante | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|
| Toys | only SFT | 0.0760 | 0.1067 | 0.0561 | 0.0660 |
| Toys | LatentR3 (RL, lr 1e-5) | 0.0767 | 0.1067 | 0.0565 | 0.0662 |
| Toys | D3 + LatentR3 | 0.0901 | 0.1141 | 0.0662 | 0.0740 |
| Toys | LatentR3 (RL, lr 5e-5) | colapsó desde el paso ~496; terminó la época, pero no se evaluó | | | |
| Toys | Nuestro BIGRec (referencia) | 0.0770 | 0.1060 | 0.0563 | 0.0657 |
| Toys | Nuestro D3 (referencia) | 0.0873 | 0.1153 | 0.0649 | 0.0740 |
| CDs | only SFT | 0.0791 | 0.0966 | 0.0642 | 0.0698 |
| CDs | LatentR3 (RL, lr 1e-5) | 0.0791 | 0.0975 | 0.0643 | 0.0702 |
| CDs | D3 + LatentR3 | 0.1163 | 0.1337 | 0.0928 | 0.0985 |
| CDs | Nuestro BIGRec (referencia; evaluado en una T4 de Colab, fp16) | 0.0822 | 0.1025 | 0.0664 | 0.0730 |
| CDs | Nuestro D3 (referencia; ídem) | 0.1109 | 0.1299 | 0.0904 | 0.0966 |

- Con 10 beams solo hay 10 predicciones, así que HR@20 y NDCG@20 de las celdas 32 y 41 son iguales a @10.
- SFT: loss de `valid` por época, Toys 0.7311 / 0.5729 / 0.6205 (celda 18) y CDs 1.1998 / 1.0248 / 1.2496 (celda 40). En los dos se usa la época 2, igual que en nuestro BIGRec de Toys (0,5748 en la época 2).
- La "mejora relativa media" de la celda 34 (+0,4 % del RL sobre BIGRec y +1,1 % de D3 + LatentR3 sobre D3) está dentro del ruido.

### LatentR3: comparación pareada en Toys

Fila a fila sobre las mismas 6738 filas: McNemar exacto para HR y bootstrap de 2000 muestras (semilla 0) para el intervalo de confianza al 95 % (IC95) de la diferencia de NDCG@10. Sección *LatentR3 en Toys_and_Games: comparación pareada* (celda 47) y [`analisis_pareado.json`](../../resultados/latentr3/Toys_and_Games/analisis_pareado.json).

| Comparación | HR@5: filas que gana / pierde (p) | HR@10: gana / pierde (p) | Diferencia de NDCG@10 (IC95) |
|---|---|---|---|
| only SFT → LatentR3 | 9 / 4 (0,27) | 7 / 7 (1,0) | +0,00016 (−0,00030; +0,00063) |
| Nuestro BIGRec → only SFT | 75 / 82 (0,63) | 111 / 106 (0,79) | +0,00038 (−0,00194; +0,00269) |
| Nuestro D3 → D3 + LatentR3 | 98 / 79 (0,18) | 104 / 112 (0,63) | +0,00002 (−0,00233; +0,00220) |
| LatentR3 → D3 + LatentR3 | 141 / 51 (6e-11) | 77 / 27 (1e-6) | +0,00783 (+0,00580; +0,01005) |

- **El RL no cambia el acierto en Toys.** Entre el SFT y el RL ninguna diferencia es significativa. El RL reordena las listas (solo 2505 de 6738 son idénticas, aunque 6402 conservan el top-1), pero casi no cambia los aciertos. El paper reporta +2 % en HR@5 y +4 % en HR@10 entre "only SFT" y BIGRec + LatentR3 (Tablas 1 y 2).
- **El RL sí optimizó su objetivo:** la recompensa de entrenamiento (−PPL) pasa de −1,615 a −1,555 de media en tramos de 200 pasos, sin valores no finitos y con `grad_norm` estable en ~0,004. Cada paso usa prompts nuevos (1 época), así que no es memorización, pero esa mejora no se traduce en aciertos del top-10.
- **Los pesos se movieron poco:** solo cambian los 6 tensores de LatentRATT (de 344). El cambio relativo en norma es de 0,3 % a 0,8 % en las matrices y de 2,6 % a 23 % en los sesgos (`value.bias`). Es lo esperable con lr 1e-5.
- **El only SFT iguala a nuestro BIGRec:** el token latente no mejora el acierto, aunque el modelo sí lo usa (sin él, la perplejidad del objetivo sube de 1,67 a ~2,6; ver [Diagnóstico del RL](#diagnóstico-del-rl)).
- **D3 + LatentR3 coincide con el paper** (0.0898 / 0.1152 / 0.0670 / 0.0752), pero no supera a nuestro D3. Toda la ganancia sobre LatentR3 viene de la decodificación (`length_penalty` 0), igual que de BIGRec a D3.
- No está aislado si la falta de efecto se debe al lr (1e-5), a la semilla única, a las 2 GPUs simuladas o al entorno.

### LatentR3: comparación pareada en CDs

Mismo método, sobre las mismas 6157 filas. Sección *LatentR3 en CDs_and_Vinyl: RL y su evaluación* (celda 45) y [`analisis_pareado.json`](../../resultados/latentr3/CDs_and_Vinyl/analisis_pareado.json).

| Comparación | HR@5: filas que gana / pierde (p) | HR@10: gana / pierde (p) | Diferencia de NDCG@10 (IC95) |
|---|---|---|---|
| only SFT → LatentR3 | 3 / 3 (1,0) | 8 / 3 (0,23) | +0,00038 (−0,00006; +0,00083) |
| Nuestro BIGRec → only SFT | 70 / 89 (0,15) | 86 / 122 (0,015) | −0,00319 (−0,00576; −0,00057) |
| Nuestro BIGRec → LatentR3 | 69 / 88 (0,15) | 90 / 121 (0,039) | −0,00280 (−0,00548; −0,00012) |
| Nuestro D3 → D3 + LatentR3 | 120 / 87 (0,026) | 134 / 111 (0,16) | +0,00186 (−0,00132; +0,00498) |
| LatentR3 → D3 + LatentR3 | 259 / 30 (1e-46) | 253 / 30 (4e-45) | +0,02827 (+0,02444; +0,03195) |

- **El RL tampoco cambia el acierto en CDs**, que es donde el paper reporta su mayor ganancia (HR@10 de 0.1005 con only SFT a 0.1160 con BIGRec + LatentR3, +15 %). Aquí sube HR@10 en +0,0008 (+0,8 %): el RL cambia 11 de 6157 filas, y la diferencia no es significativa. Igual que en Toys, reordena las listas (2368 idénticas, 5822 con el mismo top-1) sin cambiar casi los aciertos.
- La recompensa de entrenamiento mejora más que en Toys (de −2,304 a −2,117 de media en tramos de 200 pasos, siempre finita, `grad_norm` estable en ~0,006), y LatentRATT se mueve algo más: 0,25–1,0 % en las matrices y 8–34 % en los sesgos (`value.bias`). Tampoco se traduce en aciertos del top-10.
- **El only SFT queda bajo la Tabla 2 del paper** (0.0830 / 0.1005 / 0.0662 / 0.0719) por −0,0039 / −0,0039 / −0,0020 / −0,0021 (−4,7 % / −3,8 % / −3,1 % / −2,9 %). En Toys, en cambio, el HR@10 es igual al de la Tabla 2. Con una sola semilla no se puede decir si la diferencia es significativa.
- Queda sobre el only SFT reproducido en el issue #2 con el código de los autores y 2 GPUs (0.0770 / 0.0908 / 0.0639 / 0.0684) y sobre el BIGRec del paper (0.0757 / 0.0929 / 0.0616 / 0.0672).
- **El only SFT y LatentR3 quedan bajo nuestro BIGRec de CDs** (HR@10 p = 0,015 y 0,039), al revés que en el paper, donde only SFT supera a BIGRec (HR@10 0.1005 frente a 0.0929). Parte puede venir de la plataforma: nuestro BIGRec de CDs se evaluó en una T4 en fp16 con lotes de 24, y LatentR3 en local en bf16 con lotes de 12. En Toys, la T4 movió HR@10 solo −0,00045.
- BIGRec + LatentR3 queda un 15–16 % bajo la Tabla 1 (0.0934 / 0.1160 / 0.0754 / 0.0826).
- **D3 + LatentR3 iguala al paper** (0.1137 / 0.1327 / 0.0915 / 0.0977; nuestro valor queda entre +0,7 % y +2,3 % arriba). Queda sobre nuestro D3 en las 4 métricas, pero solo HR@5 tiene p < 0,05 (una prueba suelta, sin corregir por comparaciones múltiples) y el IC95 de NDCG incluye 0. Como en Toys, la ganancia sobre LatentR3 viene de `length_penalty` 0.
- En CDs, 87 objetivos de test tienen como título un fragmento de HTML que el filtro de los autores no quita, y todos los modelos aciertan ~80 % de ellos; suman ~0,010 de HR@10. Sin esas filas, only SFT da 0.0685 / 0.0863 / 0.0535 / 0.0592 (detalle en el [README de BIGRec](../bigrec/README.md)).

### Diagnóstico del RL

En Toys, con lr 5e-4, 1e-4 y 5e-5 el RL colapsa (la recompensa pasa de −1,6 a −10² … −10¹²), y con 1e-5 no cambia el acierto. El código parcheado no es la causa: las 2 GPUs simuladas reproducen la ventaja por batch de 2 GPUs, y la recompensa, `labels_length`, el relleno a la izquierda y el congelamiento son correctos. La causa más probable está en el método tal como lo implementan los autores (Eq. 5–8 y `grpo_trainer.py`), en nuestro entorno. Son dos problemas que se suman.

**1. Con σ = 1,5 el ruido no cambia la recompensa, así que la ventaja no dice nada sobre el token latente.** Sección *Diagnóstico del RL: ¿el ruido del token latente cambia la recompensa?* (celda 37), en 48 prompts de `train`:

| σ | Norma del ruido | Variación dentro del grupo de 8 | Con ruido − sin ruido | Dentro / entre prompts |
|---|---|---|---|---|
| 0 (8 copias idénticas) | 0 | 0,0032 | −0,0003 | 0,006 |
| **1,5 (el del código)** | 58,8 | **0,0043** | −0,0008 | **0,008** |
| 15 | 588 | 0,56 | −0,69 | 1,07 |
| 150 | 5879 | 2,56 | −4,58 | 4,87 |

- El token latente tiene norma ~94 (un token normal del prompt, ~1,0). Aun así, el LLM es casi insensible a un ruido de norma 59: con σ = 1,5 la variación apenas supera la que da el bf16 con 8 copias idénticas (0,0032).
- En los logs de las corridas pasa lo mismo: la recompensa media con ruido y la sin ruido difieren en ~0,0001, mientras que de un paso a otro (otros prompts) varía ~0,09.
- La ventaja se calcula contra la media de las muestras sin ruido de solo 2 prompts (Eq. 7). Por eso queda determinada por cuál de los dos títulos es más fácil: las 8 muestras del prompt fácil reciben ventaja positiva y las 8 del difícil, negativa.
- El LLM sí usa el token latente. Al reemplazarlo, la recompensa media baja de −1,67 a −2,61 (vector nulo), −2,58 (embedding promedio del prompt) o −2,96 (embedding crudo de `<|Thought|>`). El problema es que σ = 1,5 es chico para su escala. El paper no da σ.

**2. Con el objetivo fijo, la ventaja negativa empuja el log-prob del título correcto hacia −∞ sin freno.** La pérdida (Eq. 8) pondera el log-prob del **título objetivo**, no el de una respuesta generada:

- Con ventaja positiva sube su probabilidad, un efecto acotado porque el log-prob no pasa de 0.
- Con ventaja negativa la baja sin límite.
- Nada lo frena: con `num_iterations` = 1 la razón π/π_old vale 1 y el clip no actúa (`clip_ratio` = 0 en todos los pasos); β = 0, así que no hay KL; y AdamW mueve los pesos ~lr por paso aunque el gradiente sea casi solo ruido (`grad_norm` ~0,004).

La firma está en los datos:

- En los colapsos, la perplejidad del objetivo **supera la de elegir uniformemente entre los 151 936 tokens del vocabulario**: mediana de 1,0e12 en los últimos 100 pasos con 5e-4, picos de 4,7e8 con 1e-4 y de 3,1e5 con 5e-5. El modelo le da al título correcto menos probabilidad que el azar, algo que solo pasa si se lo empuja activamente.
- Con LatentRATT del checkpoint 1000 de 5e-5, la norma del token latente sube de 94 a 167; la recompensa mediana es −48,7, con 34 de 48 prompts peores que el SFT y una perplejidad máxima de 71 531 (celda 37).
- El checkpoint 400, antes del quiebre, da la misma recompensa media que el SFT en esos prompts (−1,67), con 20 de 48 peores.
- Con lr 1e-5, el redondeo en bf16 frena casi todas las actualizaciones y no pasa nada. Con lr mayor, el quiebre llega antes (5e-4: paso ~100; 1e-4: ~235; 5e-5: ~496). La suma acumulada del lr no predice el quiebre: 5e-4 y 1e-4 se rompieron con ~0,013, y 5e-5 con ~0,019.

Además, la pérdida de la Eq. 8 aplica la ventaja al log-prob del título objetivo, que no se muestrea, en vez de al token latente muestreado (r^k = r + ε, Eq. 5). Con esa pérdida, la línea base deja de ser neutra: con la ventaja por batch, el prompt más fácil de los 2 recibe un empuje a favor del SFT y el más difícil uno en contra. Con la ventaja centrada en el grupo, el paso esperado (∝ σ²·H·g) baja la recompensa cerca del óptimo del SFT. La justificación del paper para la ventaja por batch ("ventajas positivas aunque todo el grupo sea malo") solo tiene sentido con esa pérdida. El "KL = 0" del paper se debe a que la referencia usa el latente actual.

[`simulacion_perdida_rl.ipynb`](simulacion_perdida_rl.ipynb) lo comprueba con un latente lineal y un log-prob cuadrático (sección *Resumen*, celda 6): con la pérdida de los autores la recompensa empeora en las 16 configuraciones, y con el gradiente de política de la gaussiana se mantiene en el óptimo y mejora desde un punto alejado. Muestra el signo del efecto, no su tamaño en el modelo real.

### Exploración del RL

[`rl_variantes.ipynb`](rl_variantes.ipynb) prueba en Toys cambios dirigidos a cada causa. **Todos son desviaciones del paper**: el resultado de la replicación sigue siendo el RL tal como se publicó.

| Variante (carpeta) | σ | Ventaja | Pérdida | Estado |
|---|---|---|---|---|
| RL con ventaja contra la muestra sin ruido (`B_grupo`) | 8 | s^k − s^1 del mismo prompt | autores (Eq. 8) | corrida (sección 1) |
| RL con gradiente de política sobre el latente (`F_score`) | 8 | centrada en el grupo | gradiente de política de la gaussiana (−A_k·ε_k/σ², `rv.perdida_score`) | corrida (sección 1b) |
| RL con ventaja centrada en el grupo (`E_grupo_centrada`) | 8 | centrada en el grupo (promedio de las 8 muestras del prompt) | autores (Eq. 8) | corrida (sección 1b) |
| RL de los autores con σ = 8 (`A_sigma`) | 8 | por batch | autores (Eq. 8) | corrida (sección 1b) |
| Control: una época más de SFT de LatentRATT (`control_sft_latentratt`) | — | — (pérdida del SFT, batch 128, LLM congelado) | entropía cruzada | corrida (sección 2) |
| RL de los autores en fp32 (`A_fp32`), con σ = 8 y −log PPL (`A_sigma_logppl`), con ventaja centrada y −log PPL (`E_logppl`) | 1,5 / 8 / 8 | por batch / por batch / centrada | autores | opcionales, sin correr |

- σ = 8 sale del barrido (sección *0. Barrido de σ*, celda 7): es el σ más chico cuya variación de la recompensa dentro del grupo es al menos 10 veces la numérica del bf16. Con σ = 1,5 la variación es 0,0040 (frente a 0,0032 con 8 copias idénticas) y con σ = 8, 0,0635.
- El RL con ventaja contra la muestra sin ruido cambia tres cosas a la vez (fp32, σ y ventaja), así que no es una ablación. Su ventaja no suma cero dentro del grupo: con σ = 8 el ruido casi siempre baja la recompensa, casi todas las ventajas son negativas y el RL baja la probabilidad del título correcto. Las corridas siguientes forman una **escalera** con un cambio por corrida.
- Las de la escalera usan un **corte temprano** (`rv.CORTE`): se detienen si la recompensa media en `valid` cae más de 0,05 respecto del paso 0 y al menos 2/3 de las filas quedan peor que el SFT. El modelo guardado es el del paso del corte.

**Monitor en `valid` por paso** (recompensa media sin ruido en los 256 prompts; entre paréntesis, filas mejor / peor que el paso 0). Secciones *1. Corridas cortas* (celda 11) y *1b. Escalera* (celda 13):

| Paso | Ventaja contra la muestra sin ruido | Gradiente de política (`F_score`) | Ventaja centrada (`E_grupo_centrada`) | Autores con σ = 8 (`A_sigma`) |
|---|---|---|---|---|
| 0 | −1.9532 | −1.9532 | −1.9532 | −1.9532 |
| 100 | −1.9540 (119 / 137) | −1.9530 (122 / 134) | −1.9555 (125 / 131) | −1.9557 (112 / 144) |
| 200 | −2.7177 (11 / 245) | −1.9532 (132 / 124) | −6.3104 (0 / 256), corte | −2.9009 (19 / 237), corte |
| 300 | −2.8515 (2 / 254) | −1.9539 (130 / 126) | — | — |
| 400 | −2.9924 (1 / 255) | −1.9522 (127 / 129) | — | — |

**Resumen en `valid`** (sección *3b. Resumen tras la escalera*, celda 19; cada modelo medido de nuevo contra el SFT con LatentRATT en bf16):

| Variante | Pasos | Recompensa media | Filas mejor / peor que el SFT | Tiempo de entrenamiento |
|---|---|---|---|---|
| SFT (referencia) | — | −1.952629 | — | — |
| Gradiente de política (`F_score`) | 400 | −1.952242 | 142 / 114 | 2255 s (5,50 s por paso) |
| Autores con σ = 8 (`A_sigma`) | 200 (corte) | −2.90085 | 22 / 234 | 1974 s (9,72 s por paso) |
| Ventaja centrada (`E_grupo_centrada`) | 200 (corte) | −6.310351 | 0 / 256 | 1987 s (9,76 s por paso) |
| Ventaja contra la muestra sin ruido (`B_grupo`) | 400 | −2.99238 | 1 / 255 | ~67 min (9,82 s por paso) |
| Control (`control_sft_latentratt`) | 421 | −1.954315 | 132 / 124 | 49 min (6,67 s por paso) |

- La ventaja centrada se degrada y el gradiente de política no, con la misma ventaja, el mismo σ y el mismo ruido. La causa del colapso es la pérdida de la Eq. 8, como predijo la simulación.
- Ni el gradiente de política ni el control mejoran sobre el SFT. Sus diferencias son menores que el efecto de medir LatentRATT en fp32 en vez de bf16 (0,0006: −1.9532 en el paso 0 del monitor frente a −1.952629). Con la recompensa −PPL no queda margen sobre el latente del SFT. El `eval_loss` del control (0.5741) tampoco baja del SFT (0.5729).
- Al revés de lo esperado, el RL de los autores con σ = 8 se degradó menos que el de ventaja centrada en el paso 200; en el paso 100 eran iguales. Es una sola corrida por variante, así que no es concluyente.

**Escalera en `test`** (sección *4. Evaluación en `test` de las variantes de la escalera*, celda 21). Como ninguna variante mejoró en `valid`, `test` no se usó para elegir: mide si la recompensa se traduce en HR y NDCG. Los modelos con corte son los del paso 200. [`resumen_test.json`](../../resultados/latentr3/Toys_and_Games/rl_variantes/resumen_test.json) y `<variante>/comparacion_test.json`.

| Modelo | HR@5 | HR@10 | NDCG@5 | NDCG@10 | HR@10 frente al only SFT (gana / pierde, p) |
|---|---|---|---|---|---|
| only SFT | 0.0760 | 0.1067 | 0.0561 | 0.0660 | — |
| Gradiente de política (`F_score`) | 0.0764 | 0.1072 | 0.0564 | 0.0664 | 10 / 7, p = 0,63 |
| Autores con σ = 8 (`A_sigma`) | 0.0494 | 0.0754 | 0.0334 | 0.0418 | 58 / 269, p < 1e-30 |
| Ventaja centrada (`E_grupo_centrada`) | 0.0370 | 0.0669 | 0.0227 | 0.0324 | 71 / 339, p < 1e-30 |

- El orden es el mismo que en `valid`: el gradiente de política queda igual al SFT, el RL de los autores con σ = 8 pierde un 29 % de HR@10 y el de ventaja centrada, un 37 %. La recompensa en `valid` predice las métricas de recomendación.
- Con la configuración del paper (ventaja por batch y Eq. 8) y un σ que sí explora, el RL empeora la recomendación.

### Valores del paper

Tablas 1 y 2 del paper e issue #2 del repositorio de los autores. "Only SFT" es la Tabla 2 (solo Toys y CDs); BIGRec + LatentR3 y D3 + LatentR3 son la Tabla 1. Las filas de Toys se muestran en la celda 34, y las de CDs, en la 45.

| Dataset | Fuente | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|
| Toys | Tabla 1: BIGRec + LatentR3 | 0.0821 | 0.1107 | 0.0600 | 0.0693 |
| Toys | Tabla 1: D3 + LatentR3 | 0.0898 | 0.1152 | 0.0670 | 0.0752 |
| Toys | Tabla 2: w/o RL (only SFT) | 0.0804 | 0.1067 | 0.0584 | 0.0669 |
| CDs | Tabla 1: BIGRec + LatentR3 | 0.0934 | 0.1160 | 0.0754 | 0.0826 |
| CDs | Tabla 1: D3 + LatentR3 | 0.1137 | 0.1327 | 0.0915 | 0.0977 |
| CDs | Tabla 2: w/o RL (only SFT) | 0.0830 | 0.1005 | 0.0662 | 0.0719 |
| CDs | Issue #2: only SFT reproducido por un usuario con 2 GPUs | 0.07698554 | 0.09079097 | 0.0639346 | 0.06841407 |
| Games | Tabla 1: BIGRec + LatentR3 | 0.0580 | 0.0870 | 0.0413 | 0.0506 |
| Games | Tabla 1: D3 + LatentR3 | 0.0716 | 0.1006 | 0.0507 | 0.0601 |
| Instruments | Tabla 1: BIGRec + LatentR3 | 0.1029 | 0.1214 | 0.0882 | 0.0941 |
| Instruments | Tabla 1: D3 + LatentR3 | 0.1066 | 0.1229 | 0.0920 | 0.0973 |

## Desviaciones que afectan la lectura de los resultados

- **Una GPU de 16 GB en vez de 2 A100:** el RL simula las 2 GPUs con 2 grupos por micro-paso. El gradiente es el mismo, pero no se contrastó con una corrida de 2 GPUs.
- **Entorno distinto** (ROCm 7.14, torch 2.14, transformers 4.51.3, trl 0.16.1, frente a CUDA 12.1 y torch 2.6 de los autores): el autor advierte que el resultado cambia con el entorno.
- **Un solo lr del RL (1e-5), sin grilla:** el lr elegido por los autores no está especificado. 5e-4, 1e-4 y 5e-5 colapsaron en Toys; la elección no usa `test`. Con 1e-5 los pesos se mueven poco.
- **lr del SFT 3e-4 sin grilla**, como confirma el autor.
- **Sin validación en el RL:** se usa el modelo final de 1 época, sin elegir checkpoint.
- **Valores tomados del código de los autores** porque el paper no los especifica: K = 8, σ = 1,5, batch de 256 filas, coseno con warmup 200, `max_prompt_length` 512 y `max_completion_length` 256.
- **Una sola corrida con semilla 42, no determinista**, mientras el paper reporta una corrida determinista (App. E).
- **Evaluación del only SFT con lotes de 12**, no de 24 como `latent_train.sh`: algunas filas pueden cambiar su top-10, porque el padding a la izquierda depende de con qué filas se agrupa cada una (en BIGRec, 82 de 100 filas cambiaron entre lotes de 24 y de 1).
- **D3 + LatentR3 con `length_penalty` 0,0** es una deducción del proyecto, no un dato de los autores.
- **Nuestro BIGRec de Toys ya está al nivel del only SFT** (del paper y del nuestro), así que el margen que le queda al RL es menor que en el paper.
- **Referencias de CDs en otra plataforma:** nuestro BIGRec y D3 de CDs se evaluaron en una T4 en fp16; LatentR3, en la GPU local en bf16.
- **Conteo de `test` de CDs:** 6157 filas, frente a 6158 en la Tabla 3 del paper (celda 39). Se usan los CSV del repositorio.

## Adaptaciones respecto de la fuente

Entre paréntesis va la etiqueta que usan los comentarios de `latentr3.py` y de `autores/cambios.diff`.

| Cambio | Archivo | Motivo | Efecto esperado en los resultados |
|---|---|---|---|
| Quitar el import de `noisy_layer` (P1) | `model.py` | El módulo no existe en el repositorio y el RL no arranca | Ninguno: solo lo usa código comentado |
| Primer pase sin logits del vocabulario (P2): `logits_to_keep=1` en el primer pase de `generate_embs` | `model.py` | Ese pase solo usa los estados ocultos. Los logits de todo el vocabulario no caben en 16 GB con lotes de 24 × 10 beams (~15 GB, sin output guardado) | Ninguno: los estados ocultos no cambian (verificaciones, celda 10) |
| **2 GPUs simuladas** (P3): cada micro-paso trae 2 grupos; cada grupo se colaciona y puntúa por separado con el código original, la ventaja se calcula sobre los 2 grupos con las líneas originales y se hace el backward de cada grupo | `grpo_trainer.py` | El paper usa 2 A100 y los autores advierten que la ventaja por batch depende de las 2 GPUs; aquí hay una sola | El mismo gradiente que con 2 GPUs (celda 10). Cambian el generador aleatorio del ruido (con 2 GPUs cada proceso se siembra con `seed + process_index`; con uno, los ruidos de los dos grupos salen del mismo flujo con semilla 42) y el redondeo |
| Arreglo del fallo de hipBLASLt con k = 1 (P5): con gradiente, los dos productos de atención de LatentRATT se calculan elemento a elemento y se suman en fp32 | `model.py` | Defecto de hipBLASLt en ROCm 7.14 (gfx1201) que mata el proceso (ver [Problemas conocidos](#problemas-conocidos)) | Salida idéntica; gradientes idénticos con autocast (SFT) y con diferencia relativa de 4e-5 en bf16 (RL; celda 10 y medición sin output guardado) |
| Evaluación del only SFT con lotes de 12 en vez de 24 (`BATCH_GEN_SFT`) | `latentr3.py` | Con 24, el pico llega a ~14,3 GB y no cabe; con 12, las 120 filas más largas de Toys llegan a 9,63 GB | Algunas filas pueden cambiar su top-10 (ver [Desviaciones](#desviaciones-que-afectan-la-lectura-de-los-resultados)). Es el lote que usan los autores para evaluar el RL |
| AdamW con estados en la RAM (`AdamWEnCPU`, F3) para el SFT | `latentr3.py` | Pesos, gradientes y estados de AdamW no caben en 16 GB | Ninguno: llama a `torch.optim.adam.adam` con `decoupled_weight_decay=True`, la misma función de `torch.optim.AdamW`, con los estados en bf16 como `adamw_torch`. Parámetros idénticos bit a bit tras 5 pasos (sin output guardado) |

- **AdamW con estados en la RAM:** por cada parámetro copia el gradiente y el parámetro a la CPU, actualiza ahí y devuelve el parámetro a la GPU. No guarda una copia permanente del modelo en la RAM, así que no se desincroniza al retomar desde un checkpoint. Libera 5,8 GB de GPU y usa ~5,8 GB de RAM más una copia temporal del parámetro más grande.
- **Equivalencia de las 2 GPUs simuladas.** Con 2 GPUs × micro-batch 8 × acumulación 16 y con 1 proceso × micro-batch 16 × acumulación 16, el batch efectivo es 256 y el `RepeatRandomSampler` de TRL (`batch_size` = 256 / K = 32, `seed=42`) genera la misma secuencia de índices. Cada micro-paso de 16 filas trae [grupo a × 8, grupo b × 8], las 8 filas que recibía cada GPU. Con 2 GPUs, TRL divide la pérdida por la acumulación (16) y DDP promedia las 2 GPUs: (L_a + L_b)/32. El trainer parcheado hace el backward de cada grupo con L_g/(2 · 16). La equivalencia se demuestra por argumento y con las verificaciones, no contra una corrida con 2 GPUs.
- **Código de los autores que no se usa:** `grpo_eval.sh` (ruta rota), `attention_grpo.sh` para métricas (no las calcula) y el recorte de la salida de `noise_eval.py` (puede perder un lote entero si los prompts difieren en exactamente 3 tokens; aquí se decodifican solo los tokens generados).
- **Opciones descartadas porque cambian el método:** Adam de 8 bits, LoRA, offload parcial y entrenamiento parcial. Una sola búsqueda de embeddings en `generate_embs` (P4; por eso la numeración salta de P3 a P5) se probó y se revirtió: no cambió el pico de memoria (14,43 GB antes y después, sin output guardado).

### Verificaciones sin GPU

Sección *Verificaciones sin GPU* (celdas 8–10 para Toys; celda 39 para CDs). Corren en la CPU, con modelos diminutos (2 capas, dimensión 64) que sirven para comprobar el código, no la calidad. Entre paréntesis, la etiqueta que imprime el output.

| Verificación | Qué comprueba |
|---|---|
| Copia parcheada (V1) | sha256 de los originales y de las copias; `cambios.diff` igual al diff actual |
| Token latente (V2) | `<\|Thought\|>` es un solo token con id `len(tokenizer)-1`, última fila tras `resize_token_embeddings`, con los embeddings atados a `lm_head` |
| Mismo prompt en SFT y RL (V3) | Prompt del SFT = prompt del RL en 200 filas por split (y = prompt de BIGRec + token, si está `DecodingMatters/`); un solo `<\|Thought\|>` justo después de `### Response: \n`; el prompt no lleva pérdida |
| Trie de 5 tokens (V4) | Raíz de 5 tokens; todos los prompts de `test` terminan en ella; los títulos generables son exactamente los del catálogo |
| LatentRATT y los parches en un modelo diminuto (V5) | 3(d²+d) parámetros; el token latente no ve el objetivo; la query es la posición anterior al token; el padding a la izquierda solo cambia el redondeo; el primer pase sin logits no cambia los estados ocultos; el arreglo de hipBLASLt da la misma salida y los mismos gradientes que la original |
| Congelamiento del LLM en el RL (V6) | Solo `attention.*` es entrenable y un paso solo cambia esos parámetros |
| 2 GPUs simuladas (V7) | Collator por grupo, ruido nulo en la fila 0, ventaja de la Eq. 7, gradiente por grupo = gradiente en un solo grafo (diferencia < 1e-6); el original falla con 1 grupo |
| Orden del sampler del RL (V8) | Cada micro-paso de 16 filas trae los mismos 2 grupos que las 2 GPUs de los autores |
| Largos de las filas (V9) | `cutoff_len` 512 nunca trunca. Máximo de 366 tokens en Toys (celda 9) y 297 en CDs (celda 39); 441 en Instruments (sin output guardado) |

`rl_variantes.ipynb` tiene sus propias verificaciones (sección *Verificaciones sin GPU*, celda 5). Entre otras cosas, comprueban que con σ 1,5, ventaja por batch y sin recorte la variante da exactamente el ruido, las recompensas y las ventajas del trainer original.

## Costos medidos

Equipo: RX 9070 XT (16 GB). RAM no medida, salvo en el SFT.

| Etapa | Memoria GPU | Tiempo | Fuente |
|---|---|---|---|
| SFT completo en Toys (3 épocas, 1263 pasos) | 9,76 GB (máximo asignado; 15,10 GB reservados) | 6,73 h; 18,77 s por paso (mediana); `valid` 0,020 s por fila | celda 18; `Toys_and_Games/sft/entrenamiento.json` |
| RL completo en Toys (1 época, 1684 pasos) | 9,62 GB (15,33 GB reservados) | 6,77 h; 14,43 s por paso (mediana) | celda 22; `Toys_and_Games/rl_1e-5/entrenamiento.json` |
| Evaluaciones en Toys (6738 filas): only SFT / LatentR3 / D3 + LatentR3 | 8,94 / 12,05 / 9,01 GB | 2334 / 2503 / 2325 s (0,346 / 0,371 / 0,345 s por fila) | `registro.json` de cada carpeta de predicciones |
| SFT completo en CDs (3 épocas, 1152 pasos) | 9,74 GB (13,01 GB reservados) | 5,76 h (20718 s); 17,76 s por paso (mediana); `valid` 0,017 s por fila | celda 40; `CDs_and_Vinyl/sft/entrenamiento.json` |
| RL completo en CDs (1 época, 1539 pasos) | 8,82 GB (15,22 GB reservados) | 3,25 h los últimos 1339 pasos (la primera sesión no registró su tiempo); 8,11 s por paso (mediana); ~3,95 h de reloj en total, contadas desde la hora de inicio y la de término | celda 43, salvo el total; `CDs_and_Vinyl/rl_1e-5/entrenamiento.json` |
| Evaluaciones en CDs (6157 filas): only SFT / LatentR3 / D3 + LatentR3 | 8,09 / 11,18 / 8,17 GB | 1500 / 1485 / 1414 s (0,244 / 0,241 / 0,230 s por fila) | `registro.json` de cada carpeta de predicciones |
| SFT con AdamW con los estados en la RAM, filas más largas de los 4 datasets (448 tokens) | 9,8 GB; 10,6 GB de RAM | 15,1 s por paso (14,17 s + ~0,9 s) | sin output guardado |

- Toys tomó 15,3 h en total, sin contar las corridas del RL que colapsaron, y CDs ~11,3 h.
- **Prueba de tiempo previa**, en Toys y con LatentRATT recién inicializada, con scripts aparte que no están en el repositorio: SFT 22,318 s por paso con micro-batch 1 y 14,17 s con micro-batch 2 (11,70 GB sin los estados de Adam); RL 9,40 s por paso en 3 pasos (7,82 GB) y 9,70 s en 20 pasos (8,58 GB); generación 0,372 s por fila con lotes de 24 (13,14 GB) y 0,410 s con lotes de 12 (8,15 GB). JSON en [`_tiempo/`](../../resultados/latentr3/_tiempo/) y [`_tiempo_rl/`](../../resultados/latentr3/_tiempo_rl/). En la corrida completa, el SFT (18,77 s) y el RL (14,43 s) de Toys tardaron más por paso; el RL de CDs, menos (8,11 s), sin causa conocida.
- Memoria del SFT con AdamW en la GPU: los pesos (2,9 GB), los gradientes (2,9 GB) y los estados de AdamW (5,8 GB) ocupan 11,6 GB fijos, y el backward suma ~2,8 GB transitorios (copias fp32 de los logits y gradientes densos del tamaño de la matriz de embeddings). El pico es casi igual con micro-batch 2 (14,43 GB) y 1 (14,61 GB) (sin output guardado).
- Tamaños: ~9 GB por checkpoint del SFT y ~3,1 GB por modelo (sin output guardado).

## Problemas conocidos

| Problema | Causa | Solución o estado | Efecto en los resultados |
|---|---|---|---|
| `train_noise_grpo.py` y `noise_eval.py` fallan con `ModuleNotFoundError` | `model.py` importa `noisy_layer`, que no existe en el repositorio | Se quita el import en la copia parcheada | Ninguno |
| `grpo_eval.sh` no corre | Llama a `src/grpo_full/noise_eval.py`, que no existe (la ruta correcta es `src/grpo_attention_tuning/noise_eval.py`) | No se usa; la evaluación está en `latentr3.py` | Ninguno |
| `attention_grpo.sh` no calcula métricas | El script termina sin llamar a `calc.py` | Las métricas se calculan en la celda 32 y se verifican con `gao` de `calc.py` | Ninguno |
| El SFT no cabe en 16 GB | Pesos, gradientes y estados de AdamW ocupan 11,6 GB fijos más ~2,8 GB transitorios en el backward; `_tiempo/tiempos.json` muestra 14,13 GiB asignados de 15,92 GiB. Achicar el micro-batch casi no ayuda | AdamW con los estados en la RAM. El asignador con `expandable_segments` no basta (demanda ~15,1 GB) | Ninguno (idéntico bit a bit a AdamW tras 5 pasos); +~0,9 s por paso |
| La evaluación del only SFT con lotes de 24 no cabe en 16 GB | El prompt más largo de un lote de 24 lleva el pico a ~14,3 GB (lote 3 de `test` de Toys, prompts de hasta 290 tokens): `OutOfMemoryError` con 1,62 GB reservados sin usar | Lotes de 12 (`BATCH_GEN_SFT`). Con `expandable_segments` el lote de 24 cabe, pero los pesos cambian durante la generación y desde el lote 5 son NaN, sin error (HR@10 0,0010; no es un resultado) | Algunas filas pueden cambiar su top-10 |
| El RL con 1 GPU falla en `swap_adjacent_blocks` | La ventaja de la Eq. 7 necesita 2 grupos por micro-paso | 2 GPUs simuladas | El gradiente es el mismo que con 2 GPUs; cambian el generador aleatorio del ruido y el redondeo |
| `Memory access fault` en el backward de LatentRATT | hipBLASLt (ROCm 7.14, gfx1201) tiene un defecto en multiplicaciones por lotes con k = 1 (kernel 107193, `-m 1536 -n 160 -k 1 --batch_count 8`): lee más allá del final de un operando y solo falla cuando ese tensor termina justo en un borde de asignación de múltiplo de 2 MiB, por lo que aparece al azar. Fallaba siempre en el RL (5 de 5 corridas con `train()`) y a veces en el SFT. Se reprodujo aislado con `torch.bmm` | Productos de atención elemento a elemento en fp32 (copia parcheada): 50 pasos de RL, 20 con otra disposición de memoria y 15 de SFT sin fallos. rocBLAS para todo también lo evita, pero hace el RL 6,9 veces más lento (64,7 s por paso frente a 9,4 s). `TORCH_BLAS_PREFER_HIPBLASLT=0` no existe en este torch. Quedan multiplicaciones con k = 1 en las frecuencias de RoPE (fp32, sin lotes ni backward, kernels 140715 y 140716), que no fallaron en ninguna prueba (todo sin output guardado) | Diferencia relativa de 4e-5 en bf16 en los gradientes del RL |
| El RL con lr 5e-4, 1e-4 y 5e-5 colapsó en Toys | 5e-4: estable hasta el paso ~98 (`recompensa_s1` −1,61, `grad_norm` ~0,004); en los pasos 300–400, mediana de `recompensa_s1` de −3e11 a −2e12. 1e-4: estable hasta el ~220, sin mejorar; en el checkpoint 400, mediana −1422 y `grad_norm` 11,38. 5e-5: estable hasta el ~490 (`recompensa_s1` −1,57 a −1,62, `grad_norm` de 0,0041 a 0,0086); desde el ~496 la pérdida sube de ~0,002 a 0,05–0,09; en los pasos 501–600, medianas −108 y −486 con `grad_norm` 0,27 y 2,3; en los 951–1000, −6927. Causa probable: ver [Diagnóstico del RL](#diagnóstico-del-rl) | 5e-4 se detuvo en el paso ~400, y 1e-4, con un script de vigilancia en el paso 400 (checkpoints locales en `rl_5e-4/` y `rl_1e-4/`). 5e-5 terminó la época (celda 24) y no se evaluó. Se usa lr 1e-5 | Con 1e-5 los pesos se mueven poco |
| La primera sesión del RL de CDs se cortó después del paso 200 | No quedó registrada | La celda 43 retomó desde ese checkpoint | Ninguno; la primera sesión no registró su tiempo |
