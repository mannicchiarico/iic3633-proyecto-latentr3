# LatentR3 (latentr3.ipynb)

LatentR3 completo: Qwen2.5-1.5B con **LatentRATT**, una capa de atención que produce un token latente de razonamiento a partir de los estados ocultos del prompt. Se entrena en dos etapas, un SFT de todo el modelo y un RL (LR-GRPO) que solo ajusta LatentRATT, y se evalúa con decodificación restringida al catálogo, como BIGRec. Se evalúan tres variantes por dataset: "only SFT" (Tabla 2 del paper), LatentR3 (BIGRec + LatentR3, Tabla 1) y D3 + LatentR3 (Tabla 1). Cada dataset tiene su propio modelo, entrenado desde Qwen2.5-1.5B base.

**Estado:** corrido completo en Toys (SFT, RL con lr 1e-5 y las tres evaluaciones; 2026-11-25). También corrido completo en CDs: el SFT y su evaluación ("only SFT", 2026-11-27) y el RL con sus dos evaluaciones (2026-11-30). En ninguno de los dos datasets el RL cambia las métricas respecto del SFT (ver "Resultados"). Los JSON están en [`../../resultados/latentr3/`](../../resultados/latentr3/), junto con la prueba de tiempo previa (ver "Costos medidos").

## Fuente y versión

- Repo de origen: [xuwenxinedu/R3](https://github.com/xuwenxinedu/R3), commit `c558b44`, copia local en `repo_latentr3/`.
- Clonado, desde la raíz del repo: `git clone https://github.com/xuwenxinedu/R3 repo_latentr3 && git -C repo_latentr3 checkout c558b44`.
- `cargar_autores` (en `latentr3.py`) verifica los sha256 de los originales y de las copias parcheadas antes de importar; si alguno no coincide, el notebook falla.
- Dos archivos se usan desde una **copia parcheada** en [`autores/`](autores/), con el diff contra el original en [`autores/cambios.diff`](autores/cambios.diff). El resto se carga sin modificar.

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

Los argumentos de los scripts de entrenamiento y evaluación de los autores están copiados en `latentr3.py` con su línea de origen. El notebook importa `../baseline_comun.py` y `../bigrec/bigrec_baseline.py` (los hiperparámetros del SFT son los de BIGRec).

## Configuración

Fuentes: "paper" cita sección o apéndice; "repo" es el código de los autores (`latent_attention_train.py`, `train_noise_grpo.py`, `attention_grpo.sh`, `latent_train.sh`); "el paper no lo especifica" indica valores que se toman del código de los autores.

| Parámetro | Valor | Fuente |
|---|---|---|
| Modelo base | `Qwen/Qwen2.5-1.5B` (base, no Instruct), bf16 | paper, App. B |
| Token latente | 1 token `<\|Thought\|>`, id `len(tokenizer)-1` | paper, Sec. 4.2 (N = 1); repo `reasoning_dataset.py:122` |
| LatentRATT | Una cabeza d×d con Q, K y V con bias, RoPE base 1000; query = último token del prompt; 3(d²+d) parámetros | el paper no la especifica; repo `layers.py:32-120`; el autor la confirma en el issue #1 |
| Datos | Los mismos CSV de `repo_latentr3/data/` que los baselines, sin re-split | decisión del proyecto |
| Prompt | `LatentRDataset` (SFT) = `D3Dataset` (RL), con sus erratas; `cutoff_len` 512 | el paper no lo especifica; repo |
| **SFT** | | |
| Loss | Entropía cruzada sobre `"título"\n` + EOS, modelo completo; el gradiente pasa por los dos pases | paper, Sec. 3.2.1 (Eq. 4); repo `layers.py:145-158` |
| lr | 3e-4, sin grilla | decisión del proyecto; el autor lo confirma en el issue #2 (grilla del paper: {3e-3, 3e-4, 3e-5}, App. B) |
| Batch | 128 filas efectivas; micro-batch 2 con acumulación 64 | batch: repo, issue #2; micro-batch: decisión del proyecto por memoria |
| Épocas y parada | ≤ 3 épocas, loss de `valid` por época, paciencia 1, se queda con la mejor época | paper, App. B (paciencia 1); repo (3 épocas) |
| Scheduler | Lineal con warmup de 20 pasos | repo (default de HF) |
| Optimizador | AdamW con los estados en la RAM (`AdamWEnCPU`, F3) | paper, App. B (AdamW); F3: decisión del proyecto por memoria |
| Memoria | Gradient checkpointing no reentrante; evaluación de `valid` en lotes de 4 como los autores | decisión del proyecto; repo |
| **RL (LR-GRPO)** | | |
| Parámetros entrenables | Solo LatentRATT (`model.model`, embeddings y `lm_head` congelados); 7 082 496 parámetros | paper, Sec. 3.2.2; repo `train_noise_grpo.py:73-76`; medido, `resultados/latentr3/_tiempo/rl.json` |
| Muestreo | K = 8 muestras del token latente; la primera sin ruido; σ = 1,5 | el paper no especifica K ni σ (Eq. 5); repo `grpo_trainer.py:129-133` |
| Recompensa | −PPL del título objetivo con la política actual, sin generar | paper, Eq. 6; repo `grpo_trainer.py:156` |
| Ventaja | Recompensa menos la media de las muestras sin ruido de los grupos del micro-paso, dividida por la norma | paper, Eq. 7 ("batch" sin tamaño); repo |
| KL y clip | β = 0; clip 0,2 / 0,28, inactivo con `num_iterations` 1 | paper (KL cero); repo, script |
| lr | 1e-5, sin grilla | decisión del proyecto (2026-11-25). Antes 5e-4, que el autor sugiere para CDs (issue #2), y 1e-4: en Toys divergieron los dos (ver "Problemas conocidos"). Grilla del paper: {1e-5, 1e-4, 5e-4}, App. B |
| Batch | 256 filas por paso (32 prompts × 8); micro-batch 16 (2 grupos) con acumulación 16 | el paper no lo especifica; repo; micro-batch: decisión del proyecto (2 GPUs simuladas) |
| Scheduler y épocas | Coseno con warmup 200, 1 época, modelo final; checkpoint cada 200 pasos | el paper no lo especifica; repo `train_noise_grpo.py:128,151` |
| Validación | Ninguna (`eval_strategy="no"`) | decisión del proyecto, como los autores |
| Longitudes | `max_prompt_length` 512, `max_completion_length` 256, temperatura 1,0 | el paper no lo especifica; repo |
| Gradient checkpointing | No | decisión del proyecto: cabe en 16 GB (ver "Costos medidos") |
| **Evaluación** | | |
| Decodificación | Beam search de 10 beams restringido al catálogo con un trie de 5 tokens, `max_new_tokens` 128 | paper, App. B (restringida); repo `latent_attention_eval.py`, `noise_eval.py` |
| Lotes | 12 en las dos evaluaciones (SFT y RL) | RL: repo `attention_grpo.sh`. SFT: `latent_train.sh` usa 24, que no cabe en 16 GB (ver "Problemas conocidos"); decisión del proyecto, 2026-11-25 |
| LatentR3 | `length_penalty` 1,0 | repo `latent_attention_eval.py:32`, `noise_eval.py` |
| D3 + LatentR3 | `length_penalty` 0,0 sobre el modelo del RL, sin ensemble con un modelo tradicional | paper, App. B (D3 sin ensemble); el valor 0,0 es una deducción del proyecto (base: `evaluate2.sh` de D3 sin `guidance_scale`) |
| Criterio de acierto | Por título; cada `final_result.json` se verifica con `gao` de `calc.py` | es el criterio de la Tabla 1; decisión del proyecto |
| **General** | | |
| Semilla | 42; una sola corrida, no determinista (kernels de GPU) | decisión del proyecto; el paper reporta una corrida determinista (App. E) |
| Hardware | 1 AMD Radeon RX 9070 XT de 16 GB (el paper usa 2 A100) | medido, `resultados/latentr3/_tiempo/tiempos.json`; paper, App. B |
| Entorno | torch 2.14.1+rocm7.14, `transformers==4.51.3`, `trl==0.16.1` | medido, `resultados/latentr3/_tiempo/tiempos.json`; versiones: repo `environment.yaml` |

El paper no especifica σ, K, el batch, las épocas, el scheduler, la arquitectura interna de LatentRATT ni el lr elegido de la grilla.

## Adaptaciones respecto de la fuente

La numeración salta de P3 a P5 porque P4 se probó y se revirtió (era una sola búsqueda de embeddings en `generate_embs`; no cambió el pico de memoria, 14,43 GB antes y después, según medición fuera del notebook, sin output guardado).

| Cambio | Archivo | Motivo | Efecto esperado en los resultados |
|---|---|---|---|
| P1: se quita `from noisy_layer import …` | `model.py` | El módulo no existe en el repo y el RL no arranca | Ninguno: solo lo usa código comentado |
| P2: `logits_to_keep=1` en el primer pase de `generate_embs` | `model.py` | Ese pase solo usa los estados ocultos; los logits de todo el vocabulario no caben en 16 GB con lotes de 24 × 10 beams (~15 GB, medición fuera del notebook, sin output guardado) | Ninguno: los estados ocultos no cambian (verificación V5) |
| P3: **2 GPUs simuladas**. Cada micro-paso trae 2 grupos; cada grupo se colaciona y puntúa por separado con el código original, la ventaja se calcula sobre los 2 grupos con las líneas originales y se hace el backward de cada grupo | `grpo_trainer.py` | El paper usa 2 A100 y los autores advierten que la ventaja por batch depende de las 2 GPUs; aquí hay una sola GPU | El mismo gradiente que con 2 GPUs (V7, V8). Cambian el RNG del ruido (con 2 GPUs cada proceso se siembra con `seed + process_index`; con uno, los ruidos de los dos grupos salen del mismo flujo con semilla 42) y el redondeo |
| P5: con gradiente, los dos productos de atención de LatentRATT se calculan elemento a elemento y suma en fp32 | `model.py` | Defecto de hipBLASLt con k = 1 en ROCm 7.14 (gfx1201) que mata el proceso (ver "Problemas conocidos") | Salida idéntica; gradientes idénticos con autocast (SFT) y con diferencia relativa de 4e-5 en bf16 (RL), según V5 y medición fuera del notebook, sin output guardado |
| Evaluación del SFT con lotes de 12 en vez de 24 (`BATCH_GEN_SFT`) | `latentr3.py` | Con 24, el pico llega a ~14,3 GB y no cabe en 16 GB; con 12, las 120 filas más largas de Toys llegan a 9,63 GB | Algunas filas pueden cambiar su top-10, porque el padding a la izquierda depende de con qué filas se agrupa cada una (en BIGRec, 82 de 100 filas cambiaron entre lotes de 24 y de 1). Es el lote que usan los autores para evaluar el RL |
| F3: `AdamWEnCPU` para el SFT, en `latentr3.py` | `latentr3.py` | Pesos, gradientes y estados de AdamW no caben en 16 GB | Ninguno: llama a `torch.optim.adam.adam` con `decoupled_weight_decay=True`, la misma función de `torch.optim.AdamW`, con los estados en bf16 como `adamw_torch`. Parámetros idénticos bit a bit tras 5 pasos (medición fuera del notebook, sin output guardado) |

Cómo funciona F3: por cada parámetro copia el gradiente y el parámetro a la CPU, actualiza ahí y devuelve el parámetro a la GPU. No guarda una copia permanente del modelo en la RAM, así que no puede desincronizarse al retomar desde un checkpoint; al cargar un checkpoint devuelve los estados a la CPU.

**Equivalencia de las 2 GPUs simuladas (P3).** Con 2 GPUs × micro-batch 8 × acumulación 16 y con 1 proceso × micro-batch 16 × acumulación 16, el batch efectivo es 256 y el `RepeatRandomSampler` de TRL (`batch_size` = 256 / K = 32, `seed=42`) genera la misma secuencia de índices. Cada micro-paso de 16 filas trae [grupo a × 8, grupo b × 8], que son las 8 filas que recibía cada GPU (V8). Con 2 GPUs, TRL divide la loss por la acumulación (16) y DDP promedia las 2 GPUs: (L_a + L_b)/32. P3 hace el backward de cada grupo con L_g/(2 · 16), y V7 comprueba que el gradiente coincide. La equivalencia se demuestra por argumento y con V7/V8, no contra una corrida con 2 GPUs.

**Código de los autores que no se usa:** `grpo_eval.sh` (ruta rota a `src/grpo_full/noise_eval.py`), `attention_grpo.sh` para métricas (no las calcula) y el recorte de la salida de `noise_eval.py` (puede perder un lote entero si los prompts difieren en exactamente 3 tokens; aquí se decodifican solo los tokens generados).

**Opciones descartadas porque cambian el método:** Adam de 8 bits, LoRA, offload parcial y entrenamiento parcial.

### Verificaciones sin GPU (V1–V9)

Celdas 7 a 10 del notebook; corren en CPU, con modelos diminutos (2 capas, dimensión 64) que sirven para comprobar el código, no la calidad.

| # | Qué comprueba |
|---|---|
| V1 | sha256 de los originales y de las copias; `cambios.diff` igual al diff actual |
| V2 | `<\|Thought\|>` es un solo token con id `len(tokenizer)-1`, última fila tras `resize_token_embeddings`, con los embeddings atados a `lm_head` |
| V3 | Prompt del SFT = prompt del RL en 200 filas por split (y = prompt de BIGRec + token, si está `DecodingMatters/`); un solo `<\|Thought\|>` justo después de `### Response: \n`; el prompt no lleva loss |
| V4 | Trie con raíz de 5 tokens; todos los prompts de `test` terminan en ella; los títulos generables son exactamente los del catálogo |
| V5 | LatentRATT: 3(d²+d) parámetros, el token latente no ve el objetivo, la query es la posición anterior al token, el padding a la izquierda solo cambia el redondeo, P2 no cambia los estados ocultos, P5 da la misma salida y gradientes que la original |
| V6 | En el RL solo `attention.*` es entrenable y un paso solo cambia esos parámetros |
| V7 | P3: collator por grupo, ruido nulo en la fila 0, ventaja de la Eq. 7, gradiente por grupo = gradiente en un solo grafo (diferencia < 1e-6); el original falla con 1 grupo |
| V8 | Cada micro-paso de 16 filas trae los mismos 2 grupos que las 2 GPUs de los autores |
| V9 | Largos: `cutoff_len` 512 nunca trunca. Máximo de 441 tokens, en Instruments (medido fuera del notebook, sin output guardado) |

## Limitaciones y desviaciones respecto del paper

- **Una GPU de 16 GB en vez de 2 A100:** el RL se simula con 2 grupos por micro-paso (P3); el gradiente es el mismo, pero no se contrastó con una corrida de 2 GPUs.
- **Entorno distinto** (ROCm 7.14, torch 2.14, transformers 4.51.3, trl 0.16.1 frente a CUDA 12.1 y torch 2.6 de los autores): el autor advierte que el resultado cambia con el entorno.
- **Un solo lr del RL (1e-5)**, sin grilla; el lr elegido por los autores no está especificado. Se bajó de 5e-4 a 1e-4 y luego a 1e-5 porque la recompensa de entrenamiento divergió en Toys; la elección no usa `test`.
- **lr del SFT 3e-4 sin grilla**, como confirma el autor.
- **Sin validación en el RL:** se usa el modelo final de 1 época, sin elegir checkpoint.
- **Valores tomados del código de los autores** porque el paper no los especifica: K = 8, σ = 1,5, batch de 256 filas, coseno con warmup 200, `max_prompt_length` 512 y `max_completion_length` 256.
- **Una sola corrida con semilla 42, no determinista**, mientras el paper reporta una corrida determinista (App. E).
- **Evaluación del SFT ("only SFT") con lotes de 12**, no de 24 como `latent_train.sh`: con 24 no cabe en 16 GB. Algunas filas pueden cambiar su top-10.
- **D3 + LatentR3 con `length_penalty` 0,0** es una deducción del proyecto, no un dato de los autores.
- **Nuestro BIGRec en Toys ya está al nivel del "only SFT"** (del paper y del nuestro; ver "Resultados"), así que el margen que le queda al RL es menor que en el paper.
- **Retomar pierde trabajo:** en el SFT, hasta 1 época (los checkpoints son por época); en el RL, hasta 200 pasos.
- **Solo Toys tiene métricas propias**, de una corrida, con lr 1e-5 elegido tras la divergencia de 5e-4 y 1e-4.

## Cómo correrlo

- **Entorno:** `.venv-rocm` o `.venv-cuda` (ver el README de la raíz), con `transformers==4.51.3` y `trl==0.16.1`; el trainer parcheado depende de esa versión de TRL. El modelo base `Qwen/Qwen2.5-1.5B` debe estar en la caché de Hugging Face. En local el notebook trabaja sin conexión (`HF_HUB_OFFLINE=1`) y deja visible solo la GPU 0.
- **Directorio de trabajo:** `notebooks/latentr3/`. Los datos se leen desde `../../repo_latentr3/data`.
- **Fuentes externas:** `repo_latentr3/` clonado en el commit `c558b44` (ver "Fuente y versión"). Opcional, para V3: `DecodingMatters/` en la raíz, como para BIGRec.
- **Variable que hay que editar:** `DATASETS = ['toys_data']` (celda 3) define qué se entrena y evalúa; agregar uno no toca los demás.
- **Orden de las celdas:** 2-4 entorno y configuración; 6 datos; 8-10 verificaciones V1–V9 (solo CPU); 12-16 prueba rápida (opcional, ver abajo); 18 y 20 SFT y su evaluación; 22 y 24 RL y su evaluación (LatentR3 y D3 + LatentR3); 26 métricas; 28 comparación con el paper. 38–41: LatentR3 en CDs (verificaciones, SFT y su evaluación), en celdas aparte para no volver a correr las de Toys; se lanzan reiniciando el kernel y corriendo 2–4; las celdas 40 (SFT) y 41 (evaluación) no dependen de la 39 (verificaciones). 43–45: RL de CDs, sus dos evaluaciones y la copia a `resultados/` con la comparación pareada (la 45 solo usa CPU); también basta con correr 2–4 antes.
- **Prueba rápida (celdas 12-16):** en Toys, con 1024 filas de `train` (8 pasos por época), 256 de `valid`, 100 de `test` y 64 prompts para el RL (2 pasos). Comprueba el pipeline completo (0 títulos fuera del catálogo, métricas iguales a las de `calc.py`, solo cambia LatentRATT en el RL), vuelve a medir tiempos y escribe en `checkpoints/latentr3/_prueba/`, que se borra al final (`BORRAR_PRUEBA`). Duración estimada de 12 a 16 minutos de GPU (estimada, sin medición).
- **Archivos que escribe** en `checkpoints/latentr3/<categoría>/` (ignorado por git):
  - `sft/trainer/`: checkpoints por época, máximo 2; se borran al terminar. `sft/modelo/`: mejor época. `sft/entrenamiento.json` y `sft/predicciones/test/`.
  - `rl_1e-5/trainer/`: checkpoint cada 200 pasos, máximo 2; se borran al terminar. `rl_1e-5/modelo/`. `rl_1e-5/entrenamiento.json`, `rl_1e-5/predicciones/test/` (LatentR3) y `rl_1e-5/predicciones/test_d3/` (D3 + LatentR3).
- **Segunda corrida del RL con lr 5e-5 en Toys** (celdas 23–25, 28–30 y 35; `LR_RL_PRUEBA` en `latentr3.py`, decisión del 2026-11-26): mismo SFT y configuración, en `rl_5e-5/`. Guarda todos los checkpoints (cada 200 pasos, ~3,1 GB cada uno) y no borra `trainer/`. Mientras corre, `python notebooks/latentr3/revisar_rl.py checkpoints/latentr3/Toys_and_Games/rl_5e-5` resume `recompensa_s1`, `grad_norm` y la suma acumulada del lr por bloques de 50 pasos, leyendo solo los `trainer_state.json`. La celda 24 se interrumpió en el paso 1041 (después del checkpoint 1000) para el diagnóstico; la celda 25 la retoma desde el último checkpoint y la celda 30 evalúa un checkpoint intermedio. El diagnóstico del RL está en las celdas 36–37.
  - Tamaños, medidos fuera del notebook, sin output guardado: ~9 GB por checkpoint del SFT y ~3,1 GB por modelo.
- **Variantes:** `entrenar_sft`, `evaluar_categoria` y `entrenar_rl` aceptan funciones alternativas (dataset, modelo, congelamiento, trainer), y `generar` pasa `item_ids` si los encodings los traen. Los usa LatentR3-SFT + SigLIP ([`../multimodal/README.md`](../multimodal/README.md)). Con los valores por defecto, el comportamiento es el de siempre: V5 y V6 dan lo mismo que antes (2026-11-28, fuera del notebook).
- **Exploración del RL (desviaciones del paper):** [`rl_variantes.ipynb`](rl_variantes.ipynb), con el código en `rl_variantes.py`. Prueba variantes del RL en Toys en corridas de 400 pasos, con un monitor de la recompensa en `valid`: LatentRATT en fp32, otro σ del ruido, ventaja contra la muestra sin ruido del mismo prompt, solo ventajas positivas, clip de PPO activo, ventaja centrada en el grupo y un control con SFT solo de LatentRATT. Las verificaciones VR1–VR9 (celda 5) comprueban, entre otras cosas, que con los valores originales da lo mismo que el trainer de los autores.
- **Retomar:** volver a correr la celda. Cada etapa continúa desde su último checkpoint y se salta si `entrenamiento.json` dice que terminó; la evaluación se salta las partes de 256 filas ya escritas.
- **Otros procesos:** conviene cerrar los kernels de Jupyter de otros notebooks antes de entrenar; el escritorio y otros procesos ocupan ~1,4-1,9 GB de la GPU (medición fuera del notebook, sin output guardado).

## Costos medidos

Todos los tiempos son de la GPU RX 9070 XT (16 GB) en Toys, con la LatentRATT recién inicializada (el tiempo por paso no depende del entrenamiento). Las pruebas se hicieron con scripts aparte, hoy fuera de `latentr3.py`, por lo que el notebook no tiene outputs que las respalden; los JSON versionados son la fuente.

| Etapa | GPU | Memoria GPU | RAM | Tiempo | Medido o estimado | Fuente |
|---|---|---|---|---|---|---|
| SFT, micro-batch 1, AdamW en la GPU | RX 9070 XT | 11,70 GB fijos desde el paso 1, sin contar los estados de Adam | no medido | 22,318 s por paso de 128 filas | medido (Toys, 157,64 tokens por fila) | `resultados/latentr3/_tiempo/sft1.json` |
| SFT, micro-batch 2, AdamW en la GPU | RX 9070 XT | 11,70 GB sin los estados de Adam | no medido | 14,17 s por paso de 128 filas | medido | `resultados/latentr3/_tiempo/sft2.json` |
| SFT, AdamW en la GPU (sin F3) | RX 9070 XT | Falla por memoria: 14,13 GiB asignados de 15,92 GiB (error del backward) | no medido | no aplica | medido | `resultados/latentr3/_tiempo/tiempos.json` |
| SFT con F3 (configuración final) | RX 9070 XT | 9,8 GB | 10,6 GB (con las filas más largas de los 4 datasets, 448 tokens) | 15,1 s por paso (14,17 s + ~0,9 s de F3) | medido fuera del notebook, sin output guardado (el 15,1 s es esa suma) | no hay archivo versionado |
| Loss de `valid` (lotes de 4) | RX 9070 XT | no medido | no medido | 0,048 s por fila (0,051 con micro-batch 1) | medido | `resultados/latentr3/_tiempo/sft2.json`, `sft1.json` |
| RL, 3 pasos | RX 9070 XT | 7,82 GB (pico) | no medido | 9,40 s por paso de 256 filas (mediana de 3 pasos; el primero tarda 12,62 s) | medido | `resultados/latentr3/_tiempo/rl.json` |
| RL, 20 pasos | RX 9070 XT | 8,58 GB (máximo) | no medido | 9,70 s por paso (mediana de 20 pasos) | medido | `resultados/latentr3/_tiempo_rl/tiempos.json` |
| RL, mediana de 50 pasos con `train()` | RX 9070 XT | 8,8 GB | no medido | 9,62 s por paso | medido fuera del notebook, sin output guardado | no hay archivo versionado |
| Generación, lotes de 24 (SFT) | RX 9070 XT | 13,14 GB (pico) | no medido | 0,372 s por fila | medido | `resultados/latentr3/_tiempo/gen.json` |
| Generación, lotes de 12 (RL) | RX 9070 XT | 8,15 GB (pico) | no medido | 0,410 s por fila | medido | `resultados/latentr3/_tiempo/gen.json` |
| SFT completo en Toys (3 épocas, 1263 pasos) | RX 9070 XT | 9,76 GB (máximo asignado; 15,10 GB reservados) | no medido | 6,73 h; 18,77 s por paso (mediana); `valid` 0,020 s por fila | medido (celda 18) | `resultados/latentr3/Toys_and_Games/sft/entrenamiento.json` |
| RL completo en Toys (1 época, 1684 pasos) | RX 9070 XT | 9,62 GB (máximo asignado; 15,33 GB reservados) | no medido | 6,77 h; 14,43 s por paso (mediana) | medido (celda 22) | `resultados/latentr3/Toys_and_Games/rl_1e-5/entrenamiento.json` |
| Evaluación del SFT en Toys (lotes de 12, 6738 filas) | RX 9070 XT | 8,94 GB | no medido | 2334 s (0,346 s por fila) | medido (celda 20) | `.../sft/predicciones/test/registro.json` |
| Evaluación de LatentR3 en Toys (lotes de 12) | RX 9070 XT | 12,05 GB | no medido | 2503 s (0,371 s por fila) | medido (celda 27) | `.../rl_1e-5/predicciones/test/registro.json` |
| Evaluación de D3 + LatentR3 en Toys (lotes de 12) | RX 9070 XT | 9,01 GB | no medido | 2325 s (0,345 s por fila) | medido (celda 27) | `.../rl_1e-5/predicciones/test_d3/registro.json` |
| SFT completo en CDs (3 épocas, 1152 pasos) | RX 9070 XT | 9,74 GB (máximo asignado; 13,01 GB reservados) | no medido | 5,76 h (20718 s); 17,76 s por paso (mediana); `valid` 0,017 s por fila | medido (celda 40) | `resultados/latentr3/CDs_and_Vinyl/sft/entrenamiento.json` |
| Evaluación del SFT en CDs (lotes de 12, 6157 filas) | RX 9070 XT | 8,09 GB | no medido | 1500 s (0,244 s por fila) | medido (celda 41) | `resultados/latentr3/CDs_and_Vinyl/sft/predicciones/test/registro.json` |
| RL completo en CDs (1 época, 1539 pasos) | RX 9070 XT | 8,82 GB (máximo asignado; 15,22 GB reservados) | no medido | 3,25 h los últimos 1339 pasos (se retomó desde el paso 200; la primera sesión no registró su tiempo); 8,11 s por paso (mediana); ~3,95 h de reloj en total, contadas desde la hora de inicio y la de término | medido (celda 43), salvo el total | `resultados/latentr3/CDs_and_Vinyl/rl_1e-5/entrenamiento.json` |
| Evaluación de LatentR3 en CDs (lotes de 12) | RX 9070 XT | 11,18 GB | no medido | 1485 s (0,241 s por fila) | medido (celda 44) | `.../CDs_and_Vinyl/rl_1e-5/predicciones/test/registro.json` |
| Evaluación de D3 + LatentR3 en CDs (lotes de 12) | RX 9070 XT | 8,17 GB | no medido | 1414 s (0,230 s por fila) | medido (celda 44) | `.../CDs_and_Vinyl/rl_1e-5/predicciones/test_d3/registro.json` |

Notas:
- En Toys, la corrida real tardó más que la estimación: SFT 18,77 s por paso frente a 15,1 s y RL 14,43 s frente a 9,62 s. Toys tomó 15,3 h en total frente a las 12,2 h estimadas (sin contar las corridas divergentes del RL con 5e-4 y 1e-4, de unos 400 pasos cada una). La tabla de horas estimadas no se recalculó.
- En CDs, el SFT tardó 5,76 h frente a las 4,1 h estimadas. El RL, en cambio, fue más rápido de lo estimado a partir de Toys (8,11 s por paso frente a 14,43 s; no se sabe por qué). CDs tomó ~11,3 h en total frente a 9,4 h estimadas.
- La generación de `gen.json` se midió con el LLM de BIGRec en Toys más una LatentRATT nueva, porque el modelo base sin ajustar genera títulos largos y sería más lento (medición fuera del notebook, sin output guardado).
- Las memorias del RL distinguen asignada y máxima: 7,82 GB (`rl.json`, `pico_gb`) frente a 8,58 GB (`_tiempo_rl`, `memoria_max_gb`); los 8,8 GB de la fila de 50 pasos no tienen archivo.
- Memoria del SFT: los pesos (2,9 GB), los gradientes (2,9 GB) y los estados de AdamW (5,8 GB) ocupan 11,6 GB fijos, y el backward suma ~2,8 GB transitorios (copias fp32 de los logits y gradientes densos del tamaño de la matriz de embeddings). El pico es casi igual con micro-batch 2 (14,43 GB) y 1 (14,61 GB). Medición fuera del notebook, sin output guardado; el `sft1.json` y el `sft2.json` registran 11,70 GB sin los estados de Adam.
- F3 libera 5,8 GB de GPU y usa ~5,8 GB de RAM más una copia temporal del parámetro más grande.

### Horas estimadas (por dataset)

Estimación (cálculo: función `estimar` de `latentr3.py` con `MEDICION_TOYS`, que usa 14,17 s + ~0,9 s por paso del SFT con 3 épocas, 9,62 s por paso del RL, 0,048 s por fila de `valid` y 0,372 s y 0,410 s por fila de generación; el SFT y el RL se escalan por tokens por fila respecto de Toys, 157,64; la generación no se escala). No se recalculó con otras cifras. Con paciencia 1 el SFT puede parar antes de la tercera época; las horas del SFT suponen las 3 épocas.

| Dataset | SFT | RL | Evaluación (SFT + RL + D3) | Total |
|---|---|---|---|---|
| CDs | 4,1 h | 3,3 h | 2,0 h | 9,4 h |
| Toys | 5,5 h | 4,5 h | 2,2 h | 12,2 h |
| Games | 7,4 h | 6,0 h | 3,1 h | 16,5 h |
| Instruments | 8,4 h | 6,8 h | 2,8 h | 18,0 h |
| **Total** | **25,4 h** | **20,5 h** | **10,1 h** | **56,1 h** |

Estimación del RL con 9,70 s por paso (`resultados/latentr3/_tiempo_rl/tiempos.json`, campo `estimacion`):

| Dataset | RL (1 época) |
|---|---|
| CDs | 3,353074352704075 h |
| Toys | 4,539211722215017 h |
| Games | 6,109786340077773 h |
| Instruments | 6,942250098978548 h |

Las tablas del SFT y de la evaluación no tienen un JSON equivalente; el `estimacion` de `_tiempo/tiempos.json` quedó en 0 porque el SFT falló por memoria en esa prueba.

## Resultados

Criterio por título. Toys: 6738 filas de `test`, 0 títulos fuera del catálogo y 0 repetidos en las tres variantes; las métricas se calculan en la celda 32 y se verifican con `gao` de `calc.py`, y la comparación está en la celda 34. CDs: 6157 filas de `test`, 0 fuera del catálogo y 0 repetidos; métricas y verificación con `calc.py` en las celdas 41 (only SFT) y 44 (RL), y comparación en la celda 45.

| Dataset | Variante | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|
| Toys | only SFT | 0.0760 | 0.1067 | 0.0561 | 0.0660 |
| Toys | LatentR3 (RL, lr 1e-5) | 0.0767 | 0.1067 | 0.0565 | 0.0662 |
| Toys | D3 + LatentR3 | 0.0901 | 0.1141 | 0.0662 | 0.0740 |
| Toys | LatentR3 (RL, lr 5e-5) | colapsó hacia el paso ~496; pendiente terminar la época y evaluar | | | |
| Toys | Nuestro BIGRec (referencia) | 0.0770 | 0.1060 | 0.0563 | 0.0657 |
| Toys | Nuestro D3 (referencia) | 0.0873 | 0.1153 | 0.0649 | 0.0740 |
| CDs | only SFT | 0.0791 | 0.0966 | 0.0642 | 0.0698 |
| CDs | LatentR3 (RL, lr 1e-5) | 0.0791 | 0.0975 | 0.0643 | 0.0702 |
| CDs | D3 + LatentR3 | 0.1163 | 0.1337 | 0.0928 | 0.0985 |
| CDs | Nuestro BIGRec (referencia; evaluado en una T4 de Colab, fp16) | 0.0822 | 0.1025 | 0.0664 | 0.0730 |
| CDs | Nuestro D3 (referencia; ídem) | 0.1109 | 0.1299 | 0.0904 | 0.0966 |

Con 10 beams solo hay 10 predicciones, así que HR@20 y NDCG@20 de las celdas 32 y 41 son iguales a @10.

SFT: loss de `valid` por época, Toys 0,7311 / 0,5729 / 0,6205 (celda 18) y CDs 1,1998 / 1,0248 / 1,2496 (celda 40). En los dos se usa la época 2, igual que en nuestro BIGRec de Toys (0,5748 en la época 2).

**CDs, only SFT frente a las referencias** (sin las predicciones del paper; nuestro BIGRec de CDs llegó el 2026-11-28):
- Queda bajo la Tabla 2 del paper (0.0830 / 0.1005 / 0.0662 / 0.0719) por −0,0039 / −0,0039 / −0,0020 / −0,0021 (−4,7 % / −3,8 % / −3,1 % / −2,9 %). En Toys, en cambio, el HR@10 es igual al de la Tabla 2.
- Queda sobre el "only SFT" reproducido en el issue #2 con el código de los autores y 2 GPUs (0.0770 / 0.0908 / 0.0639 / 0.0684) y sobre el BIGRec del paper (0.0757 / 0.0929 / 0.0616 / 0.0672).
- Con una sola semilla no se puede decir si la diferencia con el paper es significativa.
- **Queda bajo nuestro BIGRec de CDs** (0.0822 / 0.1025 / 0.0664 / 0.0730), al revés que en el paper, donde only SFT supera a BIGRec (HR@10 0.1005 frente a 0.0929). Pareado (`analisis_pareado.py` → [`../../resultados/latentr3/CDs_and_Vinyl/analisis_pareado.json`](../../resultados/latentr3/CDs_and_Vinyl/analisis_pareado.json)): en HR@10 only SFT gana 86 filas y pierde 122 (McNemar p = 0,015); diferencia de NDCG@10 −0,0032 (IC95 −0,0059; −0,0005); en HR@5, 70 / 89 (p = 0,15). Parte puede venir de la plataforma: nuestro BIGRec de CDs se evaluó en una T4 en fp16 con lotes de 24, y el only SFT en local en bf16 con lotes de 12. En Toys, la T4 movió HR@10 solo −0,00045.
- En CDs, 87 objetivos de test tienen como título un fragmento de HTML que el filtro de los autores no quita, y todos los modelos aciertan ~80 % de ellos; suman ~0,010 de HR@10. Sin esas filas, only SFT da 0.0685 / 0.0863 / 0.0535 / 0.0592 (detalle en `../bigrec/README.md`).

**CDs, RL** (2026-11-30). Comparación pareada en la celda 45, que escribe [`../../resultados/latentr3/CDs_and_Vinyl/analisis_pareado.json`](../../resultados/latentr3/CDs_and_Vinyl/analisis_pareado.json); el pareado anterior, sin el RL, quedó en `analisis_pareado_sin_rl.json`. Mismo método que en Toys, sobre las mismas 6157 filas:

| Comparación | HR@5: filas que gana / pierde (p) | HR@10: gana / pierde (p) | Diferencia de NDCG@10 (IC95) |
|---|---|---|---|
| only SFT → LatentR3 | 3 / 3 (1,0) | 8 / 3 (0,23) | +0,00038 (−0,00006; +0,00083) |
| Nuestro BIGRec → LatentR3 | 69 / 88 (0,15) | 90 / 121 (0,039) | −0,00280 (−0,00548; −0,00012) |
| Nuestro D3 → D3 + LatentR3 | 120 / 87 (0,026) | 134 / 111 (0,16) | +0,00186 (−0,00132; +0,00498) |
| LatentR3 → D3 + LatentR3 | 259 / 30 (1e-46) | 253 / 30 (4e-45) | +0,02827 (+0,02444; +0,03195) |

- **El RL tampoco cambia las métricas en CDs**, que es donde el paper reporta su mayor ganancia (HR@10 de 0.1005 con only SFT a 0.1160 con BIGRec + LatentR3, +15 %). Aquí sube HR@10 en +0,0008 (+0,8 %): el RL cambia 11 de 6157 filas, y la diferencia no es significativa. Igual que en Toys, reordena las listas (2368 idénticas, 5822 con el mismo top-1) sin cambiar casi los aciertos.
- BIGRec + LatentR3 queda un 15–16 % bajo la Tabla 1 (0.0934 / 0.1160 / 0.0754 / 0.0826) y sigue bajo nuestro BIGRec de CDs (HR@10 p = 0,039), con la misma reserva de plataforma que el only SFT.
- **D3 + LatentR3 iguala al paper** (0.1137 / 0.1327 / 0.0915 / 0.0977; nuestro valor queda entre +0,7 % y +2,3 % arriba). Queda sobre nuestro D3 en las 4 métricas, pero solo HR@5 tiene p < 0,05 (una prueba suelta, sin corregir por comparaciones múltiples) y el IC95 de NDCG incluye 0. Como en Toys, la ganancia sobre LatentR3 viene de `length_penalty` 0.
- La recompensa de entrenamiento mejora más que en Toys (de −2,304 a −2,117 de media en tramos de 200 pasos, siempre finita, `grad_norm` estable en ~0,006), y LatentRATT se mueve algo más: 0,25–1,0 % en las matrices y 8–34 % en los sesgos (`value.bias`). Tampoco se traduce en aciertos del top-10.
- La primera sesión del RL se cortó después del paso 200 (no quedó registrada la causa); la celda se volvió a correr y retomó desde ese checkpoint.

**Comparación pareada** (fila a fila sobre las mismas 6738 filas; `analisis_pareado.py`, que escribe [`../../resultados/latentr3/Toys_and_Games/analisis_pareado.json`](../../resultados/latentr3/Toys_and_Games/analisis_pareado.json); McNemar exacto y bootstrap de 2000 muestras, semilla 0; la tabla se muestra en la sección «LatentR3 en Toys_and_Games: comparación pareada», al final del notebook):

| Comparación | HR@5: filas que gana / pierde (p) | HR@10: gana / pierde (p) | Diferencia de NDCG@10 (IC95) |
|---|---|---|---|
| only SFT → LatentR3 | 9 / 4 (0,27) | 7 / 7 (1,0) | +0,00016 (−0,00030; +0,00063) |
| Nuestro BIGRec → only SFT | 75 / 82 (0,63) | 111 / 106 (0,79) | +0,00038 (−0,00194; +0,00269) |
| Nuestro D3 → D3 + LatentR3 | 98 / 79 (0,18) | 104 / 112 (0,63) | +0,00002 (−0,00233; +0,00220) |
| LatentR3 → D3 + LatentR3 | 141 / 51 (6e-11) | 77 / 27 (1e-6) | +0,00783 (+0,00580; +0,01005) |

Qué muestran:
- **El RL no cambia las métricas en Toys.** Entre el SFT y el RL ninguna diferencia es significativa. El RL reordena las listas (solo 2505 de 6738 son idénticas, aunque 6402 conservan el top-1), pero casi no cambia los aciertos. El paper reporta +2 % en HR@5 y +4 % en HR@10 entre "only SFT" y BIGRec + LatentR3 (Tablas 1 y 2).
- **El RL sí optimizó su objetivo:** la recompensa de entrenamiento (−PPL) pasa de −1,615 a −1,555 de media en tramos de 200 pasos, sin valores no finitos y con `grad_norm` estable en ~0,004. Como cada paso usa prompts nuevos (1 época), no es memorización, pero esa mejora de la perplejidad no se traduce en aciertos del top-10.
- **Los pesos se movieron poco:** solo cambian los 6 tensores de LatentRATT (de 344). El cambio relativo en norma es de 0,3 % a 0,8 % en las matrices y de 2,6 % a 23 % en los sesgos (`value.bias`). Era lo esperable con lr 1e-5 (ver "Problemas conocidos").
- **El "only SFT" iguala a nuestro BIGRec:** el token latente no mejora las métricas, aunque el modelo sí lo usa (sin él, la perplejidad del objetivo sube de 1,67 a ~2,6; ver "Diagnóstico del RL").
- **D3 + LatentR3 coincide con el paper** (0.0898 / 0.1152 / 0.0670 / 0.0752), pero no supera a nuestro D3. Toda la ganancia sobre LatentR3 viene de la decodificación (`length_penalty` 0), igual que de BIGRec a D3.
- La "mejora relativa media" de la celda 34 (+0,4 % del RL sobre BIGRec y +1,1 % de D3 + LatentR3 sobre D3) está dentro del ruido.
- No está aislado si la falta de efecto se debe al lr (1e-5), a la semilla única, a las 2 GPUs simuladas o al entorno.

### Diagnóstico del RL (2026-11-27)

Con lr 5e-4, 1e-4 y 5e-5 el RL colapsa (la recompensa pasa de −1,6 a −10² … −10¹²), y con 1e-5 no cambia nada. El código de los parches no es la causa: P3 reproduce la ventaja por batch de 2 GPUs, y la recompensa, `labels_length`, el relleno a la izquierda y el congelamiento son correctos. La causa más probable está en el método tal como lo implementan los autores (Eq. 5–8 y `grpo_trainer.py`), en nuestro entorno. Son dos problemas que se suman:

**1. Con σ = 1,5 el ruido no cambia la recompensa, así que la ventaja no dice nada sobre el token latente.** La celda 37 lo mide en 48 prompts de `train` (medido primero con el mismo código fuera del notebook; el output de la celda 37 es la referencia y puede variar en la tercera o cuarta cifra por el no determinismo del bf16):

| σ | Norma del ruido | Variación dentro del grupo de 8 | Con ruido − sin ruido | Dentro / entre prompts |
|---|---|---|---|---|
| 0 (8 copias idénticas) | 0 | 0,0032 | −0,0003 | 0,006 |
| **1,5 (el del código)** | 58,8 | **0,0043** | −0,0008 | **0,008** |
| 15 | 588 | 0,56 | −0,69 | 1,07 |
| 150 | 5879 | 2,56 | −4,58 | 4,87 |

- El token latente tiene norma ~94 (un token normal del prompt, ~1,0). Aun así, el LLM es casi insensible a un ruido de norma 59: con σ = 1,5 la variación apenas supera la que da el bf16 con 8 copias idénticas (0,0032).
- En los logs de las tres corridas pasa lo mismo: la recompensa media con ruido y la sin ruido difieren en ~0,0001, mientras que de un paso a otro (otros prompts) varía ~0,09.
- La ventaja se calcula contra la media de las muestras sin ruido de solo 2 prompts (Eq. 7). Por eso queda determinada por cuál de los dos títulos es más fácil: las 8 muestras del prompt fácil reciben ventaja positiva y las 8 del difícil, negativa.
- El LLM sí usa el token latente. Al reemplazarlo, la recompensa media baja de −1,67 a −2,61 (vector nulo), −2,58 (embedding promedio del prompt) o −2,96 (embedding crudo de `<|Thought|>`). El problema es que σ = 1,5 es chico para su escala. El paper no da σ.

**2. Con el objetivo fijo, la ventaja negativa empuja el log-prob del título correcto hacia −∞ sin freno.** La loss (Eq. 8) pondera el log-prob del **título objetivo**, no el de una respuesta generada:
- Con ventaja positiva sube su probabilidad, un efecto acotado porque el log-prob no pasa de 0.
- Con ventaja negativa la baja sin límite.
- Nada lo frena:
  - con `num_iterations` = 1 la razón π/π_old vale 1 y el clip no actúa (`clip_ratio` = 0 en todos los pasos);
  - β = 0, así que no hay KL;
  - AdamW mueve los pesos ~lr por paso aunque el gradiente sea casi solo ruido (`grad_norm` ~0,004).

La firma está en los datos:
- En los colapsos, la perplejidad del objetivo **supera la de elegir uniformemente entre los 151 936 tokens del vocabulario**: mediana de 1,0e12 en los últimos 100 pasos con 5e-4, picos de 4,7e8 con 1e-4 y de 3,1e5 con 5e-5. El modelo aprende a darle al título correcto menos probabilidad que el azar, algo que solo pasa si se lo empuja activamente.
- Con LatentRATT del checkpoint 1000 de 5e-5, la norma del token latente sube de 94 a 167; la recompensa mediana es −48,7, con 34 de 48 prompts peores que el SFT y una perplejidad máxima de 71 531.
- El checkpoint 400, antes del quiebre, da la misma recompensa media que el SFT en esos prompts (−1,67), con 20 de 48 peores. La subida de −1,60 a −1,57 del log de entrenamiento era variación entre lotes.

Con lr 1e-5 el redondeo en bf16 frena casi todas las actualizaciones (L2d en `docs/context/latentr3_replicacion.md`) y no pasa nada; con lr mayor, el quiebre llega antes (5e-4: paso ~100; 1e-4: ~235; 5e-5: ~496). La idea de que el quiebre dependía de la suma acumulada del lr (~0,013) no se cumple: 5e-5 se rompió con ~0,019.

Cualquier arreglo sería una desviación del paper, aún no decidida: ventaja por grupo (la ablación del paper, Tabla 2, la reporta peor), acotar las ventajas negativas, KL o clip activos, o un σ mayor (con σ ≈ 15 el ruido varía la recompensa tanto como los prompts).

**Exploración (2026-11-28):** [`rl_variantes.ipynb`](rl_variantes.ipynb), con el código en `rl_variantes.py`. Prueba cambios dirigidos a cada causa, todos desviaciones del paper:
- **A:** LatentRATT en fp32, para que los pasos chicos no se redondeen a cero.
- **B:** A + un σ elegido con un barrido + ventaja contra la muestra sin ruido del mismo prompt, en vez del promedio del batch.
- **C:** B + solo ventajas positivas.
- **D:** B + `num_iterations` = 2, para que actúe el clip de PPO.
- **Control:** 1 época más del SFT solo en LatentRATT.

Son corridas de 400 pasos, con un monitor de la recompensa en 256 prompts de `valid`; solo la mejor se evalúa en `test`. Las verificaciones VR1–VR7 (celda 5) comprueban, entre otras cosas, que con los valores originales la variante da exactamente lo mismo que el trainer de los autores. Para esto, `entrenar_rl` acepta `config_extra` y `callbacks`, y `entrenar_sft` acepta `args_extra`; con los valores por defecto, nada cambia.

**Resultado de B (2026-11-28).** El barrido eligió σ = 8: con σ = 1,5 la recompensa varía dentro del grupo casi lo mismo que el ruido numérico del bf16 (0,0040 frente a 0,0032), y con σ = 8 varía 0,0635. B corrió 400 pasos (67 min, 9,82 s por paso) y empeoró el SFT:

| Paso | Recompensa media en `valid` | Filas mejor / peor que el SFT |
|---|---|---|
| 0 | −1,953 | — |
| 100 | −1,954 | 119 / 137 |
| 200 | −2,718 | 11 / 245 |
| 400 | −2,992 | 1 / 255 |

La causa es la ventaja contra la muestra sin ruido: no suma cero dentro del grupo. Con σ = 8 el ruido casi siempre baja la recompensa, así que casi todas las ventajas son negativas, y como el RL pondera el log-prob del título objetivo fijo, termina bajando la probabilidad del título correcto. Además B cambiaba tres cosas a la vez (fp32, σ y ventaja), así que no es una ablación.

**Revisión del RL del paper (2026-11-28).** La pérdida de la Eq. 8 aplica la ventaja al log-prob del **título objetivo**, que no se muestrea, en vez de al token latente muestreado (r^k = r + ε, Eq. 5). Por eso no es un gradiente de política. La línea base deja de ser neutra: con la ventaja por batch, el prompt más fácil de los 2 recibe un empuje a favor del SFT y el más difícil uno en contra. Con la ventaja de grupo, el paso esperado (∝ σ²·H·g) baja la recompensa cerca del óptimo del SFT. La justificación del paper para la ventaja por batch ("ventajas positivas aunque todo el grupo sea malo") solo tiene sentido con esa pérdida. El "KL = 0" del paper es un artefacto: la referencia usa el latente actual. Una simulación con un latente lineal y un log-prob cuadrático lo confirma: con la pérdida de los autores la recompensa empeora en las 16 configuraciones, y con el gradiente de política de la gaussiana se mantiene en el óptimo y mejora desde un punto alejado. Está en [`simulacion_perdida_rl.ipynb`](simulacion_perdida_rl.ipynb) (código en `simulacion_perdida_rl.py`; solo CPU, segundos). Muestra el signo del efecto, no su tamaño en el modelo real.

**Escalera (sección 1b).** Cada corrida cambia una cosa respecto de otra; todas en fp32, lr 1e-5 y 400 pasos desde el SFT. Por defecto corren, en este orden:
1. `F_score`: ventaja centrada en el grupo, con la pérdida de gradiente de política sobre el latente (−A_k·ε_k/σ², `rv.perdida_score`). Prueba el arreglo de la Eq. 8.
2. `E_grupo_centrada`: la misma ventaja, con la pérdida de los autores. Es el "w/o Batch Advantage" del paper con un σ útil.
3. `A_sigma`: el método de los autores (ventaja por batch y Eq. 8) con σ = 8.

Son opcionales `A_fp32` (solo la precisión), `A_sigma_logppl` y `E_logppl` (recompensa −log PPL). Lectura esperada según la simulación: si `E_grupo_centrada` se degrada y `F_score` no, la causa es la Eq. 8; `A_sigma` debería degradarse más rápido. El control (sección 2) dice si queda margen con esta recompensa. Usan un corte temprano (`rv.CORTE`): se detienen si la recompensa media en `valid` cae más de 0,05 respecto del paso 0 y al menos 2/3 de las filas quedan peor que el SFT. La sección «3b. Resumen tras la escalera» mide todas las variantes sin reemplazar el output de B. D se descarta porque usa la misma ventaja de B. VR8 y VR9 verifican la recompensa −log PPL y la pérdida `score`.

**Resultado de la escalera (2026-11-28).** Las tres corrieron con σ = 8. Recompensa media en los 256 prompts de `valid` (sección 3b), con las filas mejor / peor que el SFT:

| Variante | Pasos | Recompensa media | Filas mejor / peor | Tiempo |
|---|---|---|---|---|
| SFT de texto | — | −1,9526 | — | — |
| `F_score` | 400 | −1,9522 | 142 / 114 | 38 min (5,50 s por paso, 3,9 GB) |
| `A_sigma` | 200 (corte) | −2,9009 | 22 / 234 | 33 min (9,72 s por paso) |
| `E_grupo_centrada` | 200 (corte) | −6,3104 | 0 / 256 | 33 min (9,76 s por paso) |
| Control (1 época más del SFT, solo LatentRATT) | 421 | −1,9543 | 132 / 124 | 49 min (6,67 s por paso, 5,0 GB) |

- `E_grupo_centrada` se degrada y `F_score` no, con la misma ventaja, el mismo σ y el mismo ruido. La causa del colapso es la pérdida de la Eq. 8, como predijo la simulación.
- Ni `F_score` ni el control mejoran sobre el SFT: sus diferencias son ruido, menores incluso que el efecto de medir LatentRATT en fp32 en vez de bf16 (0,0006). Con la recompensa −PPL no queda margen sobre el latente del SFT. El `eval_loss` del control (0,5741) tampoco baja del SFT (0,5729).
- Al revés de lo esperado, `A_sigma` se degradó menos que `E_grupo_centrada` en el paso 200; en el paso 100 eran iguales. Es una sola corrida por variante, así que no es concluyente.
- La sección 3b se corrió dos veces: la primera fue antes del control. En la segunda, las cifras de las demás variantes salieron idénticas.

**Escalera en test (2026-11-29).** La sección «4. Evaluación en test de las variantes de la escalera» evaluó las tres y las comparó fila a fila con el only SFT. Como ninguna mejoró en `valid`, `test` no se usó para elegir: mide si la recompensa se traduce en HR/NDCG. Los modelos de E y A son los del paso 200, donde cortaron.

| Modelo | HR@5 | HR@10 | NDCG@5 | NDCG@10 | HR@10 frente al only SFT (gana / pierde, p) | Tiempo |
|---|---|---|---|---|---|---|
| only SFT | 0.0760 | 0.1067 | 0.0561 | 0.0660 | — | — |
| `F_score` | 0.0764 | 0.1072 | 0.0564 | 0.0664 | 10 / 7, p = 0,63 | 4003 s |
| `A_sigma` | 0.0494 | 0.0754 | 0.0334 | 0.0418 | 58 / 269, p < 1e-30 | 2405 s |
| `E_grupo_centrada` | 0.0370 | 0.0669 | 0.0227 | 0.0324 | 71 / 339, p < 1e-30 | 3718 s |

- El orden es el mismo que en `valid`: `F_score` queda igual al SFT, `A_sigma` pierde un 29 % de HR@10 y `E_grupo_centrada` un 37 %. La recompensa en `valid` predice las métricas de recomendación.
- Con la configuración del paper (ventaja por batch y Eq. 8) y un σ que sí explora, el RL empeora la recomendación.
- F y E tuvieron partes lentas (hasta 5,4 s por fila, frente a ~0,35), sin efecto en las métricas, que coinciden con `calc.py`. Resultados en `resultados/latentr3/Toys_and_Games/rl_variantes/resumen_test.json` y `<variante>/comparacion_test.json`.

### Valores del paper

Fuente: celda 34 del notebook, que copia las Tablas 1 y 2 del paper y el issue #2 del repo de los autores. "Only SFT" es la Tabla 2 (solo Toys y CDs); BIGRec + LatentR3 y D3 + LatentR3 son la Tabla 1.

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

## Dónde quedan los resultados

Las celdas se numeran desde 0 (posición en el JSON del notebook).

| Qué | Ruta local (no versionada) | Copia versionada | Celda |
|---|---|---|---|
| Log del SFT (loss de `valid` por época, tiempos, memoria) | `checkpoints/latentr3/<categoría>/sft/entrenamiento.json` | [`resultados/latentr3/Toys_and_Games/sft/entrenamiento.json`](../../resultados/latentr3/Toys_and_Games/sft/entrenamiento.json) | 18 |
| Predicciones del SFT | `.../sft/predicciones/test/` (`final_result.json`, `registro.json`) | [`.../sft/predicciones/test/`](../../resultados/latentr3/Toys_and_Games/sft/predicciones/test/) | 20 |
| Log del RL (recompensa por paso, tiempos, memoria) | `.../rl_1e-5/entrenamiento.json` | [`.../rl_1e-5/entrenamiento.json`](../../resultados/latentr3/Toys_and_Games/rl_1e-5/entrenamiento.json) | 22 |
| Predicciones de LatentR3 y de D3 + LatentR3 | `.../rl_1e-5/predicciones/test/` y `test_d3/` | [`.../rl_1e-5/predicciones/`](../../resultados/latentr3/Toys_and_Games/rl_1e-5/predicciones/) | 27 |
| Métricas de las tres variantes (con 0 títulos fuera del catálogo y verificación con `calc.py`) | calculadas desde los `final_result.json` | se recalculan desde las predicciones versionadas | 32 |
| Comparación con el paper y con nuestro BIGRec y D3 | calculada en el notebook | se recalcula desde las predicciones versionadas | 34 |
| CDs: log del SFT | `checkpoints/latentr3/CDs_and_Vinyl/sft/entrenamiento.json` | [`resultados/latentr3/CDs_and_Vinyl/sft/entrenamiento.json`](../../resultados/latentr3/CDs_and_Vinyl/sft/entrenamiento.json) | 40 |
| CDs: predicciones del SFT y sus métricas (verificadas con `calc.py`) | `checkpoints/latentr3/CDs_and_Vinyl/sft/predicciones/test/` | [`resultados/latentr3/CDs_and_Vinyl/sft/predicciones/test/`](../../resultados/latentr3/CDs_and_Vinyl/sft/predicciones/test/) | 41 |
| CDs: log del RL | `checkpoints/latentr3/CDs_and_Vinyl/rl_1e-5/entrenamiento.json` | [`resultados/latentr3/CDs_and_Vinyl/rl_1e-5/entrenamiento.json`](../../resultados/latentr3/CDs_and_Vinyl/rl_1e-5/entrenamiento.json) | 43 (copia: 45) |
| CDs: predicciones de LatentR3 y de D3 + LatentR3 (verificadas con `calc.py`) | `.../CDs_and_Vinyl/rl_1e-5/predicciones/test/` y `test_d3/` | [`resultados/latentr3/CDs_and_Vinyl/rl_1e-5/predicciones/`](../../resultados/latentr3/CDs_and_Vinyl/rl_1e-5/predicciones/) | 44 (copia: 45) |
| CDs: comparación pareada, recompensa por tramos y cambio de pesos SFT → RL | `analisis_pareado.py`, llamado desde la celda | [`resultados/latentr3/CDs_and_Vinyl/analisis_pareado.json`](../../resultados/latentr3/CDs_and_Vinyl/analisis_pareado.json) (el anterior, sin RL: `analisis_pareado_sin_rl.json`) | 45 |
| Log del RL con 5e-5 (todos los checkpoints) y su evaluación | `.../rl_5e-5/trainer/checkpoint-*/trainer_state.json`, `.../rl_5e-5/entrenamiento.json` y `predicciones/` | pendiente (al terminar) | 24, 25, 29, 30 |
| Diagnóstico del RL (ruido, token latente, checkpoints de 5e-5) | — | [`.../diagnostico_ruido.json`](../../resultados/latentr3/Toys_and_Games/diagnostico_ruido.json) (lo escribe la celda) | 37 |
| Comparación pareada (McNemar, bootstrap), recompensa por tramos y cambio de pesos SFT → RL | `analisis_pareado.py` (corrido desde la terminal el 2026-11-26) | [`.../analisis_pareado.json`](../../resultados/latentr3/Toys_and_Games/analisis_pareado.json) | 47: «LatentR3 en Toys_and_Games: comparación pareada» recalcula los pares, comprueba que coinciden con el JSON y muestra la tabla (no lo reescribe; la recompensa y los pesos quedan solo en el JSON) |
| Prueba de tiempo en Toys | scripts aparte, hoy no están en el repo | [`../../resultados/latentr3/_tiempo/`](../../resultados/latentr3/_tiempo/) (`tiempos.json`, `sft1.json`, `sft2.json`, `gen.json`, `rl.json`) y [`../../resultados/latentr3/_tiempo_rl/tiempos.json`](../../resultados/latentr3/_tiempo_rl/tiempos.json) | no hay celda |

Los pesos (`modelo/`) y los estados del entrenador (`trainer/`) no se versionan.

## Problemas conocidos

| Problema | Causa | Solución o estado | Efecto en los resultados |
|---|---|---|---|
| `train_noise_grpo.py` y `noise_eval.py` fallan con `ModuleNotFoundError` | `model.py` importa `noisy_layer`, que no existe en el repo | P1 | Ninguno |
| `grpo_eval.sh` no corre | Llama a `src/grpo_full/noise_eval.py`, que no existe (la ruta correcta es `src/grpo_attention_tuning/noise_eval.py`) | No se usa; la evaluación está en `latentr3.py` | Ninguno |
| La evaluación del SFT de Toys (celda 20, lotes de 24) no cabe en 16 GB | El prompt más largo de un lote de 24 lleva el pico a ~14,3 GB (lote 3 de `test`, prompts de hasta 290 tokens): sin margen, `OutOfMemoryError` con 1,62 GB reservados sin usar (2026-11-25, también con el kernel recién reiniciado) | Lotes de 12 (`BATCH_GEN_SFT`): las 120 filas más largas de Toys llegan a 9,63 GB, sin títulos fuera del catálogo y sin cambios en los pesos. `expandable_segments` se descartó: el lote de 24 cabe, pero los pesos cambian durante la generación (lote 3) y desde el lote 5 son NaN, sin error, y todas las predicciones siguientes salen fuera del catálogo (esa corrida quedó en `checkpoints/latentr3/Toys_and_Games/sft/predicciones/test_corrupta_expandable/`, con HR@10 0,0010; no es un resultado) | Lotes de 12: algunas filas pueden cambiar su top-10 (ver Adaptaciones) |
| El RL con lr 5e-4 divergió en Toys | Estable hasta el paso ~98 (`recompensa_s1` −1,61, `grad_norm` ~0,004). Con el lr del warmup sobre ~2,5e-4, `grad_norm` crece 10× en 8 pasos y la recompensa se dispara; en los pasos 300–400 la mediana de `recompensa_s1` queda en −3e11 a −2e12 con `grad_norm` ~0,06 (2026-11-25) | Se detuvo en el paso ~400 (checkpoints en `rl_5e-4/trainer/`) y se probó lr 1e-4, de la grilla de los autores | El lr no es el que pudieron usar los autores en Toys (no está publicado) |
| El RL con lr 1e-4 también divergió en Toys | Estable hasta el paso ~220, pero sin mejorar la recompensa; `grad_norm` sube desde el ~220 y la recompensa se dispara desde el ~245; en el checkpoint 400 la mediana de `recompensa_s1` es −1422 y la de `grad_norm` 11,38 (2026-11-25). Las dos corridas se rompen con una suma acumulada de lr parecida (~0,013), pero 5e-5 se rompió con ~0,019, así que no es esa la regla (ver "Diagnóstico del RL") | Un script de vigilancia lo detuvo en el paso 400 (checkpoints en `rl_1e-4/trainer/`); se usa lr 1e-5, también de la grilla, que suma ~0,0084 en la corrida completa | Con 1e-5 los pesos se mueven poco: es probable que el RL quede cerca del modelo del SFT |
| El RL con lr 5e-5 también colapsó en Toys | Estable hasta el paso ~490 (`recompensa_s1` −1,57 a −1,62, `grad_norm` de 0,0041 a 0,0086); desde el ~496 la loss sube de ~0,002 a 0,05–0,09 y en los pasos 501–600 la recompensa mediana es −108 y −486 con `grad_norm` 0,27 y 2,3; en los pasos 951–1000, −6927 (2026-11-26). Causa probable: "Diagnóstico del RL" | Se interrumpió en el paso 1041 para el diagnóstico (celdas 36–37); la celda 25 lo retoma hasta terminar la época. Se guardan todos los checkpoints en `rl_5e-5/trainer/` | Sin efecto en los resultados de 1e-5 |
| `attention_grpo.sh` no calcula métricas | El script termina sin llamar a `calc.py` | Las métricas se calculan en la celda 32 y se verifican con `gao` de `calc.py` | Ninguno |
| El SFT no cabe en 16 GB | Pesos, gradientes y estados de AdamW ocupan 11,6 GB fijos más ~2,8 GB transitorios en el backward; el error de `_tiempo/tiempos.json` muestra 14,13 GiB asignados de 15,92 GiB; achicar el micro-batch casi no ayuda (pico de 14,43 GB con micro-batch 2 y 14,61 GB con micro-batch 1, sin output guardado) | F3 (estados de AdamW en la RAM). El asignador sin fragmentación (`expandable_segments`) no basta (demanda ~15,1 GB) | Ninguno (bit a bit idéntico a AdamW tras 5 pasos); +~0,9 s por paso |
| El RL con 1 GPU falla en `swap_adjacent_blocks` | La ventaja de la Eq. 7 necesita 2 grupos por micro-paso | P3 | El gradiente es el mismo que con 2 GPUs; cambian el RNG del ruido y el redondeo |
| `Memory access fault` en el backward de LatentRATT | hipBLASLt (ROCm 7.14, gfx1201) tiene un defecto en multiplicaciones por lotes con k = 1 (kernel 107193, `-m 1536 -n 160 -k 1 --batch_count 8`): lee más allá del final de un operando y solo falla cuando ese tensor termina justo en un borde de asignación de múltiplo de 2 MiB, por lo que aparece al azar. Esa multiplicación solo está en el backward de LatentRATT: fallaba siempre en el RL (5 de 5 corridas con `train()`) y a veces en el SFT. Se reprodujo aislado con `torch.bmm` | P5. Usar rocBLAS para todo también lo evita, pero hace el RL 6,9 veces más lento (64,7 s por paso frente a 9,4 s; medición fuera del notebook, sin output guardado), por eso se descartó. Con P5: 50 pasos de RL, 20 pasos con otra disposición de memoria y 15 pasos de SFT sin fallos (medición fuera del notebook, sin output guardado) | Diferencia relativa de 4e-5 en bf16 en los gradientes del RL |
| Riesgo restante de hipBLASLt | Quedan multiplicaciones con k = 1 en el cálculo de las frecuencias de RoPE (Qwen y LatentRATT), en fp32, sin lotes, sin backward y con otros kernels (140715 y 140716) | No fallaron en ninguna prueba | Ninguno observado |
| La variable `TORCH_BLAS_PREFER_HIPBLASLT=0` no sirve | No existe en este torch (no aparece en `libtorch_hip.so`) | No usar | Ninguno |
| Retomar pierde trabajo | Los checkpoints del SFT son por época y los del RL cada 200 pasos | Aceptado | Solo tiempo: hasta 1 época del SFT o 200 pasos del RL (~30 min) |
| Conteo de `test` de CDs | El notebook tiene 6157 filas y la Tabla 3 del paper dice 6158 (celda 6) | Se usan los CSV del repo | Una fila de diferencia |
