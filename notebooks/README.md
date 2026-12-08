# Notebooks

Una carpeta por modelo (notebook, `.py` y README) y los notebooks comunes: datos, análisis exploratorio, diversidad y significancia. Este archivo define además el protocolo común de los baselines tradicionales (GRU4Rec, SASRec y Caser).

| Carpeta | Modelo | Estado | README |
|---|---|---|---|
| `gru4rec/` | GRU4Rec (código oficial `d1fc311`) | Corrido en los 4 datasets, con sus cuatro variantes | [README](gru4rec/README.md) |
| `sasrec/` | SASRec (port de pmixer `9f6a02b`) | Corrido en los 4 datasets | [README](sasrec/README.md) |
| `caser/` | Caser (`caser_pytorch` `c4e10e4`) | Corrido en los 4 datasets | [README](caser/README.md) |
| `bigrec/` | BIGRec (Qwen2.5-1.5B con el código de D3 `585c842`) | Corrido en los 4 datasets: SFT en la GPU local; Games, Instruments y CDs evaluados en una T4 de Colab (fp16, [`../colab/`](../colab/README.md)) | [README](bigrec/README.md) |
| `d3/` | D3 sobre el modelo de BIGRec | Corrido en los 4 datasets; Games, Instruments y CDs evaluados en una T4 de Colab (fp16) | [README](d3/README.md) |
| `base_cot/` | Base y COT (Qwen2.5-1.5B sin ajustar) | Corridos en los 4 datasets | [README](base_cot/README.md) |
| `latentr3/` | LatentR3 (SFT + LR-GRPO; código de los autores `c558b44` con una copia parcheada) | SFT y RL completos en Toys y CDs, el alcance del proyecto; exploración del RL en Toys | [README](latentr3/README.md) |
| `multimodal/` | Cobertura de imágenes, embeddings SigLIP, SASRec + SigLIP y LatentR3-SFT + SigLIP | Cobertura en los 4 datasets; lo demás en Toys, incluido el SFT con el proyector alineado, evaluado en test. RL multimodal sin correr | [README](multimodal/README.md) |

Otros archivos:
- `baseline_comun.py`: constantes, semillas, carga de datos, métricas y carga verificada del código oficial; además, `entorno()` (GPU y versiones para los registros) y `verificar_gpu()` (solo actúa en Colab). Lo importan GRU4Rec, SASRec, Caser, BIGRec, D3, Base/COT, LatentR3 y multimodal.
- `datos.ipynb`: descarga y preprocesamiento de los datos (ver el [README de la raíz](../README.md)).
- `modelos_exploracion.ipynb`: análisis exploratorio y baselines simples (Random, MostPop, LastItem).
- `diversidad.ipynb`, `diversidad_rl_cds.ipynb`, `diversidad_tradicionales.ipynb` y `significancia.ipynb`: ver [Diversidad y sesgo de popularidad (LLM)](#diversidad-y-sesgo-de-popularidad-llm) y [Significancia](#significancia).

## Protocolo común de los baselines tradicionales

Aplica a GRU4Rec, SASRec y Caser. Lo propio de cada modelo (arquitectura, pérdida exacta, adaptaciones al código original) está en el README de su carpeta.

El paper describe sus baselines tradicionales (Caser, GRU4Rec y SASRec) en una sola frase del Apéndice B:

> *"For traditional recommendation models, we use the Adam optimizer and perform grid searches over learning rates 1e-2, 1e-3, 1e-4 and weight decay values 1e-4, 1e-5, 1e-6, and all models are trained using Binary Cross-Entropy loss with randomly sampled negative items."*

A eso se suman el largo máximo de secuencia de 10 (Apéndice A) y las métricas HR (*hit rate*, tasa de acierto) y NDCG (*normalized discounted cumulative gain*) @5 y @10 (sección 4.1). El resto no está especificado, y el repositorio de los autores no incluye código de los baselines.

| Aspecto | Paper | Implementación | Justificación | Fuente |
|---|---|---|---|---|
| Optimizador | Adam (Apéndice B) | `torch.optim.Adam` con `weight_decay` (L2 sumado al gradiente); las betas de cada modelo, en su README | Lectura literal de "Adam optimizer ... weight decay"; no es AdamW | paper, App. B; decisión del proyecto |
| Búsqueda | lr {1e-2, 1e-3, 1e-4} × weight decay {1e-4, 1e-5, 1e-6} | La misma grilla; se elige por NDCG@10 por id en `valid` | `test` no se usa para elegir | paper, App. B; decisión del proyecto |
| Pérdida | BCE (entropía cruzada binaria) con negativos aleatorios | BCE: el objetivo contra un negativo uniforme del catálogo por fila | El número de negativos no se especifica; uno es la convención de SASRec | paper, App. B; decisión del proyecto |
| Datos de entrenamiento | No dice cómo se adaptan los modelos | Una muestra por fila de `train/`: historial (≤10 ítems) → `item_id`, con la pérdida sobre el objetivo de la fila | Son las mismas muestras de la Tabla 3 con las que se entrenan los LLM, con el mismo contexto | paper, Tabla 3; decisión del proyecto |
| Largo de secuencia | Máximo 10 | ≤10 ítems en entrenamiento y evaluación | Coincide | paper, App. A |
| Épocas y parada | No especificadas para los baselines (el SFT de los LLM usa early stopping con paciencia 1) | Hasta 200 épocas, early stopping por NDCG@10 (id) en `valid` con paciencia 10, mejor época | Protocolo común de los baselines tradicionales del proyecto | decisión del proyecto; `MAX_EPOCAS` y `PACIENCIA` en `baseline_comun.py` |
| Candidatos | "Full ranking" (Apéndice B, al describir BIGRec) | Todo el catálogo de `info/` | Los mismos candidatos que la decodificación restringida de los LLM | paper, App. B; decisión del proyecto |
| Criterio de acierto | No especificado; `calc.py` de los autores compara títulos | Se reportan los dos: por id y por título | Por título es lo comparable con la Tabla 1; por id es lo estándar en modelos de ids | repo de los autores, `calc.py`; decisión del proyecto |
| Historial en el ranking | No especificado | Los ítems del historial no se excluyen | Igual que `calc.py`, donde el LLM puede generar un ítem del historial | decisión del proyecto |
| Corridas | Una corrida sin fuentes de aleatoriedad (Apéndice E) | Una semilla fija (42) | Igual que el paper; la varianza se discute en Limitaciones comunes | paper, App. E; `SEED` en `baseline_comun.py` |

### Decisiones comunes (D1–D17)

El detalle de cada decisión. El código entre paréntesis es el que usan los comentarios de `baseline_comun.py` y de los notebooks.

| Decisión | Detalle | Fuente |
|---|---|---|
| Una muestra por fila de train (D1) | Los CSV de `repo_latentr3/data/` sin re-split; una muestra por fila de `train` (historial de 1 a 10 ítems → `item_id`), con la pérdida solo sobre el objetivo de la fila | paper, Tabla 3; decisión del proyecto |
| Historial de hasta 10 ítems (D2) | ≤10 ítems en entrenamiento y evaluación; cada fila usa su historial real | paper, App. A |
| Catálogo completo con ids directos (D3) | Todo el catálogo de `info/`; los ids son `0..n-1` (los asigna `process.py`) y se usan como índice del modelo, verificado con un `assert` en `cargar_catalogo`; ningún ítem ni fila se descarta, aunque no aparezca en train | decisión del proyecto |
| BCE con un negativo aleatorio (D4) | El objetivo contra un negativo uniforme del catálogo por fila; puede coincidir con el positivo (probabilidad 1/n); suma de los 2 términos por fila dividida por el tamaño del lote | paper, App. B (el número de negativos no está especificado); decisión del proyecto |
| Adam con weight decay, no AdamW (D5) | `torch.optim.Adam(lr, weight_decay)`, es decir L2 sumado al gradiente; embeddings densos | paper, App. B |
| Grilla de 9 combinaciones de lr y wd (D6) | lr × wd; se elige por NDCG@10 por id en `valid`, y solo la elegida se evalúa en `test` | paper, App. B; decisión del proyecto |
| Hasta 200 épocas con early stopping (D7) | Early stopping por NDCG@10 (id) en `valid` con paciencia 10, y se recupera la mejor época; si la configuración ganadora llega a 200, se anota como limitación | decisión del proyecto |
| Ranking top-50 sin excluir el historial (D8) | Puntaje para todo el catálogo, top-50 ids por fila | repo de los autores, `calc.py`; decisión del proyecto |
| Métricas por id y por título (D9) | HR y NDCG @5 y @10 con un solo relevante, 1/log2(pos+2); por id sobre el top-10 de ids; por título, ids → títulos sin repetir, en orden, top-10 | repo de los autores, `calc.py`; decisión del proyecto |
| Normalización de títulos de `calc.py` (D10) | `.strip().strip('"').strip()` (el id se separa desde la derecha del tabulador) | repo de los autores, `calc.py`; `cargar_catalogo` en `baseline_comun.py` |
| Arquitectura por defecto del código oficial (D11) | Los valores del código oficial de cada modelo, salvo lo que exija el protocolo (largo 10, catálogo completo) | el paper no lo especifica; decisión del proyecto |
| Código oficial sin modificar (D12) | Se importa el modelo y el entrenamiento se escribe en el notebook; el código va en la raíz del repositorio, ignorado por git. Excepción en Caser: las convoluciones y el puntaje de todo el catálogo se calculan con multiplicaciones de matrices equivalentes, sin tocar el archivo original (ver el README de Caser) | decisión del proyecto |
| Una sola semilla (42) (D13) | `fijar_semillas()` (random, numpy, torch) antes de cada combinación | paper, App. E (una corrida); `SEED` en `baseline_comun.py` |
| Variante CE catálogo (D14) | Entropía cruzada (CE) sobre todo el catálogo, misma grilla; se reporta aparte y no se compara con la Tabla 1 | decisión del proyecto |
| Formato común del reporte (D15) | Por variante y dataset, lr, wd, época, NDCG@10 en valid y las 8 métricas de test; además una tabla "Paper / BCE por id / BCE por título / CE por título" | decisión del proyecto |
| Entorno local y Colab (D16) | `IN_COLAB`: cada notebook corre en su carpeta de `notebooks/` y lee los datos desde `../../repo_latentr3/data` (en Colab, `data_amazon_2018/`); los notebooks de los baselines tradicionales no escriben archivos | decisión del proyecto |
| Grilla en paralelo con 6 procesos (D17) | Entrenamiento en un `.py` junto al notebook y combinaciones repartidas con `ProcessPoolExecutor` (contexto `spawn`, `N_PROCESOS = 6` sobre la GPU, un hilo de CPU por proceso); si el modelo ya satura la GPU con un proceso, se deja secuencial. GRU4Rec y Caser corren en 6 procesos | decisión del proyecto |

### Criterio de acierto: por id y por título

Los métodos con LLM generan títulos y `calc.py` cuenta un acierto cuando el título generado coincide con el del ítem objetivo. Varios ítems del catálogo comparten título; en CDs, por ejemplo, hay discos distintos llamados "Greatest Hits". Si el objetivo tiene un título compartido, el LLM acierta con cualquiera de los ítems homónimos, mientras que un modelo de ids solo acierta con el id exacto.

| Dataset | Objetivos de test con título compartido |
|---|---|
| CDs | 13,7 % |
| Games | 2,4 % |
| Toys | 1,0 % |
| Instruments | 0,3 % |

(Medido fuera del notebook, sin output guardado.)

Por eso las métricas se calculan de dos formas:
- **Por id:** sobre los 10 ids con mayor puntaje.
- **Por título:** los ids se convierten a títulos, se quitan los repetidos manteniendo el orden y se toman los 10 primeros. Así queda una lista como la del beam search de los LLM, que nunca repite un título. Se compara con el título del objetivo.

Un acierto por id siempre lo es también por título, así que las métricas por título nunca son menores; `evaluar` (en `baseline_comun.py`) lo verifica con un `assert`.

### Pisos de referencia (MostPop)

MostPop (los 10 ítems más frecuentes en train), HR@10 / NDCG@10 por id en `test`. Un baseline por debajo de estos valores indica un error.

| Dataset | HR@10 | NDCG@10 |
|---|---|---|
| CDs | 0.0197 | 0.0091 |
| Instruments | 0.0659 | 0.0330 |
| Toys | 0.0138 | 0.0082 |
| Games | 0.0208 | 0.0111 |

Fuente: constantes `PISOS` escritas en la sección *Pisos de referencia* de `caser/baseline_caser.ipynb` (celda 29) y de `sasrec/baseline_sasrec.ipynb` (celda 27). Esas celdas comparan la variante BCE (paper) contra los pisos y todas dan OK, pero no imprimen el cálculo de MostPop: estos valores se midieron fuera del notebook, sin output guardado.

`modelos_exploracion.ipynb` calcula otro MostPop (sección *Most Popular*, celda 29) que cuenta solo los objetivos de las filas de train, y da valores distintos (sección *Evaluar los 3 Modelos*, celda 33; HR@10 / NDCG@10): CDs 0.0192 / 0.0101, Instruments 0.0659 / 0.0348, Toys 0.0137 / 0.0083, Games 0.0208 / 0.0111. La diferencia viene de cómo se cuenta la frecuencia; la forma usada en los pisos no tiene output que la respalde.

### Datos

Tamaños de las particiones que escribe `gao` (log de la sección *Preprocesamiento* de `datos.ipynb`, celda 9). La ventana final sale del nombre de los CSV de `repo_latentr3/data/`.

| Categoría | Ventana final | Train | Valid | Test |
|---|---|---|---|---|
| Instruments | 2015-1 a 2018-11 | 66500 | 8312 | 8313 |
| Games | 2015-4 a 2018-11 | 75175 | 9397 | 9397 |
| CDs | 2015-10 a 2018-11 | 49251 | 6156 | 6157 |
| Toys | 2017-1 a 2018-11 | 53898 | 6737 | 6738 |

Son las cifras de la Tabla 3 del paper (App. A), salvo CDs test: el paper reporta 6158 y los CSV tienen 6157.

### Limitaciones comunes

- **Ítems ausentes de train** (4 a 57 por dataset): tienen embedding, pero solo aparecen como negativos, así que casi nunca se recomiendan. Son el objetivo en el 0,2–9,2 % de las filas de test (9,2 % en Games). Es una limitación de cualquier modelo basado en ids. Cifras medidas fuera del notebook, sin output guardado.
- **Una sola semilla**, como el paper. Con diferencias chicas entre configuraciones, la elección de la grilla puede cambiar con otra semilla. La reproducibilidad de cada modelo en GPU está en su README.
- **Protocolo de los autores desconocido:** no se sabe cómo entrenaron sus baselines, así que una diferencia con la Tabla 1 puede deberse al protocolo y no a la implementación.
- **Títulos compartidos:** el criterio por título favorece a los modelos que generan títulos (ver arriba); por eso se reportan ambos criterios.
- **Errores en la Tabla 1 del paper:** en Instruments, Base y COT reportan NDCG mayor que HR, lo que es imposible con un solo ítem relevante. No afecta a los baselines tradicionales, pero muestra que la tabla tiene errores de transcripción.
- El paper no informa varianza para los baselines; solo hay 5 corridas para BIGRec (Tabla 7).

## Uso común

- **Entorno:** `.venv-rocm` o `.venv-cuda` según la GPU (ver el [README de la raíz](../README.md)).
- **Directorio de trabajo:** cada notebook se ejecuta desde `notebooks/<carpeta>/` (lo normal en Jupyter y VS Code) y lee los datos desde `../../repo_latentr3/data`. Agrega `notebooks/` a `sys.path` para importar `baseline_comun.py`; los procesos de la grilla heredan ese `sys.path`. Los notebooks comunes (`datos`, `modelos_exploracion`, diversidad y significancia) se ejecutan desde `notebooks/`.
- **Colab:** los notebooks esperan en `/content` el notebook, su `.py`, `baseline_comun.py`, `data_amazon_2018/` y el código oficial en su carpeta. `colab/preparar.py` arma esa estructura con enlaces a un clon del repo; la guía está en [`../colab/README.md`](../colab/README.md).
- **Fuentes externas:** el código oficial de cada modelo se clona en la raíz del repositorio (ignorado por git), con el commit fijado; ver la sección *Fuentes externas* del [README de la raíz](../README.md). Cada `.py` verifica el sha256 de los archivos que carga antes de importarlos y se detiene si no corresponden al commit.
- **Celdas:** en todos los README las celdas se numeran desde 0 (posición en el JSON del notebook).
- Los notebooks de los baselines tradicionales no escriben archivos. BIGRec escribe checkpoints y predicciones en `checkpoints/bigrec/`, y LatentR3 en `checkpoints/latentr3/` (ver sus README).

## Diversidad y sesgo de popularidad (LLM)

Miden, por título como HR y NDCG, la cobertura del catálogo, el Gini y la entropía de la exposición, la popularidad media y la fracción de cola larga de los top-5 y top-10, y la concentración del top-1, por dataset y modelo. La popularidad es la de `multimodal/sasrec_mm.py` (usuarios distintos en `train`; cola larga ≤ 5). Las definiciones están en la primera celda de `diversidad.ipynb`.

| Notebook | Qué hace | Escribe | Recursos |
|---|---|---|---|
| `diversidad.ipynb` (código en `diversidad.py`) | Diversidad de los LLM desde los `final_result.json` de `resultados/`. Su corrida no incluye el RL de CDs, COT fuera de Toys ni el SFT con el proyector alineado, que se generaron después | `resultados/diversidad/llm.json` | Solo CPU |
| `diversidad_rl_cds.ipynb` | Diversidad de BIGRec + LatentR3 y D3 + LatentR3 (con RL) en CDs, con las mismas funciones; comprueba que los modelos de CDs que ya estaban en `llm.json` dan lo mismo | `resultados/diversidad/latentr3_rl_cds.json` (no toca `llm.json`) | Solo CPU |
| `diversidad_tradicionales.ipynb` (código en `diversidad_tradicionales.py`) | Vuelve a entrenar las 24 configuraciones elegidas de GRU4Rec, SASRec y Caser (BCE y CE catálogo; 4 datasets) hasta su época elegida, guarda el top-10 por título con el formato de los LLM y mide su diversidad, con MostPop y Random por título. La última sección repite las pruebas de `significancia.ipynb` con los tradicionales | `resultados/diversidad/tradicionales/` (top-10 por configuración), `resultados/diversidad/tradicionales.json` y los JSON de `resultados/significancia/` | GPU libre, 6 procesos, 12,8 min; la celda «Comprobación de la GPU» lo verifica |

COT fuera de Toys y el SFT con el proyector alineado están en `resultados/diversidad/llm_completo.json` (sección *A3b* de `significancia.ipynb`).

**Reproducción de los tradicionales:** 13 de las 24 corridas coinciden exacto con la original, 6 quedan dentro de 1 error estándar y 5 difieren (SASRec y Caser no son deterministas en GPU). Por ejemplo, SASRec CE de CDs da HR@10 0.1446 en vez de 0.1493. La diversidad y las pruebas usan la corrida reentrenada; las tablas de cada baseline no cambian.

## Significancia

`significancia.ipynb` (código en `significancia.py`) reúne las pruebas que acompañan a los resultados. Solo CPU, un hilo.

| Sección (celda) | Qué hace | Escribe | Tiempo |
|---|---|---|---|
| *A2. Comparaciones múltiples* (celda 3) | McNemar exacto de HR@5 y HR@10 sobre la familia principal de comparaciones, con corrección de Holm, Benjamini–Hochberg y Benjamini–Yekutieli | `resultados/significancia/comparaciones_multiples.json` | 19 s |
| *A1. Intervalos por filas frente al paper* (celda 5) | IC95 (intervalo de confianza al 95 %) bootstrap por filas de HR y NDCG, y si la cifra del paper cae dentro | `resultados/significancia/intervalos.json` | 35 s |
| *A3. Diversidad pareada* (celda 7) | Prueba pareada por aleatorización (cobertura, Gini, entropía) y bootstrap pareado (popularidad media, cola larga) | `resultados/significancia/diversidad_pareada.json` | 94 s |
| *A3b. Diversidad puntual de todo lo que hay* (celda 9) | Diversidad de todas las predicciones disponibles | `resultados/diversidad/llm_completo.json` | 7 s |

La corrida guardada de `significancia.ipynb` es anterior al RL de LatentR3 en CDs y a los tradicionales: tiene 41 pruebas y 7 pares pendientes. La versión vigente de los tres JSON de `resultados/significancia/` es la que escribe la última sección de `diversidad_tradicionales.ipynb` (*Tradicionales frente a los LLM y familia final*, celda 11): 55 pruebas McNemar, de las que 5 dejan de ser significativas con Holm.

## Celdas sin output

Los notebooks no se vuelven a ejecutar para no borrar los outputs que respaldan las cifras. Estas son las celdas de código que quedaron sin output y el motivo. Ninguna cifra publicada depende de ellas sin otro respaldo ejecutado.

| Notebook | Celdas (sección) | Motivo | Respaldo de los resultados |
|---|---|---|---|
| [`multimodal/multimodal.ipynb`](multimodal/multimodal.ipynb) | Todas | Otro integrante del equipo lo corrió en Colab; la copia versionada no guarda los outputs | JSON importados en [`../resultados/multimodal/`](../resultados/multimodal/) (`cobertura/`, `Toys_and_Games/sasrec_mm.json`); ver [`multimodal/README.md`](multimodal/README.md) |
| [`../colab/evaluar_bigrec_t4.ipynb`](../colab/evaluar_bigrec_t4.ipynb) | Todas | Plantilla que otro integrante del equipo corrió en Colab (T4); la copia versionada no guarda los outputs | Predicciones importadas en `../resultados/bigrec/<dataset>/predicciones/`; métricas calculadas en [`d3/bigrec_d3_cuatro_datasets.ipynb`](d3/bigrec_d3_cuatro_datasets.ipynb), ejecutado |
| [`bigrec/baseline_bigrec.ipynb`](bigrec/baseline_bigrec.ipynb) | «Prueba rápida» (2 celdas) | No se corrieron en el notebook | No respaldan cifras publicadas |
| [`bigrec/baseline_bigrec.ipynb`](bigrec/baseline_bigrec.ipynb) | «BIGRec y D3 en CDs_and_Vinyl», evaluación | CDs se evaluó en Colab (fila de `evaluar_bigrec_t4.ipynb`) | Ídem |
| [`latentr3/latentr3.ipynb`](latentr3/latentr3.ipynb) | «RL con lr 5e-5 en Toys (segunda corrida)», continuación | La corrida terminó la época (1684 pasos), pero la celda no guardó su output | [`../resultados/latentr3/Toys_and_Games/rl_5e-5/entrenamiento.json`](../resultados/latentr3/Toys_and_Games/rl_5e-5/entrenamiento.json); el colapso está en la celda de diagnóstico, ejecutada |
| [`latentr3/latentr3.ipynb`](latentr3/latentr3.ipynb) | «Evaluación del RL con 5e-5» (2 celdas) y «Comparación con el paper» | No se evaluó una corrida que colapsó | Las métricas de Toys (only SFT, RL con 1e-5 y D3 + LatentR3) están en la sección «Métricas», ejecutada; las cifras del paper y la comparación están en el [README de `latentr3/`](latentr3/README.md) |
| [`multimodal/latentr3_mm.ipynb`](multimodal/latentr3_mm.ipynb) | «RL multimodal (opcional)» | Opcional y no se corrió (`CORRER_RL = False`) | No hay resultados del RL multimodal |
| [`datos.ipynb`](datos.ipynb) | «Dependencias», «Código de los autores» y «Descarga» | «Dependencias» crea el entorno conda de los autores (CUDA), que no se usa en este equipo; las otras dos no guardan output | La celda de preprocesamiento, que genera los datos, tiene su output |

Algunas celdas sí tienen output, pero perdieron el contador de ejecución, así que el editor las muestra como no ejecutadas: cinco de [`latentr3/rl_variantes.ipynb`](latentr3/rl_variantes.ipynb), la comparación con la Tabla 1 de GRU4Rec, los pisos de SASRec y la carga para Colab de [`modelos_exploracion.ipynb`](modelos_exploracion.ipynb).
