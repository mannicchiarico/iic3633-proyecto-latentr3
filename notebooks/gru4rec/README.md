# GRU4Rec (`baseline_gru4rec.ipynb`)

GRU4Rec (Hidasi et al.) es un recomendador secuencial con una red recurrente GRU que lee el historial ítem por ítem. Es uno de los baselines de la Tabla 1 del paper de LatentR3. El notebook entrena el `GRU4RecModel` de la implementación oficial en PyTorch con el protocolo común de los baselines tradicionales y mide HR y NDCG @5 y @10, por id y por título, con todo el catálogo como candidatos.

El notebook corre cuatro variantes en los 4 datasets: la del paper, BCE (paper), y tres de referencia: CE catálogo (entropía cruzada sobre todo el catálogo), BCE todas las posiciones y CE todas las posiciones (ver [Configuración](#configuración)). Los outputs están guardados. El protocolo común (datos, métricas, grilla, early stopping) está en el [README de `notebooks/`](../README.md), sección *Protocolo común de los baselines tradicionales*; aquí va solo lo propio de GRU4Rec.

## Cómo correrlo

1. Activar el entorno (`.venv-rocm` o `.venv-cuda`, ver el [README raíz](../../README.md)).
2. Clonar el código oficial en la raíz del repositorio. La carpeta no se versiona. El notebook verifica el sha256 de `gru4rec_pytorch.py` antes de importarlo y se detiene si no coincide:

   ```bash
   git clone https://github.com/hidasib/GRU4Rec_PyTorch_Official GRU4Rec_PyTorch_Official
   git -C GRU4Rec_PyTorch_Official checkout d1fc31105577665d2f105de1c8d9a38d223a9a22
   sha256sum GRU4Rec_PyTorch_Official/gru4rec_pytorch.py
   # d5b52620f76f36b13e229a53d11176d822d472270f3183fda25a034051e61278  GRU4Rec_PyTorch_Official/gru4rec_pytorch.py
   ```

3. Abrir el notebook con `notebooks/gru4rec/` como directorio de trabajo. Lee los datos de `../../repo_latentr3/data`, `gru4rec_baseline.py` de su carpeta y `baseline_comun.py` de `notebooks/`.
4. Ejecutar las secciones en orden:

| Sección (celda con output) | Qué hace | Tiempo | Memoria GPU |
|---|---|---|---|
| *Importaciones* (celdas 2–3) y *Datos y código oficial* (celdas 5–7) | Carga los datos, verifica el código oficial y muestra el tamaño de cada split | — | — |
| *Grilla y evaluación* (celda 11) | Grilla de 72 combinaciones: BCE (paper) y CE catálogo × 4 datasets × 9 | 27,2 min | no medida |
| *Comparación con la Tabla 1 del paper* (celda 13) | Tabla frente a la fila GRU4Rec del paper; necesita la celda 11 | — | — |
| *Variante de referencia: BCE en todas las posiciones* (celda 15) | Grilla de 36 combinaciones (4 datasets × 9) | 29,0 min | no medida |
| *Variante de referencia: CE en todas las posiciones* (celda 17) | Grilla de 36 combinaciones (4 datasets × 9) | 17,8 min | no medida |

Las celdas 15 y 17 no dependen de la celda 11: basta con haber corrido las secciones de importaciones y datos. Las 3 grillas toman 74,0 min en una RX 9070 XT con 6 procesos.

- `N_PROCESOS` (celda 3) fija cuántas combinaciones se entrenan a la vez. Si la GPU tiene poca memoria o la CPU pocos núcleos, conviene bajarlo.
- En Colab, `GRU4Rec_PyTorch_Official/`, `gru4rec_baseline.py` y `baseline_comun.py` van en el directorio de trabajo, y los datos en `data_amazon_2018/`.

## Qué produce

- El notebook no escribe archivos. Los resultados quedan en el output de las celdas; no hay copia en `resultados/gru4rec/` ni en `checkpoints/`.
- `corridas` (celda 11), `corridas_todas` (celda 15) y `corridas_ce_todas` (celda 17) guardan en memoria un DataFrame con todas las combinaciones de su grilla: métricas de test, `NDCG@10 valid` y época elegida (las celdas 15 y 17 también las épocas corridas).
- El entrenamiento está en `gru4rec_baseline.py` porque la grilla corre en procesos paralelos, y Jupyter no puede enviarles funciones definidas en sus celdas.
- Las 8 configuraciones ganadoras de BCE (paper) y CE catálogo se reentrenaron, con su top-10 guardado, en [`../diversidad_tradicionales.ipynb`](../diversidad_tradicionales.ipynb) (sección *Reentrenamiento*, celda 7). Las 8 dieron la misma época y las mismas métricas que este notebook. La diversidad de esas listas está en ese notebook.

## Configuración

| Parámetro | Valor | Origen |
|---|---|---|
| Código | `GRU4RecModel` de `gru4rec_pytorch.py` (métodos `embed`, `hidden_step`, `score_items`), sin modificar; el resto está en `gru4rec_baseline.py` | [hidasib/GRU4Rec_PyTorch_Official](https://github.com/hidasib/GRU4Rec_PyTorch_Official) @ `d1fc311` |
| Muestras | Una por fila de `train/`: historial (hasta 10 ítems) → `item_id`, las mismas filas que usan los LLM | protocolo común |
| Tamaño de los splits (filas train / valid / test, ítems) | CDs 49251 / 6156 / 6157, 5841; Instruments 66500 / 8312 / 8313, 5030; Toys 53898 / 6737 / 6738, 6299; Games 75175 / 9397 / 9397, 5308 | celda 7 |
| Largo del historial | Hasta 10 ítems en entrenamiento y evaluación | paper, App. A |
| Optimizador | `torch.optim.Adam` con `weight_decay` (L2 sumado al gradiente, no AdamW) | paper, App. B |
| Grilla | lr {1e-2, 1e-3, 1e-4} × weight decay {1e-4, 1e-5, 1e-6}: 9 combinaciones por variante y dataset | paper, App. B |
| Elección | Mejor NDCG@10 por id en `valid`; ante un empate, la primera de la grilla. Las métricas de test se calculan para todas, pero no participan en la elección | protocolo común |
| Épocas | Hasta 200, early stopping con paciencia 10 sobre NDCG@10 por id en `valid`; se restaura la mejor época | protocolo común |
| Semilla | 42, fijada al inicio de cada combinación; el resultado no depende del orden ni del paralelismo | protocolo común |
| Batch | 64 | el paper no lo da; valor por defecto del GRU4Rec oficial |
| Arquitectura | Una capa GRU de 100, sin dropout, embedding compartido entre entrada y salida | el paper no lo da; valores por defecto del GRU4Rec oficial (`nuevo_modelo`) |
| Negativos (BCE) | 1 por fila, uniforme sobre el catálogo | paper, App. B ("randomly sampled negative items"); el número no se especifica |
| Candidatos | Todo el catálogo de `info/`; los ítems del historial no se excluyen | protocolo común |
| Procesos | `N_PROCESOS = 6`, compartiendo la GPU | celda 3 |

Variantes (los mismos nombres que en el notebook y en las tablas):

- **BCE (paper):** el objetivo de la fila contra un negativo uniforme, con la pérdida en el último paso. Es la única comparable con la Tabla 1.
- **CE catálogo:** softmax sobre todo el catálogo (5–6 mil ítems, sin muestrear) en vez de un negativo. Mide cuánto le cuesta a GRU4Rec la BCE con un solo negativo.
- **BCE todas las posiciones:** cada posición del historial predice el ítem siguiente (en la última, el objetivo de la fila), contra un negativo uniforme por posición; la pérdida es la media sobre las posiciones (`codificar_todas`, `perdida_bce_todas`). Es la supervisión del GRU4Rec oficial con la pérdida del paper. Mide cuánto cuesta entrenar solo en la última posición.
- **CE todas las posiciones:** softmax sobre el catálogo en cada posición, media sobre las posiciones (`perdida_ce_todas`). Es la variante más cercana al GRU4Rec oficial que permite el protocolo; no reproduce su contexto de sesión completa ni Adagrad.

Detalles de las variantes por posición: con historiales de largo 1 se reducen a BCE (paper) y a CE catálogo (verificado fuera del notebook, sin output guardado). Los lotes agrupan filas del mismo largo, así que no hay padding. Las filas de un usuario se solapan, así que cada transición se cuenta hasta 10 veces. No hay fuga de datos: los ítems del historial de una fila de train son objetivos de filas anteriores del mismo usuario, que también están en train.

## Resultados

Mejor configuración por variante y dataset, elegida solo con el NDCG@10 por id en `valid`. Las 8 métricas son de `test`, con 4 decimales como en el output. Fuentes: *Grilla y evaluación* (celda 11) para BCE (paper) y CE catálogo, y las secciones de las variantes de referencia (celdas 15 y 17).

- La columna wd de BCE (paper) y CE catálogo sale de las líneas por combinación de la celda 11, porque su tabla lo redondea a `0.0000`. Se buscó la línea con el mismo lr, la misma época y el mismo NDCG@10 en `valid`.
- "Épocas corridas" de BCE (paper) y CE catálogo es una deducción (época elegida + paciencia 10, con tope 200), porque la celda 11 no las imprime. Las celdas 15 y 17 sí las imprimen.

| Variante | Dataset | lr | wd | Época | Épocas corridas | NDCG@10 valid | HR@5 id | NDCG@5 id | HR@10 id | NDCG@10 id | HR@5 título | NDCG@5 título | HR@10 título | NDCG@10 título |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BCE (paper) | cd_data | 1e-3 | 1e-5 | 195 | 200 (tope, deducción) | 0.0638 | 0.0754 | 0.0555 | 0.1020 | 0.0641 | 0.0797 | 0.0580 | 0.1095 | 0.0676 |
| BCE (paper) | music_data | 1e-3 | 1e-5 | 60 | 70 (deducción) | 0.0892 | 0.0811 | 0.0685 | 0.1007 | 0.0748 | 0.0812 | 0.0686 | 0.1009 | 0.0749 |
| BCE (paper) | toys_data | 1e-3 | 1e-5 | 131 | 141 (deducción) | 0.0526 | 0.0499 | 0.0331 | 0.0703 | 0.0396 | 0.0499 | 0.0331 | 0.0703 | 0.0396 |
| BCE (paper) | games_data | 1e-3 | 1e-5 | 79 | 89 (deducción) | 0.0512 | 0.0384 | 0.0257 | 0.0629 | 0.0336 | 0.0384 | 0.0257 | 0.0630 | 0.0336 |
| CE catálogo | cd_data | 1e-2 | 1e-4 | 7 | 17 (deducción) | 0.0755 | 0.0884 | 0.0716 | 0.1117 | 0.0791 | 0.0940 | 0.0753 | 0.1200 | 0.0836 |
| CE catálogo | music_data | 1e-3 | 1e-5 | 5 | 15 (deducción) | 0.1093 | 0.0948 | 0.0825 | 0.1134 | 0.0885 | 0.0949 | 0.0826 | 0.1137 | 0.0886 |
| CE catálogo | toys_data | 1e-3 | 1e-5 | 11 | 21 (deducción) | 0.0740 | 0.0698 | 0.0539 | 0.0850 | 0.0588 | 0.0699 | 0.0541 | 0.0853 | 0.0590 |
| CE catálogo | games_data | 1e-3 | 1e-4 | 17 | 27 (deducción) | 0.0760 | 0.0597 | 0.0413 | 0.0897 | 0.0510 | 0.0597 | 0.0413 | 0.0897 | 0.0510 |
| BCE todas las posiciones | cd_data | 1e-3 | 1e-6 | 135 | 145 | 0.0639 | 0.0827 | 0.0632 | 0.0994 | 0.0686 | 0.0861 | 0.0655 | 0.1046 | 0.0715 |
| BCE todas las posiciones | music_data | 1e-3 | 1e-5 | 66 | 76 | 0.0931 | 0.0842 | 0.0711 | 0.1022 | 0.0769 | 0.0842 | 0.0711 | 0.1022 | 0.0769 |
| BCE todas las posiciones | toys_data | 1e-3 | 1e-5 | 126 | 136 | 0.0636 | 0.0545 | 0.0382 | 0.0793 | 0.0462 | 0.0545 | 0.0382 | 0.0794 | 0.0462 |
| BCE todas las posiciones | games_data | 1e-3 | 1e-5 | 82 | 92 | 0.0545 | 0.0420 | 0.0278 | 0.0666 | 0.0357 | 0.0420 | 0.0278 | 0.0666 | 0.0357 |
| CE todas las posiciones | cd_data | 1e-2 | 1e-4 | 9 | 19 | 0.0682 | 0.0846 | 0.0675 | 0.1031 | 0.0735 | 0.0893 | 0.0703 | 0.1093 | 0.0767 |
| CE todas las posiciones | music_data | 1e-3 | 1e-6 | 3 | 13 | 0.1031 | 0.0907 | 0.0794 | 0.1077 | 0.0849 | 0.0909 | 0.0795 | 0.1079 | 0.0850 |
| CE todas las posiciones | toys_data | 1e-3 | 1e-6 | 7 | 17 | 0.0632 | 0.0521 | 0.0411 | 0.0674 | 0.0460 | 0.0522 | 0.0412 | 0.0675 | 0.0461 |
| CE todas las posiciones | games_data | 1e-4 | 1e-4 | 74 | 84 | 0.0649 | 0.0517 | 0.0355 | 0.0751 | 0.0430 | 0.0517 | 0.0355 | 0.0751 | 0.0430 |

Las ganadoras de BCE (paper) necesitaron entre 60 y 195 épocas. Solo la de CDs llegó al tope de 200 (ver [Desviaciones](#desviaciones-que-afectan-la-lectura-de-los-resultados)).

### Comparación con la Tabla 1 del paper

Sección *Comparación con la Tabla 1 del paper* (celda 13; los valores del paper están en el diccionario `PAPER`). La fila comparable con el paper es "BCE (paper), título"; las demás son referencia.

| Dataset | Fuente | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|
| cd_data | Paper, Tabla 1 | 0.0481 | 0.0669 | 0.0365 | 0.0425 |
| | BCE (paper), id | 0.0754 | 0.1020 | 0.0555 | 0.0641 |
| | BCE (paper), título | 0.0797 | 0.1095 | 0.0580 | 0.0676 |
| | CE catálogo, título | 0.0940 | 0.1200 | 0.0753 | 0.0836 |
| music_data | Paper, Tabla 1 | 0.0766 | 0.0960 | 0.0630 | 0.0692 |
| | BCE (paper), id | 0.0811 | 0.1007 | 0.0685 | 0.0748 |
| | BCE (paper), título | 0.0812 | 0.1009 | 0.0686 | 0.0749 |
| | CE catálogo, título | 0.0949 | 0.1137 | 0.0826 | 0.0886 |
| toys_data | Paper, Tabla 1 | 0.0417 | 0.0564 | 0.0305 | 0.0352 |
| | BCE (paper), id | 0.0499 | 0.0703 | 0.0331 | 0.0396 |
| | BCE (paper), título | 0.0499 | 0.0703 | 0.0331 | 0.0396 |
| | CE catálogo, título | 0.0699 | 0.0853 | 0.0541 | 0.0590 |
| games_data | Paper, Tabla 1 | 0.0322 | 0.0517 | 0.0207 | 0.0270 |
| | BCE (paper), id | 0.0384 | 0.0629 | 0.0257 | 0.0336 |
| | BCE (paper), título | 0.0384 | 0.0630 | 0.0257 | 0.0336 |
| | CE catálogo, título | 0.0597 | 0.0897 | 0.0413 | 0.0510 |

- Con BCE (paper) y el criterio por título, GRU4Rec supera a la Tabla 1 en las 4 métricas de los 4 datasets. La mayor diferencia está en CDs: NDCG@10 de 0.0676 frente a 0.0425.
- CE catálogo supera a BCE (paper) en los 4 datasets. NDCG@10 por título: 0.0836 frente a 0.0676 (CDs), 0.0886 frente a 0.0749 (Instruments), 0.0590 frente a 0.0396 (Toys) y 0.0510 frente a 0.0336 (Games).
- BCE todas las posiciones mejora a BCE (paper) en NDCG@10 por título en los 4 datasets: 0.0715 frente a 0.0676 (CDs), 0.0769 frente a 0.0749 (Instruments), 0.0462 frente a 0.0396 (Toys) y 0.0357 frente a 0.0336 (Games). Queda por debajo de CE catálogo en los 4.
- CE todas las posiciones queda por debajo de CE catálogo en NDCG@10 por título en los 4 datasets: 0.0767 frente a 0.0836 (CDs), 0.0850 frente a 0.0886 (Instruments), 0.0461 frente a 0.0590 (Toys) y 0.0430 frente a 0.0510 (Games). Supera a BCE todas las posiciones en CDs, Instruments y Games, y queda casi igual en Toys (0.0461 frente a 0.0462).
- Las tres variantes de referencia quedan por encima de la Tabla 1 en NDCG@10 por título en los 4 datasets.

### Pisos MostPop

Este notebook no tiene celda de pisos. Los pisos MostPop están en el [README de `notebooks/`](../README.md), sección *Pisos de referencia (MostPop)*.

## Desviaciones que afectan la lectura de los resultados

- **Protocolo de los autores desconocido:** el paper no dice cómo adaptó GRU4Rec a las muestras de los LLM. Una diferencia con la Tabla 1 puede venir del protocolo y no de la implementación.
- **Una muestra por fila, con la pérdida en el último paso:** es una decisión del proyecto. BCE todas las posiciones mide el efecto de supervisar cada posición, como el original.
- **Pérdida, negativos, batch y arquitectura:** el paper no los especifica; se usaron los valores de [Configuración](#configuración). Las cifras dependen de esas elecciones.
- **Tope de épocas en CDs:** la ganadora de BCE (paper) en CDs (lr 1e-3, wd 1e-5) eligió la época 195 (celda 11). Con paciencia 10, corrió hasta el tope de 200 (deducción), así que seguía mejorando y puede estar subentrenada.
- **Combinaciones no ganadoras que llegan al tope:** CE catálogo en CDs con lr 1e-4 y wd 1e-4 (época 200, celda 11) y BCE todas las posiciones en Games con lr 1e-4 y wd 1e-5 (época 200 de 200, celda 15). En CE todas las posiciones ninguna llega: la que más corre son 179 épocas (CDs, lr 1e-4, wd 1e-4, celda 17).
- **Una sola semilla:** con diferencias chicas entre configuraciones, la elección de la grilla puede cambiar con otra semilla.
- **Métricas del paper en vez de las del original:** HR y NDCG @5 y @10 por fila, en vez de Recall y MRR @20 por sesión. No son comparables con las cifras del GRU4Rec original.
- **Ítems ausentes de `train`:** ver las limitaciones comunes en el [README de `notebooks/`](../README.md).

## Adaptaciones respecto del código oficial

Del código oficial se usa solo `GRU4RecModel`; el resto se escribió en `gru4rec_baseline.py`. `gru4rec_pytorch.py` se carga sin agregar su carpeta a `sys.path` e importa solo `math`, `numpy`, `pandas`, `torch`, `collections` y `time`.

| Cambio | Motivo | Efecto esperado en los resultados |
|---|---|---|
| Lotes de filas con el mismo largo de historial, estado oculto en cero por fila (el oficial usa `SessionDataIterator`, con estado acumulado por toda la sesión) | Con el iterador no se puede limitar el contexto a 10 ítems sin perder transiciones o contexto | Contexto igual al de los métodos con LLM; difiere del GRU4Rec original |
| Retropropagación completa por los hasta 10 pasos (el oficial la trunca a un paso, `h.detach_()`, `gru4rec_pytorch.py:470`) | Con 10 pasos no hace falta truncar | Posible mejora del gradiente respecto del oficial |
| BCE con un negativo uniforme por fila (el oficial usa 2048 negativos por popularidad compartidos en el lote, `SampleCache`) | El paper pide BCE con negativos aleatorios | Menos señal por paso que la pérdida oficial |
| Pérdida BCE (paper) o entropía cruzada sobre el catálogo (el oficial usa entropía cruzada o BPR-max con negativos muestreados) | BCE por el paper; CE como referencia | CE catálogo supera a BCE (ver Resultados) |
| Adam con embeddings densos y `weight_decay` (el oficial usa Adagrad disperso, sin weight decay) | Lo pide el paper; Adam no acepta gradientes dispersos | Distinto régimen de lr que el oficial (Adagrad con lr 0.05) |
| Early stopping en `valid`, tope de 200 épocas (el oficial corre 10 épocas fijas y se queda con la última) | Las 10 épocas oficiales están pensadas para Adagrad con lr altas y millones de eventos | Las ganadoras de BCE (paper) necesitan entre 60 y 195 épocas |
| Catálogo completo de `info/`; el id del ítem es su índice en el modelo (el oficial usa los ítems de train y descarta los desconocidos en evaluación) | Mismos candidatos que los LLM; ninguna fila de test se descarta | Los ítems ausentes de train tienen un embedding sin entrenar |
| Inicialización en torch de `GRU4RecModel` (el oficial ofrece `compatibility_mode` con numpy) | `compatibility_mode` falla con numpy 2 | Ninguno esperado |
| Evaluación: HR y NDCG @5 y @10 por fila, por id y por título (el oficial reporta Recall y MRR @20 por sesión) | Métricas y formato del paper | No comparable con las cifras del GRU4Rec original |

El repo oficial trae hiperparámetros ajustados por dataset en `paramfiles/`, ninguno para Amazon.

## Costos medidos

Equipo: Ryzen 5 7600X (sin output guardado) y RX 9070 XT (celda 3). Memoria GPU y RAM no medidas.

| Etapa | Tiempo | Medido o estimado | Fuente |
|---|---|---|---|
| Grilla BCE (paper) + CE catálogo, 72 combinaciones, 6 procesos | 27,2 min | medido | celda 11 |
| BCE todas las posiciones, 36 combinaciones, 6 procesos | 29,0 min | medido | celda 15 |
| CE todas las posiciones, 36 combinaciones, 6 procesos | 17,8 min | medido | celda 17 |
| Total de las 3 grillas | 74,0 min | medido | suma de las celdas 11, 15 y 17 |
| Una época de CDs, 6 procesos frente a 1 | 6 procesos dan unas 3,6 veces más épocas por segundo | medido fuera del notebook, sin output guardado | — |

El modelo es tan chico que, con un solo proceso, la GPU espera casi todo el tiempo a Python; por eso se usan 6 procesos.

## Problemas conocidos

| Problema | Solución o estado | Efecto en los resultados |
|---|---|---|
| La celda 13 muestra "The Kernel crashed" y no tiene número de ejecución. El kernel de VS Code se cayó después de generar la salida | La tabla de la celda 13 está completa y sus cifras coinciden con la celda 11 | Ninguno |
| La tabla de la celda 11 redondea `weight_decay` a `0.0000` y no imprime las épocas corridas | El weight decay se recupera de las líneas por combinación; las épocas corridas se deducen (época + paciencia 10, tope 200). Las celdas 15 y 17 sí las imprimen | Ninguno en las métricas; solo afecta la lectura |
| Reproducibilidad en GPU (prueba fuera del notebook, sin output guardado: CDs, lr 1e-3, wd 1e-5, 2 épocas, dos corridas seguidas en el mismo proceso) | BCE, CE y BCE todas las posiciones se repitieron exactas. CE todas las posiciones dio las mismas métricas, con pesos que difirieron hasta 6,56e-7. En CPU, las 4 variantes dieron resultados idénticos | Ninguno observado en las métricas |
| Aviso `rocSHMEM Could not open libnuma` en los outputs | No afecta con una sola GPU; `sudo apt install libnuma1` lo quita (README raíz) | Ninguno |
