# SASRec (`baseline_sasrec.ipynb`)

SASRec (Kang y McAuley, 2018) es un recomendador secuencial basado en autoatención con máscara causal sobre los últimos ítems del historial. Es uno de los baselines de la Tabla 1 del paper de LatentR3. El notebook usa la clase `SASRec` del port en PyTorch de pmixer, sin modificarla, la entrena con el protocolo común de los baselines tradicionales y mide HR y NDCG @5 y @10 con todo el catálogo como candidatos.

El notebook corre cuatro variantes en los 4 datasets: la del paper, BCE (paper), y tres de referencia: CE catálogo (entropía cruzada sobre todo el catálogo), BCE todas las posiciones y CE todas las posiciones (ver [Variantes](#configuración)). Los outputs están guardados, salvo parte de la tabla final (ver [Problemas conocidos](#problemas-conocidos)). El protocolo común (datos, métricas, grilla, early stopping) está en el [README de `notebooks/`](../README.md), sección *Protocolo común de los baselines tradicionales*; aquí va solo lo propio de SASRec.

## Cómo correrlo

1. Activar el entorno (`.venv-rocm` o `.venv-cuda`, ver el [README raíz](../../README.md)).
2. Clonar el port en la raíz del repositorio (la carpeta está en `.gitignore`). El notebook verifica el sha256 de `python/model.py` antes de importarlo (constante `SHA256_MODELO` de `sasrec_baseline.py`):

   ```bash
   git clone https://github.com/pmixer/SASRec.pytorch SASRec.pytorch
   git -C SASRec.pytorch checkout 9f6a02b86a95e616fe815a0edc92dafa9911773d
   sha256sum SASRec.pytorch/python/model.py
   # eefdc8211841d6fbb7b8e16ec68e76af87e148156daaefb45ad0cd3c94d1e8e9  SASRec.pytorch/python/model.py
   ```

3. Abrir el notebook con `notebooks/sasrec/` como directorio de trabajo. Lee los datos de `../../repo_latentr3/data`, `sasrec_baseline.py` de su carpeta y `baseline_comun.py` de `notebooks/`.
4. Ejecutar las secciones en orden:

| Sección (celda con output) | Qué hace | Tiempo | Memoria GPU |
|---|---|---|---|
| *Importaciones* (celdas 2–3) y *Datos y código del port* (celdas 5–7) | Carga los datos, verifica el port y muestra el tamaño de cada split | — | — |
| *Prueba rápida* (celda 11, opcional) | 3 épocas de BCE (paper) en CDs; verifica el padding, el determinismo de la evaluación y las pérdidas | 2,8 s por época | 98 MiB |
| *Grilla y evaluación* (celda 13) | Define `correr_grilla` | — | — |
| *BCE (paper)* (celda 15) | Grilla de 36 combinaciones (4 datasets × 9) | 20,7 min | no medida |
| *CE catálogo (referencia)* (celda 17) | Grilla de 36 combinaciones | 25,7 min | no medida |
| *BCE todas las posiciones (referencia)* (celda 19) | Grilla de 36 combinaciones | 31,8 min | no medida |
| *CE todas las posiciones (referencia)* (celda 21) | Grilla de 36 combinaciones y su mejor configuración por dataset | 27,6 min | no medida |
| *Mejor configuración por variante y dataset* (celda 23), *Comparación con la Tabla 1 del paper* (celda 25), *Pisos de referencia* (celda 27) | Tablas de resultados | — | — |

Las 4 grillas toman 105,8 min en una RX 9070 XT con 6 procesos. Para comparar con la Tabla 1 basta con correr *BCE (paper)*.

- `N_PROCESOS` (celda 3, 6 en la corrida guardada) fija los procesos de la grilla, que comparten la GPU con 1 hilo de CPU cada uno.
- Las celdas 23 y 25 usan solo las variantes corridas en la sesión, y la celda 27 falla si falta BCE (paper). Para correr una sola variante sin perder los outputs de las otras: importaciones, datos, `correr_grilla` y la celda de esa variante. *CE todas las posiciones* muestra su propia tabla.
- En Colab, `SASRec.pytorch/`, `sasrec_baseline.py` y `baseline_comun.py` van en el directorio de trabajo, y los datos en `data_amazon_2018/`.

## Qué produce

- El notebook no escribe archivos. Los resultados quedan en el output de las celdas.
- Cada celda de grilla imprime una línea por combinación: NDCG@10 en `valid`, época elegida de las épocas corridas y minutos acumulados.
- `corridas` guarda un DataFrame por variante. Cada fila es una combinación, con las métricas de test, `NDCG@10 valid`, la época elegida, las épocas corridas y los segundos.
- No hay copia de SASRec en `resultados/`.

## Configuración

| Parámetro | Valor | Origen |
|---|---|---|
| Grilla | lr {1e-2, 1e-3, 1e-4} × weight decay {1e-4, 1e-5, 1e-6} | paper, App. B |
| Optimizador | `torch.optim.Adam`, betas (0.9, 0.98), con `weight_decay` | paper, App. B (Adam y weight decay); betas del original (`model.py:103`) |
| Elección | mejor NDCG@10 por id en `valid`; ante un empate, la primera de la grilla | protocolo común |
| Épocas | hasta 200, early stopping con paciencia 10; se restaura la mejor época | protocolo común |
| Semilla | 42, una sola corrida | protocolo común |
| Largo del historial | 10, padding a la izquierda | paper, App. A |
| Arquitectura | dimensión 50, 2 bloques, 1 cabeza, dropout 0.5, batch 128 | valores por defecto del original (`main.py:20-27`); el paper no los da. El port usa dropout 0.2: su README lo baja solo para ml-1m |
| Inicialización | Xavier normal y padding en cero | `main.py:58-65` del port |
| Muestras | una por fila de `train` (historial de hasta 10 ítems → `item_id`), las mismas filas que usan los LLM | protocolo común |
| Negativos (BCE) | 1 por fila (o por posición), uniforme sobre el catálogo; puede coincidir con el positivo | protocolo común |
| Candidatos | todo el catálogo; los ítems del historial no se excluyen | protocolo común |

Del port ([pmixer/SASRec.pytorch](https://github.com/pmixer/SASRec.pytorch), Apache-2.0, commit `9f6a02b`, 2025-04-15) solo se importa la clase `SASRec` de `python/model.py`: `log2feats`, `forward` (solo en BCE todas las posiciones) e `item_emb`. Ese archivo importa solo `numpy` y `torch`, y se carga sin agregar la carpeta a `sys.path`. El original ([kang205/SASRec](https://github.com/kang205/SASRec)) usa TensorFlow 1.12 y Python 2 y no corre en este entorno. `9f6a02b` es el último commit antes de que el port cambiara la posición de las LayerNorm (`fcf5588`): hasta ahí cada bloque es igual al del original. El resto (datos, pérdidas, early stopping, evaluación) está en `sasrec_baseline.py`.

Variantes (los mismos nombres que en el notebook y en las tablas):

- **BCE (paper):** BCE en la última posición, el objetivo de la fila contra un negativo uniforme. Es la única comparable con la Tabla 1.
- **CE catálogo:** entropía cruzada (softmax) sobre todo el catálogo en la última posición. Mide cuánto le cuesta a SASRec la BCE con un solo negativo.
- **BCE todas las posiciones:** cada posición del historial predice el ítem siguiente con su contexto causal, como el SASRec original, con un negativo por posición y media sobre las posiciones que no son padding. Mide cuánto le cuesta entrenar solo en la última posición.
- **CE todas las posiciones:** softmax sobre todo el catálogo en cada posición, con media sobre las posiciones que no son padding. Mide si la supervisión de todas las posiciones suma algo cuando la pérdida ya es CE.

En las variantes de todas las posiciones, cada transición se cuenta hasta 10 veces, porque las filas de un usuario se solapan. No hay fuga de datos: los ítems del historial de una fila de `train` son objetivos de filas anteriores del mismo usuario, también en `train`. En CDs, sobre un lote y sin entrenar, CE todas las posiciones da lo mismo que calcular la CE posición por posición, y con historiales de largo 1 da lo mismo que CE catálogo (sin output guardado).

## Resultados

Mejor configuración por variante y dataset, elegida solo con el NDCG@10 por id en `valid`. lr, wd, época, épocas corridas y NDCG@10 en `valid` salen de las líneas de cada grilla (celdas 15, 17, 19 y 21). Para BCE (paper), CE catálogo y BCE todas las posiciones, la configuración se reconstruyó de esas líneas con la regla del código, porque el output de la celda 23 contiene solo CE todas las posiciones.

| Variante | Dataset | lr | wd | Época | Épocas corridas | NDCG@10 valid | Fuente |
|---|---|---|---|---|---|---|---|
| BCE (paper) | cd_data | 1e-3 | 1e-6 | 30 | 40 | 0.0471 | celda 15 |
| BCE (paper) | music_data | 1e-3 | 1e-6 | 19 | 29 | 0.0649 | celda 15 |
| BCE (paper) | toys_data | 1e-4 | 1e-6 | 138 | 148 | 0.0595 | celda 15 |
| BCE (paper) | games_data | 1e-3 | 1e-5 | 23 | 33 | 0.0515 | celda 15 |
| CE catálogo | cd_data | 1e-4 | 1e-4 | 120 | 130 | 0.0838 | celda 17 |
| CE catálogo | music_data | 1e-4 | 1e-5 | 84 | 94 | 0.1092 | celda 17; empate a 4 decimales con wd 1e-6 (época 83 de 93), ver [Desviaciones](#desviaciones-que-afectan-la-lectura-de-los-resultados) |
| CE catálogo | toys_data | 1e-4 | 1e-5 | 95 | 105 | 0.0794 | celda 17 |
| CE catálogo | games_data | 1e-4 | 1e-4 | 122 | 132 | 0.0754 | celda 17 |
| BCE todas las posiciones | cd_data | 1e-3 | 1e-5 | 37 | 47 | 0.0548 | celda 19 |
| BCE todas las posiciones | music_data | 1e-3 | 1e-5 | 23 | 33 | 0.0665 | celda 19 |
| BCE todas las posiciones | toys_data | 1e-4 | 1e-4 | 99 | 109 | 0.0608 | celda 19 |
| BCE todas las posiciones | games_data | 1e-3 | 1e-6 | 12 | 22 | 0.0503 | celda 19 |
| CE todas las posiciones | cd_data | 1e-2 | 1e-6 | 21 | 31 | 0.0812 | celda 21 |
| CE todas las posiciones | music_data | 1e-3 | 1e-5 | 4 | 14 | 0.1037 | celda 21 |
| CE todas las posiciones | toys_data | 1e-3 | 1e-4 | 24 | 34 | 0.0744 | celda 21 |
| CE todas las posiciones | games_data | 1e-3 | 1e-6 | 33 | 43 | 0.0704 | celda 21 |

Ninguna combinación, ganadora o no, llegó al tope de 200 épocas. La que más corrió fue BCE (paper) en Toys con lr 1e-4 y wd 1e-4 (154 épocas, celda 15).

Métricas de `test` de esas configuraciones, con 4 decimales como en el output. "sin output guardado": la cifra no está en ningún output del notebook (ver [Problemas conocidos](#problemas-conocidos)).

| Variante | Dataset | HR@5 id | NDCG@5 id | HR@10 id | NDCG@10 id | HR@5 título | NDCG@5 título | HR@10 título | NDCG@10 título | Fuente |
|---|---|---|---|---|---|---|---|---|---|---|
| BCE (paper) | cd_data | 0.0640 | 0.0409 | 0.0903 | 0.0493 | 0.0697 | 0.0466 | 0.0986 | 0.0559 | celda 25 |
| BCE (paper) | music_data | 0.0764 | 0.0423 | 0.1030 | 0.0509 | 0.0765 | 0.0425 | 0.1033 | 0.0512 | celda 25 |
| BCE (paper) | toys_data | 0.0561 | 0.0364 | 0.0772 | 0.0432 | 0.0564 | 0.0368 | 0.0773 | 0.0435 | celda 25 |
| BCE (paper) | games_data | 0.0412 | 0.0262 | 0.0687 | 0.0350 | 0.0414 | 0.0262 | 0.0690 | 0.0351 | celda 25 |
| CE catálogo | cd_data | sin output guardado | sin output guardado | sin output guardado | sin output guardado | 0.1145 | 0.0812 | 0.1493 | 0.0925 | celda 25 |
| CE catálogo | music_data | sin output guardado | sin output guardado | sin output guardado | sin output guardado | 0.0994 | 0.0840 | 0.1209 | 0.0909 | celda 25 |
| CE catálogo | toys_data | sin output guardado | sin output guardado | sin output guardado | sin output guardado | 0.0821 | 0.0560 | 0.1125 | 0.0658 | celda 25 |
| CE catálogo | games_data | sin output guardado | sin output guardado | sin output guardado | sin output guardado | 0.0636 | 0.0411 | 0.0985 | 0.0523 | celda 25 |
| BCE todas las posiciones | cd_data | sin output guardado | sin output guardado | sin output guardado | sin output guardado | 0.0872 | 0.0551 | 0.1192 | 0.0653 | celda 25 |
| BCE todas las posiciones | music_data | sin output guardado | sin output guardado | sin output guardado | sin output guardado | 0.0826 | 0.0465 | 0.1022 | 0.0527 | celda 25 |
| BCE todas las posiciones | toys_data | sin output guardado | sin output guardado | sin output guardado | sin output guardado | 0.0600 | 0.0367 | 0.0868 | 0.0454 | celda 25 |
| BCE todas las posiciones | games_data | sin output guardado | sin output guardado | sin output guardado | sin output guardado | 0.0444 | 0.0274 | 0.0749 | 0.0372 | celda 25 |
| CE todas las posiciones | cd_data | 0.0997 | 0.0757 | 0.1257 | 0.0841 | 0.1041 | 0.0786 | 0.1338 | 0.0882 | celda 21 |
| CE todas las posiciones | music_data | 0.0923 | 0.0784 | 0.1150 | 0.0858 | 0.0924 | 0.0786 | 0.1150 | 0.0859 | celda 21 |
| CE todas las posiciones | toys_data | 0.0793 | 0.0523 | 0.1064 | 0.0611 | 0.0795 | 0.0525 | 0.1064 | 0.0612 | celda 21 |
| CE todas las posiciones | games_data | 0.0590 | 0.0376 | 0.0916 | 0.0481 | 0.0590 | 0.0376 | 0.0916 | 0.0481 | celda 21 |

### Comparación con la Tabla 1 del paper

Sección *Comparación con la Tabla 1 del paper* (celda 25; los valores del paper son el diccionario `PAPER` de esa celda). La fila comparable con el paper es "BCE (paper), título"; las demás variantes (en la tabla de arriba) son referencia. El output de la celda 25 no incluye CE todas las posiciones.

| Dataset | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|
| cd_data | 0.0841 | 0.1054 | 0.0622 | 0.0691 |
| music_data | 0.0793 | 0.0950 | 0.0708 | 0.0758 |
| toys_data | 0.0601 | 0.0760 | 0.0458 | 0.0510 |
| games_data | 0.0416 | 0.0633 | 0.0280 | 0.0350 |

Observaciones (NDCG@10 por título):

- BCE (paper) queda por debajo de la Tabla 1 en CDs (0.0559 frente a 0.0691), Instruments (0.0512 frente a 0.0758) y Toys (0.0435 frente a 0.0510), y prácticamente igual en Games (0.0351 frente a 0.0350). En HR@10 por título supera a la Tabla 1 en Instruments, Toys y Games, así que la diferencia está sobre todo en la posición del acierto dentro del top-10.
- CE catálogo supera a la Tabla 1 en los 4 datasets: 0.0925, 0.0909, 0.0658 y 0.0523.
- BCE todas las posiciones supera a BCE (paper) en los 4 datasets: 0.0653 frente a 0.0559 (CDs), 0.0527 frente a 0.0512 (Instruments), 0.0454 frente a 0.0435 (Toys) y 0.0372 frente a 0.0351 (Games).
- CE todas las posiciones queda por debajo de CE catálogo en los 4 datasets (0.0882 frente a 0.0925, 0.0859 frente a 0.0909, 0.0612 frente a 0.0658, 0.0481 frente a 0.0523) y por encima de BCE todas las posiciones y de la Tabla 1. Con CE, supervisar todas las posiciones no ayuda a SASRec.

### Pisos MostPop

Sección *Pisos de referencia* (celda 27). BCE (paper) supera los pisos MostPop (definidos en el [README de `notebooks/`](../README.md)) en los 4 datasets. HR@10 / NDCG@10 por id: CDs 0.0903 / 0.0493 (piso 0.0197 / 0.0091), Instruments 0.1030 / 0.0509 (0.0659 / 0.0330), Toys 0.0772 / 0.0432 (0.0138 / 0.0082) y Games 0.0687 / 0.0350 (0.0208 / 0.0111).

## Desviaciones que afectan la lectura de los resultados

- **Protocolo de los autores desconocido:** el paper solo da la grilla y la BCE con negativos aleatorios (App. B). Épocas, parada, número de negativos, arquitectura y datos de entrenamiento son decisión del proyecto, así que una diferencia con la Tabla 1 puede venir del protocolo y no de la implementación.
- **Una muestra por fila en vez de una ventana por usuario** (`sampler.py:12-33`; `utils.py:33-66` del port): con 10 ítems, la ventana usaría el 80,4 % de las transiciones en CDs y el 94,9 % en Toys (sin output guardado), con el mismo peso para cada usuario.
- **BCE solo en la última posición** (el original usa todas, `model.py:83-91`; `main.py:108-110`): menos señal por fila. BCE todas las posiciones mide ese efecto.
- **Un negativo uniforme que puede coincidir con el positivo** (el original excluye los ítems del usuario, `sampler.py:5-9, 28`).
- **Largo del historial 10** en vez de 50 (original) o 200 (port).
- **Grilla y early stopping en `valid`** en vez de lr 1e-3 sin regularización y 201 épocas que evalúan cada 20 sin elegir época (`main.py:59-79`; el port usa 1000 épocas).
- **Métricas del paper en vez de las del original:** HR y NDCG por fila sobre todo el catálogo, en vez de 100 negativos muestreados por usuario con un máximo de 10 000 usuarios (`util.py:47-69`). Las métricas del original no son comparables y serían más altas.
- **Padding sin máscara:** el port no excluye el padding de la atención ni lo vuelve a cero entre bloques, como sí hace el original (`modules.py:185-208`; `model.py:46, 66`). Desde el segundo bloque puede aportar valores distintos de cero a la última posición, sobre todo en historiales cortos. No se corrige para no modificar el port.
- **Dropout 0.5** (el del original) frente a 0.2 del port; no se exploró otro valor.
- **Una sola semilla y GPU no determinista:** la mejor de la grilla puede cambiar con otra corrida cuando hay casi un empate en `valid` (ver [Problemas conocidos](#problemas-conocidos)). En CE catálogo de Instruments, wd 1e-5 y 1e-6 empatan a 4 decimales (0.1092). Se asume wd 1e-5 por el orden de la grilla, pero el log redondea y no se puede confirmar; las métricas de la celda 25 son las de la que haya elegido el código.
- **Grilla en paralelo sin validar:** corrió con 6 procesos sin medir antes una época con 1, 3 y 6 procesos ni comprobar que el paralelo da lo mismo que el secuencial.
- **Ítems ausentes de `train`:** ver las limitaciones comunes en el [README de `notebooks/`](../README.md).

## Adaptaciones respecto del código original

| Cambio | Efecto |
|---|---|
| Los ids del catálogo (0 a n-1) van +1 dentro del modelo, porque el port reserva el 0 para el padding; los puntajes se calculan sin la fila de padding, así que la columna j es el id j | Ninguno |
| Representación: salida de la última posición de `log2feats`, como `predict` del port; puntajes con los embeddings de todo el catálogo | Ninguno |
| `entrenar` y `correr_combinacion` aceptan `crear_modelo` y `con_recs`, que usa el baseline SASRec + SigLIP de [`../multimodal/`](../multimodal/README.md) | Ninguno: con los valores por defecto, las métricas son idénticas bit a bit (comprobado en CPU, Toys, 2 épocas) |

Las demás diferencias con el original (muestras, pérdida, negativos, largo del historial, épocas, métricas, padding y dropout) están en [Desviaciones](#desviaciones-que-afectan-la-lectura-de-los-resultados).

## Costos medidos

Equipo: RX 9070 XT (16 GB). RAM no medida.

| Etapa | Memoria GPU | Tiempo | Medido o estimado | Fuente |
|---|---|---|---|---|
| Prueba rápida, 1 proceso, BCE (paper), CDs | 98 MiB | 2,8 s por época (incluye la evaluación en `valid`) | medido | celda 11 |
| Peor caso de la grilla con 1 proceso (todas las combinaciones a 200 épocas) | — | 20,6 h | estimado por el notebook a partir de la prueba rápida | celda 11 |
| Grillas con 6 procesos: BCE (paper) / CE catálogo / BCE todas las posiciones / CE todas las posiciones (36 combinaciones cada una) | no medida | 20,7 / 25,7 / 31,8 / 27,6 min | medido | celdas 15, 17, 19 y 21 |
| Grilla con 1, 3 y 6 procesos | — | no medido | pendiente | — |

## Problemas conocidos

| Problema | Solución o estado | Efecto en los resultados |
|---|---|---|
| El output de la celda 23 contiene solo CE todas las posiciones ("Variantes corridas: ['CE todas las posiciones']") | Las cifras de las otras variantes salen de las celdas 15, 17, 19 y 25 | Las 16 métricas por id de CE catálogo y BCE todas las posiciones no tienen output; verificarlas exige volver a correr las grillas |
| La celda 25 no incluye CE todas las posiciones | Las cifras de esa variante están en la celda 21 | Ninguno |
| La celda 27 termina con el aviso "The Kernel crashed" de VS Code | El texto del output está completo | Ninguno |
| Las tablas muestran `0.0000` como weight decay cuando es 1e-5 o 1e-6 (redondeo a 4 decimales) | El weight decay se toma de las líneas de cada grilla | Ninguno |
| No es exactamente reproducible en GPU (CDs, lr 1e-3, wd 1e-5, 2 épocas, dos corridas seguidas en un proceso; sin output guardado): CE catálogo difirió hasta 1,14e-3 en las métricas de test y 0,114 en los pesos; CE todas las posiciones, hasta 4,70e-4 y 0,069; en BCE y BCE todas las posiciones las métricas coincidieron y los pesos difirieron hasta 1,5e-8 y 6,3e-6. En CPU, dos corridas dieron lo mismo en las cuatro variantes | Sin resolver; la causa no se identificó (hipótesis sin verificar: una operación no determinista de la GPU en la atención) | La mejor configuración puede cambiar si hay casi un empate en `valid` |
| Avisos al arrancar: `ParseAndLoadDb ... gfx1201_32.HIP.fdb.txt is unreadable` y `rocSHMEM Could not open libnuma` (celdas 2, 11 y 15) | Sin acción; `sudo apt install libnuma1` quita el segundo (README raíz) | Ninguno observado |
