# Caser (`baseline_caser.ipynb`)

Caser (Tang y Wang, 2018) es un recomendador secuencial que aplica convoluciones sobre los últimos ítems del historial y suma un embedding de usuario. Es uno de los baselines de la Tabla 1 del paper de LatentR3. El notebook lo entrena con el protocolo común de los baselines tradicionales y mide HR y NDCG @5 y @10 con todo el catálogo como candidatos.

El notebook corre cuatro variantes en los 4 datasets: la del paper, BCE (paper), y tres de referencia: BCE sin usuario, CE catálogo (entropía cruzada sobre todo el catálogo) y BCE T=3 (ver [Variantes](#configuración)). Los outputs están guardados. El protocolo común (datos, métricas, grilla, early stopping) está en el [README de `notebooks/`](../README.md), sección *Protocolo común de los baselines tradicionales*; aquí va solo lo propio de Caser.

## Cómo correrlo

1. Activar el entorno (`.venv-rocm` o `.venv-cuda`, ver el [README raíz](../../README.md)).
2. Clonar el código original en la raíz del repositorio. El notebook verifica el sha256 de los dos archivos antes de importarlos:

   ```bash
   git clone https://github.com/graytowne/caser_pytorch caser_pytorch
   git -C caser_pytorch checkout c4e10e4c12f0fce8a0cba12008b3aff5d07a26d1
   sha256sum caser_pytorch/caser.py caser_pytorch/utils.py
   # 63dd99f91021d99093d33cc1c71e182acdca4c8d3c366e00369981a297a22d31  caser_pytorch/caser.py
   # 8f63d96e9e3449a71543e382157c594104999df0ee36f484e2c4416ca2ab3ab1  caser_pytorch/utils.py
   ```

3. Abrir el notebook con `notebooks/caser/` como directorio de trabajo. Lee los datos de `../../repo_latentr3/data`, `caser_baseline.py` de su carpeta y `baseline_comun.py` de `notebooks/`.
4. Ejecutar las secciones en orden:

| Sección (celda con output) | Qué hace | Tiempo | Memoria GPU |
|---|---|---|---|
| *Importaciones* (celdas 2–3) y *Datos y código original* (celdas 5–7) | Carga los datos, verifica el código original y muestra el tamaño de cada split | — | — |
| *Prueba rápida* (celda 11) | 3 épocas en CDs con cada variante; verifica los puntajes y las convoluciones | 0,49–0,60 s por época | 171,55–206,17 MiB |
| *BCE (paper)* (celda 15) | Grilla de 36 combinaciones (4 datasets × 9) | 13,1 min | 144–171 MiB por combinación ganadora |
| *BCE sin usuario (referencia)* (celda 17) | Grilla de 36 combinaciones | 5,2 min | 136–160 MiB por combinación ganadora |
| *CE catálogo (referencia)* (celda 19) | Grilla de 36 combinaciones | 7,3 min | 154–181 MiB por combinación ganadora |
| *BCE T=3 (referencia)* (celda 21) | Grilla de 36 combinaciones | 5,9 min | 143–171 MiB por combinación ganadora |
| *Mejor configuración por variante y dataset* (celda 23), *Comparación con la Tabla 1 del paper* (celda 25), *Usuarios conocidos y nuevos* (celda 27), *Pisos de referencia* (celda 29) | Tablas de resultados | — | — |

Las 4 grillas toman 31,5 min en una RX 9070 XT con 6 procesos. Para comparar con la Tabla 1 basta con correr *BCE (paper)*; las tablas usan solo las variantes que se hayan corrido.

- `N_PROCESOS` y `N_PROCESOS_CE` (celda 3) fijan los procesos de la grilla.
- `CONV_MATMUL` en `caser_baseline.py` elige cómo se calculan las convoluciones (ver [Adaptaciones](#adaptaciones-respecto-del-código-original)).
- En Colab, `caser_pytorch/`, `caser_baseline.py` y `baseline_comun.py` van en el directorio de trabajo, y los datos en `data_amazon_2018/`.

## Qué produce

- El notebook no escribe archivos. Los resultados quedan en el output de las celdas.
- `corridas` guarda un DataFrame por variante. Cada fila es una combinación, con las métricas de test, `NDCG@10 valid`, la época elegida, las épocas corridas, los segundos y los MiB de GPU.
- No hay copia de Caser en `resultados/`.

## Configuración

| Parámetro | Valor | Origen |
|---|---|---|
| Grilla | lr {1e-2, 1e-3, 1e-4} × weight decay {1e-4, 1e-5, 1e-6} | paper, App. B |
| Optimizador | Adam con las betas por defecto; L2 como `weight_decay` | paper, App. B; `train_caser.py:83-85` |
| Elección | mejor NDCG@10 por id en `valid`; ante un empate, la primera de la grilla | protocolo común |
| Épocas | hasta 200, early stopping con paciencia 10; se restaura la mejor época | protocolo común |
| Semilla | 42, una sola corrida | paper, App. E |
| Largo del historial L | 10, padding a la izquierda | paper, App. A |
| Arquitectura | d = 50, 4 filtros verticales, 16 horizontales por altura, ReLU, dropout 0.5, batch 512 | `train_caser.py:291, 301-306` (el paper no los da) |
| Muestras | una por fila de `train` (historial de hasta 10 ítems → `item_id`), las mismas filas que usan los LLM | protocolo común |
| Negativos (BCE) | 1 por fila, uniforme sobre el catálogo; puede coincidir con el positivo | protocolo común |
| Usuarios | embedding para los usuarios con filas en `train`; el índice 0, en cero, para los demás | decisión del proyecto |
| Candidatos | todo el catálogo; los ítems del historial no se excluyen | protocolo común |

Variantes (los mismos nombres que en el notebook y en las tablas):

- **BCE (paper):** el objetivo de la fila contra un negativo uniforme, con embedding de usuario. Es la única comparable con la Tabla 1.
- **BCE sin usuario:** la misma BCE con el vector de usuario fijo en cero. El puntaje depende solo del historial, como en GRU4Rec, SASRec y los LLM.
- **CE catálogo:** entropía cruzada (softmax) sobre todo el catálogo, sin negativos muestreados. Mide cuánto le cuesta a Caser la BCE con un solo negativo.
- **BCE T=3:** cada fila supervisa su objetivo y los 2 ítems siguientes del mismo usuario en `train`, contra 3 negativos uniformes. Replica la supervisión por defecto del original (T = 3) sobre las filas del proyecto, sin sus ventanas ni su exclusión de los ítems del usuario. Los objetivos que faltan (las últimas 1 o 2 filas de cada usuario) no entran en la pérdida.

## Resultados

Mejor configuración por variante y dataset, elegida solo con el NDCG@10 por id en `valid` (sección *Mejor configuración por variante y dataset*, celda 23). Las 8 métricas son de `test`, con 4 decimales como en el output.

- La columna wd sale de las líneas de cada grilla (celdas 15, 17, 19 y 21), porque la celda 23 lo redondea a `0.0000`.
- `—` en NDCG@5 id: pandas ocultó esa columna en la celda 23. Para BCE (paper) el valor sale de la celda 25; para las otras variantes no está en el output.

| Variante | Dataset | lr | wd | Época | Épocas corridas | NDCG@10 valid | HR@5 id | NDCG@5 id | HR@10 id | NDCG@10 id | HR@5 título | NDCG@5 título | HR@10 título | NDCG@10 título |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BCE (paper) | cd_data | 1e-3 | 1e-5 | 163 | 173 | 0.0260 | 0.0297 | 0.0230 | 0.0414 | 0.0268 | 0.0328 | 0.0250 | 0.0465 | 0.0294 |
| BCE (paper) | music_data | 1e-2 | 1e-5 | 32 | 42 | 0.0795 | 0.0754 | 0.0610 | 0.0986 | 0.0685 | 0.0754 | 0.0610 | 0.0988 | 0.0685 |
| BCE (paper) | toys_data | 1e-3 | 1e-5 | 151 | 161 | 0.0350 | 0.0324 | 0.0228 | 0.0435 | 0.0264 | 0.0324 | 0.0228 | 0.0435 | 0.0264 |
| BCE (paper) | games_data | 1e-2 | 1e-5 | 10 | 20 | 0.0324 | 0.0276 | 0.0177 | 0.0441 | 0.0230 | 0.0276 | 0.0177 | 0.0441 | 0.0230 |
| BCE sin usuario | cd_data | 1e-2 | 1e-6 | 89 | 99 | 0.0314 | 0.0387 | — | 0.0516 | 0.0324 | 0.0406 | 0.0295 | 0.0567 | 0.0346 |
| BCE sin usuario | music_data | 1e-3 | 1e-4 | 63 | 73 | 0.0840 | 0.0796 | — | 0.0971 | 0.0745 | 0.0796 | 0.0689 | 0.0971 | 0.0745 |
| BCE sin usuario | toys_data | 1e-2 | 1e-5 | 38 | 48 | 0.0274 | 0.0191 | — | 0.0285 | 0.0158 | 0.0191 | 0.0128 | 0.0285 | 0.0158 |
| BCE sin usuario | games_data | 1e-2 | 1e-5 | 8 | 18 | 0.0335 | 0.0235 | — | 0.0399 | 0.0210 | 0.0237 | 0.0158 | 0.0403 | 0.0212 |
| CE catálogo | cd_data | 1e-2 | 1e-4 | 21 | 31 | 0.0652 | 0.0773 | — | 0.0926 | 0.0680 | 0.0823 | 0.0661 | 0.1013 | 0.0721 |
| CE catálogo | music_data | 1e-2 | 1e-4 | 6 | 16 | 0.1056 | 0.0956 | — | 0.1175 | 0.0896 | 0.0956 | 0.0826 | 0.1175 | 0.0896 |
| CE catálogo | toys_data | 1e-2 | 1e-4 | 26 | 36 | 0.0669 | 0.0603 | — | 0.0761 | 0.0517 | 0.0603 | 0.0466 | 0.0761 | 0.0517 |
| CE catálogo | games_data | 1e-2 | 1e-4 | 13 | 23 | 0.0685 | 0.0566 | — | 0.0827 | 0.0477 | 0.0566 | 0.0393 | 0.0827 | 0.0477 |
| BCE T=3 | cd_data | 1e-3 | 1e-4 | 53 | 63 | 0.0204 | 0.0270 | — | 0.0422 | 0.0252 | 0.0307 | 0.0228 | 0.0486 | 0.0285 |
| BCE T=3 | music_data | 1e-2 | 1e-4 | 11 | 21 | 0.0665 | 0.0677 | — | 0.0847 | 0.0579 | 0.0677 | 0.0524 | 0.0848 | 0.0579 |
| BCE T=3 | toys_data | 1e-3 | 1e-4 | 59 | 69 | 0.0272 | 0.0236 | — | 0.0350 | 0.0190 | 0.0236 | 0.0153 | 0.0350 | 0.0190 |
| BCE T=3 | games_data | 1e-3 | 1e-4 | 45 | 55 | 0.0371 | 0.0330 | — | 0.0543 | 0.0283 | 0.0331 | 0.0216 | 0.0544 | 0.0284 |

Ninguna combinación, ganadora o no, llegó al tope de 200 épocas. La que más corrió fue BCE (paper) en CDs con lr 1e-3 y wd 1e-5 (173 épocas).

### Comparación con la Tabla 1 del paper

Sección *Comparación con la Tabla 1 del paper* (celda 25). La fila comparable con el paper es "BCE (paper), título"; las demás son referencia.

| Dataset | Fuente | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|
| cd_data | Paper, Tabla 1 | 0.0469 | 0.0689 | 0.0312 | 0.0382 |
| | BCE (paper), id | 0.0297 | 0.0414 | 0.0230 | 0.0268 |
| | BCE (paper), título | 0.0328 | 0.0465 | 0.0250 | 0.0294 |
| | BCE sin usuario, título | 0.0406 | 0.0567 | 0.0295 | 0.0346 |
| | CE catálogo, título | 0.0823 | 0.1013 | 0.0661 | 0.0721 |
| | BCE T=3, título | 0.0307 | 0.0486 | 0.0228 | 0.0285 |
| music_data | Paper, Tabla 1 | 0.0781 | 0.0977 | 0.0564 | 0.0627 |
| | BCE (paper), id | 0.0754 | 0.0986 | 0.0610 | 0.0685 |
| | BCE (paper), título | 0.0754 | 0.0988 | 0.0610 | 0.0685 |
| | BCE sin usuario, título | 0.0796 | 0.0971 | 0.0689 | 0.0745 |
| | CE catálogo, título | 0.0956 | 0.1175 | 0.0826 | 0.0896 |
| | BCE T=3, título | 0.0677 | 0.0848 | 0.0524 | 0.0579 |
| toys_data | Paper, Tabla 1 | 0.0251 | 0.0384 | 0.0170 | 0.0214 |
| | BCE (paper), id | 0.0324 | 0.0435 | 0.0228 | 0.0264 |
| | BCE (paper), título | 0.0324 | 0.0435 | 0.0228 | 0.0264 |
| | BCE sin usuario, título | 0.0191 | 0.0285 | 0.0128 | 0.0158 |
| | CE catálogo, título | 0.0603 | 0.0761 | 0.0466 | 0.0517 |
| | BCE T=3, título | 0.0236 | 0.0350 | 0.0153 | 0.0190 |
| games_data | Paper, Tabla 1 | 0.0324 | 0.0538 | 0.0211 | 0.0280 |
| | BCE (paper), id | 0.0276 | 0.0441 | 0.0177 | 0.0230 |
| | BCE (paper), título | 0.0276 | 0.0441 | 0.0177 | 0.0230 |
| | BCE sin usuario, título | 0.0237 | 0.0403 | 0.0158 | 0.0212 |
| | CE catálogo, título | 0.0566 | 0.0827 | 0.0393 | 0.0477 |
| | BCE T=3, título | 0.0331 | 0.0544 | 0.0216 | 0.0284 |

- BCE (paper) por título queda por debajo de la Tabla 1 en NDCG@10 en CDs (0.0294 frente a 0.0382) y Games (0.0230 frente a 0.0280), y por encima en Instruments (0.0685 frente a 0.0627) y Toys (0.0264 frente a 0.0214).
- CE catálogo supera a la Tabla 1 y a las otras variantes en los 4 datasets. NDCG@10 por título: 0.0721, 0.0896, 0.0517 y 0.0477.
- Quitar el embedding de usuario mejora la BCE en CDs e Instruments (NDCG@10 por título 0.0346 y 0.0745, frente a 0.0294 y 0.0685) y la empeora en Toys y Games (0.0158 y 0.0212, frente a 0.0264 y 0.0230).
- En NDCG@10 por título, BCE T=3 no mejora a la BCE con T=1, salvo en Games (0.0284 frente a 0.0230).

### Usuarios conocidos y nuevos

Sección *Usuarios conocidos y nuevos* (celda 27). HR@10 y NDCG@10 por título en `test`. "Conocidos" son las filas de usuarios con filas en `train`; "nuevos", las de usuarios sin ellas.

| Dataset | Variante | HR@10 conocidos | NDCG@10 conocidos | HR@10 nuevos | NDCG@10 nuevos |
|---|---|---|---|---|---|
| cd_data | BCE (paper) | 0.0451 | 0.0338 | 0.0478 | 0.0252 |
| | BCE sin usuario | 0.0447 | 0.0310 | 0.0683 | 0.0382 |
| | CE catálogo | 0.0816 | 0.0598 | 0.1206 | 0.0842 |
| | BCE T=3 | 0.0493 | 0.0326 | 0.0478 | 0.0244 |
| music_data | BCE (paper) | 0.0626 | 0.0402 | 0.1464 | 0.1058 |
| | BCE sin usuario | 0.0618 | 0.0444 | 0.1436 | 0.1141 |
| | CE catálogo | 0.0762 | 0.0541 | 0.1721 | 0.1364 |
| | BCE T=3 | 0.0535 | 0.0334 | 0.1260 | 0.0902 |
| toys_data | BCE (paper) | 0.0202 | 0.0113 | 0.0736 | 0.0460 |
| | BCE sin usuario | 0.0155 | 0.0077 | 0.0453 | 0.0263 |
| | CE catálogo | 0.0379 | 0.0233 | 0.1257 | 0.0886 |
| | BCE T=3 | 0.0221 | 0.0108 | 0.0518 | 0.0297 |
| games_data | BCE (paper) | 0.0404 | 0.0212 | 0.0475 | 0.0248 |
| | BCE sin usuario | 0.0351 | 0.0191 | 0.0452 | 0.0231 |
| | CE catálogo | 0.0564 | 0.0318 | 0.1074 | 0.0625 |
| | BCE T=3 | 0.0419 | 0.0217 | 0.0661 | 0.0347 |

- En la mayoría de los casos, los usuarios nuevos tienen mejores métricas que los conocidos, también sin embedding de usuario. Por ejemplo, BCE (paper) en Instruments: NDCG@10 de 0.1058 en nuevos frente a 0.0402 en conocidos.
- La excepción es CDs con BCE (paper) y con BCE T=3, donde los conocidos tienen mejor NDCG@10.
- La causa no se analizó. Una hipótesis sin verificar: las secuencias de los usuarios nuevos caen enteras en el período de `test`, cerca de los ítems más recientes.
- El vector cero no perjudica a los usuarios nuevos de forma uniforme. Sin embedding de usuario, su NDCG@10 sube en CDs (0.0382 frente a 0.0252) e Instruments (0.1141 frente a 0.1058), y baja en Toys (0.0263 frente a 0.0460) y Games (0.0231 frente a 0.0248).

### Pisos MostPop

Sección *Pisos de referencia* (celda 29). BCE (paper) supera los pisos MostPop (definidos en el [README de `notebooks/`](../README.md)) en los 4 datasets. HR@10 / NDCG@10 por id: CDs 0.0414 / 0.0268, Instruments 0.0986 / 0.0685, Toys 0.0435 / 0.0264 y Games 0.0441 / 0.0230.

## Desviaciones que afectan la lectura de los resultados

- **Protocolo de los autores desconocido:** el paper no dice cómo entrenaron Caser ni si usaron el embedding de usuario. Una diferencia con la Tabla 1 puede venir del protocolo y no de la implementación.
- **Una muestra por fila en vez de ventanas deslizantes** (`interactions.py:148, 209-236`): más muestras y más padding que el original. Las ventanas del original usarían solo el 33,6 % (CDs), 27,1 % (Instruments), 23,9 % (Toys) y 28,5 % (Games) de las filas (sin output guardado).
- **L = 10 y T = 1 en vez de L = 5 y T = 3** (`train_caser.py:286-287`): menos señal por muestra. BCE T=3 mide ese efecto.
- **Un negativo uniforme por fila en vez de 3 por secuencia sin los ítems del usuario** (`train_caser.py:130, 203-234`): pérdida con menos negativos.
- **Grilla y early stopping en `valid`** en vez de lr 1e-3, l2 1e-6 y 50 épocas fijas que evalúan en test (`train_caser.py:83-85, 119-201, 292-293`).
- **Métricas del paper en vez de las del original:** HR y NDCG por fila sobre todo el catálogo, en vez de precisión, recall y MAP por usuario sin los ítems ya vistos (`evaluation.py:67-89`). Las métricas del original no son comparables.
- **Padding en la mayoría de las filas:** entre el 78 % (CDs) y el 93,5 % (Toys) de las filas de `train` tiene menos de 10 ítems de historial (sin output guardado).
- **Usuarios nuevos con vector cero:** son el 43,1–51,5 % de las filas de test (celda 7) y el 25–31 % de los usuarios de test (sin output guardado). El original no admite usuarios nuevos.
- **Una sola semilla:** 10 de las 16 configuraciones ganadoras usan lr 1e-2 (celda 23), y con ese lr dos corridas pueden dar pesos distintos (ver [Problemas conocidos](#problemas-conocidos)).
- **Cálculo distinto del original** (ver [Adaptaciones](#adaptaciones-respecto-del-código-original)): frente a `nn.Conv2d`, en combinaciones cortas de CDs las métricas difirieron hasta 0,010 con lr 1e-2, 0,004 con lr 1e-3 y 0,0002 con lr 1e-4 y en CE (sin output guardado). Es el mismo orden que la variación entre corridas con lr 1e-2.
- **Ítems ausentes de `train`:** ver las limitaciones comunes en el [README de `notebooks/`](../README.md).

## Adaptaciones respecto del código original

Del repositorio [graytowne/caser_pytorch](https://github.com/graytowne/caser_pytorch) (LGPL-3.0, se usa sin modificar ni redistribuir) solo se importan la clase `Caser` de `caser.py` y `activation_getter` de `utils.py`. El resto está en `caser_baseline.py`. Dos cambios de cálculo dan los mismos puntajes que el original:

- **Puntaje de todo el catálogo:** `b2 + x·W2ᵀ` en una multiplicación, con x = [z, usuario] tomado de `forward` con hooks, en bloques de 1024 filas. El `forward` original con `for_pred=True` (`caser.py:117-125`) copia W2 por fila: 128 × n_ítems × 100 por bloque, ~2,4 GB por lote en CE catálogo. Con el mismo modelo, Δ = 0 (sin output guardado).
- **Convoluciones como multiplicación de matrices:** se reemplaza el `forward` de `conv_h` (`unfold` por el filtro aplanado) y de `conv_v` (`einsum`) en cada modelo, en vez de `nn.Conv2d` (`caser.py:43-47`). `Caser.forward`, los parámetros y el `state_dict` son los del original. La prueba rápida (celda 11) verifica puntajes con `atol` 1e-5 y gradientes con error relativo ≤ 1e-4. `CONV_MATMUL = False` vuelve a `nn.Conv2d`.

## Costos medidos

Equipo: Ryzen 5 7600X y RX 9070 XT (16 GB). RAM no medida.

| Etapa | Memoria GPU | Tiempo | Medido o estimado | Fuente |
|---|---|---|---|---|
| Prueba rápida, 1 proceso: BCE (paper) / sin usuario / CE catálogo / T=3 | 171,55 / 185,29 / 203,56 / 206,17 MiB | 0,60 / 0,49 / 0,52 / 0,53 s por época | medido | celda 11 |
| Peor caso de la grilla con 1 proceso (todas las combinaciones a 200 épocas), mismo orden | — | 1,49 / 1,21 / 1,28 / 1,33 h | estimado: s por época de CDs × 200 × 9 × 4,97 (filas de `train` de los 4 datasets sobre las de CDs: 244.824 frente a 49.251, celda 7) | celda 11 |
| Grillas con 6 procesos, mismo orden (36 combinaciones cada una) | no medida en total | 13,1 / 5,2 / 7,3 / 5,9 min | medido | celdas 15, 17, 19 y 21 |
| Total de las 4 grillas | no medida | 31,5 min | medido | suma de las celdas 15 a 21 |

## Problemas conocidos

| Problema | Solución o estado | Efecto en los resultados |
|---|---|---|
| Con `nn.Conv2d`, el backward de las convoluciones de MIOpen es el 94 % del tiempo de GPU (sin output guardado) | Convoluciones y puntajes como multiplicación de matrices (`CONV_MATMUL = True`): una época de CDs toma 0,60 s (celda 11), frente a 2,36 s con `nn.Conv2d` (sin output guardado) | Mismo resultado salvo redondeo (ver [Desviaciones](#desviaciones-que-afectan-la-lectura-de-los-resultados)) |
| No es exactamente reproducible con lr 1e-2: dos corridas de la misma combinación pueden dar pesos distintos, también en secuencia. La causa no se identificó | Se corre en 6 procesos igual. Con lr 1e-3 las repeticiones coincidieron. En 12 repeticiones de lr 1e-2, wd 1e-4, 5 épocas, en 6 procesos a la vez, con las convoluciones como multiplicación de matrices dio los mismos pesos 10 veces, y con `nn.Conv2d`, 12 resultados distintos (sin output guardado) | Con lr 1e-2 el NDCG@10 por título en test llegó a variar entre 0,0059 y 0,0159 en 5 épocas (sin output guardado). La configuración ganadora puede cambiar si hay casi un empate en `valid` |
| Avisos al arrancar: `ParseAndLoadDb ... gfx1201_32.HIP.fdb.txt is unreadable` y `rocSHMEM Could not open libnuma` (celdas 11 y 15) | Sin acción; `sudo apt install libnuma1` quita el segundo (README raíz) | Ninguno observado |
| La tabla de la celda 23 oculta `NDCG@5 id` y redondea `weight_decay` a `0.0000` | `NDCG@5 id` de BCE (paper) sale de la celda 25; el weight decay, de las líneas de las celdas 15 a 21 | Falta `NDCG@5 id` de las otras 3 variantes |
