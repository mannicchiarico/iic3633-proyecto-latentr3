# D3 (`baseline_d3.ipynb` y `bigrec_d3_cuatro_datasets.ipynb`)

D3 (Bao et al., [EMNLP 2024](https://aclanthology.org/2024.emnlp-main.589/)) es el modelo de BIGRec con otra decodificación. Quita la normalización por largo en el beam search (los "ghost tokens") y, en su versión completa, agrega un *text-free assistant* (TFA) que mezcla los logits de un modelo tradicional. Aquí se evalúa solo la primera pieza, sobre el modelo de BIGRec y sin reentrenar. Corresponde a la fila "D3" de la Tabla 1 del paper de LatentR3 (HR@K y NDCG@K con K = 5 y 10).

Corrido en los 4 datasets. Toys se evaluó en la GPU local (bf16) con `baseline_d3.ipynb`. CDs, Instruments y Games se evaluaron en una T4 de Colab (fp16) con los modelos de BIGRec entrenados en local, con [`../../colab/evaluar_bigrec_t4.ipynb`](../../colab/evaluar_bigrec_t4.ipynb). `bigrec_d3_cuatro_datasets.ipynb` reúne BIGRec y D3 en los 4 datasets a partir de las predicciones versionadas.

## Cómo correrlo

1. Activar el entorno (`.venv-rocm` o `.venv-cuda`, ver el [README raíz](../../README.md)). `baseline_d3.ipynb` necesita GPU con bf16.
2. Clonar `DecodingMatters/` en la raíz del repositorio (ver [Fuente y versión](#fuente-y-versión)).
3. Tener el modelo de BIGRec entrenado: `checkpoints/bigrec/<categoría>/modelo/` y `entrenamiento.json` con `terminado: true`. Se entrena con `../bigrec/baseline_bigrec.ipynb`.
4. Abrir los notebooks con `notebooks/d3/` como directorio de trabajo. Leen los datos de `../../repo_latentr3/data`.

### `baseline_d3.ipynb` (evaluación de D3)

`DATASETS` (celda 3) elige qué categorías evaluar; está en `['toys_data']`. Las cifras de CDs, Instruments y Games no salen de este notebook, sino de `bigrec_d3_cuatro_datasets.ipynb`.

| Sección (celda con output) | Qué hace | Qué cifra o JSON respalda | Tiempo | Memoria GPU |
|---|---|---|---|---|
| *Entorno y configuración* (celdas 2–4) | Importa, fija `DATASETS` y verifica el sha256 de `DecodingMatters/` y las versiones | `torch 2.14.1+rocm7.14`, `transformers 4.51.3`, bf16; `length_penalty` 1.0 y 0.0 | — | — |
| *Modelo de BIGRec* (celda 6) | Comprueba que el SFT de BIGRec terminó y muestra la época elegida | `checkpoint-844`, `eval_loss` 0.57483 | — | — |
| *Evaluación* (celda 8) | Genera 10 títulos por fila de `test` con `length_penalty` 0; se retoma si se corta | `checkpoints/bigrec/<categoría>/predicciones/d3/` (copia en `resultados/bigrec/Toys_and_Games/predicciones/d3/`) | 1756.8 s en Toys | 9.47 GB |
| *Métricas* (celda 10) | HR y NDCG @1, 3, 5, 10 y 20 de BIGRec y D3, verificados con `calc.py` | Tabla de Toys en [Resultados](#resultados) | — | — |
| *Efecto del cambio de decodificación* (celda 12) | Filas con otro top-1 o top-10 y largo del top-1 | Tabla de decodificación en Toys | — | — |
| *Comparación con el paper* (celdas 14–15) | Tabla 1 del paper frente a la corrida y mejora relativa de D3 sobre BIGRec | Tabla de mejora relativa | — | — |
| *Efecto de la plataforma y la precisión: BIGRec Toys en la T4 (fp16) frente a la GPU local (bf16)* (celda 17) | Compara BIGRec en Toys evaluado en la T4 y en local. Basta con las celdas 2–4 | `resultados/bigrec/Toys_and_Games/predicciones/{bigrec,bigrec_t4}/` | solo CPU | — |

Las celdas 10, 12, 14 y 15 usan todas las categorías que tengan predicciones de BIGRec y D3, no solo las de `DATASETS`. El notebook no toca el modelo ni las predicciones de BIGRec.

### `bigrec_d3_cuatro_datasets.ipynb` (BIGRec y D3 en los 4 datasets)

Usa solo CPU y no escribe archivos. Lee `resultados/bigrec/<categoría>/predicciones/{bigrec,d3}/`, las predicciones de LatentR3 "only SFT" y de Base de CDs, `resultados/colab/evaluaciones/validacion_t4.json` y los catálogos de `repo_latentr3/data/info/`.

| Sección (celda con output) | Qué muestra | Qué cifra o JSON respalda |
|---|---|---|
| *1. Entorno* (celda 2) | Catálogo y filas de cada dataset | 6157 / 8313 / 6738 / 9397 filas |
| *2. Métricas y verificación con `calc.py`* (celda 4) | HR y NDCG de BIGRec y D3; las 8 evaluaciones coinciden con `calc.py` | Tabla de los 4 datasets |
| *3. Comparación con la Tabla 1 del paper* (celda 6) | Diferencia con el paper, en valor y en % | Columna "Paper, Tabla 1" |
| *4. Mejora relativa de D3 sobre BIGRec* (celda 8) | Mejora en %, propia y del paper | Columna "Mejora sobre nuestro BIGRec" |
| *5. Comparación pareada (McNemar exacto y bootstrap de NDCG)* (celda 10) | Filas que gana y pierde D3, p de McNemar e IC95 de NDCG@10 | `resultados/latentr3/<categoría>/analisis_pareado.json` (CDs, Instruments, Games) |
| *6. Efecto de la decodificación (BIGRec frente a D3)* (celda 12) | Filas con otro top-1 o top-10 y largo del top-1 | Tabla de decodificación de los 4 datasets |
| *7. CDs: títulos con HTML en el catálogo* (celda 14) | Aciertos en los objetivos con título HTML y métricas sin esas filas | HR@10 de D3 en CDs sin HTML: 0.1203 |
| *8. Evaluación en la T4: tiempos y validación* (celda 16) | Tiempo y memoria de cada evaluación; validación de la T4 | `registro.json` de cada evaluación, `validacion_t4.json` |

## Qué produce

- `baseline_d3.ipynb` escribe en `checkpoints/bigrec/<categoría>/predicciones/d3/` (local, no versionado): las partes de 256 filas, `registro.json` y `final_result.json`, junto a `predicciones/bigrec/`.
- Copias versionadas: `../../resultados/bigrec/<categoría>/predicciones/d3/` y `.../predicciones/bigrec/` (`final_result.json` y `registro.json`) en los 4 datasets. El entrenamiento de BIGRec está en `../../resultados/bigrec/<categoría>/entrenamiento.json`.
- `bigrec_d3_cuatro_datasets.ipynb` no escribe archivos.

## Fuente y versión

D3 no tiene código propio en este repositorio. Usa `../bigrec/bigrec_baseline.py` con la variante `"d3"`, que solo cambia `length_penalty`, y el modelo entrenado de BIGRec (ver el [README de BIGRec](../bigrec/README.md)).

| Elemento | Valor |
|---|---|
| Repo de origen | [SAI990323/DecodingMatters](https://github.com/SAI990323/DecodingMatters) |
| Commit | `585c8427dd327a33155b5566f32bc22e21b5236c` |
| Archivos que se importan | `code/dataset.py` (`D3Dataset`, prompt y etiquetas), `code/LogitProcesser.py` (`CFEnhancedLogitsProcessor`) |
| sha256 `code/dataset.py` | `2b0ea46ef8cab6f9f97516e050c219a009405a4698c1e5da0ffef8aaf9f8b706` |
| sha256 `code/LogitProcesser.py` | `f0b52d7accfca944641274bd67ad4e3b52ce4cd36224659cd2a94ed5ad73bae6` |
| Verificación | `bb.cargar_d3` compara los sha256 antes de importar y falla si no coinciden (celda 4) |

```bash
git clone https://github.com/SAI990323/DecodingMatters DecodingMatters
git -C DecodingMatters checkout 585c8427dd327a33155b5566f32bc22e21b5236c
```

## Configuración

| Parámetro | Valor | Fuente |
|---|---|---|
| Modelo | el `modelo/` de BIGRec de la categoría; D3 no se reentrena | decisión del proyecto (el paper no dice si D3 usa un modelo aparte) |
| Checkpoint usado (Toys) | `checkpoint-844`, la época con menor `eval_loss` (0.57483; por época 0.731, 0.5748, 0.6258) | celda 6 |
| TFA (ensemble con un modelo tradicional) | no se usa | decisión del proyecto, coherente con el paper, App. B (LatentR3 omite el ensemble con modelos tradicionales) |
| `guidance_scale` | no se pasa; con el default 1.0, `CFEnhancedLogitsProcessor` no mezcla logits | deducción del proyecto: `evaluate2.sh:8` de DecodingMatters pasa `--length_penalty 0.0` y no `--guidance_scale`; el default está en `evaluate.py:38` y el retorno sin mezcla en `code/LogitProcesser.py:122-124` |
| `length_penalty` | 0.0 (BIGRec usa 1.0) | `evaluate2.sh:8`; el paper no dice si los autores de LatentR3 usaron exactamente 0.0 |
| `num_beams` / secuencias devueltas | 10 / 10, restringido por el trie a los títulos del catálogo | `bigrec_baseline.py` (`NUM_BEAMS`), igual que BIGRec |
| `max_new_tokens` | 128 | el de BIGRec (`MAX_NEW_TOKENS`); el código de D3 usa 64 (`evaluate.py:115`) y el paper no lo especifica |
| Lote de generación | 24 | `registro.json` (`batch_size`) |
| Inferencia | determinista (sin muestreo) | `bigrec_baseline.py` |
| Semilla | 42, la del SFT de BIGRec; la inferencia no la usa | `baseline_comun.py` (`SEED`) |
| Datos | `repo_latentr3/data`, split `test`: Toys 6738 filas (celda 8 y `registro.json`); CDs 6157, Instruments 8313 y Games 9397 (`bigrec_d3_cuatro_datasets.ipynb`, celda 2) | — |
| Hardware (Toys) | AMD Radeon RX 9070 XT (16 GB), ROCm; `torch 2.14.1+rocm7.14`, `transformers 4.51.3`, bf16 | celda 4 |
| Hardware (CDs, Instruments, Games) | Tesla T4 de Colab, fp16 | `bigrec_d3_cuatro_datasets.ipynb`, celda 16 |

`transformers 4.51.3` es la versión de los autores, que advierten que otra versión cambia los resultados.

## Resultados

### Toys

Test completo (6738 filas, 0 títulos fuera del catálogo, 0 repetidos), sección *Métricas* (celda 10), verificado con `calc.py`:

| Modelo | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|
| BIGRec (nuestro) | 0.0770 | 0.1060 | 0.0563 | 0.0657 |
| D3 (nuestro) | 0.0873 | 0.1153 | 0.0649 | 0.0740 |

La celda 10 también imprime HR y NDCG @1, @3 y @20. HR@20 es igual a HR@10 porque se generan solo 10 títulos.

Mejora relativa de D3 sobre BIGRec en %, sección *Comparación con el paper* (celda 15):

| Fuente | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|
| paper, Tabla 1 | 18.4 | 10.2 | 20.1 | 15.8 |
| nuestra | 13.3 | 8.8 | 15.2 | 12.7 |

Efecto de la decodificación en Toys, sección *Efecto del cambio de decodificación* (celda 12). El modelo y los beams son los mismos; solo cambia el orden final.

| Medida | Valor |
|---|---|
| Top-1 distinto entre BIGRec y D3 | 58.44 % de las filas |
| Top-10 distinto como lista | 99.96 % |
| Top-10 distinto como conjunto | 84.86 % |
| Largo medio del top-1 (caracteres) | 74.18 (BIGRec) y 52.71 (D3) |

D3 elige títulos más cortos, como predice su argumento sobre el sesgo hacia títulos largos.

### Los 4 datasets

Sección *2. Métricas y verificación con `calc.py`* (celda 4), *3. Comparación con la Tabla 1 del paper* (celda 6) y *4. Mejora relativa de D3 sobre BIGRec* (celda 8) de `bigrec_d3_cuatro_datasets.ipynb`. CDs, Instruments y Games se evaluaron en la T4 (fp16, lotes de 24). Los 4 tienen 0 títulos fuera del catálogo y 0 repetidos.

| Dataset | Filas | Nuestro D3 (HR@5 / HR@10 / NDCG@5 / NDCG@10) | Paper, Tabla 1 | Mejora sobre nuestro BIGRec, % (paper) |
|---|---|---|---|---|
| CDs | 6157 | 0.1109 / 0.1299 / 0.0904 / 0.0966 | 0.1122 / 0.1272 / 0.0906 / 0.0955 | 35.0 / 26.8 / 36.0 / 32.3 (48.2 / 36.9 / 47.1 / 42.1) |
| Instruments | 8313 | 0.1049 / 0.1235 / 0.0909 / 0.0969 | 0.0984 / 0.1167 / 0.0848 / 0.0907 | 3.4 / 0.3 / 3.6 / 2.3 (4.9 / 0.8 / 5.1 / 3.2) |
| Toys | 6738 | 0.0873 / 0.1153 / 0.0649 / 0.0740 | 0.0830 / 0.1026 / 0.0610 / 0.0674 | 13.3 / 8.8 / 15.2 / 12.7 (18.4 / 10.2 / 20.1 / 15.8) |
| Games | 9397 | 0.0717 / 0.0986 / 0.0499 / 0.0586 | 0.0608 / 0.0860 / 0.0423 / 0.0505 | 24.1 / 11.0 / 20.6 / 14.1 (31.9 / 21.3 / 26.6 / 22.0) |

- La mejora de D3 sigue el mismo orden que en el paper (CDs > Games > Toys > Instruments). En HR@5 es entre un 69 y un 76 % de la del paper en los 4 datasets.
- Comparación pareada con nuestro BIGRec, sección *5. Comparación pareada* (celda 10): McNemar exacto sobre los aciertos y un IC95 (intervalo de confianza al 95 %) bootstrap de la diferencia de NDCG@10. En CDs y Games D3 gana con p < 1e-11 en HR@5 y HR@10. En Toys gana con p = 1.46e-08 en HR@10 (gana 94 filas y pierde 31). En Instruments casi solo reordena: en HR@10 gana 10 filas y pierde 7 (p = 0.629), y NDCG@10 sube 0.0022 (IC95 [+0.0007, +0.0036]).

Efecto de la decodificación, sección *6. Efecto de la decodificación (BIGRec frente a D3)* (celda 12):

| Dataset | Top-1 distinto | Top-10 distinto como conjunto | Largo medio del top-1, BIGRec / D3 |
|---|---|---|---|
| CDs | 73.64 % | 90.22 % | 54.65 / 22.56 |
| Instruments | 63.78 % | 31.14 % | 99.04 / 69.23 |
| Toys | 58.44 % | 84.86 % | 74.18 / 52.71 |
| Games | 63.90 % | 88.63 % | 67.85 / 44.49 |

En CDs, el top-1 más frecuente de D3 es "Greatest Hits", en una fracción 0.1054 de las filas (649 de 6157). Es un título que comparten 54 ítems del catálogo (sección *Título más repetido en el top-1*, celda 14, de [`../diversidad.ipynb`](../diversidad.ipynb)).

Paper, Tabla 1, fila D3 (copiada en el dict `PAPER` del código de la celda 14 de `baseline_d3.ipynb`; su output solo muestra Toys) y fila BIGRec de Toys como referencia:

| Modelo | Dataset | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|
| D3 | Toys_and_Games | 0.0830 | 0.1026 | 0.0610 | 0.0674 |
| D3 | CDs_and_Vinyl | 0.1122 | 0.1272 | 0.0906 | 0.0955 |
| D3 | Video_Games | 0.0608 | 0.0860 | 0.0423 | 0.0505 |
| D3 | Musical_Instruments | 0.0984 | 0.1167 | 0.0848 | 0.0907 |
| BIGRec | Toys_and_Games | 0.0701 | 0.0931 | 0.0508 | 0.0582 |

### T4 (fp16) frente a la GPU local (bf16)

Sección *Efecto de la plataforma y la precisión* (celda 17 de `baseline_d3.ipynb`), con BIGRec en Toys: ΔHR@10 −0.000445 y ΔNDCG@10 +0.000166 (T4 − local), dentro del umbral de 0,003. Mismo top-10 en el 40.47195 % de las filas, mismo conjunto de 10 en el 67.690709 % y mismo top-1 en el 95.369546 %. La T4 es 3.586792 veces más lenta por fila.

## Desviaciones que afectan la lectura de los resultados

- **CDs, Instruments y Games en fp16 en una T4**, no en bf16. En Toys, el cambio movió HR@10 en −0.000445.
- **Una sola corrida determinista**, sin intervalos frente al paper ni varias semillas (el paper reporta una corrida, App. E).
- **Entorno distinto del de los autores** (ROCm 7.14 en una GPU de 16 GB, lotes de 24): puede haber diferencias numéricas.
- **No es D3 completo:** sin TFA y sobre el modelo de BIGRec.
- **Nuestros valores quedan sobre el paper:** D3 lo supera en Toys, Instruments y Games y queda cerca en CDs (−1.1 a +2.1 % según la métrica); nuestro BIGRec lo supera en los 4. La causa no está identificada, así que no se debe leer como mejora del método.
- **Mejora de D3 sobre BIGRec menor que la del paper** en los 4 datasets (ver [Los 4 datasets](#los-4-datasets)).
- **Títulos HTML en CDs:** 87 objetivos de test tienen como título un fragmento de HTML (ver el README de BIGRec). Suman 0.0096 de HR@10 a D3 (0.1299 con esas filas, 0.1203 sin ellas; sección *7. CDs: títulos con HTML en el catálogo*, celda 14).

## Adaptaciones respecto de la fuente

| Cambio | Motivo | Efecto esperado en los resultados |
|---|---|---|
| Se evalúa sobre el modelo de BIGRec en vez de uno entrenado para D3 | Mismo procedimiento de entrenamiento; la diferencia entre BIGRec y D3 queda como efecto puro de la decodificación | Si los autores reentrenaron D3, sus valores pueden diferir por ruido de entrenamiento |
| Sin TFA | LatentR3 omite el ensemble (paper, App. B) y el `evaluate2.sh` publicado ya corre sin mezclar logits | Ninguno respecto de ese script |
| `max_new_tokens` 128 en vez de 64 | Se usa el de BIGRec para que ambas variantes comparen igual | Solo afecta a títulos de más de 64 tokens; no medido para D3 |
| Generación por lotes de 24 con `attention_mask`, con el código de `bigrec_baseline.py` | Cabe en 16 GB; el código de D3 genera con lote 1 | Posibles diferencias numéricas menores por el padding; no medidas |
| Evaluación por partes de 256 filas, retomable | Corridas de unos 29 min en local | Ninguno |

## Costos medidos

Entrenamiento: no aplica (se usa el modelo de BIGRec; ver el README de BIGRec). RAM no medida.

| Etapa | GPU | Memoria GPU (máximo) | Tiempo | Fuente |
|---|---|---|---|---|
| Evaluación D3, Toys (6738 filas, lotes de 24) | RX 9070 XT, bf16 | 9.47 GB (9.466790199279785) | 1756.8 s (1756.827294588089), 0.261 s por fila | `resultados/bigrec/Toys_and_Games/predicciones/d3/registro.json`; `bigrec_d3_cuatro_datasets.ipynb`, celda 16 |
| Evaluación BIGRec, Toys (referencia) | RX 9070 XT, bf16 | 9.54 GB (9.541008949279785) | 1724.18 s (1724.1821973323822), 0.256 s por fila | `.../predicciones/bigrec/registro.json`; ídem |
| Evaluación D3, CDs (6157 filas) | Tesla T4, fp16 | 8.48 GB | 3355.0 s, 0.545 s por fila | `bigrec_d3_cuatro_datasets.ipynb`, celda 16 |
| Evaluación D3, Instruments (8313 filas) | Tesla T4, fp16 | 11.15 GB | 9685.0 s, 1.165 s por fila | ídem |
| Evaluación D3, Games (9397 filas) | Tesla T4, fp16 | 9.25 GB | 7077.0 s, 0.753 s por fila | ídem |

## Problemas conocidos

| Problema | Causa | Solución o estado | Efecto en los resultados |
|---|---|---|---|
| La celda 8 imprime 3 avisos `HIPCachingAllocator ... memory allocation failed with OOM`, entre las partes 4 y 5, 10 y 11, y 25 y 26 de 27 | Falta de memoria libre en la GPU de 16 GB en esos lotes (por ejemplo, 490733568 B libres al pedir 1247805440 B) | El asignador se recupera y la evaluación completa las 27 partes | Ninguno visible: 6738 filas evaluadas y 0 títulos fuera del catálogo; no se comparó con una corrida sin avisos |
| Si se cambia `transformers` de 4.51.3, la celda 4 avisa | Los autores advierten que otra versión cambia los resultados | Usar 4.51.3 | Resultados distintos |
| Faltan `DecodingMatters/` o `repo_latentr3/src/` | Dependencias externas no versionadas | La celda 4 lanza un error con la instrucción de clonado | — |
