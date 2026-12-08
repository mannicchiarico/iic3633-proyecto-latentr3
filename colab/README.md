# Colab: tareas que corren en la GPU gratuita

Dos tareas del proyecto corren en Colab gratis, con una GPU T4, sin ocupar la GPU local. Las dos ya se corrieron y sus resultados están en `resultados/`. Las copias versionadas de los notebooks no guardan los outputs de Colab (ver el [README de `notebooks/`](../notebooks/README.md), sección *Celdas sin output*).

| Tarea | Qué hace | Notebook | Nombre en `preparar.py` |
|---|---|---|---|
| Evaluación de BIGRec y D3 en Colab | Evalúa BIGRec y D3 en Video_Games, Musical_Instruments y CDs_and_Vinyl con los modelos de BIGRec entrenados en local | [`evaluar_bigrec_t4.ipynb`](evaluar_bigrec_t4.ipynb) | `evaluaciones` |
| Parte multimodal en Colab | Cobertura de imágenes de los 4 datasets, embeddings SigLIP de Toys y el baseline SASRec + SigLIP | [`notebooks/multimodal/multimodal.ipynb`](../notebooks/multimodal/multimodal.ipynb) | `multimodal` |

No hace falta instalar nada ni clonar el repositorio en el computador propio: la primera celda del notebook lo hace en Colab. Lo que importa queda en Google Drive, en `Mi unidad/IIC3633/`, así que un corte de Colab no borra lo ya terminado.

## Antes de empezar (una vez)

1. Abrir el notebook desde GitHub. En Colab: **Archivo > Abrir cuaderno > GitHub**, pegar `https://github.com/mannicchiarico/iic3633-proyecto-latentr3` y elegir el notebook de la tarea. Abrirlo siempre desde ahí, no desde una copia vieja.
2. **Solo para la evaluación de BIGRec y D3:** los modelos están en una carpeta de Drive compartida, `bigrec_compartido`, con una subcarpeta por dataset (`Toys_and_Games`, `Video_Games`, `Musical_Instruments`, `CDs_and_Vinyl`), cada una con `modelo/` y `entrenamiento.json`. En Drive, en **Compartido conmigo**, clic derecho en `bigrec_compartido` > **Organizar > Agregar acceso directo**, dentro de `Mi unidad/IIC3633/checkpoints/`. Después, renombrar el acceso directo a `bigrec`. El notebook espera `Mi unidad/IIC3633/checkpoints/bigrec/Video_Games/modelo/`, etc.
   - *Supuesto:* Colab ve los accesos directos como carpetas normales. Si la tabla de estado del notebook dice `modelo listo: False` para un modelo que ya está subido, copiar esa subcarpeta a `Mi unidad/IIC3633/checkpoints/bigrec/<dataset>/`, de a un dataset a la vez (cada modelo pesa 3,1 GB y Drive gratis tiene 15 GB).

## En cada sesión

1. **Entorno de ejecución > Cambiar tipo de entorno de ejecución > T4 GPU.** Colab puede asignar otra máquina al reconectar, así que hay que revisarlo en cada sesión. Si no hay GPU disponible, probar más tarde: **no correr en CPU**. La evaluación de BIGRec y D3 se detiene sola si no hay GPU. La cobertura y la descarga de imágenes sí pueden correr sin GPU (ver más abajo).
2. **Entorno de ejecución > Ejecutar todas.** La primera celda clona el repositorio en el commit fijado, instala las versiones correctas, monta Drive (hay que aceptar el permiso) y revisa la GPU. Debe imprimir una línea como `[preparación] GPU Tesla T4 | 14.7 GiB | capacidad [7, 5] | ...`.
3. Dejar la pestaña abierta y el computador sin suspenderse. *Supuesto:* Colab gratis corta las sesiones inactivas y limita las horas de GPU por día, en una cantidad que varía.
4. **Si se corta:** volver a abrir el notebook y repetir los pasos 1 y 2. Todo se retoma solo: las evaluaciones por partes de 256 filas, la cobertura y la descarga por ítem, y SASRec por combinación.
5. **Al terminar la sesión:** correr la última celda (**Exportar**). Descarga un zip y deja una copia en `Mi unidad/IIC3633/export/`. Ese zip se importa en local (ver [Pasos en local](#pasos-en-local)). Después, vaciar la papelera de Drive: lo borrado sigue ocupando espacio.

No modificar el código ni los parámetros, salvo los que indica esta guía. Si algo falla, exportar y guardar el mensaje de error.

## Evaluación de BIGRec y D3 en Colab

Con cada modelo de BIGRec, el notebook genera el top-10 de todas las filas de `test` con BIGRec (`length_penalty` 1,0) y con D3 (`length_penalty` 0,0). Usa las funciones de `notebooks/bigrec/bigrec_baseline.py` con los hiperparámetros de siempre: 10 beams restringidos al catálogo, lotes de 24 y `max_new_tokens` 128. La T4 no tiene bf16 en hardware, así que evalúa en **fp16** (ver [Desviaciones](#desviaciones-que-afectan-la-lectura-de-los-resultados)).

| Sección (celda) | Qué hace |
|---|---|
| Celdas 1–3, tras la introducción | Prepara la sesión, fija los parámetros (`DATASETS`, `UMBRAL` = 0.003, `CONTINUAR_SIN_VALIDAR` = `False`) y muestra la tabla de estado de cada dataset |
| *Validación de la GPU con BIGRec Toys* (celda 5) | Evalúa BIGRec Toys en la T4 y lo compara con la corrida local en bf16. Se detiene si HR@10 o NDCG@10 difieren en más de `UMBRAL` |
| *Evaluación de BIGRec y D3* (celda 7) | BIGRec y D3 en Games, Instruments y CDs; salta los datasets sin modelo en Drive |
| *Métricas* (celda 9) | HR y NDCG @5 y @10 por título, verificados con `calc.py` de los autores, junto a la Tabla 1 del paper |
| *Exportar* (celda 11) | Arma el zip con los resultados permitidos |

Sesiones y duración medida en la T4 (`registro.json` de cada evaluación):

| Sesión | Qué corre | Filas de `test` | Duración |
|---|---|---|---|
| 1 | Validación: BIGRec Toys | 6738 | 6184 s (0,918 s por fila, 3,6 veces la GPU local) |
| 2 | Video_Games: BIGRec y D3 | 9397 | 7350 + 7077 s (4,0 h) |
| 3 | Musical_Instruments: BIGRec y D3 | 8313 | 9688 + 9685 s (5,4 h) |
| 4 | CDs_and_Vinyl: BIGRec y D3 | 6157 | 3477 + 3355 s (1,9 h) |

Memoria máxima de GPU: 9,40 GB (Toys), 9,25 GB (Games), 11,15 GB (Instruments) y 8,48 GB (CDs).

Qué revisar:

- La celda de validación imprime `'ok': True`. Si dice `False`, el notebook se detiene: correr **Exportar**. Solo se sigue con Games, Instruments y CDs con `CONTINUAR_SIN_VALIDAR = True`.
- En la tabla de métricas, la columna `fuera del catálogo` es 0 y la celda termina sin error (falla si las métricas no coinciden con `calc.py`).
- `Mi unidad/IIC3633/colab/evaluaciones/gpu_log.csv` (una línea por minuto). En las corridas guardadas, durante la evaluación la utilización estuvo casi siempre entre 89 y 100 % y `memory.used` entre unos 10.400 y 14.000 MiB (percentiles 10 y 90). Si la utilización queda bajo 20 % por más de 10 minutos, o la memoria baja a casi 0, revisar que la celda siga avanzando (imprime `parte k/n`). Si está detenida, reiniciar la sesión y volver a correr todo.

Qué produce (en Drive, y en local tras importar el zip):

- `resultados/bigrec/<dataset>/predicciones/{bigrec,d3}/`: `final_result.json` y `registro.json` (filas, segundos, memoria, `dtype` y GPU de cada sesión) de Games, Instruments y CDs.
- `resultados/bigrec/Toys_and_Games/predicciones/bigrec_t4/`: la validación en la T4, sin tocar las predicciones locales.
- `resultados/colab/evaluaciones/`: `validacion_t4.json`, `etapas.json` (duración, estado y pico de memoria de cada etapa) y `gpu_log.csv`.

Validación guardada (`validacion_t4.json`): `ok` = `true`. Diferencias T4 − local: HR@5 +0.000297, HR@10 −0.000445, NDCG@5 +0.000405, NDCG@10 +0.000166. Top-10 idéntico en el 40,47 % de las filas y top-1 en el 95,37 %.

Las métricas de los 4 datasets, la comparación con la Tabla 1 y los tiempos están en [`notebooks/d3/bigrec_d3_cuatro_datasets.ipynb`](../notebooks/d3/bigrec_d3_cuatro_datasets.ipynb) (secciones *3. Comparación con la Tabla 1 del paper*, celda 6, y *8. Evaluación en la T4: tiempos y validación*, celda 16). La comparación de la validación con más detalle está en [`notebooks/d3/baseline_d3.ipynb`](../notebooks/d3/baseline_d3.ipynb), sección *Efecto de la plataforma y la precisión: BIGRec Toys en la T4 (fp16) frente a la GPU local (bf16)* (celda 17).

## Parte multimodal en Colab

El notebook [`notebooks/multimodal/multimodal.ipynb`](../notebooks/multimodal/multimodal.ipynb):

1. Revisa qué ítems de los 4 datasets tienen imagen y si el enlace sigue funcionando.
2. Descarga las imágenes de Toys.
3. Calcula sus embeddings con SigLIP (`google/siglip-so400m-patch14-384`).
4. Entrena SASRec con esos embeddings y lo compara con SASRec sin imágenes: 28 combinaciones (3 variantes con la grilla de 9, más SASRec solo con id en la combinación ganadora local, entrenado de nuevo en la misma GPU).

| Sesión | Parámetro | Qué corre | Duración |
|---|---|---|---|
| 1 | `PRUEBA = True` (como viene) | Todo con 100 ítems y 1 combinación de 2 épocas, para detectar errores | Estimada en 15–30 min (incluye bajar SigLIP, ~3,5 GB) |
| 2 | `PRUEBA = False` | Cobertura de los 4 datasets (~22.500 ítems) y descarga de Toys (~5.700 imágenes) | Estimada en 20–60 min. Puede correr **sin GPU** (entorno "CPU") para ahorrar cuota. Si el notebook se detiene en los embeddings por falta de GPU, se sigue en la sesión 3 |
| 3 | `PRUEBA = False`, con T4 | Embeddings y SASRec + SigLIP | Medida: embeddings 1450,2 s y SASRec + SigLIP 7429,5 s (`etapas.json`) |

Qué revisar:

- La tabla de cobertura. `url_responde_imagen` dice cuántas URLs siguen vivas **en la fecha de la revisión**. Por eso la cobertura no se vuelve a correr: al retomar, conserva lo ya revisado.
- La descarga: `fallidas` incluye enlaces caídos y archivos que no son una imagen.
- El manifiesto de embeddings: `items_con_imagen` cercano a las imágenes descargadas.
- La tabla final de SASRec: una fila por variante, más la referencia local.
- `gpu_log.csv` en `Mi unidad/IIC3633/colab/multimodal/`: en la cobertura y la descarga la GPU no se usa (0 % es lo esperable). En SASRec el modelo es chico y una utilización baja o media es normal (supuesto).

Qué produce, en `resultados/multimodal/` tras importar:

- `cobertura/`: un CSV por dataset y `resumen.json`. Ítems con URL de imagen que responde: CDs 2991 de 5841 (51,2 %), Instruments 3926 de 5030 (78,1 %), Toys 5698 de 6299 (90,5 %) y Games 4781 de 5308 (90,1 %); ninguna URL caída.
- `Toys_and_Games/`: `manifiesto_imagenes.csv`, `manifiesto_embeddings.json`, `sasrec_mm.json` y `sasrec_mm/`. Los embeddings (`siglip.npz`) no se versionan.
- `resultados/colab/multimodal/`: `etapas.json` y `gpu_log.csv`.

Resultados y análisis: [README de `notebooks/multimodal/`](../notebooks/multimodal/README.md).

## Pasos en local

- **Fijar la versión:** `COMMIT`, en la primera celda de cada notebook, es el commit que se clona en Colab. Con `'PENDIENTE'`, el notebook se detiene.
- **Subir los modelos de BIGRec:** salen del SFT local de [`notebooks/bigrec/baseline_bigrec.ipynb`](../notebooks/bigrec/baseline_bigrec.ipynb). En Drive (desde drive.google.com, "Subir carpeta"), `bigrec_compartido/<dataset>/` lleva `checkpoints/bigrec/<dataset>/modelo/` y `entrenamiento.json`. La carpeta se comparte como Editor con quien corre la evaluación. Los modelos ocupan el cupo de Drive de quien los sube (3,1 GB cada uno); las predicciones, el de quien evalúa.
- **Importar los resultados:** desde la raíz del repositorio, `python colab/importar_resultados.py <zip>` (con `--seco` solo verifica). Rechaza cualquier archivo fuera de la lista blanca ([`lista_blanca.py`](lista_blanca.py)) o con un sha256 distinto del del manifiesto, no pisa archivos distintos sin `--sobrescribir` y corre `calc.py` sobre cada `final_result.json`.
- **Qué entra a `resultados/`:** las predicciones y los `registro.json` de BIGRec y D3 (Games, Instruments, CDs y `bigrec_t4` de Toys), la validación, la cobertura, los manifiestos de imágenes y embeddings, los resultados de SASRec + SigLIP, `gpu_log.csv` y `etapas.json`. Nunca pesos, imágenes, embeddings ni partes intermedias.

## Desviaciones que afectan la lectura de los resultados

- **fp16 en vez de bf16** en la evaluación de BIGRec y D3 de Games, Instruments y CDs: la T4 no tiene bf16 en hardware. En Toys, la validación da diferencias de menos de 0.0005 en HR y NDCG @5 y @10, pero solo el 40,47 % de las filas con el mismo top-10.
- **Entrenamiento y evaluación en GPU distintas** dentro de un mismo dataset: el SFT de BIGRec corrió en la RX 9070 XT (bf16) y la evaluación en la T4.
- **Sin verificación del modelo por hash en Colab:** `modelo_listo` solo comprueba que `config.json` y los `.safetensors` se puedan leer.

## Archivos de esta carpeta

| Archivo | Qué es |
|---|---|
| `evaluar_bigrec_t4.ipynb` | Notebook de la evaluación de BIGRec y D3 |
| `preparar.py` | Preparación de la sesión (la llama la primera celda de los notebooks; se puede repetir) |
| `monitor.py` | Registro de `nvidia-smi` cada 60 s y de cada etapa (duración, estado, pico de memoria) en Drive |
| `exportar.py`, `lista_blanca.py` | Zip con los resultados permitidos y su manifiesto sha256 |
| `importar_resultados.py` | Importación local a `resultados/`, con verificación |
