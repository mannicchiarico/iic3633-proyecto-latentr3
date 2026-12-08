# Resultados versionados

Archivos de resultados que respaldan las cifras de los README: métricas, predicciones finales, logs de entrenamiento y tiempos. Hay tres orígenes:

- **Copias de `checkpoints/`:** copia exacta (mismo sha256) de lo que escriben los notebooks de BIGRec, D3, Base/COT, LatentR3 y LatentR3-SFT + SigLIP. `checkpoints/` no se versiona porque también contiene los pesos de los modelos (~3 GB); la estructura de carpetas es la misma. Si se vuelve a correr un experimento, hay que copiar sus archivos de nuevo.
- **Importados de Colab:** se copian con `python colab/importar_resultados.py <zip>`, que solo acepta los archivos de `colab/lista_blanca.py` y verifica el sha256 de cada uno contra el manifiesto del zip.
- **Escritos aquí directamente:** `diversidad/` y `significancia/`, y, de LatentR3, los `analisis_pareado.json` y `diagnostico_ruido.json`.

| Ruta | Contenido | Lo genera |
|---|---|---|
| `bigrec/<categoría>/entrenamiento.json` | Log del SFT de BIGRec: pérdida por época, tiempos, memoria y configuración | `notebooks/bigrec/baseline_bigrec.ipynb` |
| `bigrec/Toys_and_Games/predicciones/{bigrec,d3}/` | `final_result.json` (top-10 por fila de test, entrada de `repo_latentr3/src/utils/calc.py`) y `registro.json` (tiempo, filas y memoria de la evaluación) | `notebooks/bigrec/baseline_bigrec.ipynb`, `notebooks/d3/baseline_d3.ipynb` |
| `bigrec/{Video_Games,Musical_Instruments,CDs_and_Vinyl}/predicciones/{bigrec,d3}/` | Lo mismo para la evaluación de BIGRec y D3 en Colab (T4, fp16; el `registro.json` trae `dtype` y la GPU de cada sesión) | `colab/evaluar_bigrec_t4.ipynb` |
| `bigrec/Toys_and_Games/predicciones/bigrec_t4/` y `colab/evaluaciones/validacion_t4.json` | Validación de la GPU de Colab: BIGRec de Toys evaluado en la T4 frente a la corrida local | `colab/evaluar_bigrec_t4.ipynb` |
| `colab/{evaluaciones,multimodal}/gpu_log.csv` y `etapas.json` | Uso de la GPU cada 60 s y duración y pico de memoria de cada etapa en Colab | `colab/monitor.py` |
| `base_cot/<categoría>/predicciones/{base,cot_256}/` | `final_result.json` y `registro.json` de Base y COT (4 categorías) | `notebooks/base_cot/base_cot.ipynb` |
| `base_cot/comparacion_cot_base.json` | COT frente a Base fila a fila | `notebooks/base_cot/base_cot.ipynb` |
| `latentr3/{Toys_and_Games,CDs_and_Vinyl}/sft/` | `entrenamiento.json` del SFT y `predicciones/test/` (only SFT) | `notebooks/latentr3/latentr3.ipynb` |
| `latentr3/{Toys_and_Games,CDs_and_Vinyl}/rl_1e-5/` | `entrenamiento.json` del RL, `predicciones/test/` (BIGRec + LatentR3) y `predicciones/test_d3/` (D3 + LatentR3) | `notebooks/latentr3/latentr3.ipynb` |
| `latentr3/Toys_and_Games/rl_5e-5/entrenamiento.json` | Log de la segunda corrida del RL en Toys, con lr 5e-5, que colapsó | `notebooks/latentr3/latentr3.ipynb` |
| `latentr3/Toys_and_Games/diagnostico_ruido.json` | Diagnóstico del RL en Toys | `notebooks/latentr3/latentr3.ipynb` |
| `latentr3/<categoría>/analisis_pareado.json` | Comparación pareada (McNemar exacto y bootstrap de NDCG) entre BIGRec, D3 y las variantes de LatentR3 que existen en cada categoría. En CDs, `analisis_pareado_sin_rl.json` es la versión anterior al RL | `notebooks/latentr3/analisis_pareado.py` |
| `latentr3/Toys_and_Games/rl_variantes/` | Exploración del RL (desviaciones del paper): `barrido_sigma.json`, `resumen_valid.json` (recompensa en valid de la variante B, de la escalera y del control), `resumen_test.json` (métricas en test de la escalera, el only SFT y el RL de texto) y, por variante (`B_grupo`, `F_score`, `E_grupo_centrada`, `A_sigma`), `monitor.json`, `configuracion.json` y `entrenamiento.json`; F, E y A además `predicciones/test/` y `comparacion_test.json`; el control (`control_sft_latentratt/`), solo `entrenamiento.json` | `notebooks/latentr3/rl_variantes.ipynb` (código en `rl_variantes.py`) |
| `latentr3/_tiempo/*.json`, `latentr3/_tiempo_rl/tiempos.json` | Prueba de tiempo y memoria de LatentR3 en Toys (SFT, generación y RL) | Funciones de medición de una versión anterior de `notebooks/latentr3/latentr3.py` (p. ej. `_tiempo_sft`, citada en el traceback de `_tiempo/tiempos.json`), que ya no están en el archivo |
| `multimodal/cobertura/` | Cobertura de imágenes por dataset (CSV por ítem y `resumen.json`) | `notebooks/multimodal/multimodal.ipynb` (Colab) |
| `multimodal/Toys_and_Games/` (`manifiesto_imagenes.csv`, `manifiesto_embeddings.json`, `sasrec_mm.json`, `sasrec_mm/`) | Manifiestos de imágenes y embeddings SigLIP, y resultados de SASRec + SigLIP (una combinación por archivo en `sasrec_mm/`; la mejor de cada variante en `sasrec_mm.json`) | `notebooks/multimodal/multimodal.ipynb` (Colab) |
| `multimodal/Toys_and_Games/latentr3_mm/` | LatentR3-SFT + SigLIP: `entrenamiento.json`, `predicciones/{test,test_sin_imagenes,test_d3}/`, `analisis.json` y `analisis_d3.json` (D3 + SFT + SigLIP y diagnóstico del proyector) | `notebooks/multimodal/latentr3_mm.ipynb` |
| `multimodal/Toys_and_Games/latentr3_mm_alineado/` | SFT con el proyector alineado antes del SFT: logs de la alineación y del SFT, pruebas de lectura de la imagen en `valid` (`c1_sft.json`, `c3_valid.json`, `c3b_valid_*.json`, `c5_valid.json`, `alineacion_valid.csv`), `predicciones/{test,test_sin_imagenes}/` y `analisis.json` | `notebooks/multimodal/latentr3_mm_alineado.ipynb` |
| `diversidad/llm.json` | Diversidad y sesgo de popularidad de los top-5 y top-10 de los LLM (cobertura, Gini, entropía, popularidad media, cola larga, top-1) | `notebooks/diversidad.ipynb` (código en `notebooks/diversidad.py`) |
| `diversidad/latentr3_rl_cds.json` | Lo mismo para BIGRec + LatentR3 y D3 + LatentR3 (con RL) en CDs, que faltan en `llm.json` | `notebooks/diversidad_rl_cds.ipynb` |
| `diversidad/llm_completo.json` | Lo mismo con COT de CDs, Instruments y Games y el SFT con el proyector alineado (sin el RL de CDs) | `notebooks/significancia.ipynb` |
| `diversidad/tradicionales/`, `diversidad/tradicionales.json` | Top-10 por título de las 24 configuraciones tradicionales reentrenadas y de MostPop y Random (`final_result.json` y `registro.json` por dataset y modelo), y su diversidad | `notebooks/diversidad_tradicionales.ipynb` |
| `significancia/{comparaciones_multiples,intervalos,diversidad_pareada}.json` | Corrección de Holm, Benjamini–Hochberg y Benjamini–Yekutieli sobre las 55 pruebas McNemar, IC95 bootstrap por filas frente al paper y diversidad pareada (aleatorización) | Versión vigente: última sección de `notebooks/diversidad_tradicionales.ipynb`; la primera versión, `notebooks/significancia.ipynb` |

No se incluyen los pesos (`modelo/`), los estados del entrenador (`trainer*/`) ni las partes intermedias (`parte_*.json`), que se pueden volver a generar. Tampoco las imágenes ni los embeddings (`siglip.npz`); sus manifiestos traen el sha256.
