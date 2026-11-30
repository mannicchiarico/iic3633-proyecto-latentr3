# Resultados versionados

Copia exacta (mismo sha256) de los archivos de resultados que los notebooks escriben en `checkpoints/`, que no se versiona porque también contiene los pesos de los modelos (~3 GB). La estructura de carpetas es la misma que en `checkpoints/`. Los archivos se copiaron el 2026-11-06; si se vuelve a correr un experimento, hay que copiarlos de nuevo.

| Ruta | Contenido | Lo genera |
|---|---|---|
| `bigrec/<categoría>/entrenamiento.json` | Log del SFT de BIGRec: pérdida por época, tiempos, memoria y configuración (Toys copiado el 2026-11-06; Games, Instruments y CDs el 2026-11-28) | `notebooks/bigrec/baseline_bigrec.ipynb` |
| `bigrec/Toys_and_Games/predicciones/{bigrec,d3}/registro.json` | Tiempo, filas y memoria de la evaluación | `notebooks/bigrec/baseline_bigrec.ipynb`, `notebooks/d3/baseline_d3.ipynb` |
| `bigrec/Toys_and_Games/predicciones/{bigrec,d3}/final_result.json` | Top-10 por fila de test (entrada de `repo_latentr3/src/utils/calc.py`) | Los mismos |
| `base_cot/<categoría>/predicciones/{base,cot_256}/registro.json` y `final_result.json` | Lo mismo para Base y COT (4 categorías); `base_cot/comparacion_cot_base.json`: COT frente a Base fila a fila | `notebooks/base_cot/base_cot.ipynb` |
| `bigrec/{Video_Games,Musical_Instruments,CDs_and_Vinyl}/predicciones/{bigrec,d3}/registro.json` y `final_result.json` | Evaluación de BIGRec y D3 en Colab (T4, fp16; el `registro.json` trae `dtype` y la GPU de cada sesión). Importada el 2026-11-28 | `colab/evaluar_bigrec_t4.ipynb` |
| `bigrec/Toys_and_Games/predicciones/bigrec_t4/` y `colab/evaluaciones/validacion_t4.json` | Validación de la GPU de Colab: BIGRec Toys evaluado en la T4 frente a la corrida local | `colab/evaluar_bigrec_t4.ipynb` |
| `multimodal/cobertura/`, `multimodal/Toys_and_Games/` | Cobertura de imágenes (4 datasets), manifiestos de imágenes y embeddings, y resultados de SASRec + SigLIP | `notebooks/multimodal/multimodal.ipynb` |
| `multimodal/Toys_and_Games/latentr3_mm/` | LatentR3-SFT + SigLIP: `entrenamiento.json`, `predicciones/{test,test_sin_imagenes,test_d3}/`, `analisis.json` y `analisis_d3.json` (D3 + SFT + SigLIP y diagnóstico del proyector) | `notebooks/multimodal/latentr3_mm.ipynb` |
| `colab/{evaluaciones,multimodal}/gpu_log.csv`, `etapas.json` | Uso de la GPU cada 60 s y duración y pico de memoria de cada etapa en Colab | `colab/monitor.py` |
| `diversidad/llm.json` | Diversidad y sesgo de popularidad de los top-10 de los LLM (cobertura, Gini, entropía, popularidad media, cola larga, top-1) | `notebooks/diversidad.ipynb` (código en `notebooks/diversidad.py`) |
| `latentr3/<categoría>/analisis_pareado.json` | Comparación pareada (McNemar exacto y bootstrap de NDCG) entre BIGRec, D3 y las variantes de LatentR3; CDs, Instruments y Games desde el 2026-11-28; CDs con el RL desde el 2026-11-30 (el anterior, sin RL, en `latentr3/CDs_and_Vinyl/analisis_pareado_sin_rl.json`) | `notebooks/latentr3/analisis_pareado.py` |
| `latentr3/{Toys_and_Games,CDs_and_Vinyl}/{sft,rl_1e-5}/` | LatentR3: `entrenamiento.json` del SFT y del RL, y `predicciones/test/` (only SFT y LatentR3) y `rl_1e-5/predicciones/test_d3/` (D3 + LatentR3) con `final_result.json` y `registro.json`. Toys desde el 2026-11-26; CDs, el SFT desde el 2026-11-28 y el RL desde el 2026-11-30 | `notebooks/latentr3/latentr3.ipynb` |
| `latentr3/Toys_and_Games/rl_variantes/` | Exploración del RL (desviaciones del paper): `barrido_sigma.json`, `resumen_valid.json` (recompensa en valid de B, de la escalera y del control), `resumen_test.json` (métricas en test de la escalera, el only SFT y el RL de texto) y, por variante (`B_grupo`, `F_score`, `E_grupo_centrada`, `A_sigma`), `monitor.json`, `configuracion.json` y `entrenamiento.json`; F, E y A además `predicciones/test/` y `comparacion_test.json`; el control (`control_sft_latentratt/`), solo `entrenamiento.json` | `notebooks/latentr3/rl_variantes.ipynb` (código en `rl_variantes.py`) |
| `latentr3/_tiempo/*.json`, `latentr3/_tiempo_rl/tiempos.json` | Prueba de tiempo y memoria de LatentR3 en Toys (SFT, generación y RL) | Funciones de medición de una versión anterior de `notebooks/latentr3/latentr3.py` (p. ej. `_tiempo_sft`, citada en el traceback de `_tiempo/tiempos.json`), que ya no están en el archivo |

No se incluyen los pesos (`modelo/`), los estados del entrenador (`trainer*/`) ni las partes intermedias (`parte_*.json`), que se pueden volver a generar. Tampoco las imágenes ni los embeddings (`siglip.npz`); sus manifiestos traen el sha256.

Lo que viene de Colab se copia con `python colab/importar_resultados.py <zip>`, que solo acepta los archivos de `colab/lista_blanca.py` y verifica el sha256 de cada uno contra el manifiesto del zip.
