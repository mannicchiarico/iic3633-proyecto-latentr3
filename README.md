# iic3633-proyecto-latentr3

Replicación de [LatentR3](https://github.com/xuwenxinedu/R3) (*Reinforced Latent Reasoning*) para recomendación secuencial, con sus baselines. Usa cuatro categorías de Amazon Reviews 2018: `CDs_and_Vinyl`, `Musical_Instruments`, `Toys_and_Games` y `Video_Games`.

El repositorio reúne los notebooks, el código de los autores, el código adaptado y los resultados del proyecto semestral del curso de Sistemas Recomendadores.

## Estado

| Modelo     | Estado                                                                                                                                                                                                                                                                                                                           | README                                                          |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| GRU4Rec    | Corrido en los 4 datasets; falta la variante CE todas las posiciones                                                                                                                                                                                                                                                             | [notebooks/gru4rec/README.md](notebooks/gru4rec/README.md)       |
| SASRec     | Corrido en los 4 datasets                                                                                                                                                                                                                                                                                                        | [notebooks/sasrec/README.md](notebooks/sasrec/README.md)         |
| Caser      | Corrido en los 4 datasets                                                                                                                                                                                                                                                                                                        | [notebooks/caser/README.md](notebooks/caser/README.md)           |
| BIGRec     | Corrido en los 4 datasets: SFT en local; Games, Instruments y CDs evaluados en una T4 de Colab (fp16)                                                                                                                                                                                                                            | [notebooks/bigrec/README.md](notebooks/bigrec/README.md)         |
| D3         | Corrido en los 4 datasets sobre el modelo de BIGRec; Games, Instruments y CDs evaluados en una T4 de Colab (fp16)                                                                                                                                                                                                                | [notebooks/d3/README.md](notebooks/d3/README.md)                 |
| Base       | Corrido en los 4 datasets                                                                                                                                                                                                                                                                                                        | [notebooks/base_cot/README.md](notebooks/base_cot/README.md)     |
| COT        | Corrido en los 4 datasets; no mejora sobre Base. En Instruments y Games, parte de los títulos se generó con lotes de 6 en vez de 12 por falta de memoria                                                                                                                                                                       | [notebooks/base_cot/README.md](notebooks/base_cot/README.md)     |
| LatentR3   | Toys y CDs: SFT y RL completos; en ninguno de los dos el RL mejora sobre el SFT. Games e Instruments quedan fuera de alcance. Ninguna variante de la exploración del RL en Toys (desviaciones del paper) mejora sobre el SFT                                                                                                    | [notebooks/latentr3/README.md](notebooks/latentr3/README.md)     |
| Multimodal | Cobertura de imágenes en los 4 datasets; embeddings SigLIP, SASRec + SigLIP y LatentR3-SFT + SigLIP en Toys. El LatentR3-SFT + SigLIP no usa las imágenes. Con el proyector alineado antes del SFT, las pruebas en `valid` están corridas y las evaluaciones en test están pendientes (en curso). RL multimodal sin correr | [notebooks/multimodal/README.md](notebooks/multimodal/README.md) |

- Las tareas que corren en Colab gratis (evaluación de BIGRec y D3, y la parte multimodal) están en [colab/README.md](colab/README.md).
- El protocolo común de los baselines tradicionales está en [notebooks/README.md](notebooks/README.md).
- Qué hay en `resultados/` está en [resultados/README.md](resultados/README.md).

## Estructura

```plaintext
.
├── colab/           Notebooks y scripts para Colab gratis (evaluación de BIGRec y D3; exportar e importar resultados)
├── docs/
│   ├── 12149_Reinforced_Latent_Reason.pdf   Paper de LatentR3
│   └── context/                    Notas de contexto del paper y de la replicación (fuente de las cifras del informe)
├── informe/
│   ├── paper/                      Paper final en formato ACM (main.tex, refs.bib); README con cómo compilarlo y de dónde sale cada cifra
│   ├── paper_icml/                 El mismo paper en formato ICML 2025 (main.tex, refs.bib y los archivos de estilo), más condensado
│   ├── poster.tex, poster_tablas.tex   Póster y sus tablas
│   └── figuras/                    Figuras del póster y del paper (las genera notebooks/poster.ipynb)
├── notebooks/
│   ├── README.md                   Índice de baselines y protocolo común
│   ├── baseline_comun.py           Datos, métricas y semillas comunes a los baselines
│   ├── datos.ipynb                 Descarga y preprocesamiento de los datos
│   ├── modelos_exploracion.ipynb   Análisis exploratorio (Random, MostPop, LastItem)
│   ├── diversidad.ipynb, diversidad.py   Diversidad y sesgo de popularidad de los LLM
│   ├── diversidad_rl_cds.ipynb     Diversidad del RL de LatentR3 en CDs (faltaba en diversidad.ipynb)
│   ├── diversidad_tradicionales.ipynb, significancia.ipynb   Diversidad de los tradicionales y pruebas de significancia
│   ├── poster.ipynb                Figuras del póster y del paper
│   ├── gru4rec/, sasrec/, caser/, bigrec/, d3/   Un baseline por carpeta: notebook, .py y README
│   ├── base_cot/                   Baselines Base y COT (Qwen2.5-1.5B sin ajustar)
│   ├── multimodal/                 Imágenes, embeddings SigLIP, SASRec + SigLIP y LatentR3-SFT + SigLIP
│   └── latentr3/                   LatentR3 completo (SFT + LR-GRPO) en 1 GPU de 16 GB y exploración del RL
│       └── autores/                Copia parcheada del código de los autores
├── resultados/      Copias versionadas de los JSON de métricas, tiempos y predicciones finales
├── checkpoints/     Local, no versionada: pesos y salidas completas
├── raw/             No versionada: archivos .json.gz de Amazon 2018 (los genera datos.ipynb)
├── repo_latentr3/   Código original de los autores de LatentR3
│   ├── data/        Datos procesados: info/ (título → item_id), train/, valid/, test/
│   ├── scripts/     Scripts de entrenamiento y evaluación (SFT y GRPO)
│   ├── src/         Código del modelo
│   └── environment.yaml
└── GRU4Rec_PyTorch_Official/, SASRec.pytorch/, caser_pytorch/, DecodingMatters/
                     Fuentes externas: no versionadas, se clonan (ver abajo)
```

## Fuentes externas

Se clonan en la raíz del repositorio y no se versionan. Los notebooks comprueban el sha256 de los archivos que cargan de ellas.

| Carpeta                      | Repo                                                | Commit                                       | Usada por                             |
| ---------------------------- | --------------------------------------------------- | -------------------------------------------- | ------------------------------------- |
| `GRU4Rec_PyTorch_Official` | https://github.com/hidasib/GRU4Rec_PyTorch_Official | `d1fc31105577665d2f105de1c8d9a38d223a9a22` | gru4rec                               |
| `SASRec.pytorch`           | https://github.com/pmixer/SASRec.pytorch            | `9f6a02b86a95e616fe815a0edc92dafa9911773d` | sasrec, multimodal                    |
| `caser_pytorch`            | https://github.com/graytowne/caser_pytorch          | `c4e10e4c12f0fce8a0cba12008b3aff5d07a26d1` | caser                                 |
| `DecodingMatters`          | https://github.com/SAI990323/DecodingMatters        | `585c8427dd327a33155b5566f32bc22e21b5236c` | bigrec, d3, base_cot, latentr3, colab |

```bash
git clone https://github.com/hidasib/GRU4Rec_PyTorch_Official
git -C GRU4Rec_PyTorch_Official checkout d1fc31105577665d2f105de1c8d9a38d223a9a22
git clone https://github.com/pmixer/SASRec.pytorch
git -C SASRec.pytorch checkout 9f6a02b86a95e616fe815a0edc92dafa9911773d
git clone https://github.com/graytowne/caser_pytorch
git -C caser_pytorch checkout c4e10e4c12f0fce8a0cba12008b3aff5d07a26d1
git clone https://github.com/SAI990323/DecodingMatters
git -C DecodingMatters checkout 585c8427dd327a33155b5566f32bc22e21b5236c
```

## Requisitos

Python 3.12 y las librerías de `requirements.txt`. `torch` no está en ese archivo: se instala aparte, desde el índice que corresponde a la GPU (ROCm, CUDA o CPU).

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch    # o con el índice ROCm/CUDA de abajo
pip install -r requirements.txt
```

### Entorno con GPU (AMD o NVIDIA)

El código usa la API `torch.cuda`, que PyTorch mantiene igual en NVIDIA (CUDA) y en AMD (ROCm). Solo cambia el índice desde el que se instala `torch`:

```bash
# AMD Radeon (ROCm)
python3 -m venv .venv-rocm
source .venv-rocm/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.14

# NVIDIA (CUDA): usar el índice cuXXX que indique https://pytorch.org/get-started/locally/
python3 -m venv .venv-cuda
source .venv-cuda/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX

# Ambos
pip install -r requirements.txt
```

- `transformers`, `trl` y `accelerate` van en las versiones del `environment.yaml` de los autores.
- No se instalan `flash-attn`, `vllm`, `xformers` ni `bitsandbytes`: el código no las usa con Qwen.
- Los wheels de PyTorch incluyen el runtime de ROCm o CUDA; no hace falta instalarlo en el sistema.

Para verificar que se detecta la GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
```

Probado con una AMD Radeon RX 9070 XT (gfx1201, 16 GB) en Ubuntu 24.04, donde muestra `2.14.1+rocm7.14 AMD Radeon RX 9070 XT`.

- **NVIDIA:** el entrenamiento usa bf16, que requiere una GPU Ampere o posterior (RTX 30xx, RTX 40xx, A100, etc.). Una T4 o una RTX 20xx no sirve sin cambiar a fp16. Para ser más fiel al paper, se puede usar el entorno original de los autores (CUDA 12.1, `torch 2.6`): `conda env create -n your_env -f repo_latentr3/environment.yaml`.
- **AMD:** las RX 9070 requieren ROCm 6.4 o superior. El aviso `rocSHMEM Could not open libnuma` no afecta con una sola GPU; `sudo apt install libnuma1` lo quita.
- **Con una GPU integrada además de la dedicada:** la dedicada es el índice `0`. No se debe combinar `HIP_VISIBLE_DEVICES` con `CUDA_VISIBLE_DEVICES`: el proceso se cae.

## Datos

Los datos ya procesados están en `repo_latentr3/data/`. Para correr los demás notebooks no hace falta ejecutar `notebooks/datos.ipynb`.

`datos.ipynb` se puede ejecutar desde `notebooks/` (lo normal en Jupyter y VS Code) o desde la raíz del repositorio. Si se vuelve a ejecutar, conviene reiniciar el kernel antes: la última celda cambia el directorio de trabajo a `repo_latentr3/`.

Qué hace:

1. Clona el repositorio de LatentR3 en `repo_latentr3/` si no existe e importa `gao` desde `process.py`.
2. Descarga las reseñas y la metadata de las cuatro categorías en `raw/` (varios GB; se salta los archivos que ya existen).
3. Filtra las reseñas desde 2010 y llama a `gao` para cada categoría, con la zona horaria fijada en UTC. `gao` parte con la ventana 2017-10 a 2018-11 y retrocede el inicio de a 3 meses hasta tener al menos 5000 ítems.

Output esperado: los logs de `gao` con usuarios, ítems, reseñas y densidad de cada categoría, y los archivos `info/*.txt` y `train|valid|test/*.csv` en `repo_latentr3/data/`. Los nombres llevan la ventana final de cada categoría (por ejemplo, `Video_Games_5_2015-4-2018-11.csv`), así que coinciden con los incluidos y los sobrescriben.

## Cómo correr los notebooks

### `notebooks/modelos_exploracion.ipynb`

Análisis exploratorio de los datos con los modelos Random, MostPop y LastItem. Corre en local y en Google Colab:

- **Local:** se ejecuta con `notebooks/` como directorio de trabajo (lo normal en Jupyter y VS Code). Lee los datos desde `../repo_latentr3/data`. Las celdas de Google Drive y del zip no hacen nada.
- **Colab:** monta Google Drive, descomprime `IIC3633/data_amazon_2018.zip` en `/content/` y lee los datos desde `data_amazon_2018/`.

### Baselines y LatentR3

Cada modelo se corre desde su carpeta (`notebooks/<modelo>/`), según la sección "Cómo correrlo" de su README (ver la tabla de [Estado](#estado)). Los que usan código externo requieren clonar antes las [fuentes externas](#fuentes-externas).

## Entrenamiento de LatentR3 con los scripts de los autores

Los notebooks de `notebooks/latentr3/` no usan estos scripts: usan una copia parcheada del código (ver [Problemas conocidos](#problemas-conocidos)). Esta sección sirve para correr los scripts originales.

### Modelo base

El paper usa `Qwen/Qwen2.5-1.5B` (versión base, no Instruct). Se descarga una vez (~3,1 GB) a la caché de Hugging Face (`~/.cache/huggingface/hub/`):

```bash
hf download Qwen/Qwen2.5-1.5B
```

Si la descarga de `model.safetensors` falla con `No CA certificates were loaded from the system`, la variable `SSL_CERT_DIR` apunta a una ruta inválida. Se corrige con `export SSL_CERT_DIR=/etc/ssl/certs` antes de descargar.

### Cambios en los scripts

Los scripts de `repo_latentr3/scripts/` traían fijas las GPUs de los autores (por ejemplo, `CUDA_VISIBLE_DEVICES=6,7`). Ahora se eligen con la variable `GPUS`, que por defecto es `0`:

| Script                         | Cambio                                                                                                               |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| `latent_train.sh` (SFT)      | `GPUS` define `CUDA_VISIBLE_DEVICES`, `--nproc_per_node`, `array` y `nn`; `BASE_MODEL=Qwen/Qwen2.5-1.5B` |
| `attention_grpo.sh` (GRPO)   | `GPUS` define `CUDA_VISIBLE_DEVICES`, `--nproc_per_node`, `array` y `nn`                                   |
| `grpo_eval.sh` (evaluación) | `GPUS` define `array` y `nn`                                                                                   |

El número de procesos de entrenamiento y de particiones de la evaluación es la cantidad de GPUs en `GPUS`. Usar una GPU en vez de dos es una desviación del paper: los autores advierten que la ventaja por batch del GRPO depende de usar 2 GPUs.

### Ejecución

Los scripts usan rutas relativas: se ejecutan desde `repo_latentr3/`, con el entorno activado.

```bash
cd repo_latentr3
source ../.venv-rocm/bin/activate    # o ../.venv-cuda
bash scripts/latent_train.sh         # una GPU (índice 0)
GPUS=0,1 bash scripts/latent_train.sh  # dos GPUs, como en el paper
```

Los checkpoints y resultados quedan en `repo_latentr3/output_dir/<categoría>/`, que los scripts crean al ejecutarse.

## Problemas conocidos

- `src/grpo_attention_tuning/model.py` importa `noisy_layer`, que no existe en el repositorio. Por eso `train_noise_grpo.py` y `noise_eval.py` fallan con `ModuleNotFoundError`. La función importada solo se usa en código comentado.
- `grpo_eval.sh` llama a `src/grpo_full/noise_eval.py`, que no existe; la ruta correcta es `src/grpo_attention_tuning/noise_eval.py`.
- `attention_grpo.sh` no calcula las métricas al final; hay que ejecutar `src/utils/calc.py` sobre el `final_result.json`.
- **En una GPU de 16 GB, el SFT no cabe desde el segundo paso.** Sin los estados de AdamW, el primer paso ya llega a 11,70 GB; al crearlos se agota la memoria (14,13 GiB asignados de 15,92 GiB; `resultados/latentr3/_tiempo/sft2.json` y `tiempos.json`).
- **El RL con 1 GPU falla** en `swap_adjacent_blocks`.
- **En ROCm 7.14 (gfx1201)**, hipBLASLt tiene un defecto en las multiplicaciones por lotes con k = 1 que mata el proceso ("Memory access fault"). Esa operación aparece en el backward de LatentRATT.
- [notebooks/latentr3/](notebooks/latentr3/README.md) resuelve los tres últimos con una copia parcheada del código (`notebooks/latentr3/autores/`) y AdamW con los estados en la RAM, sin cambiar el método. El detalle está en su README.

NOTA: Se utilizó Claude Code para la documentación y entendimiento de las particularidades del código oficial de las distintos métodos implementados. También apoyó en la sugerencia y aplicación de distintas alternativas para compatibilizar el código con las especificaciones del computador utilizado y aprovechar recursos del computador de tal manera de que se lograra reducir los tiempos de ejecución. Aún con esto, fueron exigidas explicaciones y las decisiones de proyecto fueron tomadas por nosotros.
