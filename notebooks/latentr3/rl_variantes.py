"""Exploración del RL de LatentR3 en Toys (L2g; lo usa rl_variantes.ipynb). Son desviaciones del paper.

En nuestro entorno el RL publicado colapsa (lr 5e-4, 1e-4, 5e-5) o no cambia nada (1e-5); ver README.md,
"Diagnóstico del RL". Este módulo prueba cambios que atacan cada causa, con corridas cortas y un monitor en `valid`:
- `sigma`: desviación del ruido del token latente (Eq. 5). El código de los autores la fija en 1,5, y con eso el ruido
  casi no cambia la recompensa. Se elige con un barrido (`lr3.diagnosticar_ruido`).
- `ventaja="grupo"`: ventaja s^k − s^1 contra la muestra sin ruido del mismo prompt, en vez del promedio del batch
  (Eq. 7), que mide la dificultad del prompt. Con perturbaciones gaussianas es un estimador de gradiente tipo
  "evolution strategies" (Salimans et al. 2017, arXiv 1703.03864). Resultado (B, 2026-11-28): estas ventajas no suman
  cero, y con σ = 8 el ruido casi siempre baja la recompensa, así que casi todas son negativas y el RL desaprende el
  título objetivo (Eq. 8 con el título fijo).
- `ventaja="grupo_centrada"`: s^k − promedio de las 8 muestras del mismo prompt (línea base por grupo de GRPO,
  arXiv 2402.03300). Suma cero en cada prompt, así que no hay empuje neto contra el título; la muestra sin ruido entra
  en el promedio. Corrige el sesgo de "grupo" sin quitar el empuje sin freno de las ventajas negativas (causa 2).
- `recompensa="logppl"`: −log PPL (log-prob medio por token del título) en vez de −PPL (Eq. 6). Ordena igual las
  muestras, pero no amplifica exponencialmente a los prompts difíciles; aísla el papel de la PPL en la ventaja.
- `solo_positiva`: A = max(A, 0). Quita el empuje sin freno del log-prob del título objetivo hacia −∞ (Eq. 8 con el
  título fijo, sin clip activo ni KL); equivale a imitar las mejores muestras (reward-weighted regression, Peters y
  Schaal 2007).
- `num_iterations=2` (argumento de GRPOConfig): activa el clip de PPO/DAPO que ya está en el código.
- `fp32=True`: LatentRATT en fp32 (el LLM sigue en bf16). En bf16 los pasos de ~1e-5 se redondean a cero (L2d).
- Control: seguir el SFT solo en LatentRATT (CE, mismo objetivo que la recompensa −PPL). Si tampoco mejora, ningún RL
  con esta recompensa puede mejorar mucho.

- `perdida="score"` (L2j, 2026-11-28): reemplaza la pérdida de la Eq. 8 (ventaja × log-prob del título objetivo, que
  no es la acción muestreada) por el gradiente de política de la gaussiana de la Eq. 5 sobre el latente:
  −mean_k A_k · log N(r^k; r_θ, σ²I), cuyo gradiente respecto de r_θ es −A_k ε_k / σ² (REINFORCE; Williams 1992).
  Solo se retropropaga por LatentRATT; la recompensa, la ventaja y el ruido son los mismos. Simulación en
  `simulacion_perdida_rl.ipynb` (código en `simulacion_perdida_rl.py`).

No se agrega un KL contra el SFT: con el LLM congelado, la referencia y la política dan los mismos log-probs sobre los
mismos embeddings (el latente con ruido lo calcula la política), así que el KL de la Eq. 8 vale 0 (el paper lo dice en
la Sec. 3.2.2). Ojo (L2j): eso es un artefacto, no un ancla al SFT; ninguna variante tiene región de confianza.
"""
import os
import json
import time
import numpy as np
import torch

import latentr3 as lr3

CATEGORIA = "Toys_and_Games"
RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SALIDA = os.path.join(RAIZ, "checkpoints", "latentr3", CATEGORIA, "rl_variantes")
RESULTADOS = os.path.join(RAIZ, "resultados", "latentr3", CATEGORIA, "rl_variantes")
DIR_SFT = os.path.join(RAIZ, "checkpoints", "latentr3", CATEGORIA, "sft", "modelo")
SIGMAS_BARRIDO = (0.0, 1.5, 3.0, 5.0, 8.0, 10.0, 15.0)
PASOS_CORTOS = 400      # 67 min con los 9,82 s por paso medidos en B (2026-11-28)
N_VALID = 256           # prompts fijos de valid para el monitor
CADA = 100              # pasos entre mediciones del monitor
# Corte temprano: se detiene si, en una medición, la recompensa media en valid cae más de `caida` respecto del paso 0
# y al menos `frac_peor` de las filas quedan peor que el SFT. Con B habría cortado en el paso 200 (caída 0,765,
# 245 de 256 filas peor), sin cortar en el 100 (caída 0,0008).
CORTE = {"caida": 0.05, "frac_peor": 2 / 3}


# ---------- Precisión de LatentRATT ----------

def latentratt_fp32(modelo):
    """LatentRATT en fp32 con el LLM en bf16: los estados ocultos entran en fp32 y la salida vuelve al dtype de los
    embeddings (generate_embs ya hace .to(input_embs.dtype)). Así AdamW acumula pasos chicos que en bf16 se perderían."""
    modelo.attention.float()

    def a_fp32(_, args, kwargs):
        kwargs = dict(kwargs)
        kwargs["hidden_states"] = kwargs["hidden_states"].float()
        return args, kwargs

    modelo.attention.register_forward_pre_hook(a_fp32, with_kwargs=True)
    return modelo


def _cargar(dir_modelo, fp32):
    """LatentModel en bf16; con fp32, LatentRATT con los pesos guardados en fp32 (sin pasar por bf16)."""
    from safetensors import safe_open
    import glob
    modelo = lr3.LatentModel.from_pretrained(dir_modelo, torch_dtype=torch.bfloat16)
    modelo.attention.end_k = -1
    if fp32:
        latentratt_fp32(modelo)
        archivos = glob.glob(os.path.join(dir_modelo, "*.safetensors"))
        assert len(archivos) == 1
        with safe_open(archivos[0], "pt") as f:
            pesos = {c[len("attention."):]: f.get_tensor(c).float() for c in f.keys() if c.startswith("attention.")}
        modelo.attention.load_state_dict(pesos)
    return modelo


def modelo_rl(dir_sft, fp32):
    return _cargar(dir_sft, fp32)


def cargar_para_generar(fp32):
    """Como lr3.cargar_modelo_latente, conservando LatentRATT en fp32 si se entrenó así."""
    def cargar(dir_modelo, tokenizer):
        modelo = _cargar(dir_modelo, fp32).to(lr3.device)
        modelo.config.pad_token_id = modelo.config.eos_token_id = tokenizer.eos_token_id
        modelo.config.bos_token_id = tokenizer.bos_token_id
        modelo.config.use_cache = True
        return modelo.eval()
    return cargar


# ---------- Trainer con las variantes ----------

def perdida_score(embeds, where_thought_ids, noise, advantages, sigma):
    """Pérdida de gradiente de política de la gaussiana de la Eq. 5 sobre el latente (L2j):
    −mean_k A_k · log N(r^k; r_θ, σ²I) con r^k = r_θ (sin gradiente) + ε_k, cuyo gradiente respecto de r_θ es
    −A_k ε_k / (σ² · B). Se escribe como −mean_k A_k (ε_k · r_θ) / σ², que tiene el mismo gradiente. La fila sin ruido
    (ε = 0) no aporta. r_θ es la fila del token latente en `embeds` (salida de LatentRATT)."""
    r = embeds[torch.arange(embeds.size(0), device=embeds.device), where_thought_ids[:, 1]]
    return -(advantages.float() * (noise.float() * r.float()).sum(-1)).mean() / sigma ** 2


def trainer_variante(sigma=1.5, ventaja="batch", solo_positiva=False, recompensa="ppl", perdida="autores"):
    """NoiseGRPORecTrainer (copia parcheada) con σ, tipo de ventaja, recorte, recompensa y pérdida configurables.

    recompensa="ppl" es la Eq. 6 (−PPL del título objetivo); "logppl" usa −log PPL = log-prob medio por token del
    título. Las dos ordenan igual las muestras, pero −PPL es exponencial: los prompts difíciles (PPL alta) dan
    recompensas y ventajas negativas mucho más grandes, y la normalización por la norma (Eq. 7) las hace dominar.
    perdida="autores" es la Eq. 8 del código (compute_loss sin cambios); "score" usa `perdida_score`.
    Con sigma=1.5, ventaja="batch", solo_positiva=False, recompensa="ppl" y perdida="autores" es el trainer original
    (VR1 lo comprueba).
    """
    assert ventaja in ("batch", "grupo", "grupo_centrada")
    assert recompensa in ("ppl", "logppl")
    assert perdida in ("autores", "score")

    class NoiseGRPORecTrainerVariante(lr3.NoiseGRPORecTrainer):
        if perdida == "score":
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                # Mismo latente que compute_loss de los autores (generate_embs con gradiente solo en LatentRATT), pero
                # sin la segunda pasada del LLM: la pérdida solo depende de r_θ, del ruido y de la ventaja
                if return_outputs:
                    raise ValueError("The GRPOTrainer does not support returning outputs")
                input_ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
                attention_mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
                embeds = self.model.generate_embs(input_ids, attention_mask)
                where_thought_ids = torch.nonzero(input_ids == self.model.model.embed_tokens.num_embeddings - 1)
                return perdida_score(embeds, where_thought_ids, inputs["noise"], inputs["advantages"], sigma)

        def _puntuar_grupo(self, prompt_inputs, device):
            # Cuerpo de _puntuar_grupo de autores/grpo_trainer.py (L143-207, = original L105-157) con σ configurable
            prompt_completion_ids, prompt_completion_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
            labels = prompt_inputs["labels"]
            labels_length = (labels[0] != -100).sum(dim=-1)
            prompt_length = prompt_completion_ids.size(1) - labels_length
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            completion_ids = prompt_completion_ids[:, prompt_length:]
            completion_mask = prompt_completion_mask[:, prompt_length:]
            prompt_mask = prompt_completion_mask[:, :prompt_length]
            logits_to_keep = completion_ids.size(1)
            with torch.no_grad():
                batch_size = prompt_completion_ids.size(0)
                original_embeds = self.model.generate_embs(prompt_completion_ids, prompt_completion_mask)
                where_thought_ids = torch.nonzero(
                    prompt_completion_ids == self.model.model.embed_tokens.num_embeddings - 1)
                noise = torch.randn((batch_size, original_embeds.size(-1)), device=self.model.device).mul(sigma)
                noise[0, :] = 0
                original_embeds[torch.arange(batch_size), where_thought_ids[:, 1]] += noise
            with torch.no_grad():
                old_per_token_logps = self.my_get_per_token_logps(
                    self.model, prompt_completion_ids, original_embeds, prompt_completion_mask, logits_to_keep)
                ref_per_token_logps = None if self.beta == 0.0 else self.my_get_per_token_logps(
                    self.ref_model, prompt_completion_ids, original_embeds, prompt_completion_mask, logits_to_keep)
            rewards_per_func = torch.zeros(len(prompt_ids), len(self.reward_funcs), device=device)
            for i in range(len(self.reward_funcs)):
                logp_medio = old_per_token_logps.clone().sum(dim=-1) / labels_length
                if recompensa == "ppl":   # Eq. 6, como los autores (L196-198)
                    rewards_per_func[:, i] = -(-logp_medio).exp().to(torch.float32)
                else:                     # −log PPL
                    rewards_per_func[:, i] = logp_medio.to(torch.float32)
            return {"prompt_ids": prompt_ids, "prompt_mask": prompt_mask, "completion_ids": completion_ids,
                    "completion_mask": completion_mask, "old_per_token_logps": old_per_token_logps,
                    "ref_per_token_logps": ref_per_token_logps, "original_embeds": original_embeds,
                    "noise": noise}, rewards_per_func

        def _generate_and_score_completions(self, inputs):
            # _generate_and_score_completions de la copia parcheada (P3) con la ventaja configurable
            from transformers import Trainer
            device = self.accelerator.device
            grupos = Trainer._prepare_inputs(self, inputs)["grupos"]
            salidas, recompensas = [], []
            for prompt_inputs in grupos:
                salida, rewards_per_func = self._puntuar_grupo(prompt_inputs, device)
                salidas.append(salida)
                recompensas.append(rewards_per_func)
            rewards_per_func = torch.cat(recompensas)
            rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).sum(dim=1)
            n = self.num_generations
            temp_rewards = rewards.clone().view(-1, n)
            if ventaja == "batch":   # Eq. 7 / L172-176 de los autores
                xx = temp_rewards[:, 0].unsqueeze(1).expand_as(temp_rewards).reshape(-1)
                xx = lr3.swap_adjacent_blocks(xx, n)
                advantages = rewards - xx.mean()
            elif ventaja == "grupo":   # contra la muestra sin ruido del mismo prompt (s^1)
                advantages = (temp_rewards - temp_rewards[:, :1]).reshape(-1)
            else:                      # contra el promedio del grupo del mismo prompt (suma cero por prompt)
                advantages = (temp_rewards - temp_rewards.mean(dim=1, keepdim=True)).reshape(-1)
            advantages = advantages / (torch.norm(advantages) + 1e-6)   # misma normalización (Eq. 7)
            if solo_positiva:
                advantages = advantages.clamp(min=0)
            for i, salida in enumerate(salidas):
                salida["advantages"] = advantages[i * n:(i + 1) * n]
            mode = "eval" if self.control.should_evaluate else "train"
            self._metrics[mode]["recompensa"].append(rewards.mean().item())
            self._metrics[mode]["recompensa_s1"].append(temp_rewards[:, 0].mean().item())
            self._metrics[mode]["dif_ruido_s1"].append((temp_rewards[:, 1:].mean() - temp_rewards[:, 0].mean()).item())
            return {"grupos": salidas}

    return NoiseGRPORecTrainerVariante


# ---------- Monitor en valid ----------

def filas_valid(base, tokenizer, n=N_VALID, seed=lr3.SEED):
    """Prompts fijos de valid con su título objetivo (D3Dataset del RL, con labels)."""
    return lr3.dataset_rl(tokenizer, lr3.buscar_archivo(base, "valid", CATEGORIA), CATEGORIA, sample=n, seed=seed)


@torch.no_grad()
def recompensa_valid(modelo, tokenizer, filas):
    """Recompensa sin ruido (−PPL del objetivo, Eq. 6) de cada fila, como _puntuar_grupo y diagnosticar_ruido:
    colación con pad_to_multiple_of=8 y relleno a la izquierda, logits_to_keep = n + 1."""
    from transformers import DataCollatorForSeq2Seq
    import torch.nn.functional as F
    colacion = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True)
    estaba_entrenando = modelo.training
    modelo.eval()
    dispositivo = next(modelo.parameters()).device
    valores = []
    for i in range(len(filas)):
        g = {c: v.to(dispositivo) for c, v in colacion([filas[i]]).items()}
        ids, mascara = g["input_ids"], g["attention_mask"]
        n = int((g["labels"][0] != -100).sum())
        emb = modelo.generate_embs(ids, mascara)
        logits = modelo(input_ids=None, inputs_embeds=emb, attention_mask=mascara, use_cache=False,
                        logits_to_keep=n + 1).logits[:, :-1, :][:, -n:]
        lp = torch.gather(F.log_softmax(logits.float(), -1), 2, ids[:, -n:].unsqueeze(-1)).squeeze(-1)
        valores.append(float(-(-lp.sum(-1) / n).exp()))
    if estaba_entrenando:
        modelo.train()
    return np.array(valores)


def _resumen_valid(r, referencia=None):
    salida = {"media": float(r.mean()), "mediana": float(np.median(r)), "ppl_max": float(-r.min())}
    if referencia is not None:
        salida["filas_mejor_que_sft"] = int((r > referencia).sum())
        salida["filas_peor_que_sft"] = int((r < referencia).sum())
    return salida


def _debe_cortar(medicion, inicial, n_filas, corte):
    """Regla de CORTE: caída de la media respecto del paso 0 mayor que `caida` y fracción de filas peor ≥ `frac_peor`."""
    return (corte is not None and inicial["media"] - medicion["media"] > corte["caida"]
            and medicion["filas_peor_que_sft"] >= corte["frac_peor"] * n_filas)


def monitor(tokenizer, filas, ruta_json, cada=CADA, pasos_max=None, corte=None, retomar=False):
    """Callback: mide la recompensa en valid al empezar y cada `cada` pasos, la escribe en `ruta_json` y, con
    pasos_max, corta el entrenamiento ahí. El calendario de lr sigue siendo el de la época completa (warmup 200 y
    coseno sobre todos los pasos), así que los primeros pasos son los mismos que en una corrida completa.

    Con `corte` (p. ej. CORTE) también se detiene antes si la recompensa cae (`_debe_cortar`); el paso queda en
    `cortado_en_paso`. La recompensa por fila del paso 0 se guarda junto a `ruta_json` (`referencia_valid.npy`); con
    retomar=True (hay un checkpoint) se cargan el historial y esa referencia, para comparar contra el SFT y no contra
    el checkpoint."""
    from transformers import TrainerCallback
    ruta_ref = os.path.join(os.path.dirname(ruta_json), "referencia_valid.npy")

    class MonitorValid(TrainerCallback):
        def __init__(self):
            self.historial, self.referencia, self.inicio = [], None, time.time()
            self.cortado_en_paso = None
            if retomar and os.path.isfile(ruta_json) and os.path.isfile(ruta_ref):
                with open(ruta_json) as f:
                    self.historial = json.load(f)
                self.referencia = np.load(ruta_ref)

        def _medir(self, paso, modelo):
            r = recompensa_valid(modelo, tokenizer, filas)
            if self.referencia is None:
                self.referencia = r
                os.makedirs(os.path.dirname(ruta_ref), exist_ok=True)
                np.save(ruta_ref, r)
            self.historial.append({"paso": paso, "segundos": time.time() - self.inicio,
                                   **_resumen_valid(r, self.referencia)})
            os.makedirs(os.path.dirname(ruta_json), exist_ok=True)
            with open(ruta_json, "w") as f:
                json.dump(self.historial, f, indent=1)
            print(f"[monitor] paso {paso}: {self.historial[-1]}")

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            if not self.historial:
                self._medir(state.global_step, model)

        def on_step_end(self, args, state, control, model=None, **kwargs):
            if state.global_step % cada == 0:
                self._medir(state.global_step, model)
                if _debe_cortar(self.historial[-1], self.historial[0], len(filas), corte):
                    self.cortado_en_paso = state.global_step
                    print(f"[monitor] corte temprano en el paso {state.global_step}: la recompensa en valid cayó")
                    control.should_training_stop = True
            if pasos_max is not None and state.global_step >= pasos_max:
                control.should_training_stop = True

    return MonitorValid()


def _parchar_barra_notebook():
    """Evita un error de la barra de progreso de transformers 4.51.3 en Jupyter (utils/notebook.py L155-188).

    Si el monitor corta el entrenamiento 2 pasos después de empezar la sesión (la prueba rápida, pasos=2),
    on_train_end llama a update() con value igual al valor inicial de la barra. average_time_per_item queda en None,
    pero predicted_remaining conserva el valor del paso anterior, y update_bar divide por None (TypeError) después de
    entrenar y antes de guardar el modelo. Solo cambia la etiqueta de la barra.
    """
    from transformers.utils import notebook
    original = notebook.NotebookProgressBar.update_bar
    if getattr(original, "parcheado", False):
        return

    def update_bar(self, value, comment=None):
        if getattr(self, "average_time_per_item", None) is None:   # no existe antes del primer update
            self.predicted_remaining = None
        return original(self, value, comment)

    update_bar.parcheado = True
    notebook.NotebookProgressBar.update_bar = update_bar


# ---------- Corridas ----------

def correr_variante(nombre, base, sigma, ventaja, solo_positiva, fp32, lr=lr3.LR_RL, num_iterations=1,
                    pasos=PASOS_CORTOS, dir_sft=DIR_SFT, salida_base=SALIDA, n_valid=N_VALID, corte=None,
                    recompensa="ppl", perdida="autores"):
    """RL corto de una variante desde el SFT de texto. Escribe en <salida_base>/<nombre>/ (modelo, entrenamiento.json,
    monitor.json y configuracion.json); se salta si ya terminó. Con corte (p. ej. CORTE) se detiene antes si la
    recompensa en valid cae; el modelo guardado es el del paso del corte."""
    salida = os.path.join(salida_base, nombre)
    if lr3.entrenado(salida):
        print(f"{nombre}: ya terminó; se salta.")
        with open(os.path.join(salida, "entrenamiento.json")) as f:
            return json.load(f)
    tok = lr3.para_generar(lr3.tokenizer_con_latente(dir_sft))
    filas = filas_valid(base, tok, n_valid)
    _parchar_barra_notebook()
    retomar = lr3._ultimo_checkpoint(os.path.join(salida, "trainer")) is not None
    mon = monitor(tok, filas, os.path.join(salida, "monitor.json"), pasos_max=pasos, corte=corte, retomar=retomar)
    registro = lr3.entrenar_rl(
        CATEGORIA, base, salida, dir_sft, lr=lr, cargar_modelo=lambda d: modelo_rl(d, fp32),
        clase_trainer=trainer_variante(sigma, ventaja, solo_positiva, recompensa, perdida),
        config_extra={"num_iterations": num_iterations}, callbacks=[mon], **lr3.CONFIG_RL)
    configuracion = {"sigma": sigma, "ventaja": ventaja, "solo_positiva": solo_positiva, "recompensa": recompensa,
                     "perdida": perdida, "fp32": fp32, "lr": lr,
                     "num_iterations": num_iterations, "pasos_max": pasos, "corte": corte,
                     "cortado_en_paso": mon.cortado_en_paso}
    with open(os.path.join(salida, "configuracion.json"), "w") as f:
        json.dump(configuracion, f, indent=1)
    return registro


def _modelo_control(dir_sft):
    modelo = _cargar(dir_sft, fp32=False)
    lr3.congelar_llm(modelo)
    latentratt_fp32(modelo)
    modelo.config.loss_type = "ce"
    return modelo


def correr_control(base, lr=lr3.LR_RL, dir_sft=DIR_SFT, salida_base=SALIDA, sample_train=-1, sample_valid=-1):
    """Control C: 1 época más del SFT (CE, batch 128, F3) solo en LatentRATT (fp32), con el LLM congelado."""
    salida = os.path.join(salida_base, "control_sft_latentratt")
    return lr3.entrenar_sft(CATEGORIA, base, salida, sample_train=sample_train, sample_valid=sample_valid,
                            modelo_base=dir_sft,
                            crear_modelo=lambda tok, ruta: _modelo_control(ruta),
                            args_extra={"num_train_epochs": 1, "learning_rate": lr}, **lr3.CONFIG_SFT)


def elegir_sigma(diagnostico, factor=10.0):
    """El σ más chico cuya variación dentro del grupo es al menos `factor` veces la de 8 copias idénticas (σ = 0)."""
    base_numerica = diagnostico["sigma"]["0.0"]["desv_dentro_del_grupo"]
    candidatos = sorted((float(s), v["desv_dentro_del_grupo"]) for s, v in diagnostico["sigma"].items() if float(s) > 0)
    for s, desv in candidatos:
        if desv >= factor * base_numerica:
            return s
    return None


# ---------- Verificaciones sin GPU ----------

def verificar(base, tokenizer, salida_tmp):
    """VR1–VR9 en CPU, con un LatentModel diminuto y 2 filas reales de train (como lr3.verificar_p3).

    VR1: con σ 1,5, ventaja por batch y sin recorte, la variante da el mismo ruido, recompensas y ventajas que el
    trainer original. VR2: la ventaja "grupo" es (s − s^1)/‖·‖. VR3: solo_positiva deja A ≥ 0. VR4: LatentRATT en fp32
    funciona con el LLM en bf16 y conserva pasos de 1e-5 que en bf16 se pierden. VR5: el monitor da para la fila 0 la
    misma recompensa que el trainer. VR6: la ventaja "grupo_centrada" es (s − promedio del grupo)/‖·‖ y suma cero en
    cada prompt. VR7: la regla de corte no corta B en el paso 100 y sí en el 200. VR8: con recompensa="logppl" la
    ventaja se calcula sobre el log-prob medio del título. VR9: con perdida="score" el gradiente respecto del latente es
    −A ε / (σ² B), el valor coincide con la fórmula, solo LatentRATT recibe gradiente y el ruido y las ventajas son los
    de la pérdida de los autores.
    """
    lr3._reiniciar_accelerate()
    try:
        return _verificar(base, tokenizer, salida_tmp)
    finally:
        lr3._reiniciar_accelerate()
        import shutil
        shutil.rmtree(salida_tmp, ignore_errors=True)


def _trainer_diminuto(clase, modelo, tok, datos, salida_tmp):
    return clase(prefix_allowed_tokens_fn=lambda _, ids: [], model=modelo, reward_funcs=[lr3.recompensa_exact_match],
                 args=lr3.config_rl(salida_tmp, bf16=False, use_cpu=True, max_steps=1, save_strategy="no"),
                 train_dataset=lr3.a_hf(datos), eval_dataset=None, processing_class=tok)


def _verificar(base, tokenizer, salida_tmp):
    tok = lr3.para_generar(tokenizer)
    modelo = lr3._diminuto(len(tok)).train()
    lr3.congelar_llm(modelo)
    datos = lr3.dataset_rl(tok, lr3.buscar_archivo(base, "train", CATEGORIA), CATEGORIA, sample=2, seed=lr3.SEED)
    n = lr3.NUM_GENERATIONS
    filas = [datos[0]] * n + [datos[1]] * n
    salida = {}
    original = _trainer_diminuto(lr3.NoiseGRPORecTrainer, modelo, tok, datos, salida_tmp)
    lote = original.data_collator(filas)

    def puntuar(trainer):
        torch.manual_seed(0)
        return trainer._generate_and_score_completions(lote)["grupos"]

    a = puntuar(original)
    # VR1
    b = puntuar(_trainer_diminuto(trainer_variante(1.5, "batch", False), modelo, tok, datos, salida_tmp))
    for x, y in zip(a, b):
        for clave in ["noise", "old_per_token_logps", "advantages", "original_embeds"]:
            assert torch.equal(x[clave], y[clave]), clave
    salida["VR1 igual al original"] = True
    # VR2
    g = puntuar(_trainer_diminuto(trainer_variante(1.5, "grupo", False), modelo, tok, datos, salida_tmp))
    S = torch.cat([-(-s["old_per_token_logps"].sum(-1) / s["completion_ids"].size(1)).exp() for s in g]).view(-1, n)
    esperada = (S - S[:, :1]).reshape(-1)
    esperada = esperada / (torch.norm(esperada) + 1e-6)
    obtenida = torch.cat([s["advantages"] for s in g])
    assert torch.allclose(obtenida, esperada, atol=1e-5) and torch.all(obtenida.view(-1, n)[:, 0] == 0)
    salida["VR2 ventaja por grupo: dif. máx."] = float((obtenida - esperada).abs().max())
    # VR6
    c = puntuar(_trainer_diminuto(trainer_variante(1.5, "grupo_centrada", False), modelo, tok, datos, salida_tmp))
    S = torch.cat([-(-s["old_per_token_logps"].sum(-1) / s["completion_ids"].size(1)).exp() for s in c]).view(-1, n)
    esperada = (S - S.mean(dim=1, keepdim=True)).reshape(-1)
    esperada = esperada / (torch.norm(esperada) + 1e-6)
    obtenida = torch.cat([s["advantages"] for s in c])
    suma = obtenida.view(-1, n).sum(dim=1).abs().max()
    assert torch.allclose(obtenida, esperada, atol=1e-5) and suma < 1e-4   # float32 con recompensas ~1e5 en el diminuto
    salida["VR6 ventaja centrada: dif. máx. / suma por prompt"] = [float((obtenida - esperada).abs().max()),
                                                                   float(suma)]
    # VR8: recompensa −log PPL (con ventaja centrada, para comparar sin la línea base entre prompts)
    q = puntuar(_trainer_diminuto(trainer_variante(1.5, "grupo_centrada", False, "logppl"), modelo, tok, datos,
                                  salida_tmp))
    L = torch.cat([s["old_per_token_logps"].sum(-1) / s["completion_ids"].size(1) for s in q]).view(-1, n)
    esperada = (L - L.mean(dim=1, keepdim=True)).reshape(-1)
    esperada = esperada / (torch.norm(esperada) + 1e-6)
    obtenida = torch.cat([s["advantages"] for s in q])
    assert torch.allclose(obtenida, esperada, atol=1e-5)
    assert torch.equal(torch.cat([s["noise"] for s in q]), torch.cat([s["noise"] for s in c]))   # mismo ruido que VR6
    salida["VR8 recompensa −log PPL: dif. máx."] = float((obtenida - esperada).abs().max())
    # VR7: regla de corte con las mediciones de B (pasos 100 y 200)
    b0 = {"media": -1.9532224531285465}
    b100 = {"media": -1.9540126048959792, "filas_peor_que_sft": 137}
    b200 = {"media": -2.7177248653024435, "filas_peor_que_sft": 245}
    salida["VR7 corte con B en pasos 100 / 200"] = [_debe_cortar(b100, b0, N_VALID, CORTE),
                                                     _debe_cortar(b200, b0, N_VALID, CORTE)]
    assert salida["VR7 corte con B en pasos 100 / 200"] == [False, True]
    # VR3
    p = puntuar(_trainer_diminuto(trainer_variante(1.5, "batch", True), modelo, tok, datos, salida_tmp))
    ventajas = torch.cat([s["advantages"] for s in p])
    assert torch.all(ventajas >= 0) and torch.allclose(ventajas, torch.cat([s["advantages"] for s in a]).clamp(min=0))
    salida["VR3 solo positiva"] = True
    # VR4
    m16 = lr3._diminuto(len(tok)).to(torch.bfloat16)
    latentratt_fp32(m16)
    ids, mascara = lote["grupos"][0]["input_ids"][:2], lote["grupos"][0]["attention_mask"][:2]
    emb = m16.generate_embs(ids, mascara)
    assert emb.dtype == torch.bfloat16 and all(q.dtype == torch.float32 for q in m16.attention.parameters())
    w16 = torch.tensor(0.01, dtype=torch.bfloat16)
    w32 = torch.tensor(0.01, dtype=torch.float32)
    salida["VR4 paso de 1e-5 en bf16 / fp32"] = [bool((w16 + 1e-5) != w16), bool((w32 + 1e-5) != w32)]
    assert salida["VR4 paso de 1e-5 en bf16 / fp32"] == [False, True]
    # VR5
    r = recompensa_valid(modelo, tok, [datos[0]])[0]
    s1 = float(-(-a[0]["old_per_token_logps"][0].sum() / a[0]["completion_ids"].size(1)).exp())
    assert abs(r - s1) < 1e-5, (r, s1)
    salida["VR5 monitor = recompensa del trainer (fila 0)"] = [r, s1]
    # VR9: pérdida "score" (F_score). (a) gradiente respecto de r_θ = −A ε / (σ² B), con 0 en la fila sin ruido;
    # (b) en el trainer, el valor coincide con la fórmula sobre el latente de generate_embs y solo LatentRATT recibe
    # gradiente; (c) con la misma semilla, el ruido y las ventajas son los de la variante con la pérdida de los autores
    sigma = 1.5
    f = puntuar(_trainer_diminuto(trainer_variante(sigma, "grupo_centrada", False, "ppl", "score"), modelo, tok, datos,
                                  salida_tmp))
    for clave in ["noise", "advantages"]:
        assert torch.equal(torch.cat([s[clave] for s in f]), torch.cat([s[clave] for s in c])), clave
    g0 = f[0]
    ids = torch.cat([g0["prompt_ids"], g0["completion_ids"]], dim=1)
    mascara = torch.cat([g0["prompt_mask"], g0["completion_mask"]], dim=1)
    donde = torch.nonzero(ids == modelo.model.embed_tokens.num_embeddings - 1)
    with torch.no_grad():
        emb = modelo.generate_embs(ids, mascara)
    r_hoja = emb[torch.arange(emb.size(0)), donde[:, 1]].clone().requires_grad_(True)
    emb_hoja = emb.clone()
    emb_hoja[torch.arange(emb.size(0)), donde[:, 1]] = r_hoja
    perdida_score(emb_hoja, donde, g0["noise"], g0["advantages"], sigma).backward()
    esperado = -g0["advantages"].float().unsqueeze(1) * g0["noise"].float() / (sigma ** 2 * emb.size(0))
    assert torch.allclose(r_hoja.grad, esperado, atol=1e-6) and torch.all(r_hoja.grad[0] == 0)
    entrenador = _trainer_diminuto(trainer_variante(sigma, "grupo_centrada", False, "ppl", "score"), modelo, tok, datos,
                                   salida_tmp)
    modelo.zero_grad(set_to_none=True)
    valor = entrenador.compute_loss(modelo, g0)
    manual = -(g0["advantages"].float() * (g0["noise"].float() * emb[torch.arange(emb.size(0)), donde[:, 1]].float()
                                           ).sum(-1)).mean() / sigma ** 2
    assert torch.allclose(valor.detach(), manual, rtol=1e-4, atol=1e-6), (valor, manual)
    valor.backward()
    con_grad = sorted({n.split(".")[0] for n, q in modelo.named_parameters() if q.grad is not None})
    assert con_grad == ["attention"], con_grad
    modelo.zero_grad(set_to_none=True)
    salida["VR9 pérdida score: dif. gradiente / valor; módulos con gradiente"] = [
        float((r_hoja.grad - esperado).abs().max()), float((valor.detach() - manual).abs()), con_grad]
    return salida
