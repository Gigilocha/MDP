import torch
import time
from dataclasses import dataclass
from common.settings.configs.generate import GenerateConfig
from .sampling import (
    apply_repetition_penalty, apply_freq_presence_penalty,
    apply_top_k, apply_top_p
)
from common.monitoring.logger import get_logger

logger = get_logger(__name__)

@dataclass
class GenResult:
    text: str
    full_text: str
    prompt_tokens: int
    new_tokens: int
    finish_reason: str
    seconds: float

@torch.inference_mode()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    gen_config: GenerateConfig,
    device: str = "cuda",
    stop_strings: tuple[str, ...] = (),
    telemetry_handle=None
) -> GenResult:
    
    if gen_config.seed is not None:
        torch.manual_seed(gen_config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(gen_config.seed)

    input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    prompt_tokens = input_ids.shape[1]
    generated = input_ids.clone()

    # Стоп-токены
    stop_ids = set()
    if tokenizer.eos_token_id is not None:
        stop_ids.add(tokenizer.eos_token_id)
    for t in gen_config.stop_tokens:
        tid = tokenizer.convert_tokens_to_ids(t)
        if tid is not None and tid != tokenizer.unk_token_id:
            stop_ids.add(tid)

    # KV Cache
    past_key_values = None
    
    max_len = getattr(model, "context_length", 512)
    t0 = time.perf_counter()
    finish = "length"

    for step in range(gen_config.max_new_tokens):
        if generated.shape[1] >= max_len:
            finish = "context"
            break

        # --- ЛОГИКА KV CACHE ---
        if past_key_values is None:
            # Первый шаг: подаем весь промпт
            current_input_ids = generated
        else:
            # Последующие шаги: подаем только последний сгенерированный токен
            current_input_ids = generated[:, -1:]

        # Forward
        # KV-кэша в модели пока нет: каждый раз подаём всю последовательность
        outputs = model(generated)
        
        if isinstance(outputs, tuple):
            logits, past_key_values = outputs
        else:
            logits = outputs
            past_key_values = None # Если модель не поддерживает кэш

        next_token_logits = logits[:, -1, :]
        
        # Применяем фильтры
        next_token_logits = apply_repetition_penalty(next_token_logits, generated[0], gen_config.repetition_penalty)
        next_token_logits = apply_freq_presence_penalty(next_token_logits, generated[0], gen_config.frequency_penalty, gen_config.presence_penalty)
        
        if gen_config.do_sample and gen_config.temperature > 0:
            next_token_logits = next_token_logits / gen_config.temperature
            next_token_logits = apply_top_k(next_token_logits, gen_config.top_k)
            next_token_logits = apply_top_p(next_token_logits, gen_config.top_p)
            next_token = torch.multinomial(torch.softmax(next_token_logits, dim=-1), 1)
        else:
            next_token = next_token_logits.argmax(dim=-1, keepdim=True)

        generated = torch.cat([generated, next_token], dim=-1)
        
        # --- ТЕЛЕМЕТРИЯ ---
        if telemetry_handle is not None:
            if step == 0:
                telemetry_handle.first_token()
            telemetry_handle.tokens(1)

        tid = next_token.item()
        if tid in stop_ids:
            finish = "eos" if tid == tokenizer.eos_token_id else "stop_token"
            generated = generated[:, :-1]
            break

    seconds = time.perf_counter() - t0
    continuation = tokenizer.decode(generated[0, prompt_tokens:], skip_special_tokens=False)

    return GenResult(
        text=continuation,
        full_text=prompt + continuation,
        prompt_tokens=prompt_tokens,
        new_tokens=generated.shape[1] - prompt_tokens,
        finish_reason=finish,
        seconds=seconds,
    )