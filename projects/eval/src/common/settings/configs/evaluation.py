from pydantic import BaseModel


from typing import Literal
from pydantic import BaseModel

class PerplexityRules(BaseModel):
    enabled: bool = True
    batch_size: int = 4
    max_batches: int | None = None
    context_length: int | None = None

class BenchmarkRules(BaseModel):
    enabled: bool = True
    max_samples: int | None = None

class OccupancyRules(BaseModel):          # = телеметрия эффективности
    enabled: bool = False
    num_prompts: int = 20                # размер workload для замера
    memory_probe: Literal["torch", "nvml", "off"] = "torch"
    record_workload: bool = True

class GenerationSamplesRules(BaseModel):
    enabled: bool = True
    num_samples: int = 5

class InstructionFollowingRules(BaseModel):
    enabled: bool = True
    metric: Literal["rouge", "exact_match", "judge"] = "rouge"

class PreferenceAccuracyRules(BaseModel):
    enabled: bool = True

class PTEvalRules(BaseModel):
    perplexity: PerplexityRules = PerplexityRules()
    benchmark: BenchmarkRules = BenchmarkRules()
    occupancy: OccupancyRules = OccupancyRules(enabled=True)
    generation_samples: GenerationSamplesRules = GenerationSamplesRules()

class SFTEvalRules(PTEvalRules):
    occupancy: OccupancyRules = OccupancyRules(enabled=False)
    instruction_following: InstructionFollowingRules = InstructionFollowingRules()

class AlignmentEvalRules(SFTEvalRules):
    type: Literal["dpo", "rlhf"] = "dpo"
    preference_accuracy: PreferenceAccuracyRules = PreferenceAccuracyRules()

RULES = {
    "pt": PTEvalRules, "mid": PTEvalRules, "sft": SFTEvalRules,
    "align": AlignmentEvalRules, "rlvr": AlignmentEvalRules,
}

def load_eval_rules(yaml_path, stage: str):
    import yaml
    data = yaml.safe_load(open(yaml_path, encoding="utf-8"))[f"{stage}_eval"]
    return RULES[stage](**data)

class EvaluationRules(BaseModel):
    # Общие поля, которые есть у всех стадий (можно сделать опциональными)
    perplexity: dict | None = None
    benchmark: dict | None = None
    occupancy: dict | None = None
    generation_samples: dict | None = None
    
    # Специфичные для SFT / Alignment (тоже опциональные)
    instruction_following: dict | None = None
    preference_accuracy: dict | None = None
    type: str | None = None  # для alignment (dpo/rlhf)