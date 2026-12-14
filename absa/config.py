from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TrainingConfig:
    base_model: str = 'Qwen/Qwen3-4B-Instruct-2507'
    revision: str = 'cdbee75f17c01a7cc42f958dc650907174af0554'
    cache_dir: str = str(ROOT / 'models/base_cache')
    epochs: int = 5
    batch_size: int = 1
    accumulation: int = 8
    learning_rate: float = 1e-4
    rank: int = 16
    max_length: int = 1536
    patience: int = 3
    min_delta: float = .002
    seed: int = 42
    required_train_reviews: int = 0
    init_adapter: str | None = None
    max_steps: int = 0
    eval_steps: int = 0
    early_stopping: bool = True
    system_prompt_file: str | None = None

    def __post_init__(self):
        if not 1 <= self.epochs <= 10:
            raise ValueError('Кількість епох має бути від 1 до 10; це максимум, early stopping може зупинити раніше')
        if min(self.batch_size, self.accumulation, self.rank, self.max_length, self.patience) < 1:
            raise ValueError('Параметри розміру мають бути додатні')
        if self.learning_rate <= 0 or self.min_delta < 0:
            raise ValueError('Некоректний learning_rate або min_delta')
        if self.max_steps<0 or self.eval_steps<0:
            raise ValueError('max_steps та eval_steps не можуть бути від’ємними')
