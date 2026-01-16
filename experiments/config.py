from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import torch


@dataclass
class DataConfig:
    """Конфигурация данных."""
    train_dir: str = "../data/train"
    test_dir: str = "../data/test"
    image_size: Tuple[int, int] = (224, 224)
    batch_size: int = 32
    num_workers: int = 4
    train_split: float = 0.8
    val_split: float = 0.2
    # Параметры нормализации
    use_dataset_normalization: bool = False  # True = вычислить из датасета, False = использовать ImageNet
    normalize_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])  # ImageNet значения
    normalize_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])   # ImageNet значения


@dataclass
class ModelConfig:
    """Конфигурация модели."""
    model_name: str = "efficientnet_b0"  # Модель из библиотеки timm
    pretrained: bool = True
    num_classes: int = 3  
    freeze_layers: bool = True
    unfreeze_after_epoch: Optional[int] = 5
    dropout_rate: float = 0.2


@dataclass
class TrainingConfig:
    """Конфигурация обучения."""
    num_epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"  # adam, adamw, sgd
    scheduler: str = "cosine"  # cosine, step, exponential, plateau
    scheduler_patience: int = 3
    scheduler_factor: float = 0.1
    early_stopping_patience: int = 7
    gradient_clip_val: Optional[float] = 1.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    save_best_only: bool = True
    checkpoint_dir: str = "./checkpoints"


@dataclass
class AugmentationConfig:
    """Конфигурация аугментации данных."""
    use_augmentation: bool = True
    random_rotation: int = 15
    random_horizontal_flip: float = 0.5
    random_vertical_flip: float = 0.0
    color_jitter_brightness: float = 0.2
    color_jitter_contrast: float = 0.2
    color_jitter_saturation: float = 0.2
    color_jitter_hue: float = 0.1
    random_resized_crop_scale: Tuple[float, float] = (0.8, 1.0)
    random_erasing_prob: float = 0.1


@dataclass
class ExperimentConfig:
    """Полная конфигурация эксперимента."""
    experiment_name: str = "классификация_одежды"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    
    def to_dict(self):
        """Преобразовать конфигурацию в словарь."""
        return {
            'experiment_name': self.experiment_name,
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'augmentation': self.augmentation.__dict__
        }
