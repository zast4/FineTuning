"""Основной скрипт обучения моделей для классификации одежды."""

import os
import json
import random
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder
import timm
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

from config import ExperimentConfig, ModelConfig


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_dataset_statistics(data_dir: str, image_size: tuple = (224, 224)) -> tuple:
    """
    Вычисляет средние значения и стандартные отклонения для нормализации
    на основе всех изображений в датасете.
    """
    
    # Простая трансформация без нормализации
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor()
    ])
    
    # Загружаем датасет
    dataset = ImageFolder(data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
    
    # Переменные для накопления статистик
    mean = torch.zeros(3)
    std = torch.zeros(3)
    total_samples = 0
    
    with torch.no_grad():
        for images, _ in tqdm(dataloader, desc="Вычисление статистик"):
            # images shape: [batch_size, 3, height, width]
            batch_size = images.size(0)
            images = images.view(batch_size, images.size(1), -1)
            
            # Вычисляем среднее по пикселям для каждого канала
            mean += images.mean(2).sum(0)
            total_samples += batch_size
    
    # Вычисляем общее среднее
    mean /= total_samples
    
    # Теперь вычисляем стандартное отклонение
    with torch.no_grad():
        for images, _ in tqdm(dataloader, desc="Вычисление стандартного отклонения"):
            batch_size = images.size(0)
            images = images.view(batch_size, images.size(1), -1)
            
            # Вычисляем сумму квадратов отклонений
            std += ((images - mean.unsqueeze(0).unsqueeze(2)) ** 2).sum(2).sum(0)
    
    # Вычисляем стандартное отклонение
    std = torch.sqrt(std / (total_samples * image_size[0] * image_size[1]))
    
    mean_list = mean.tolist()
    std_list = std.tolist()
    
    return mean_list, std_list


def get_data_transforms(config: ExperimentConfig):
    """
    Создает пайплайны трансформации данных для обучения и валидации.
    """
    # Вычисляем статистики нормализации
    dataset_mean, dataset_std = compute_dataset_statistics(
            config.data.train_dir, 
            config.data.image_size
        )
    config.data.normalize_mean = dataset_mean
    config.data.normalize_std = dataset_std
    train_transform_list = []  # Список трансформаций для обучающих данных
    
    # Проверяем, нужно ли применять аугментацию данных
    if config.augmentation.use_augmentation:
        # Случайно вырезает область изображения и изменяет её размер
        # scale=(0.8, 1.0) означает, что вырезается от 80% до 100% от исходного размера
        train_transform_list.extend([
            transforms.RandomResizedCrop(
                config.data.image_size[0],  # Целевой размер (224x224)
                scale=config.augmentation.random_resized_crop_scale  # (0.8, 1.0)
            ),
            # Переворачивает изображение по горизонтали с заданной вероятностью
            transforms.RandomHorizontalFlip(p=config.augmentation.random_horizontal_flip),  # 0.5 = 50%
        ])
        
        # Переворачивает изображение по вертикали
        if config.augmentation.random_vertical_flip > 0:
            train_transform_list.append(
                transforms.RandomVerticalFlip(p=config.augmentation.random_vertical_flip)
            )
        
        # Поворачивает изображение на случайный угол
        if config.augmentation.random_rotation > 0:
            train_transform_list.append(
                transforms.RandomRotation(config.augmentation.random_rotation)
            )
        
        # Случайно изменяет яркость, контраст, насыщенность и оттенок
        train_transform_list.append(
            transforms.ColorJitter(
                brightness=config.augmentation.color_jitter_brightness,  
                contrast=config.augmentation.color_jitter_contrast,    
                saturation=config.augmentation.color_jitter_saturation, 
                hue=config.augmentation.color_jitter_hue               
            )
        )
    else:
        # Если аугментация отключена, просто изменяем размер изображения
        train_transform_list.append(transforms.Resize(config.data.image_size))
    
    train_transform_list.extend([
        # Преобразование PIL изображения в тензор PyTorch (значения 0-1)
        transforms.ToTensor(),
        # Нормализация по каналам RGB с использованием ImageNet статистик
        # Это помогает модели быстрее сходиться и лучше обобщать
        transforms.Normalize(
            mean=config.data.normalize_mean,  # [0.485, 0.456, 0.406] для RGB
            std=config.data.normalize_std     # [0.229, 0.224, 0.225] для RGB
        )
    ])
    
    # Случайно стирает прямоугольную область изображения
    if config.augmentation.use_augmentation and config.augmentation.random_erasing_prob > 0:
        train_transform_list.append(
            transforms.RandomErasing(p=config.augmentation.random_erasing_prob) 
        )
    
    # Создаем финальный пайплайн для обучающих данных
    train_transform = transforms.Compose(train_transform_list)
    
    # Использует только базовые преобразования без аугментации
    val_transform = transforms.Compose([
        # Сначала увеличиваем изображение до 256x256
        transforms.Resize((256, 256)),
        # Затем вырезаем центральную часть размером 224x224
        transforms.CenterCrop(config.data.image_size),
        # Преобразуем в тензор
        transforms.ToTensor(),
        # Нормализуем теми же параметрами, что и для обучения
        transforms.Normalize(
            mean=config.data.normalize_mean,
            std=config.data.normalize_std
        )
    ])
    
    return train_transform, val_transform


def create_data_loaders(config: ExperimentConfig):
    """Создание загрузчиков данных для обучения, валидации и тестирования."""
    train_transform, val_transform = get_data_transforms(config)
    
    # Загрузка обучающих данных
    train_dataset = ImageFolder(config.data.train_dir, transform=train_transform)
    
    # Разделение на обучение и валидацию
    total_size = len(train_dataset)
    train_size = int(config.data.train_split * total_size)
    val_size = total_size - train_size
    
    train_subset, val_subset = random_split(
        train_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.training.seed)
    )
    
    # Применение валидационного преобразования к валидационному подмножеству
    val_dataset = ImageFolder(config.data.train_dir, transform=val_transform)
    val_subset.dataset = val_dataset
    
    # Загрузка тестовых данных
    test_dataset = ImageFolder(config.data.test_dir, transform=val_transform)
    
    # Создание загрузчиков данных
    train_loader = DataLoader(
        train_subset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, train_dataset.classes


def create_model(config: ModelConfig, device: str):
    """Создание и настройка модели."""
    model = timm.create_model(
        config.model_name,
        pretrained=config.pretrained,
        num_classes=config.num_classes,
        drop_rate=config.dropout_rate
    )
    
    # Заморозка слоёв если указано
    if config.freeze_layers:
        for param in model.parameters():
            param.requires_grad = False
        
        # Размораживание головы классификатора
        if hasattr(model, 'classifier'):
            for param in model.classifier.parameters():
                param.requires_grad = True
        elif hasattr(model, 'fc'):
            for param in model.fc.parameters():
                param.requires_grad = True
        elif hasattr(model, 'head'):
            for param in model.head.parameters():
                param.requires_grad = True
    
    return model.to(device)


def get_optimizer(model: nn.Module, config: ExperimentConfig):
    """Получение оптимизатора на основе конфигурации."""
    params = filter(lambda p: p.requires_grad, model.parameters())
    
    if config.training.optimizer == 'adam':
        optimizer = optim.Adam(
            params,
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
    elif config.training.optimizer == 'adamw':
        optimizer = optim.AdamW(
            params,
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
    elif config.training.optimizer == 'sgd':
        optimizer = optim.SGD(
            params,
            lr=config.training.learning_rate,
            momentum=0.9,
            weight_decay=config.training.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.training.optimizer}")
    
    return optimizer


def get_scheduler(optimizer: optim.Optimizer, config: ExperimentConfig, train_loader_len: int):
    """Получение планировщика скорости обучения на основе конфигурации."""
    if config.training.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.training.num_epochs
        )
    elif config.training.scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=5,
            gamma=config.training.scheduler_factor
        )
    elif config.training.scheduler == 'exponential':
        scheduler = optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=0.95
        )
    elif config.training.scheduler == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            patience=config.training.scheduler_patience,
            factor=config.training.scheduler_factor
        )
    else:
        scheduler = None
    
    return scheduler


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
    config: ExperimentConfig
) -> Tuple[float, float]:
    """Обучение за одну эпоху."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        loss.backward()
        
        if config.training.gradient_clip_val:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.gradient_clip_val)
        
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: str
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Валидация модели."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in tqdm(val_loader, desc='Validation'):
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = accuracy_score(all_targets, all_preds) * 100
    
    return epoch_loss, epoch_acc, np.array(all_targets), np.array(all_preds)


def unfreeze_model(model: nn.Module, config: ModelConfig):
    """Разморозка всех слоёв модели."""
    for param in model.parameters():
        param.requires_grad = True
    print("Модель разморожена - все слои теперь обучаются")


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    loss: float,
    acc: float,
    config: ExperimentConfig,
    is_best: bool = False
):
    """Сохранение чекпоинта модели."""
    checkpoint_dir = Path(config.training.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'accuracy': acc,
        'config': config.to_dict()
    }
    
    if is_best:
        torch.save(checkpoint, checkpoint_dir / 'best_model.pth')
    
    torch.save(checkpoint, checkpoint_dir / f'checkpoint_epoch_{epoch}.pth')


def plot_training_curves(history: Dict, save_path: str):
    """Построить и сохранить кривые обучения."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # График потерь
    axes[0].plot(history['train_loss'], label='Обучение')
    axes[0].plot(history['val_loss'], label='Валидация')
    axes[0].set_xlabel('Эпоха')
    axes[0].set_ylabel('Потери')
    axes[0].set_title('Потери при обучении и валидации')
    axes[0].legend()
    axes[0].grid(True)
    
    # График точности
    axes[1].plot(history['train_acc'], label='Обучение')
    axes[1].plot(history['val_acc'], label='Валидация')
    axes[1].set_xlabel('Эпоха')
    axes[1].set_ylabel('Точность (%)')
    axes[1].set_title('Точность при обучении и валидации')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_confusion_matrix(targets: np.ndarray, predictions: np.ndarray, classes: list, save_path: str):
    """Построить и сохранить матрицу ошибок."""
    cm = confusion_matrix(targets, predictions)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Предсказано')
    plt.ylabel('Истинное')
    plt.title('Матрица ошибок')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def export_to_onnx(model: nn.Module, config: ExperimentConfig, save_path: str):
    """Экспорт модели в формат ONNX."""
    model.eval()
    dummy_input = torch.randn(1, 3, *config.data.image_size, device=config.training.device)
    
    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    print(f"Модель экспортирована в {save_path}")


def main(args):
    """Основная функция обучения."""
    # Загрузка конфигурации
    config = ExperimentConfig()
    if args.model:
        config.model.model_name = args.model
    if args.epochs:
        config.training.num_epochs = args.epochs
    if args.batch_size:
        config.data.batch_size = args.batch_size
    if args.learning_rate:
        config.training.learning_rate = args.learning_rate
    
    # Установка имени эксперимента с отметкой времени
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config.experiment_name = f"{config.model.model_name}_{timestamp}"
    
    # Создание отдельных папок для каждой модели
    model_log_dir = f"./logs/{config.model.model_name}_{timestamp}"
    model_checkpoint_dir = f"./checkpoints/{config.model.model_name}_{timestamp}"
    config.training.log_dir = model_log_dir
    config.training.checkpoint_dir = model_checkpoint_dir
    
    # Создание директорий
    Path(config.training.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(config.training.log_dir).mkdir(parents=True, exist_ok=True)
    
    # Установка seed для воспроизводимости
    set_seed(config.training.seed)
    
    # Создание data loaders
    print("Загрузка данных...")
    train_loader, val_loader, test_loader, classes = create_data_loaders(config)
    print(f"Классы: {classes}")
    print(f"Батчей обучения: {len(train_loader)}, Батчей валидации: {len(val_loader)}, Батчей теста: {len(test_loader)}")
    
    # Создание модели
    print(f"Создание модели: {config.model.model_name}")
    model = create_model(config.model, config.training.device)
    
    # Настройка обучения
    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config, len(train_loader))
    
    # История обучения
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0
    patience_counter = 0
    
    # Цикл обучения
    print("Начало обучения...")
    for epoch in range(config.training.num_epochs):
        print(f"\nЭпоха [{epoch+1}/{config.training.num_epochs}]")
        
        # Проверка необходимости размораживания модели
        if (config.model.freeze_layers and 
            config.model.unfreeze_after_epoch and 
            epoch == config.model.unfreeze_after_epoch):
            unfreeze_model(model, config.model)
            # Пересоздание оптимизатора со всеми параметрами
            optimizer = get_optimizer(model, config)
            scheduler = get_scheduler(optimizer, config, len(train_loader))
        
        # Обучение
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, 
            config.training.device, config
        )
        
        # Валидация
        val_loss, val_acc, val_targets, val_preds = validate(
            model, val_loader, criterion, config.training.device
        )
        
        # Обновление планировщика
        if scheduler:
            if config.training.scheduler == 'plateau':
                scheduler.step(val_loss)
            else:
                scheduler.step()
        
        # Логирование результатов
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Потери обучения: {train_loss:.4f}, Точность обучения: {train_acc:.2f}%")
        print(f"Потери валидации: {val_loss:.4f}, Точность валидации: {val_acc:.2f}%")
        
        # Сохранение чекпоинта
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            patience_counter = 0
            save_checkpoint(model, optimizer, epoch, val_loss, val_acc, config, is_best=True)
        else:
            patience_counter += 1
        
        if not config.training.save_best_only:
            save_checkpoint(model, optimizer, epoch, val_loss, val_acc, config, is_best=False)
        
        # Ранняя остановка
        if patience_counter >= config.training.early_stopping_patience:
            print(f"Ранняя остановка после {epoch+1} эпох")
            break
    
    # Загрузка лучшей модели для финальной оценки
    print("\nЗагрузка лучшей модели для финальной оценки...")
    checkpoint = torch.load(Path(config.training.checkpoint_dir) / 'best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Финальная оценка на тесте
    test_loss, test_acc, test_targets, test_preds = validate(
        model, test_loader, criterion, config.training.device
    )
    print(f"\nПотери на тесте: {test_loss:.4f}, Точность на тесте: {test_acc:.2f}%")
    
    # Сохранение графиков
    log_dir = Path(config.training.log_dir)
    plot_training_curves(history, log_dir / 'training_curves.png')
    plot_confusion_matrix(test_targets, test_preds, classes, log_dir / 'confusion_matrix.png')
    
    # Сохранение отчёта о классификации
    report = classification_report(test_targets, test_preds, target_names=classes)
    with open(log_dir / 'classification_report.txt', 'w') as f:
        f.write(report)
    print("\nОтчёт о классификации:")
    print(report)
    
    # Экспорт в ONNX
    if args.export_onnx:
        onnx_path = Path(config.training.checkpoint_dir) / 'model.onnx'
        export_to_onnx(model, config, str(onnx_path))
    
    # Сохранение конфигурации
    with open(log_dir / 'config.json', 'w') as f:
        json.dump(config.to_dict(), f, indent=2)
    
    print(f"\nОбучение завершено! Лучшая точность на валидации: {best_val_acc:.2f}%")
    print(f"Результаты сохранены в {config.training.log_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Обучение модели классификации одежды')
    parser.add_argument('--model', type=str, help='Название модели из timm')
    parser.add_argument('--epochs', type=int, help='Количество эпох')
    parser.add_argument('--batch-size', type=int, help='Размер батча')
    parser.add_argument('--learning-rate', type=float, help='Скорость обучения')
    parser.add_argument('--export-onnx', action='store_true', help='Экспортировать модель в ONNX')
    
    args = parser.parse_args()
    main(args)
