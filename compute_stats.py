#!/usr/bin/env python3
"""
Скрипт для вычисления статистик нормализации из датасета.
Запустите этот скрипт, чтобы увидеть, какие статистики у вашего датасета.
"""

import sys
import os
sys.path.append('experiments')

from experiments.train import compute_dataset_statistics

def main():
    """Вычисляет и выводит статистики нормализации для датасета."""
    
    # Путь к обучающим данным
    train_dir = "data/train"
    
    if not os.path.exists(train_dir):
        print(f"Ошибка: Директория {train_dir} не найдена!")
        return
    
    print("="*60)
    print("ВЫЧИСЛЕНИЕ СТАТИСТИК НОРМАЛИЗАЦИИ ДАТАСЕТА")
    print("="*60)
    
    # Вычисляем статистики
    mean, std = compute_dataset_statistics(train_dir, image_size=(224, 224))
    
    print("\n" + "="*60)
    print("РЕЗУЛЬТАТЫ:")
    print("="*60)
    print(f"Средние значения (mean): {mean}")
    print(f"Стандартные отклонения (std): {std}")
    
    print("\n" + "="*60)
    print("СРАВНЕНИЕ С IMAGENET:")
    print("="*60)
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    
    print(f"Ваш датасет:     mean={mean}")
    print(f"ImageNet:        mean={imagenet_mean}")
    print(f"Разница:         mean={[abs(m - im) for m, im in zip(mean, imagenet_mean)]}")
    print()
    print(f"Ваш датасет:     std={std}")
    print(f"ImageNet:        std={imagenet_std}")
    print(f"Разница:         std={[abs(s - is_) for s, is_ in zip(std, imagenet_std)]}")
    
    print("\n" + "="*60)
    print("РЕКОМЕНДАЦИИ:")
    print("="*60)
    
    # Анализируем разницу
    mean_diff = [abs(m - im) for m, im in zip(mean, imagenet_mean)]
    std_diff = [abs(s - is_) for s, is_ in zip(std, imagenet_std)]
    
    max_mean_diff = max(mean_diff)
    max_std_diff = max(std_diff)
    
    if max_mean_diff > 0.05 or max_std_diff > 0.05:
        print("✅ РЕКОМЕНДУЕТСЯ использовать статистики вашего датасета!")
        print("   Разница с ImageNet статистиками значительная.")
        print("   Это может улучшить качество обучения.")
    else:
        print("⚠️  ImageNet статистики подходят для вашего датасета.")
        print("   Разница незначительная, можно использовать любые.")
    
    print(f"\nДля использования статистик датасета установите в config.py:")
    print(f"use_dataset_normalization = True")

if __name__ == "__main__":
    main()

