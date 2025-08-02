# Проект по компьютерному зрению

Этот проект содержит реализации трёх моделей компьютерного зрения:
1. Компактный конволюционный трансформер (CCT) для классификации изображений CIFAR-10
2. Модели сегментации дорожного покрытия (U-Net и на основе ResNet)
3. Оценка глубины изображения с помощью монокулярной камеры (Monodepth)


## Установка

1. Установка Poetry:
```bash
curl -sSL https://install.python-poetry.org | python3 -
```

2. Клонируйте репозиторий и установите зависимости:
```bash
git clone https://github.com/your-username/segmentation-project.git
cd segmentation-project
poetry install
```

3. Активируйте виртуальное окружение:
```bash
poetry shell
```

## Использование

### Запуск моделей
```bash
# Классификация CIFAR-10
poetry run python cct_cifar10/training/train_cifar.py

# Сегментация дороги
poetry run python road_segmentation/training/train_seg.py

# Оценка глубины
poetry run python monodepth/training/train.py
```

### Для разработки
```bash
# Проверка стиля кода
make lint

# Проверка типов
make typecheck

# Форматирование кода
make format
```