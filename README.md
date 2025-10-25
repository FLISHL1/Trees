# 🍄 Классификация грибов: съедобные или ядовитые

Проект по машинному обучению с использованием деревьев решений для классификации грибов.

## 🚀 Быстрый старт

### 1. Установка зависимостей

```bash
# Активируйте виртуальное окружение (если используете)
source venv/bin/activate  # Linux/Mac
# или
venv\Scripts\activate  # Windows

# Установите зависимости
pip install -r requirements.txt
```

### 2. Запуск проекта

```bash
python mushroom_classification.py
```

## 🔧 Решение проблем

### Проблема с SSL сертификатами на macOS

Если вы получаете ошибку `SSL: CERTIFICATE_VERIFY_FAILED`, выполните:

```bash
# Для Python установленного через python.org
/Applications/Python\ 3.10/Install\ Certificates.command

# Или установите certifi
pip install --upgrade certifi
```

Скрипт автоматически попробует несколько методов загрузки данных:
1. Через библиотеку `ucimlrepo`
2. Прямая загрузка с обходом SSL
3. Классический датасет Mushroom

### Ручная загрузка датасета

Если автоматическая загрузка не работает:

1. Скачайте датасет вручную:
   - **Secondary Mushroom**: https://archive.ics.uci.edu/dataset/848
   - **Классический Mushroom**: https://archive.ics.uci.edu/dataset/73

2. Поместите CSV файл в директорию проекта

3. Измените функцию `load_data()` в коде:
```python
def load_data():
    print_section("1. ЗАГРУЗКА И ПЕРВИЧНЫЙ АНАЛИЗ ДАННЫХ")
    
    # Загрузка из локального файла
    df = pd.read_csv('путь_к_вашему_файлу.csv', delimiter=';')
    
    # Укажите название целевой колонки
    target_col = 'class'  # или другое название
    
    X = df.drop(columns=[target_col])
    y = df[[target_col]]
    
    print(f"✅ Датасет загружен из локального файла!")
    print(f"Размер: {X.shape}")
    
    return df, X, y
```

## 📦 Зависимости

- Python 3.8+
- numpy >= 1.21.0
- pandas >= 1.3.0
- scipy >= 1.7.0
- scikit-learn >= 1.0.0
- matplotlib >= 3.4.0
- seaborn >= 0.11.0
- ucimlrepo >= 0.0.3

## 📂 Структура результатов

После выполнения создается директория `mushroom_results/`:

```
mushroom_results/
├── figures/                          # Визуализации
│   ├── 01_target_distribution.png    # Распределение классов
│   ├── 02_categorical_features.png   # Категориальные признаки
│   ├── 03_feature_correlations.png   # Корреляции
│   ├── 04_baseline_confusion_matrix.png  # Матрица ошибок baseline
│   ├── 05_model_comparison.png       # Сравнение моделей
│   ├── 06_final_confusion_matrix.png # Финальная матрица ошибок
│   ├── 07_feature_importances.png    # Важность признаков
│   └── 08_permutation_importance.png # Permutation importance
├── model_comparison.csv              # Таблица сравнения моделей
├── error_analysis_report.txt         # Детальный анализ ошибок
└── final_report.txt                  # Итоговый отчет
```

## 🎯 Что делает скрипт

### 1. Загрузка и анализ данных
- Загрузка датасета из UCI ML Repository
- Анализ баланса классов, пропусков, дубликатов
- Визуализация распределений

### 2. Подготовка данных
- Стратифицированное разделение train/test (80/20)
- Кодирование категориальных признаков
- Обработка пропущенных значений

### 3. Базовая модель
- Decision Tree Classifier
- 5-Fold Cross-Validation
- Метрики с 95% доверительными интервалами

### 4. Feature Engineering
- Удаление признаков с низкой вариативностью
- One-Hot Encoding
- Создание агрегированных признаков

### 5. Ансамблевые модели
- **Random Forest** с настройкой гиперпараметров
- **Gradient Boosting** с настройкой гиперпараметров
- GridSearchCV для оптимизации

### 6. Оценка и анализ
- Сравнение всех моделей
- Матрицы ошибок
- Анализ типов ошибок
- Feature importance и Permutation importance

## 📊 Метрики

Для каждой модели рассчитываются:
- **Accuracy** - общая точность
- **Precision** - точность (weighted)
- **Recall** - полнота (weighted)
- **F1-Score** - гармоническое среднее (weighted)

Для финальной модели дополнительно:
- Матрица ошибок
- Метрики для каждого класса
- Classification report

## 🔬 Воспроизводимость

- Все random seed'ы зафиксированы (`RANDOM_STATE = 42`)
- Детерминированное разделение данных
- Стратифицированная кросс-валидация

## 💡 Основные результаты

Скрипт выполняет полный цикл ML проекта:

1. ✅ Загружает и анализирует данные
2. ✅ Обучает базовую модель (Decision Tree)
3. ✅ Проводит feature engineering
4. ✅ Обучает и настраивает ансамблевые модели
5. ✅ Сравнивает модели по метрикам
6. ✅ Анализирует ошибки и важность признаков
7. ✅ Генерирует визуализации и отчеты

## 🛠️ Возможные улучшения

- Использование RandomizedSearchCV для более широкого поиска
- Дополнительные методы кодирования (Target Encoding, WOE)
- Ансамбли ансамблей (Stacking, Voting)
- Балансировка классов (SMOTE, ADASYN)
- Настройка порогов классификации

