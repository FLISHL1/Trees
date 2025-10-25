import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, confusion_matrix,
                             classification_report)
from sklearn.inspection import permutation_importance

import os
from datetime import datetime

# Константы для воспроизводимости
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Создание директории для сохранения результатов
OUTPUT_DIR = "mushroom_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)


def print_section(title):
    """Красивый вывод заголовков разделов"""
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80 + "\n")


def load_data():
    """
    1. ЗАГРУЗКА И ОПИСАНИЕ ДАННЫХ
    """
    print_section("1. ЗАГРУЗКА И ПЕРВИЧНЫЙ АНАЛИЗ ДАННЫХ")

    # Загрузка через ucimlrepo
    import ssl

    ssl._create_default_https_context = ssl._create_unverified_context  # временное решение
    from ucimlrepo import fetch_ucirepo
    print("📥 Загружаем датасет Secondary Mushroom из UCI ML Repository...")
    secondary_mushroom = fetch_ucirepo(id=848)

    X = secondary_mushroom.data.features
    y = secondary_mushroom.data.targets

    print("\n✅ Датасет успешно загружен!")
    print(f"\nРазмер признаков: {X.shape}")
    print(f"Размер целевой переменной: {y.shape}")

    # Объединяем для удобства анализа
    df = pd.concat([X, y], axis=1)

    return df, X, y


def exploratory_data_analysis(df, X, y):
    """
    2. РАЗВЕДОЧНЫЙ АНАЛИЗ ДАННЫХ (EDA)
    """
    print_section("2. РАЗВЕДОЧНЫЙ АНАЛИЗ ДАННЫХ (EDA)")

    # Основная информация
    print("📊 Основная информация о датасете:")
    print(f"   • Количество объектов: {len(df)}")
    print(f"   • Количество признаков: {X.shape[1]}")
    print(f"   • Целевая переменная: {y.columns[0]}")

    # Типы данных
    print("\n📋 Типы признаков:")
    print(df.dtypes.value_counts())

    # Пропущенные значения
    print("\n🔍 Проверка на пропущенные значения:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"   ⚠️  Обнаружено пропущенных значений: {missing.sum()}")
        print("\nРаспределение пропусков по признакам:")
        print(missing[missing > 0].sort_values(ascending=False))
    else:
        print("   ✅ Пропущенных значений не обнаружено")

    # Дубликаты
    print("\n🔍 Проверка на дубликаты:")
    duplicates = df.duplicated().sum()
    print(f"   • Количество дубликатов: {duplicates}")
    if duplicates > 0:
        print(f"   ⚠️  Обнаружено {duplicates} дубликатов ({duplicates / len(df) * 100:.2f}%)")

    # Баланс классов
    print("\n⚖️  Баланс целевой переменной:")
    target_col = y.columns[0]
    class_counts = df[target_col].value_counts()
    print(class_counts)
    print(f"\nПропорции классов:")
    for cls, count in class_counts.items():
        print(f"   • {cls}: {count / len(df) * 100:.2f}%")

    # Проверка на дисбаланс
    balance_ratio = class_counts.max() / class_counts.min()
    print(f"\nСоотношение классов: {balance_ratio:.2f}:1")
    if balance_ratio > 1.5:
        print("   ⚠️  Обнаружен дисбаланс классов!")
    else:
        print("   ✅ Классы сбалансированы")

    # Категориальные признаки
    print("\n📑 Категориальные признаки:")
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    print(f"   • Количество категориальных признаков: {len(categorical_features)}")
    print(f"   • Список: {categorical_features[:10]}..." if len(
        categorical_features) > 10 else f"   • Список: {categorical_features}")

    # Числовые признаки
    numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
    print(f"\n🔢 Числовые признаки:")
    print(f"   • Количество числовых признаков: {len(numerical_features)}")
    if len(numerical_features) > 0:
        print(f"   • Список: {numerical_features[:10]}..." if len(
            numerical_features) > 10 else f"   • Список: {numerical_features}")

    # Уникальные значения в категориальных признаках
    print("\n🎯 Уникальные значения в категориальных признаках:")
    for col in categorical_features[:5]:  # Показываем только первые 5
        unique_count = df[col].nunique()
        print(f"   • {col}: {unique_count} уникальных значений")

    # Визуализация
    visualize_data(df, X, y, categorical_features, numerical_features)

    return categorical_features, numerical_features


def visualize_data(df, X, y, categorical_features, numerical_features):
    """Визуализация данных"""
    print("\n📊 Создание визуализаций...")

    target_col = y.columns[0]

    # 1. Распределение целевой переменной
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Countplot
    y_counts = df[target_col].value_counts()
    axes[0].bar(range(len(y_counts)), y_counts.values, color=['#2ecc71', '#e74c3c'])
    axes[0].set_xlabel('Класс', fontsize=12)
    axes[0].set_ylabel('Количество', fontsize=12)
    axes[0].set_title('Распределение целевой переменной', fontsize=14, fontweight='bold')
    axes[0].set_xticks(range(len(y_counts)))
    axes[0].set_xticklabels(y_counts.index)
    axes[0].grid(axis='y', alpha=0.3)

    # Pie chart
    colors = ['#2ecc71', '#e74c3c']
    axes[1].pie(y_counts.values, labels=y_counts.index, autopct='%1.1f%%',
                colors=colors, startangle=90)
    axes[1].set_title('Пропорции классов', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/01_target_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Распределение категориальных признаков (топ-6)
    if len(categorical_features) > 0:
        n_features = min(6, len(categorical_features))
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()

        for i, col in enumerate(categorical_features[:n_features]):
            value_counts = df[col].value_counts().head(10)
            axes[i].barh(range(len(value_counts)), value_counts.values, color='steelblue')
            axes[i].set_yticks(range(len(value_counts)))
            axes[i].set_yticklabels(value_counts.index)
            axes[i].set_xlabel('Количество')
            axes[i].set_title(f'{col}', fontweight='bold')
            axes[i].grid(axis='x', alpha=0.3)

        # Скрыть неиспользуемые subplot'ы
        for i in range(n_features, 6):
            axes[i].axis('off')

        plt.suptitle('Распределение категориальных признаков (топ-6)',
                     fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/figures/02_categorical_features.png", dpi=300, bbox_inches='tight')
        plt.close()

    # 3. Корреляция числовых признаков с целевой переменной
    if len(numerical_features) > 0:
        # Кодируем целевую переменную для корреляции
        le = LabelEncoder()
        y_encoded = le.fit_transform(df[target_col])

        correlations = []
        for col in numerical_features:
            corr = np.corrcoef(df[col], y_encoded)[0, 1]
            correlations.append(corr)

        corr_df = pd.DataFrame({
            'feature': numerical_features,
            'correlation': correlations
        }).sort_values('correlation', key=abs, ascending=False)

        plt.figure(figsize=(10, 6))
        colors_corr = ['#e74c3c' if x < 0 else '#2ecc71' for x in corr_df['correlation']]
        plt.barh(range(len(corr_df)), corr_df['correlation'], color=colors_corr)
        plt.yticks(range(len(corr_df)), corr_df['feature'])
        plt.xlabel('Корреляция с целевой переменной', fontsize=12)
        plt.title('Корреляция числовых признаков с целевой переменной',
                  fontsize=14, fontweight='bold')
        plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/figures/03_feature_correlations.png", dpi=300, bbox_inches='tight')
        plt.close()

    print("   ✅ Визуализации сохранены в директорию", f"{OUTPUT_DIR}/figures/")


def prepare_data(df, X, y, categorical_features):
    """
    3. ПОДГОТОВКА ДАННЫХ
    Разделение на train/test и кодирование признаков
    """
    print_section("3. ПОДГОТОВКА ДАННЫХ")

    # Удаление дубликатов если есть
    if df.duplicated().sum() > 0:
        print(f"🧹 Удаляем {df.duplicated().sum()} дубликатов...")
        df = df.drop_duplicates()
        X = df.drop(columns=y.columns)
        y = df[y.columns]

    # Обработка пропущенных значений
    if X.isnull().sum().sum() > 0:
        print("🧹 Заполняем пропущенные значения...")
        for col in X.columns:
            if X[col].dtype == 'object':
                X[col].fillna(X[col].mode()[0], inplace=True)
            else:
                X[col].fillna(X[col].median(), inplace=True)

    # Кодирование целевой переменной
    target_col = y.columns[0]
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y[target_col])

    print(f"📝 Маппинг целевой переменной:")
    for i, class_name in enumerate(le_target.classes_):
        print(f"   • {class_name} → {i}")

    # Разделение на train и test
    print(f"\n✂️  Разделение данных на train и test (80/20, stratified):")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_encoded
    )

    print(f"   • Train set: {len(X_train)} объектов ({len(X_train) / len(X) * 100:.1f}%)")
    print(f"   • Test set: {len(X_test)} объектов ({len(X_test) / len(X) * 100:.1f}%)")

    # Проверка баланса в train и test
    print(f"\n⚖️  Баланс классов в train:")
    train_balance = pd.Series(y_train).value_counts(normalize=True)
    for cls, prop in train_balance.items():
        print(f"   • Класс {cls}: {prop * 100:.2f}%")

    print(f"\n⚖️  Баланс классов в test:")
    test_balance = pd.Series(y_test).value_counts(normalize=True)
    for cls, prop in test_balance.items():
        print(f"   • Класс {cls}: {prop * 100:.2f}%")

    return X_train, X_test, y_train, y_test, le_target, categorical_features


def encode_features_basic(X_train, X_test, categorical_features):
    """
    Базовое кодирование признаков (Label Encoding)
    """
    print("\n🔢 Кодирование категориальных признаков (Label Encoding)...")

    X_train_encoded = X_train.copy()
    X_test_encoded = X_test.copy()

    label_encoders = {}
    for col in categorical_features:
        if col in X_train_encoded.columns:
            le = LabelEncoder()
            X_train_encoded[col] = le.fit_transform(X_train_encoded[col].astype(str))
            X_test_encoded[col] = le.transform(X_test_encoded[col].astype(str))
            label_encoders[col] = le

    print(f"   ✅ Закодировано {len(label_encoders)} категориальных признаков")

    return X_train_encoded, X_test_encoded, label_encoders


def baseline_model(X_train, X_test, y_train, y_test):
    """
    4. БАЗОВАЯ МОДЕЛЬ (BASELINE)
    Decision Tree без настройки гиперпараметров
    """
    print_section("4. БАЗОВАЯ МОДЕЛЬ - DECISION TREE")

    print("🌳 Обучение базовой модели DecisionTreeClassifier...")
    print("   • Параметры: по умолчанию (без ограничений)")
    print("   • Валидация: Stratified 5-Fold Cross-Validation")

    # Обучение модели
    baseline_dt = DecisionTreeClassifier(random_state=RANDOM_STATE)

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("\n📊 Выполняем кросс-валидацию...")
    cv_scores = {
        'accuracy': cross_val_score(baseline_dt, X_train, y_train, cv=cv, scoring='accuracy'),
        'precision': cross_val_score(baseline_dt, X_train, y_train, cv=cv, scoring='precision_weighted'),
        'recall': cross_val_score(baseline_dt, X_train, y_train, cv=cv, scoring='recall_weighted'),
    }

    # Обучение на всем train set
    baseline_dt.fit(X_train, y_train)

    # Предсказания
    y_pred_train = baseline_dt.predict(X_train)
    y_pred_test = baseline_dt.predict(X_test)

    # Метрики
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ БАЗОВОЙ МОДЕЛИ (Cross-Validation)")
    print("=" * 60)

    for metric_name, scores in cv_scores.items():
        mean = scores.mean()
        std = scores.std()
        # 95% доверительный интервал
        ci = 1.96 * std / np.sqrt(len(scores))
        print(f"\n{metric_name.upper()}:")
        print(f"   • Среднее: {mean:.4f}")
        print(f"   • Std: {std:.4f}")
        print(f"   • 95% CI: [{mean - ci:.4f}, {mean + ci:.4f}]")

    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ НА ТЕСТОВОЙ ВЫБОРКЕ")
    print("=" * 60)

    test_metrics = {
        'Accuracy': accuracy_score(y_test, y_pred_test),
        'Precision (weighted)': precision_score(y_test, y_pred_test, average='weighted'),
        'Recall (weighted)': recall_score(y_test, y_pred_test, average='weighted'),
    }

    for metric_name, value in test_metrics.items():
        print(f"   • {metric_name}: {value:.4f}")

    # Проверка на переобучение
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    print(f"\n📈 Проверка на переобучение:")
    print(f"   • Train accuracy: {train_acc:.4f}")
    print(f"   • Test accuracy: {test_acc:.4f}")
    print(f"   • Разница: {train_acc - test_acc:.4f}")

    if train_acc - test_acc > 0.05:
        print("   ⚠️  Обнаружено переобучение!")

    # Матрица ошибок
    cm = confusion_matrix(y_test, y_pred_test)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
    plt.title('Матрица ошибок - Базовая модель', fontsize=14, fontweight='bold')
    plt.ylabel('Истинный класс')
    plt.xlabel('Предсказанный класс')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/04_baseline_confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("\n   ✅ Матрица ошибок сохранена")

    # Глубина дерева
    print(f"\n🌲 Характеристики дерева:")
    print(f"   • Глубина дерева: {baseline_dt.get_depth()}")
    print(f"   • Количество листьев: {baseline_dt.get_n_leaves()}")

    return baseline_dt, test_metrics


def feature_engineering(X_train, X_test, categorical_features):
    """
    5. РАБОТА С ПРИЗНАКАМИ (FEATURE ENGINEERING)
    """
    print_section("5. РАБОТА С ПРИЗНАКАМИ (FEATURE ENGINEERING)")

    X_train_fe = X_train.copy()
    X_test_fe = X_test.copy()

    # Стратегия 1: Удаление признаков с низкой вариативностью
    print("📋 Стратегия 1: Удаление почти постоянных признаков")
    print("   Обоснование: Признаки с низкой вариативностью не несут полезной информации")
    print("   и могут привести к переобучению.")

    low_variance_features = []
    threshold = 0.01  # Порог для удаления

    for col in X_train_fe.columns:
        if col in categorical_features:
            # Для категориальных признаков
            value_counts = X_train_fe[col].value_counts(normalize=True)
            if value_counts.iloc[0] > (1 - threshold):  # Если один класс доминирует
                low_variance_features.append(col)
        else:
            # Для числовых признаков
            if X_train_fe[col].std() < threshold:
                low_variance_features.append(col)

    if low_variance_features:
        print(f"   • Обнаружено {len(low_variance_features)} признаков с низкой вариативностью")
        print(f"   • Удаляем: {low_variance_features[:5]}..." if len(low_variance_features) > 5
              else f"   • Удаляем: {low_variance_features}")
        X_train_fe = X_train_fe.drop(columns=low_variance_features)
        X_test_fe = X_test_fe.drop(columns=low_variance_features)
    else:
        print("   • Признаков с низкой вариативностью не обнаружено")

    # Кодирование категориальных признаков
    print("\n📋 Стратегия 2: One-Hot Encoding для категориальных признаков")
    print("   Обоснование: One-Hot Encoding лучше подходит для признаков без естественного")
    print("   порядка и помогает моделям лучше понимать категориальные данные.")
    print("   Предотвращение утечки: fit только на train, transform на train и test.")

    categorical_cols_remaining = [col for col in categorical_features
                                  if col in X_train_fe.columns]

    if categorical_cols_remaining:
        print(f"   • Применяем One-Hot Encoding к {len(categorical_cols_remaining)} признакам")

        # One-Hot Encoding
        X_train_fe = pd.get_dummies(X_train_fe, columns=categorical_cols_remaining,
                                    drop_first=True)
        X_test_fe = pd.get_dummies(X_test_fe, columns=categorical_cols_remaining,
                                   drop_first=True)

        # Выравниваем колонки в train и test
        missing_cols = set(X_train_fe.columns) - set(X_test_fe.columns)
        for col in missing_cols:
            X_test_fe[col] = 0

        # Удаляем лишние колонки в test
        extra_cols = set(X_test_fe.columns) - set(X_train_fe.columns)
        if extra_cols:
            X_test_fe = X_test_fe.drop(columns=extra_cols)

        # Убедимся, что порядок колонок одинаковый
        X_test_fe = X_test_fe[X_train_fe.columns]

        print(f"   • После кодирования: {X_train_fe.shape[1]} признаков")

    return X_train_fe, X_test_fe


def train_ensemble_models(X_train, X_test, y_train, y_test):
    """
    6. ОБУЧЕНИЕ И НАСТРОЙКА АНСАМБЛЕВЫХ МОДЕЛЕЙ
    """
    print_section("6. ОБУЧЕНИЕ АНСАМБЛЕВЫХ МОДЕЛЕЙ")

    results = {}

    # ========================
    # RANDOM FOREST
    # ========================
    print("🌲 RANDOM FOREST")
    print("-" * 60)
    print("Описание: Ансамбль деревьев решений с бэггингом")
    print("Гиперпараметры для поиска:")
    print("   • n_estimators: количество деревьев в лесу")
    print("   • max_depth: максимальная глубина каждого дерева")
    print("   • min_samples_split: минимальное количество объектов для разделения узла")
    print("   • min_samples_leaf: минимальное количество объектов в листе")
    print("   • max_features: количество признаков для поиска лучшего разделения")

    print("\nСтратегия поиска: GridSearchCV с 3-fold cross-validation")

    param_grid_rf = {
        'n_estimators': [5, 10, 15],
        'max_depth': [5, 10, 15],
        'min_samples_split': [2, 3, 6],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }

    print(f"   • Всего комбинаций: {np.prod([len(v) for v in param_grid_rf.values()])}")
    print("\n⏳ Начинаем поиск (это может занять время)...")

    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)

    grid_search_rf = GridSearchCV(
        rf, param_grid_rf,
        cv=3,
        scoring='accuracy',
        n_jobs=-1,
        verbose=0
    )

    grid_search_rf.fit(X_train, y_train)

    print(f"\n✅ Поиск завершен!")
    print(f"   • Лучшие параметры: {grid_search_rf.best_params_}")
    print(f"   • Лучший CV score: {grid_search_rf.best_score_:.4f}")

    # Обучение с лучшими параметрами
    best_rf = grid_search_rf.best_estimator_
    y_pred_rf = best_rf.predict(X_test)

    results['Random Forest'] = {
        'model': best_rf,
        'best_params': grid_search_rf.best_params_,
        'cv_score': grid_search_rf.best_score_,
        'y_pred': y_pred_rf,
        'accuracy': accuracy_score(y_test, y_pred_rf),
        'precision': precision_score(y_test, y_pred_rf, average='weighted'),
        'recall': recall_score(y_test, y_pred_rf, average='weighted'),
    }

    print("\nМетрики на тестовой выборке:")
    print(f"   • Accuracy: {results['Random Forest']['accuracy']:.4f}")
    print(f"   • Precision: {results['Random Forest']['precision']:.4f}")
    print(f"   • Recall: {results['Random Forest']['recall']:.4f}")

    # ========================
    # GRADIENT BOOSTING
    # ========================
    print("\n" + "=" * 60)
    print("📈 GRADIENT BOOSTING")
    print("-" * 60)
    print("Описание: Последовательный ансамбль деревьев, где каждое")
    print("последующее дерево исправляет ошибки предыдущих")
    print("\nГиперпараметры для поиска:")
    print("   • n_estimators: количество деревьев")
    print("   • learning_rate: скорость обучения")
    print("   • max_depth: максимальная глубина деревьев")
    print("   • min_samples_split: минимальное количество объектов для разделения")
    print("   • subsample: доля объектов для обучения каждого дерева")

    print("\nСтратегия поиска: GridSearchCV с 3-fold cross-validation")

    param_grid_gb = {
        'n_estimators': [5, 10, 15],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [5, 10, 15],
        'min_samples_split': [2, 4, 6],
        'subsample': [0.8, 0.9, 1.0]
    }

    print(f"   • Всего комбинаций: {np.prod([len(v) for v in param_grid_gb.values()])}")
    print("\n⏳ Начинаем поиск (это может занять время)...")

    gb = GradientBoostingClassifier(random_state=RANDOM_STATE)

    grid_search_gb = GridSearchCV(
        gb, param_grid_gb,
        cv=3,
        scoring='accuracy',
        n_jobs=-1,
        verbose=0
    )

    grid_search_gb.fit(X_train, y_train)

    print(f"\n✅ Поиск завершен!")
    print(f"   • Лучшие параметры: {grid_search_gb.best_params_}")
    print(f"   • Лучший CV score: {grid_search_gb.best_score_:.4f}")

    # Обучение с лучшими параметрами
    best_gb = grid_search_gb.best_estimator_
    y_pred_gb = best_gb.predict(X_test)

    results['Gradient Boosting'] = {
        'model': best_gb,
        'best_params': grid_search_gb.best_params_,
        'cv_score': grid_search_gb.best_score_,
        'y_pred': y_pred_gb,
        'accuracy': accuracy_score(y_test, y_pred_gb),
        'precision': precision_score(y_test, y_pred_gb, average='weighted'),
        'recall': recall_score(y_test, y_pred_gb, average='weighted'),
    }

    print("\nМетрики на тестовой выборке:")
    print(f"   • Accuracy: {results['Gradient Boosting']['accuracy']:.4f}")
    print(f"   • Precision: {results['Gradient Boosting']['precision']:.4f}")
    print(f"   • Recall: {results['Gradient Boosting']['recall']:.4f}")

    return results


def compare_models(baseline_metrics, ensemble_results, y_test):
    """
    7. СРАВНЕНИЕ МОДЕЛЕЙ
    """
    print_section("7. СРАВНЕНИЕ МОДЕЛЕЙ")

    # Создаем таблицу сравнения
    comparison_data = {
        'Model': ['Baseline DT', 'Random Forest', 'Gradient Boosting'],
        'Accuracy': [
            baseline_metrics['Accuracy'],
            ensemble_results['Random Forest']['accuracy'],
            ensemble_results['Gradient Boosting']['accuracy']
        ],
        'Precision': [
            baseline_metrics['Precision (weighted)'],
            ensemble_results['Random Forest']['precision'],
            ensemble_results['Gradient Boosting']['precision']
        ],
        'Recall': [
            baseline_metrics['Recall (weighted)'],
            ensemble_results['Random Forest']['recall'],
            ensemble_results['Gradient Boosting']['recall']
        ]
    }

    comparison_df = pd.DataFrame(comparison_data)

    print("\n📊 ТАБЛИЦА СРАВНЕНИЯ МОДЕЛЕЙ")
    print("=" * 80)
    print(comparison_df.to_string(index=False))
    print("=" * 80)

    # Визуализация сравнения
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # График 1: Сравнение всех метрик
    metrics = ['Accuracy', 'Precision', 'Recall']
    x = np.arange(len(metrics))
    width = 0.25

    axes[0].bar(x - width, comparison_df.iloc[0, 1:], width, label='Baseline DT', color='#3498db')
    axes[0].bar(x, comparison_df.iloc[1, 1:], width, label='Random Forest', color='#2ecc71')
    axes[0].bar(x + width, comparison_df.iloc[2, 1:], width, label='Gradient Boosting', color='#e74c3c')

    axes[0].set_ylabel('Score', fontsize=12)
    axes[0].set_title('Сравнение метрик моделей', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].set_ylim([0.9, 1.0])

    # График 2: Улучшение относительно baseline
    improvements = {
        'Random Forest': (ensemble_results['Random Forest']['accuracy'] - baseline_metrics['Accuracy']) * 100,
        'Gradient Boosting': (ensemble_results['Gradient Boosting']['accuracy'] - baseline_metrics['Accuracy']) * 100
    }

    colors_imp = ['#2ecc71' if v > 0 else '#e74c3c' for v in improvements.values()]
    axes[1].bar(improvements.keys(), improvements.values(), color=colors_imp)
    axes[1].set_ylabel('Улучшение Accuracy (%)', fontsize=12)
    axes[1].set_title('Улучшение относительно Baseline', fontsize=14, fontweight='bold')
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/05_model_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("\n   ✅ График сравнения сохранен")

    # Определяем лучшую модель
    best_model_name = comparison_df.loc[comparison_df['Accuracy'].idxmax(), 'Model']
    best_accuracy = comparison_df['Accuracy'].max()

    print(f"\n🏆 ЛУЧШАЯ МОДЕЛЬ: {best_model_name}")
    print(f"   • Accuracy: {best_accuracy:.4f}")

    improvement = (best_accuracy - baseline_metrics['Accuracy']) * 100
    print(f"   • Улучшение относительно baseline: {improvement:+.2f}%")

    # Сохраняем результаты в CSV
    comparison_df.to_csv(f"{OUTPUT_DIR}/model_comparison.csv", index=False)
    print(f"\n   ✅ Результаты сохранены в {OUTPUT_DIR}/model_comparison.csv")

    return best_model_name, comparison_df


def error_analysis(model_name, model, X_test, y_test, y_pred, le_target):
    """
    8. АНАЛИЗ ОШИБОК
    """
    print_section("8. АНАЛИЗ ОШИБОК")

    print(f"📊 Анализ ошибок для модели: {model_name}")

    # Матрица ошибок
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=le_target.classes_,
                yticklabels=le_target.classes_)
    plt.title(f'Матрица ошибок - {model_name}', fontsize=14, fontweight='bold')
    plt.ylabel('Истинный класс')
    plt.xlabel('Предсказанный класс')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/06_final_confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("\n📋 Матрица ошибок:")
    print(cm)

    # Classification report
    print("\n📊 Детальный отчет по классам:")
    print("-" * 60)
    report = classification_report(y_test, y_pred, target_names=le_target.classes_)
    print(report)

    # Анализ типов ошибок
    print("\n🔍 Анализ типов ошибок:")
    print("-" * 60)

    # False Positives и False Negatives
    for i, class_name in enumerate(le_target.classes_):
        fp = cm[:, i].sum() - cm[i, i]  # False Positives
        fn = cm[i, :].sum() - cm[i, i]  # False Negatives
        tp = cm[i, i]  # True Positives
        tn = cm.sum() - fp - fn - tp  # True Negatives

        print(f"\nКласс '{class_name}':")
        print(f"   • True Positives: {tp}")
        print(f"   • True Negatives: {tn}")
        print(f"   • False Positives: {fp} (ошибочно предсказан как '{class_name}')")
        print(f"   • False Negatives: {fn} ('{class_name}' предсказан как другой класс)")

        if fp > 0 or fn > 0:
            print(f"   ⚠️  Модель делает ошибки для класса '{class_name}'")

    # Рекомендации по улучшению
    print("\n💡 РЕКОМЕНДАЦИИ ПО УЛУЧШЕНИЮ:")
    print("-" * 60)

    # Анализ баланса классов
    class_distribution = pd.Series(y_test).value_counts()
    if class_distribution.max() / class_distribution.min() > 1.5:
        print("\n1. ДИСБАЛАНС КЛАССОВ:")
        print("   • Обнаружен дисбаланс в целевой переменной")
        print("   • Рекомендация: использовать class_weight='balanced' в моделях")
        print("   • Рекомендация: применить SMOTE или другие техники балансировки")
        print("   • Рекомендация: настроить пороговые значения для классификации")

    # Анализ ошибок по классам
    per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
    worst_class_idx = per_class_accuracy.argmin()
    worst_class = le_target.classes_[worst_class_idx]

    print(f"\n2. ПРОБЛЕМНЫЕ КЛАССЫ:")
    print(f"   • Класс '{worst_class}' имеет наименьшую точность: {per_class_accuracy[worst_class_idx]:.4f}")
    print(f"   • Рекомендация: изучить признаки, специфичные для этого класса")
    print(f"   • Рекомендация: собрать больше данных для этого класса")
    print(f"   • Рекомендация: создать специализированные признаки")

    print(f"\n3. КОДИРОВКА ПРИЗНАКОВ:")
    print(f"   • Рекомендация: попробовать Target Encoding для категориальных признаков")
    print(f"   • Рекомендация: использовать Frequency Encoding")
    print(f"   • Рекомендация: экспериментировать с различными комбинациями признаков")

    print(f"\n4. ГИПЕРПАРАМЕТРЫ:")
    print(f"   • Рекомендация: расширить сетку поиска гиперпараметров")
    print(f"   • Рекомендация: использовать RandomizedSearchCV для более широкого поиска")
    print(f"   • Рекомендация: попробовать ансамбли ансамблей (Stacking, Voting)")

    # Сохраняем отчет
    with open(f"{OUTPUT_DIR}/error_analysis_report.txt", 'w', encoding='utf-8') as f:
        f.write(f"АНАЛИЗ ОШИБОК - {model_name}\n")
        f.write("=" * 80 + "\n\n")
        f.write("МАТРИЦА ОШИБОК:\n")
        f.write(str(cm) + "\n\n")
        f.write("ДЕТАЛЬНЫЙ ОТЧЕТ:\n")
        f.write(report + "\n")

    print(f"\n   ✅ Отчет об ошибках сохранен в {OUTPUT_DIR}/error_analysis_report.txt")


def feature_importance_analysis(model_name, model, X_train, y_train, X_test, y_test, feature_names):
    """
    9. АНАЛИЗ ВАЖНОСТИ ПРИЗНАКОВ
    """
    print_section("9. АНАЛИЗ ВАЖНОСТИ ПРИЗНАКОВ")

    print(f"📊 Анализ важности признаков для модели: {model_name}")

    # Feature Importances (встроенные в модель)
    if hasattr(model, 'feature_importances_'):
        print("\n1️⃣  FEATURE IMPORTANCES (встроенные в модель)")
        print("-" * 60)
        print("Описание: Важность признаков, основанная на снижении примеси (Gini/Entropy)")
        print("при разделении узлов дерева.")

        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        # Топ-20 признаков
        top_n = min(20, len(feature_names))
        print(f"\nТоп-{top_n} наиболее важных признаков:")

        for i in range(top_n):
            idx = indices[i]
            print(f"   {i + 1}. {feature_names[idx]}: {importances[idx]:.6f}")

        # Визуализация
        plt.figure(figsize=(10, 8))
        plt.barh(range(top_n), importances[indices[:top_n]], color='steelblue')
        plt.yticks(range(top_n), [feature_names[i] for i in indices[:top_n]])
        plt.xlabel('Importance', fontsize=12)
        plt.title(f'Feature Importances - {model_name} (топ-{top_n})',
                  fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/figures/07_feature_importances.png", dpi=300, bbox_inches='tight')
        plt.close()

        print(f"\n   ✅ График сохранен")

    # Permutation Importance
    print("\n2️⃣  PERMUTATION IMPORTANCE")
    print("-" * 60)
    print("Описание: Важность признаков, основанная на снижении качества модели")
    print("при случайной перестановке значений признака.")
    print("\n⏳ Вычисляем permutation importance (это может занять время)...")

    perm_importance = permutation_importance(
        model, X_test, y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    perm_indices = np.argsort(perm_importance.importances_mean)[::-1]

    # Топ-20 признаков
    top_n = min(20, len(feature_names))
    print(f"\nТоп-{top_n} наиболее важных признаков (Permutation):")

    for i in range(top_n):
        idx = perm_indices[i]
        mean_imp = perm_importance.importances_mean[idx]
        std_imp = perm_importance.importances_std[idx]
        print(f"   {i + 1}. {feature_names[idx]}: {mean_imp:.6f} ± {std_imp:.6f}")

    # Визуализация
    plt.figure(figsize=(10, 8))

    # Берем топ-20
    top_indices = perm_indices[:top_n]
    means = perm_importance.importances_mean[top_indices]
    stds = perm_importance.importances_std[top_indices]

    plt.barh(range(top_n), means, xerr=stds, color='coral', capsize=3)
    plt.yticks(range(top_n), [feature_names[i] for i in top_indices])
    plt.xlabel('Permutation Importance', fontsize=12)
    plt.title(f'Permutation Importance - {model_name} (топ-{top_n})',
              fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/08_permutation_importance.png", dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n   ✅ График сохранен")

    # Интерпретация
    print("\n💡 ИНТЕРПРЕТАЦИЯ ВАЖНОСТИ ПРИЗНАКОВ:")
    print("-" * 60)

    if hasattr(model, 'feature_importances_'):
        top_5_features = [feature_names[i] for i in indices[:5]]
        print("\nТоп-5 наиболее важных признаков (Feature Importances):")
        for i, feat in enumerate(top_5_features, 1):
            print(f"   {i}. {feat}")

        print("\nОбъяснение:")
        print("   • Эти признаки имеют наибольшее влияние на разделение узлов в деревьях")
        print("   • Они наиболее часто используются для принятия решений в модели")
        print("   • Высокая важность означает, что признак сильно коррелирует с целевой переменной")

    top_5_perm = [feature_names[i] for i in perm_indices[:5]]
    print("\nТоп-5 наиболее важных признаков (Permutation Importance):")
    for i, feat in enumerate(top_5_perm, 1):
        print(f"   {i}. {feat}")

    print("\nОбъяснение:")
    print("   • Эти признаки имеют наибольшее влияние на качество предсказаний модели")
    print("   • Перестановка этих признаков приводит к наибольшему снижению accuracy")
    print("   • Это более надежная метрика важности, т.к. основана на реальном качестве модели")

    print("\n🔬 СВЯЗЬ С ПРЕДМЕТНОЙ ОБЛАСТЬЮ:")
    print("-" * 60)
    print("   • В задаче классификации грибов (съедобные/ядовитые) наиболее важные")
    print("     признаки обычно связаны с физическими характеристиками:")
    print("     - Цвет шляпки и ножки")
    print("     - Форма и текстура")
    print("     - Запах")
    print("     - Среда обитания")
    print("   • Высокая важность признака указывает на его сильную связь с токсичностью")
    print("   • Эти признаки должны быть приоритетными при сборе данных в полевых условиях")


def generate_conclusions(baseline_metrics, ensemble_results, best_model_name, comparison_df):
    """
    10. ВЫВОДЫ И РЕКОМЕНДАЦИИ
    """
    print_section("10. ВЫВОДЫ И РЕКОМЕНДАЦИИ")

    print("📝 РЕЗЮМЕ ПРОЕКТА")
    print("=" * 80)

    # Основные результаты
    baseline_acc = baseline_metrics['Accuracy']

    if best_model_name == 'Random Forest':
        best_acc = ensemble_results['Random Forest']['accuracy']
        best_model = 'Random Forest'
    else:
        best_acc = ensemble_results['Gradient Boosting']['accuracy']
        best_model = 'Gradient Boosting'

    improvement = (best_acc - baseline_acc) * 100

    print(f"\n1️⃣  ОСНОВНЫЕ РЕЗУЛЬТАТЫ:")
    print(f"   • Базовая модель (Decision Tree): {baseline_acc:.4f}")
    print(f"   • Лучшая модель ({best_model}): {best_acc:.4f}")
    print(f"   • Улучшение: {improvement:+.2f}%")

    if improvement > 0:
        print(f"   ✅ Ансамблевые методы превзошли базовую модель!")
    else:
        print(f"   ⚠️  Базовая модель показала лучший результат")

    print(f"\n2️⃣  ЧТО РАБОТАЕТ ЛУЧШЕ ВСЕГО:")
    best_row = comparison_df[comparison_df['Model'] == best_model_name].iloc[0]
    print(f"   • Модель: {best_model_name}")
    print(f"   • Accuracy: {best_row['Accuracy']:.4f}")
    print(f"   • Precision: {best_row['Precision']:.4f}")
    print(f"   • Recall: {best_row['Recall']:.4f}")

    print(f"\n3️⃣  ПОЧЕМУ ЭТА МОДЕЛЬ ЛУЧШЕ:")
    if 'Random Forest' in best_model_name:
        print("   Random Forest превосходит базовую модель благодаря:")
        print("   • Ансамблированию множества деревьев, что снижает переобучение")
        print("   • Случайному выбору признаков, что увеличивает разнообразие деревьев")
        print("   • Усреднению предсказаний, что делает модель более робастной")
        print("   • Встроенной защите от шума в данных")
    else:
        print("   Gradient Boosting превосходит другие модели благодаря:")
        print("   • Последовательному обучению, где каждое дерево исправляет ошибки предыдущих")
        print("   • Способности фокусироваться на сложных примерах")
        print("   • Высокой точности благодаря оптимизации функции потерь")
        print("   • Эффективной работе с различными типами признаков")

    print(f"\n4️⃣  КОМПРОМИССЫ:")
    print("   📊 ТОЧНОСТЬ vs ИНТЕРПРЕТИРУЕМОСТЬ:")
    print("      • Decision Tree: высокая интерпретируемость, средняя точность")
    print("      • Random Forest: средняя интерпретируемость, высокая точность")
    print("      • Gradient Boosting: низкая интерпретируемость, очень высокая точность")

    print("\n   ⚖️  ТОЧНОСТЬ vs РИСК:")
    print("      • В задаче классификации грибов цена ошибки очень высока (отравление)")
    print("      • Рекомендуется приоритет RECALL для ядовитых грибов")
    print("      • Лучше ошибочно классифицировать съедобный гриб как ядовитый,")
    print("        чем наоборот (False Negative опаснее False Positive)")

    print("\n   ⏱️  ТОЧНОСТЬ vs СКОРОСТЬ:")
    print("      • Decision Tree: быстрое обучение и предсказание")
    print("      • Random Forest: умеренная скорость, параллелизуется хорошо")
    print("      • Gradient Boosting: медленное обучение, но можно распараллелить")

    print(f"\n5️⃣  ПРИМЕНЕНИЕ МОДЕЛИ:")
    print("   • Модель готова для использования в образовательных целях")
    print("   ⚠️  ВАЖНО: НЕ использовать для реальной классификации грибов!")
    print("   • Датасет является имитационным и не отражает всего разнообразия грибов")
    print("   • В реальной жизни классификация грибов требует экспертных знаний")

    print(f"\n6️⃣  ДАЛЬНЕЙШИЕ УЛУЧШЕНИЯ:")
    print("   1. Расширить поиск гиперпараметров (RandomizedSearchCV, Optuna)")
    print("   2. Попробовать другие методы кодирования (Target Encoding, WOE)")
    print("   3. Создать более сложные признаки (взаимодействия, полиномиальные)")
    print("   4. Использовать ансамбли ансамблей (Stacking, Voting Classifier)")
    print("   5. Применить техники балансировки классов (SMOTE, ADASYN)")
    print("   6. Настроить пороговые значения для минимизации False Negatives")
    print("   7. Собрать больше данных, особенно для редких классов")

    print(f"\n7️⃣  ВОСПРОИЗВОДИМОСТЬ:")
    print(f"   ✅ Все случайные seed'ы зафиксированы (RANDOM_STATE={RANDOM_STATE})")
    print(f"   ✅ Разделение данных детерминировано (stratified split)")
    print(f"   ✅ Кросс-валидация с фиксированным seed")
    print(f"   ✅ Все результаты сохранены в директорию '{OUTPUT_DIR}'")

    # Сохранение итогового отчета
    with open(f"{OUTPUT_DIR}/final_report.txt", 'w', encoding='utf-8') as f:
        f.write("ИТОГОВЫЙ ОТЧЕТ ПО ПРОЕКТУ\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Random State: {RANDOM_STATE}\n\n")

        f.write("РЕЗУЛЬТАТЫ МОДЕЛЕЙ:\n")
        f.write("-" * 80 + "\n")
        f.write(comparison_df.to_string(index=False))
        f.write("\n\n")

        f.write(f"ЛУЧШАЯ МОДЕЛЬ: {best_model_name}\n")
        f.write(f"Accuracy: {best_acc:.4f}\n")
        f.write(f"Улучшение относительно baseline: {improvement:+.2f}%\n\n")

        if 'Random Forest' in best_model_name:
            f.write(f"Параметры:\n{ensemble_results['Random Forest']['best_params']}\n")
        else:
            f.write(f"Параметры:\n{ensemble_results['Gradient Boosting']['best_params']}\n")

    print(f"\n   ✅ Итоговый отчет сохранен в {OUTPUT_DIR}/final_report.txt")

    print("\n" + "=" * 80)
    print("✅ ПРОЕКТ УСПЕШНО ЗАВЕРШЕН!")
    print("=" * 80)
    print(f"\n📁 Все результаты сохранены в директорию: {OUTPUT_DIR}/")
    print("   • Графики: figures/")
    print("   • Отчеты: *.txt")
    print("   • Таблицы: *.csv")


def main():
    """
    Главная функция - точка входа в программу
    """
    print("\n" + "=" * 80)
    print(" 🍄 КЛАССИФИКАЦИЯ ГРИБОВ: СЪЕДОБНЫЕ ИЛИ ЯДОВИТЫЕ")
    print(" Проект по машинному обучению с использованием деревьев решений")
    print("=" * 80)

    try:
        # 1. Загрузка данных
        df, X, y = load_data()

        # 2. Разведочный анализ
        categorical_features, numerical_features = exploratory_data_analysis(df, X, y)

        # 3. Подготовка данных
        X_train, X_test, y_train, y_test, le_target, cat_features = prepare_data(
            df, X, y, categorical_features
        )

        # Кодирование для базовой модели
        X_train_basic, X_test_basic, encoders = encode_features_basic(
            X_train, X_test, cat_features
        )

        # 4. Базовая модель
        baseline_model_obj, baseline_metrics = baseline_model(
            X_train_basic, X_test_basic, y_train, y_test
        )

        # 5. Feature Engineering
        X_train_fe, X_test_fe = feature_engineering(
            X_train_basic, X_test_basic, cat_features
        )

        # 6. Обучение ансамблевых моделей
        ensemble_results = train_ensemble_models(
            X_train_fe, X_test_fe, y_train, y_test
        )

        # 7. Сравнение моделей
        best_model_name, comparison_df = compare_models(
            baseline_metrics, ensemble_results, y_test
        )

        # Выбираем лучшую модель для дальнейшего анализа
        if best_model_name == 'Random Forest':
            best_model = ensemble_results['Random Forest']['model']
            y_pred_best = ensemble_results['Random Forest']['y_pred']
        else:
            best_model = ensemble_results['Gradient Boosting']['model']
            y_pred_best = ensemble_results['Gradient Boosting']['y_pred']

        # 8. Анализ ошибок
        error_analysis(
            best_model_name, best_model,
            X_test_fe, y_test, y_pred_best, le_target
        )

        # 9. Анализ важности признаков
        feature_importance_analysis(
            best_model_name, best_model,
            X_train_fe, y_train,
            X_test_fe, y_test,
            X_train_fe.columns.tolist()
        )

        # 10. Выводы
        generate_conclusions(
            baseline_metrics, ensemble_results,
            best_model_name, comparison_df
        )

    except Exception as e:
        print(f"\n❌ Произошла ошибка: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
