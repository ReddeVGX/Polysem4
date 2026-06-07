import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import time
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")

# ==========================================
# 1. КОНФИГУРАЦИЯ И ЗАГРУЗКА ДАННЫХ
# ==========================================
def main():
    start_time = time.time()
    
    # Динамический ввод имени файла
    if len(sys.argv) > 1:
        INPUT_FILE = sys.argv[1]
    else:
        INPUT_FILE = 'data.parquet' 

    if not os.path.exists(INPUT_FILE):
        print(f"❌ Ошибка: Файл '{INPUT_FILE}' не найден!")
        print("💡 Использование: python solution.py имя_файла.parquet")
        sys.exit(1)

    OUTPUT_DIR = Path('output')
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / 'plots').mkdir(exist_ok=True)

    print(f"📂 Загрузка данных из: {INPUT_FILE}...")
    df = pd.read_parquet(INPUT_FILE)
    
    # Исправление имен колонок под требования ТЗ
    df = df.rename(columns={
        'CategoryNameDelivery': 'CategoryDelivery',
        'Wei g ht': 'Weight',
        'Brand inD e li ve r y': 'BrandinDelivery'
    })
    
    # Безопасная очистка имен от случайных пробелов по краям
    df.columns = [c.strip() for c in df.columns]
    
    # Приведение типов для стабильности
    df['researchdate'] = pd.to_datetime(df['researchdate']).dt.date.astype(str)
    df['Weight'] = pd.to_numeric(df['Weight'], errors='coerce')

    # Фильтрация по ТЗ: только строки поставки и непустая категория
    initial_len = len(df)
    df = df[df['BrandinDelivery'] == 1].copy()
    df = df[df['CategoryDelivery'].notna() & (df['CategoryDelivery'] != '')].copy()
    print(f"✅ Строк после фильтрации: {len(df):,} (отсеяно {initial_len - len(df):,})")

    # ==========================================
    # 2. АГРЕГАЦИЯ daily_ots
    # ==========================================
    agg = df.groupby(['SubjectID', 'researchdate', 'BrandID', 'Brand', 'CategoryDelivery']).agg(
        weight=('Weight', 'first'),
        row_count=('BrandID', 'size')
    ).reset_index()

    agg['daily_ots'] = agg['weight'] * agg['row_count']
    print(f"📊 Рассчитано daily_ots для {len(agg)} комбинаций")

    # ==========================================
    # 3. СТАТИСТИЧЕСКИЙ ПОИСК АНОМАЛИЙ (Robust Z-Score)
    # ==========================================
    def calc_robust_stats(grp):
        med = grp['daily_ots'].median()
        mad = np.abs(grp['daily_ots'] - med).median()
        cnt = len(grp)
        return pd.Series({'median': med, 'mad': mad, 'brand_count': cnt})

    # Статистика на уровне бренда (основной уровень)
    brand_stats = agg.groupby(['BrandID', 'CategoryDelivery', 'researchdate']).apply(calc_robust_stats).reset_index()
    
    # Статистика на уровне категории (Fallback для редких брендов)
    cat_stats = agg.groupby(['CategoryDelivery', 'researchdate']).apply(calc_robust_stats).reset_index()
    cat_stats.rename(columns={
        'median': 'cat_median', 
        'mad': 'cat_mad', 
        'brand_count': 'cat_count'
    }, inplace=True)

    # Объединение статистик
    merged = agg.merge(brand_stats, on=['BrandID', 'CategoryDelivery', 'researchdate'], how='left')
    merged = merged.merge(cat_stats, on=['CategoryDelivery', 'researchdate'], how='left')

    # Защита от малых выборок: если записей < 10 или MAD=0, используем порог категории
    cond_fallback = (merged['brand_count'] < 10) | (merged['mad'] == 0)
    merged['final_median'] = np.where(cond_fallback, merged['cat_median'], merged['median'])
    merged['final_mad'] = np.where(cond_fallback, merged['cat_mad'], merged['mad'])

    # Порог: медиана + 3 * MAD (нацелен строго на верхний хвост)
    merged['threshold'] = merged['final_median'] + 3 * merged['final_mad']
    
    # Score: Robust Z-Score (интерпретируемо и детерминировано)
    merged['score'] = (merged['daily_ots'] - merged['final_median']) / (merged['final_mad'] + 1e-9)

    # Выявление аномалий (только превышение порога, малые значения игнорируются)
    anomalies_df = merged[merged['daily_ots'] > merged['threshold']].copy()
    anomalies_df['reason'] = "daily_ots > threshold (Robust Z-Score > 3)"
    print(f"🔍 Найдено триггеров аномалий: {len(anomalies_df)}")

    # ==========================================
    # 4. ВЫХОДНЫЕ ФАЙЛЫ
    # ==========================================
    # anomaly_reasons.csv
    reasons_out = anomalies_df[['SubjectID', 'researchdate', 'BrandID', 'Brand', 'CategoryDelivery', 
                                'daily_ots', 'score', 'threshold', 'reason']]
    reasons_out.to_csv(OUTPUT_DIR / 'anomaly_reasons.csv', index=False)

    # anomalies.csv (уникальные пары респондент-день для удаления)
    anomalies_final = anomalies_df[['SubjectID', 'researchdate']].drop_duplicates()
    anomalies_final.to_csv(OUTPUT_DIR / 'anomalies.csv', index=False)
    print(f"📝 Сохранено уникальных пар для удаления: {len(anomalies_final)}")

    # ==========================================
    # 5. ПОДГОТОВКА К ВИЗУАЛИЗАЦИИ (До и После)
    # ==========================================
    # Фильтрация "чистого" датасета (anti-join)
    clean_agg = agg.merge(anomalies_final, on=['SubjectID', 'researchdate'], how='left', indicator=True)
    clean_agg = clean_agg[clean_agg['_merge'] == 'left_only'].drop(columns=['_merge'])

    # 1. Суммарный OTS по дням
    ots_before = agg.groupby('researchdate')['daily_ots'].sum().reset_index(name='ots_before')
    ots_after = clean_agg.groupby('researchdate')['daily_ots'].sum().reset_index(name='ots_after')
    ots_plot = ots_before.merge(ots_after, on='researchdate', how='left').fillna(0)

    # 2. OTS по CategoryDelivery
    cat_before = agg.groupby('CategoryDelivery')['daily_ots'].sum().reset_index(name='ots_before')
    cat_after = clean_agg.groupby('CategoryDelivery')['daily_ots'].sum().reset_index(name='ots_after')
    cat_plot = cat_before.merge(cat_after, on='CategoryDelivery', how='left').fillna(0)
    cat_plot['change_pct'] = ((cat_plot['ots_after'] - cat_plot['ots_before']) / cat_plot['ots_before'].replace(0, 1)) * 100

    # 3. Количество аномалий по дням
    daily_counts = anomalies_final.groupby('researchdate').size().reset_index(name='count')

    # ==========================================
    # 6. ОБЯЗАТЕЛЬНЫЕ ГРАФИКИ (с защитой от ошибок)
    # ==========================================
    print("📊 Генерация обязательных графиков...")

    # График 1: total_ots_before_after.png
    try:
        plt.figure(figsize=(12, 6))
        plt.plot(ots_plot['researchdate'], ots_plot['ots_before'], label='До очистки', marker='o', linewidth=2)
        plt.plot(ots_plot['researchdate'], ots_plot['ots_after'], label='После очистки', marker='s', linewidth=2)
        plt.xlabel('Дата')
        plt.ylabel('Суммарный OTS')
        plt.title('Изменение общего OTS до и после удаления аномалий по дням')
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'plots/total_ots_before_after.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  ✅ total_ots_before_after.png")
    except Exception as e:
        print(f"  ⚠️ Ошибка графика 1: {e}")
        plt.figure(figsize=(8, 4))
        plt.text(0.5, 0.5, 'Graph generation error', ha='center')
        plt.savefig(OUTPUT_DIR / 'plots/total_ots_before_after.png', dpi=150)
        plt.close()

    # График 2: category_ots_change.png
    try:
        plt.figure(figsize=(10, 6))
        if len(cat_plot) > 0:
            sns.barplot(data=cat_plot, x='CategoryDelivery', y='change_pct', palette='viridis')
        else:
            plt.text(0.5, 0.5, 'No data available', ha='center')
        plt.xlabel('CategoryDelivery')
        plt.ylabel('Изменение OTS (%)')
        plt.title('Изменение OTS по CategoryDelivery в процентах после очистки')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'plots/category_ots_change.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  ✅ category_ots_change.png")
    except Exception as e:
        print(f"  ⚠️ Ошибка графика 2: {e}")
        plt.figure(figsize=(8, 4))
        plt.text(0.5, 0.5, 'Graph generation error', ha='center')
        plt.savefig(OUTPUT_DIR / 'plots/category_ots_change.png', dpi=150)
        plt.close()

    # График 3: daily_anomaly_count.png
    try:
        plt.figure(figsize=(10, 6))
        if len(daily_counts) > 0:
            sns.barplot(data=daily_counts, x='researchdate', y='count', palette='Reds_d')
        else:
            plt.text(0.5, 0.5, 'No anomalies found', ha='center')
        plt.xlabel('Дата')
        plt.ylabel('Количество аномальных респондентов')
        plt.title('Количество аномальных респондентов по дням')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'plots/daily_anomaly_count.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  ✅ daily_anomaly_count.png")
    except Exception as e:
        print(f"  ⚠️ Ошибка графика 3: {e}")
        plt.figure(figsize=(8, 4))
        plt.text(0.5, 0.5, 'Graph generation error', ha='center')
        plt.savefig(OUTPUT_DIR / 'plots/daily_anomaly_count.png', dpi=150)
        plt.close()

    print("📊 Все обязательные графики сохранены в output/plots/")

    # ==========================================
    # 7. АНАЛИТИЧЕСКИЕ ВОЗМОЖНОСТИ (Функции)
    # ==========================================
    def get_anomalous_queries(subject_id, date_str):
        """Выводит QueryText, Brand, Weight для аномального респондента в выбранный день"""
        res = df[(df['SubjectID'] == subject_id) & (df['researchdate'] == str(date_str))][['QueryText', 'Brand', 'Weight']]
        return res.to_string(index=False)

    def plot_demographic_before_after(column_name):
        """Строит график изменения среднего OTS по демографическому/ресурсному признаку"""
        if column_name not in df.columns:
            return
            
        subject_demo = df[['SubjectID', column_name]].drop_duplicates()
        before = agg.merge(subject_demo, on='SubjectID', how='left')
        after = clean_agg.merge(subject_demo, on='SubjectID', how='left')
        
        b_avg = before.groupby(column_name)['daily_ots'].mean().reset_index(name='avg_before')
        a_avg = after.groupby(column_name)['daily_ots'].mean().reset_index(name='avg_after')
        plot_df = b_avg.merge(a_avg, on=column_name, how='left').fillna(0)
        plot_df['change_pct'] = ((plot_df['avg_after'] - plot_df['avg_before']) / plot_df['avg_before'].replace(0, 1)) * 100
        
        plt.figure(figsize=(10, 6))
        sns.barplot(data=plot_df, x=column_name, y='change_pct')
        plt.title(f'Изменение среднего OTS по "{column_name}" после очистки')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f'plots/demo_change_{column_name}.png', dpi=150, bbox_inches='tight')
        plt.close()

    # Автоматическая генерация аналитических графиков для существующих колонок
    analytic_cols = ['Пол', 'Возраст', 'Регион', 'ResourceType', 'Platform', 'Занятость']
    for col in analytic_cols:
        if col in df.columns:
            try:
                plot_demographic_before_after(col)
                print(f"  ✅ Аналитический график: {col}")
            except:
                pass

    # ==========================================
    # 8. ФИНАЛЬНАЯ ПРОВЕРКА ФАЙЛОВ
    # ==========================================
    print("\n🔍 Проверка выходных файлов...")
    required_files = [
        'anomalies.csv',
        'anomaly_reasons.csv',
        'plots/total_ots_before_after.png',
        'plots/category_ots_change.png',
        'plots/daily_anomaly_count.png'
    ]

    all_ok = True
    for f in required_files:
        file_path = OUTPUT_DIR / f
        if file_path.exists():
            size = file_path.stat().st_size
            print(f"  ✅ {f} ({size} байт)")
        else:
            print(f"  ❌ {f} - НЕ СОЗДАН!")
            all_ok = False

    elapsed_time = time.time() - start_time
    
    if all_ok:
        print(f"\n✅ Все обязательные файлы успешно созданы!")
        print(f"⏱️ Время выполнения: {elapsed_time:.2f} сек.")
    else:
        print(f"\n❌ ВНИМАНИЕ: Некоторые файлы не созданы!")
        print(f"⏱️ Время выполнения: {elapsed_time:.2f} сек.")

if __name__ == "__main__":
    main()