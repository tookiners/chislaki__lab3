import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.datasets import load_iris

np.random.seed(67)

print('1. ПОДГОТОВКА ДАННЫХ')
A = np.random.normal(0, 1, 1000)
B = np.random.uniform(-3, 3, 1000)
C = np.concatenate([np.random.normal(-2, 0.5, 500),
                    np.random.normal(2, 0.5, 500)])
np.random.shuffle(C)
samples = pd.DataFrame({'A': A, 'B': B, 'C': C})
samples.to_csv('samples.csv', index=False)

iris = load_iris(as_frame=True)
features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
df = iris.data.copy()
df.columns = features
df['species'] = iris.target_names[iris.target]
species = iris.target_names.tolist()
colors = ['#2878b5', '#e88b26', '#39965b']

print('Строка — одно растение; четыре числовых столбца — размеры в см; species — вид.')
print(df.head().to_string(index=False))
print('Размер:', df.shape)
print('Типы столбцов:\n', df.dtypes)
print('Пропуски:\n', df.isna().sum())
counts = df['species'].value_counts().reindex(species)
print('Количество растений по видам:\n', counts)

print('\n2. БАЗОВЫЕ ХАРАКТЕРИСТИКИ')


def count_values(values):
    n = 0
    for x in values:
        n += 1
    return n


def min_value(values):
    result = values[0]
    for x in values:
        if x < result:
            result = x
    return result


def max_value(values):
    result = values[0]
    for x in values:
        if x > result:
            result = x
    return result


def mean_value(values):
    total = 0
    for x in values:
        total += x
    return total / count_values(values)


def median_value(values):
    values = sorted(values)
    n = count_values(values)
    if n % 2 == 1:
        return values[n // 2]
    return (values[n // 2 - 1] + values[n // 2]) / 2


def std_value(values):
    mean = mean_value(values)
    total = 0
    for x in values:
        total += (x - mean) ** 2
    return (total / (count_values(values) - 1)) ** 0.5


def quantile_value(values, q):
    values = sorted(values)
    position = (count_values(values) - 1) * q
    i = int(position)
    if i == count_values(values) - 1:
        return values[i]
    return values[i] + (values[i + 1] - values[i]) * (position - i)


def range_value(values):
    return max_value(values) - min_value(values)


def iqr_value(values):
    return quantile_value(values, 0.75) - quantile_value(values, 0.25)


def statistics(data):
    rows = []
    for name in data.columns:
        values = data[name].tolist()
        rows.append([count_values(values), min_value(values), max_value(values),
                     mean_value(values), median_value(values), std_value(values),
                     quantile_value(values, 0.25), quantile_value(values, 0.75),
                     range_value(values), iqr_value(values)])
    return pd.DataFrame(rows, index=data.columns,
                        columns=['n', 'min', 'max', 'mean', 'median', 'std', 'Q25', 'Q75', 'R', 'IQR'])


synthetic_stats = statistics(samples)
iris_stats = statistics(df[features])
rows = []
for s in species:
    values = df[df['species'] == s]['petal_length'].tolist()
    rows.append([count_values(values), mean_value(values), median_value(values), std_value(values)])
group_stats = pd.DataFrame(rows, index=species, columns=['count', 'mean', 'median', 'std'])
group_stats.index.name = 'species'
print('Синтетические выборки (std с ddof=1):')
print(synthetic_stats.round(3).to_string())
print('\nПризнаки Iris:')
print(iris_stats.round(3).to_string())
print('\nДлина лепестка по видам:')
print(group_stats.round(3).to_string())
ordered = np.array(sorted(A))
print('Первые пять A:', ordered[:5])
print('Последние пять A:', ordered[-5:])
print('Наибольшее стандартное отклонение:', synthetic_stats['std'].idxmax())
print('Наибольший IQR в Iris:', iris_stats['IQR'].idxmax())

print('\n3. ГРАФИКИ')


def save_png(fig, filename):
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)


all_values = list(A) + list(B) + list(C)
edges = np.linspace(min_value(all_values), max_value(all_values), 21)
centers = (edges[:-1] + edges[1:]) / 2
width = edges[1] - edges[0]
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
fig.suptitle('Распределения синтетических выборок')
interactive = make_subplots(rows=1, cols=3, subplot_titles=list(samples.columns), shared_yaxes=True)
for i in range(3):
    name = samples.columns[i]
    values = samples[name]
    mean = mean_value(values)
    median = median_value(values)
    ax = axes[i]
    ax.hist(values, bins=edges, color=colors[i], edgecolor='white')
    ax.axvline(mean, color='black', linestyle='--', label='Среднее')
    ax.axvline(median, color='red', linestyle=':', label='Медиана')
    ax.set(title=name, xlabel='Значение (безразм.)', xlim=(edges[0], edges[-1]))
    ax.legend()
    heights, _ = np.histogram(values, bins=edges)
    interactive.add_trace(go.Bar(x=centers, y=heights, width=width,
                                 marker_color=colors[i], showlegend=False), row=1, col=i + 1)
    interactive.add_vline(x=mean, line_color='black', line_dash='dash', row=1, col=i + 1)
    interactive.add_vline(x=median, line_color='red', line_dash='dot', row=1, col=i + 1)
    interactive.update_xaxes(title_text='Значение (безразм.)', range=[edges[0], edges[-1]], row=1, col=i + 1)
axes[0].set_ylabel('Число наблюдений')
save_png(fig, '01_histograms.png')
interactive.update_yaxes(title_text='Число наблюдений', row=1, col=1)
interactive.update_layout(title='Распределения: среднее — черная линия, медиана — красная', bargap=0)
interactive.write_html('01_histograms.html', include_plotlyjs=True)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
fig.suptitle('Выборка C: влияние числа интервалов')
bins = [5, 15, 40]
for i in range(3):
    axes[i].hist(C, bins=bins[i], color=colors[2], edgecolor='white')
    axes[i].set_title(str(bins[i]) + ' интервалов')
    axes[i].set_xlabel('Значение (безразм.)')
    axes[i].set_ylabel('Число наблюдений')
save_png(fig, '02_bins.png')
print('При 5 интервалах форма C грубая, при 15 и 40 виднее детали. Два скопления сохраняются.')

fig, ax = plt.subplots(figsize=(7, 5))
ax.bar(species, counts, color=colors)
for i in range(3):
    count = counts.iloc[i]
    ax.text(i, count + 1, f'{count} ({count / len(df):.1%})', ha='center')
ax.set(title='Число растений каждого вида Iris', xlabel='Вид', ylabel='Число растений', ylim=(0, max_value(counts.tolist()) * 1.2))
save_png(fig, '03_species.png')
print('Столбчатая диаграмма показывает частоты отдельных категорий, а гистограмма — частоты числовых интервалов.')

groups = []
for s in species:
    group = df[df['species'] == s]
    groups.append(group['petal_length'].to_numpy())
fig, ax = plt.subplots(figsize=(7, 5))
ax.boxplot(groups, whis=1.5)
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(species)
ax.set(title='Длина лепестков по видам Iris', xlabel='Вид', ylabel='Длина лепестка, см')
save_png(fig, '04_boxplot.png')
print('Медианы ящиков:', group_stats['median'].to_dict())
for s, values in zip(species, groups):
    print(f'{s}: IQR = {iqr_value(values):.2f} см')
print('Усы доходят до крайних наблюдений в пределах 1.5 IQR от соответствующих квартилей.')

fig, ax = plt.subplots(figsize=(7, 5))
for i in range(3):
    s = species[i]
    group = df[df['species'] == s]
    ax.scatter(group['petal_length'], group['petal_width'], label=s, color=colors[i], alpha=0.8)
ax.set(title='Связь длины и ширины лепестка Iris', xlabel='Длина лепестка, см', ylabel='Ширина лепестка, см')
ax.legend()
save_png(fig, '05_scatter.png')
interactive = px.scatter(df, x='petal_length', y='petal_width', color='species',
                         color_discrete_sequence=colors, title='Связь длины и ширины лепестка Iris',
                         labels={'petal_length': 'Длина лепестка, см', 'petal_width': 'Ширина лепестка, см'})
interactive.write_html('05_scatter.html', include_plotlyjs=True)
print('Setosa хорошо отделяется. Versicolor и virginica частично перекрываются.')

corr = df[features].corr(method='pearson')
print('Корреляционная матрица:\n', corr.round(2).to_string())
fig = px.imshow(corr, text_auto='.2f', zmin=-1, zmax=1,
                color_continuous_scale='RdBu_r',
                title='Корреляция Пирсона между признаками Iris',
                labels={'x': 'Признак', 'y': 'Признак', 'color': 'r'})
fig.write_html('06_correlation.html', include_plotlyjs=True)

best = 0
pair = (features[0], features[1])
for i in range(len(features)):
    for j in range(i + 1, len(features)):
        value = corr.iloc[i, j]
        if abs(value) > abs(best):
            best = value
            pair = (features[i], features[j])
print(f'Максимальная корреляция: {pair[0]} и {pair[1]}, r = {best:.3f}.')
print('На рисунке 05 заметна сильная положительная связь длины и ширины лепестка.')


def ecdf(ax, values, name, color, left, right):
    x = sorted(values)
    y = np.arange(1, len(x) + 1) / len(x)
    x = [left] + list(x) + [right]
    y = [0] + list(y) + [1]
    ax.step(x, y, where='post', label=name, color=color)
    ax.axvline(median_value(values), color=color, linestyle=':', alpha=0.8)


fig, ax = plt.subplots(figsize=(8, 5))
left = min_value(all_values) - 0.2
right = max_value(all_values) + 0.2
for name, color in zip(samples.columns, colors):
    ecdf(ax, samples[name], name, color, left, right)
ax.axhline(0.5, color='gray', linestyle='--', label='Уровень 0.5')
ax.set(title='Эмпирические функции распределения A, B, C', xlabel='Значение (безразм.)', ylabel='Накопленная доля', ylim=(0, 1.03))
ax.legend()
save_png(fig, '08_ecdf_samples.png')

fig, ax = plt.subplots(figsize=(8, 5))
petals = df['petal_length'].tolist()
left = min_value(petals) - 0.2
right = max_value(petals) + 0.2
for s, values, color in zip(species, groups, colors):
    ecdf(ax, values, s, color, left, right)
ax.axhline(0.5, color='gray', linestyle='--', label='Уровень 0.5')
ax.axvline(4, color='black', linestyle='--', label='4 см')
ax.set(title='Эмпирические функции распределения длины лепестка', xlabel='Длина лепестка, см', ylabel='Накопленная доля', ylim=(0, 1.03))
ax.legend()
save_png(fig, '08_ecdf_iris.png')
print('Доля растений с длиной лепестка не более 4 см:')
print('По графику при x = 4: setosa около 100%, versicolor около 30%, virginica около 0%. Проверка подсчетом:')
for s, values in zip(species, groups):
    count = 0
    for x in values:
        if x <= 4:
            count += 1
    share = count / count_values(values)
    print(f'{s}: {share:.2%} ({count} из {count_values(values)})')
print('Пунктирные вертикальные линии отмечают медианы; они соответствуют уровню 0.5 или скачку через него.')
print('C имеет два участка быстрого роста около -2 и 2. A растет быстрее в центре, B — почти равномерно.')
print('Кривая setosa расположена левее остальных: лепестки короче. Versicolor занимает промежуточное положение.')

print('\n4. НАБЛЮДЕНИЯ И ГИПОТЕЗЫ')
print(f'Гистограммы 01 и 02: C имеет два скопления, std = {synthetic_stats.loc["C", "std"]:.3f}.')
print(f'Выборка A сосредоточена около нуля: среднее = {synthetic_stats.loc["A", "mean"]:.3f}, std = {synthetic_stats.loc["A", "std"]:.3f}.')
print(f'У setosa медиана длины лепестка {group_stats.loc["setosa", "median"]:.2f} см, у virginica — {group_stats.loc["virginica", "median"]:.2f} см (рисунок 04).')
print(f'Во всем Iris длина и ширина лепестка положительно связаны (r = {best:.3f}, рисунки 05 и 06).')
print('Гипотеза 1: длина лепестка лучше разделяет виды, чем ширина чашелистика.')
print('Основание: различия медиан на рисунке 04. Проверка: сравнить ящики двух признаков по видам.')
print('Гипотеза 2: корреляция длины и ширины лепестка внутри вида слабее, чем в общей выборке.')
print('Основание: на рисунке 05 видны отдельные группы. Проверка: вычислить корреляции для каждого вида.')

print('\n5. БУТСТРЕП')
group = df[df['species'] == 'versicolor']
values = group['petal_length'].to_numpy()
n = len(values)
original_mean = mean_value(values)
original_median = median_value(values)
means = []
medians = []
for i in range(1000):
    bootstrap_sample = np.random.choice(values, size=n, replace=True)
    means.append(mean_value(bootstrap_sample))
    medians.append(median_value(bootstrap_sample))
bootstrap = pd.DataFrame({'mean': means, 'median': medians})
bootstrap.to_csv('bootstrap.csv', index=False)
print(f'versicolor: n = {n}, среднее = {original_mean:.3f}, медиана = {original_median:.3f}')
print('Первые пять строк бутстрепа:\n', bootstrap.head().round(3).to_string(index=False))
spread = pd.Series({'mean': std_value(means), 'median': std_value(medians)})
print('Стандартное отклонение бутстреп-оценок:\n', spread.round(4).to_string())
if spread['mean'] > spread['median']:
    print('В этом эксперименте среднее меняется сильнее, медиана устойчивее.')
elif spread['mean'] < spread['median']:
    print('В этом эксперименте медиана меняется сильнее, среднее устойчивее.')
else:
    print('В этом эксперименте разбросы оценок совпали.')
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
fig.suptitle('Бутстреп: длина лепестка versicolor')
boot_edges = np.linspace(min_value(means + medians), max_value(means + medians), 21)
axes[0].hist(means, bins=boot_edges, color=colors[0], edgecolor='white')
axes[0].axvline(original_mean, color='red', linestyle='--', label='Исходная оценка')
axes[0].set_title('Среднее')
axes[1].hist(medians, bins=boot_edges, color=colors[0], edgecolor='white')
axes[1].axvline(original_median, color='red', linestyle='--', label='Исходная оценка')
axes[1].set_title('Медиана')
for ax in axes:
    ax.set_xlabel('Длина лепестка, см')
    ax.set_ylabel('Число бутстреп-выборок')
    ax.legend()
save_png(fig, '09_bootstrap.png')
print('Готово: графики PNG и HTML, выборки и бутстреп CSV сохранены.')
