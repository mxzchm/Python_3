import os
import json
import time
import numpy as np
import pandas as pd

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 20)

os.makedirs('data', exist_ok=True)


def measure(func, n=3):
    times = []
    for i in range(n):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return min(times)


def size_mb(path):
    return os.path.getsize(path) / 1024 / 1024


print('ЗАДАЧА 1')

# 1.1
rng = np.random.default_rng(42)
n = 100000

names = ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve', 'Frank', 'Grace', 'Henry', 'Ivan', 'Olga']
departments = ['IT', 'HR', 'Finance', 'Sales', 'Marketing']

df = pd.DataFrame({
    'id': np.arange(1, n + 1),
    'name': rng.choice(names, n),
    'age': rng.integers(20, 66, n),
    'salary': np.round(rng.uniform(30000, 200000, n), 2),
    'department': rng.choice(departments, n),
    'hiredate': (pd.to_datetime('2015-01-01') + pd.to_timedelta(rng.integers(0, 3650, n), unit='D')).astype('datetime64[ns]'),
    'is_active': rng.random(n) < 0.8
})

print('\n1.1 Тестовый DataFrame:')
print(df.head())
print('Размер:', df.shape)
print(df.dtypes)


print('\n\nЗАДАЧА 2')

# 2.1
df.to_csv('data/employees.csv')
df.to_csv('data/employees_noindex.csv', index=False)
print('\n2.1 Файлы сохранены: employees.csv (с индексом) и employees_noindex.csv (index=False)')

# 2.2
csv_with_index = pd.read_csv('data/employees.csv')
csv_no_index = pd.read_csv('data/employees_noindex.csv')
print('\n2.2 Столбцы файла с индексом:', csv_with_index.columns.tolist())
print('Столбцы файла без индекса:', csv_no_index.columns.tolist())
print('\nТипы данных до записи и после чтения:')
print(pd.DataFrame({'исходный df': df.dtypes, 'после read_csv': csv_no_index.dtypes}))

# 2.3
size_with = os.path.getsize('data/employees.csv')
size_without = os.path.getsize('data/employees_noindex.csv')
print('\n2.3 Размер с индексом:   ', size_with, 'байт')
print('Размер без индекса:      ', size_without, 'байт')
print('Разница:', size_with - size_without, 'байт',
      f'({(size_with - size_without) / size_with:.1%})')

# 2.4
path = 'data/employees_noindex.csv'
dtypes = {'department': 'category', 'age': 'int8'}

t_plain = measure(lambda: pd.read_csv(path))
t_dtype = measure(lambda: pd.read_csv(path, dtype=dtypes))
t_dates = measure(lambda: pd.read_csv(path, parse_dates=['hiredate']))
t_usecols = measure(lambda: pd.read_csv(path, usecols=['id', 'salary']))
t_all = measure(lambda: pd.read_csv(path, dtype=dtypes, parse_dates=['hiredate'],
                                    usecols=['id', 'age', 'salary', 'department', 'hiredate']))

print('\n2.4 Время чтения CSV (лучшее из 3), сек:')
print('обычное чтение:             ', round(t_plain, 4))
print('dtype:                      ', round(t_dtype, 4))
print('parse_dates:                ', round(t_dates, 4))
print('usecols (2 столбца):        ', round(t_usecols, 4))
print('dtype + parse_dates + usecols:', round(t_all, 4))

csv_params = pd.read_csv(path, dtype=dtypes, parse_dates=['hiredate'],
                         usecols=['id', 'age', 'salary', 'department', 'hiredate'])
print('\nТипы при чтении с параметрами:')
print(csv_params.dtypes)
print('Память, МБ: обычное чтение =', round(csv_no_index.memory_usage(deep=True).sum() / 1024 / 1024, 2),
      '| с параметрами =', round(csv_params.memory_usage(deep=True).sum() / 1024 / 1024, 2))


print('\n\nЗАДАЧА 3')

# 3.1
skills_df = pd.DataFrame({
    'id': [1, 2, 3, 4],
    'name': ['Alice', 'Bob', 'Charlie', 'Diana'],
    'skills': [['Python', 'SQL'], ['Excel'], ['Python', 'Pandas', 'Docker'], ['SQL', 'Tableau']],
    'contacts': [
        {'email': 'alice@mail.ru', 'phone': '111-11-11'},
        {'email': 'bob@mail.ru', 'phone': '222-22-22'},
        {'email': 'charlie@mail.ru', 'phone': '333-33-33'},
        {'email': 'diana@mail.ru', 'phone': '444-44-44'}
    ]
})
print('\n3.1 DataFrame с вложенными столбцами:')
print(skills_df)

# 3.2
orients = ['records', 'columns', 'index', 'split']
for orient in orients:
    skills_df.to_json('data/skills_' + orient + '.json', orient=orient)
print('\n3.2 Файлы сохранены в ориентациях:', orients)

# 3.3
print('\n3.3 Размеры файлов:')
for orient in orients:
    print(orient.ljust(8), os.path.getsize('data/skills_' + orient + '.json'), 'байт')

print('\nСтруктура файлов:')
for orient in orients:
    with open('data/skills_' + orient + '.json', encoding='utf-8') as f:
        print('\n' + orient + ':')
        print(f.read())

# 3.4
print('\n3.4 Чтение JSON обратно через read_json:')
for orient in orients:
    back = pd.read_json('data/skills_' + orient + '.json', orient=orient)
    print(orient.ljust(8), 'форма:', back.shape, '| столбцы:', back.columns.tolist())

with open('data/skills_records.json', encoding='utf-8') as f:
    records = json.load(f)

flat = pd.json_normalize(records)
print('\njson_normalize (вложенный словарь contacts разворачивается в столбцы):')
print(flat)

skills_long = pd.json_normalize(records, record_path='skills', meta=['id', 'name'])
skills_long = skills_long.rename(columns={0: 'skill'})
print('\njson_normalize с record_path="skills" (по строке на каждый навык):')
print(skills_long)


print('\n\nЗАДАЧА 4')

# 4.1
df.to_parquet('data/employees_snappy.parquet', compression='snappy')
df.to_parquet('data/employees_gzip.parquet', compression='gzip')
df.to_parquet('data/employees_brotli.parquet', compression='brotli')
print('\n4.1 Parquet сохранён со сжатием snappy, gzip, brotli')

# 4.2
sizes = pd.DataFrame({
    'файл': ['CSV', 'Parquet snappy', 'Parquet gzip', 'Parquet brotli'],
    'размер, МБ': [size_mb('data/employees_noindex.csv'),
                   size_mb('data/employees_snappy.parquet'),
                   size_mb('data/employees_gzip.parquet'),
                   size_mb('data/employees_brotli.parquet')]
})
sizes['размер, МБ'] = sizes['размер, МБ'].round(2)
sizes['меньше CSV в'] = (sizes.loc[0, 'размер, МБ'] / sizes['размер, МБ']).round(1)
print('\n4.2 Сравнение размеров:')
print(sizes)

# 4.3
t_csv = measure(lambda: pd.read_csv('data/employees_noindex.csv'))
t_parquet = measure(lambda: pd.read_parquet('data/employees_snappy.parquet'))
print('\n4.3 Время чтения (лучшее из 3), сек:')
print('CSV:    ', round(t_csv, 4))
print('Parquet:', round(t_parquet, 4))
print('Parquet быстрее в', round(t_csv / t_parquet, 1), 'раз')

# 4.4
pq_full = pd.read_parquet('data/employees_snappy.parquet')
pq_part = pd.read_parquet('data/employees_snappy.parquet', columns=['name', 'salary'])
t_full = measure(lambda: pd.read_parquet('data/employees_snappy.parquet'))
t_part = measure(lambda: pd.read_parquet('data/employees_snappy.parquet', columns=['name', 'salary']))
print('\n4.4 Чтение всех столбцов:', pq_full.shape, '-', round(t_full, 4), 'сек')
print('Чтение двух столбцов (name, salary):', pq_part.shape, '-', round(t_part, 4), 'сек')
print(pq_part.head())

# 4.5
print('\n4.5 Типы данных:')
print(pd.DataFrame({'исходный df': df.dtypes, 'CSV': csv_no_index.dtypes, 'Parquet': pq_full.dtypes}))
print('Типы после Parquet совпадают с исходными:', (df.dtypes == pq_full.dtypes).all())
print('Данные после Parquet совпадают с исходными:', df.equals(pq_full))


print('\n\nЗАДАЧА 5')

# 5.1
agg = df.groupby('department')['salary'].agg(['mean', 'max', 'count']).reset_index()
print('\n5.1 Агрегированный DataFrame:')
print(agg)

df.to_hdf('data/store.h5', key='employees', mode='w')
agg.to_hdf('data/store.h5', key='salary_by_department', mode='a')
with pd.HDFStore('data/store.h5') as store:
    print('Ключи в файле store.h5:', store.keys())

# 5.2
agg_back = pd.read_hdf('data/store.h5', key='salary_by_department')
print('\n5.2 Прочитан только ключ salary_by_department:')
print(agg_back)

# 5.3
df.to_hdf('data/employees_fixed.h5', key='employees', mode='w', format='fixed')
df.to_hdf('data/employees_table.h5', key='employees', mode='w', format='table',
          data_columns=['age', 'department'])
print('\n5.3 Размер fixed:', round(size_mb('data/employees_fixed.h5'), 2), 'МБ')
print('Размер table:    ', round(size_mb('data/employees_table.h5'), 2), 'МБ')

try:
    pd.read_hdf('data/employees_fixed.h5', key='employees', where='age > 60')
except TypeError as e:
    print('\nfixed не поддерживает where:', e)

part = pd.read_hdf('data/employees_table.h5', key='employees', where='age > 60')
print('table поддерживает where: строк с age > 60 =', len(part))

# 5.4
query_result = pd.read_hdf('data/employees_table.h5', key='employees',
                           where='age > 60 & department == "IT"')
print('\n5.4 Запрос age > 60 и department == "IT" прямо из файла:')
print(query_result.head())
print('Найдено строк:', len(query_result), 'из', len(df))

check = df[(df['age'] > 60) & (df['department'] == 'IT')]
print('Проверка обычной фильтрацией pandas:', len(check), 'строк')

# 5.5
df.to_hdf('data/employees_table_zlib.h5', key='employees', mode='w', format='table',
          data_columns=['age', 'department'], complevel=5, complib='zlib')
print('\n5.5 Размеры файлов, МБ:')
print('CSV:                ', round(size_mb('data/employees_noindex.csv'), 2))
print('HDF5 fixed:         ', round(size_mb('data/employees_fixed.h5'), 2))
print('HDF5 table:         ', round(size_mb('data/employees_table.h5'), 2))
print('HDF5 table + zlib:  ', round(size_mb('data/employees_table_zlib.h5'), 2))


print('\n\nЗАДАЧА 6')

# 6.1
results = []

t_write = measure(lambda: df.to_csv('data/report.csv', index=False))
t_read = measure(lambda: pd.read_csv('data/report.csv'))
results.append({'формат': 'CSV', 'размер, МБ': size_mb('data/report.csv'),
                'запись, с': t_write, 'чтение, с': t_read})

t_write = measure(lambda: df.to_json('data/report.json', orient='records', date_format='iso'))
t_read = measure(lambda: pd.read_json('data/report.json', orient='records'))
results.append({'формат': 'JSON', 'размер, МБ': size_mb('data/report.json'),
                'запись, с': t_write, 'чтение, с': t_read})

t_write = measure(lambda: df.to_parquet('data/report.parquet', compression='snappy'))
t_read = measure(lambda: pd.read_parquet('data/report.parquet'))
results.append({'формат': 'Parquet', 'размер, МБ': size_mb('data/report.parquet'),
                'запись, с': t_write, 'чтение, с': t_read})

t_write = measure(lambda: df.to_hdf('data/report.h5', key='employees', mode='w', format='table'))
t_read = measure(lambda: pd.read_hdf('data/report.h5', key='employees'))
results.append({'формат': 'HDF5', 'размер, МБ': size_mb('data/report.h5'),
                'запись, с': t_write, 'чтение, с': t_read})

# 6.2
report = pd.DataFrame(results)
report['размер, МБ'] = report['размер, МБ'].round(2)
report['запись, с'] = report['запись, с'].round(3)
report['чтение, с'] = report['чтение, с'].round(3)
print('\n6.2 Итоговый отчёт (100 000 строк, лучшее из 3 запусков):')
print(report)

print('\nКакой формат самый компактный:', report.loc[report['размер, МБ'].idxmin(), 'формат'])
print('Какой формат быстрее всех пишется:', report.loc[report['запись, с'].idxmin(), 'формат'])
print('Какой формат быстрее всех читается:', report.loc[report['чтение, с'].idxmin(), 'формат'])

# 6.3
print('\n6.3 Выводы:')
print('Для аналитики - Parquet: компактный, быстро читается, хранит типы данных,')
print('  можно читать только нужные столбцы.')
print('Для обмена данными - CSV (простые таблицы, открывается где угодно) или JSON')
print('  (API и вложенные структуры).')
print('Для научных расчётов - HDF5: быстрый произвольный доступ, несколько объектов')
print('  в одном файле, запросы через where (формат table).')