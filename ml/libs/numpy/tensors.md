# np.asarray

Преобразует входные данные (список, кортеж и т.д.) в массив NumPy. Если вход уже является массивом нужного типа — копия не создаётся, возвращается тот же объект. В отличие от `np.array`, который всегда создаёт новый массив.

```python
np.asarray(a, dtype=None)
```

- `dtype` — приводит элементы к указанному типу;
- если `a` уже `ndarray` с нужным `dtype` — возвращается без копирования.

```python
import numpy as np

data = [(1, 2), (3, 4)]
arr = np.asarray(data, dtype=float)
# [[1. 2.]
#  [3. 4.]]

x = np.array([1, 2, 3])
y = np.asarray(x)  # тот же объект, копии нет
print(x is y)  # True
```

# np.newaxis / None — добавление оси

Вставляет новую ось размера 1 в указанную позицию. Используется для управления формой перед broadcasting.

`np.newaxis` — именованная константа, равна `None`. Оба варианта взаимозаменяемы.

```python
import numpy as np

a = np.array([1, 2, 3])  # shape (3,)

a[np.newaxis, :]  # shape (1, 3) — строка [[1, 2, 3]]
a[:, np.newaxis]  # shape (3, 1) — столбец [[1], [2], [3]]

# То же самое через None:
a[None, :]        # shape (1, 3)
a[:, None]        # shape (3, 1)
```

Вставка оси в середину трёхмерного индекса:

```python
x = np.array([[1, 2, 3],
              [4, 5, 6]])  # shape (2, 3)

x[:, None, :]
# shape (2, 1, 3) — каждая строка обёрнута в свой «мини-массив»
# [[[1, 2, 3]],
#  [[4, 5, 6]]]

x[None, :, :]
# shape (1, 2, 3) — вся матрица обёрнута в один внешний массив
# [[[1, 2, 3],
#   [4, 5, 6]]]
```

Типичный случай — попарные расстояния от `l` точек до `K` центров:

```python
# data_x: (l, 2),  ma: (K, 2)
distances = ((data_x[:, None, :] - ma[None, :, :]) ** 2).mean(axis=2)
# (l, 1, 2) - (1, K, 2)  →  (l, K, 2)  →  .mean(axis=2)  →  (l, K)
```

Эквивалентно `reshape`, но читается как намерение: «добавить ось для broadcasting», а не «изменить форму».

```python
a = np.array([1, 2, 3])  # shape (3,)

a[:, None]       # [[1], [2], [3]]  shape (3, 1)
a[:, np.newaxis] # [[1], [2], [3]]  shape (3, 1)
a.reshape(-1, 1) # [[1], [2], [3]]  shape (3, 1)
```

---

# np.concatenate

Объединяет массивы вдоль уже существующей оси. Размеры по всем остальным
осям должны совпадать.

```python
np.concatenate((a1, a2, ...), axis=0)
```

- `axis=0` — объединение по первой оси;
- `axis=1` — объединение по второй оси;
- `axis=None` — перед объединением все массивы преобразуются в 1D;
- в отличие от `np.stack`, новая ось не создаётся.

Объединение одномерных массивов меток:

```python
import numpy as np

y1 = np.full(3, -1)  # [-1, -1, -1]
y2 = np.full(2, 1)   # [1, 1]

y = np.concatenate([y1, y2])
# [-1, -1, -1, 1, 1]
```

Объединение двумерных массивов:

```python
a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6]])

rows = np.concatenate([a, b], axis=0)
# [[1, 2],
#  [3, 4],
#  [5, 6]]

c = np.array([[10], [20]])
columns = np.concatenate([a, c], axis=1)
# [[ 1,  2, 10],
#  [ 3,  4, 20]]
```

# np.reshape

Позволяет преобразовать размерность массива
В np.reshape() можно использовать одно отрицательное значение -1, чтобы NumPy сам вычислил нужный размер этой оси.
Можно использовать только один -1:

```python
a = np.arange(6).reshape((3, 2))
# [[0, 1],
# [2, 3],
# [4, 5]]

a = np.arange(12)

a.reshape(3, -1)
# [
#  [ 0  1  2  3]
#  [ 4  5  6  7]
#  [ 8  9 10 11]
# ]
a.reshape(-1, 2)
# [
#  [ 0  1]
#  [ 2  3]
#  [ 4  5]
#  [ 6  7]
#  [ 8  9]
#  [10 11]
# ]
a.reshape(-1, 1)
# [
#  [ 0]
#  [ 1]
#  [ 2]
#  ...
#  [11]
# ]
```

# np.ravel

Разворачивает массив любой размерности в одномерный массив формы `(a.size,)`. По умолчанию двумерный массив читается по строкам.

```python
np.ravel(a, order="C")  # для ndarray также a.ravel()
```

- `order="C"` — последняя ось меняется быстрее всего, для матрицы это обход по строкам.
- `order="F"` — первая ось меняется быстрее всего, для матрицы это обход по столбцам.

`ravel()` по возможности возвращает представление исходного массива. `flatten()` всегда создаёт копию.

```python
import numpy as np

y = np.array([[1], [2], [3]])   # shape (3, 1)
y_pred = np.array([2, 2, 4])    # shape (3,)

y.ravel()                     # [1, 2, 3], shape (3,)
y_pred - y.ravel()            # [1, 0, 1], shape (3,)
(y_pred - y).shape            # (3, 3) из-за broadcasting
```

# np.stack

```python
# сформировать массив вида [[1,1], [1, 2], [1, 3] ... [1, n]]
import numpy as np

np.stack([np.ones_like(x), x], axis=1)
```

## np.column_stack

Количество строк должно совпадать.

```python
# добавить число в каждую строку массива
import numpy as np

x_test = np.array([(-5, 2), (-4, 6), (3, 2), (3, -3), (5, 5), (5, 2), (-1, 3)])
X = np.column_stack((np.ones(len(x_test)), x_test))
# x_test = np.array([(1, -5, 2), (1,-4, 6,1), (1,3, 2), (1,3, -3), (1,5, 5), (1,5, 2), (1,-1, 3)])
```

```python
x = np.array([1,2,3])

X = np.column_stack((
    np.ones(len(x)),
    x,
    x**2
))

# [1, x, x²]
# [
#  [1,1,1],
#  [1,2,4],
#  [1,3,9]
# ]
```

# np.vstack

```python
import numpy as np

a = np.array([[1, 2],[3, 4]])
b = np.array([[5, 6]])

result = np.vstack([a, b])
# [[1 2]
#  [3 4]
#  [5 6]]

```

# np.hstack

Горизонтальное объединение

```python
import numpy as np

a = np.array([
    [1],
    [2],
    [3]
])

b = np.array([
    [10],
    [20],
    [30]
])

result = np.hstack([a, b])
# [
#  [ 1 10]
#  [ 2 20]
#  [ 3 30]
# ]
```

```python
# сформировать массив вида [[1,1], [1, 2], [1, 3] ... [1, n]]
x = np.arange(-1.0, 1.0, 0.1)
ones = np.ones((len(x), 1))
X = np.hstack((ones, x.reshape(-1, 1)))
```

# np.unique

Возвращает уникальные значения массива. По умолчанию многомерный массив
разворачивается в одномерный, а результат сортируется.

```python
np.unique(a, return_index=False, return_inverse=False, return_counts=False, axis=None)
```

- `return_index=True` — индексы первых вхождений уникальных значений во входном массиве;
- `return_inverse=True` — для каждого элемента входа его индекс в массиве уникальных значений;
- `return_counts=True` — число вхождений каждого уникального значения;
- `axis=0` — уникальные строки в двумерном массиве, `axis=1` — уникальные столбцы.

Дополнительные массивы возвращаются в порядке `(values, indices, inverse, counts)`
с пропуском отключённых частей.

```python
import numpy as np

a = np.array([3, 1, 3, 2, 1, 3])
values, indices, inverse, counts = np.unique(
    a, return_index=True, return_inverse=True, return_counts=True
)

values              # [1, 2, 3]
indices             # [1, 3, 0]
inverse             # [2, 0, 2, 1, 0, 2]
counts              # [2, 1, 3] — значение 1 встречается 2 раза
a[indices]          # [1, 2, 3]
values[inverse]     # [3, 1, 3, 2, 1, 3] — исходный массив
a[np.sort(indices)] # [3, 1, 2] — порядок первого появления
```

Уникальные значения, строки и столбцы в двумерном массиве.

```python
m = np.array([[1, 1, 2], [3, 3, 4], [1, 1, 2]])

np.unique(m)          # [1, 2, 3, 4]
np.unique(m, axis=0)  # [[1, 1, 2], [3, 3, 4]]
np.unique(m, axis=1)  # [[1, 2], [3, 4], [1, 2]]
```

Подсчёт долей классов для [критерия Джини](../../ml/logic-classification/1-decision-trees.md#критерий-джини).

```python
y = np.array([0, 1, 0, 0, 1])
classes, counts = np.unique(y, return_counts=True)
proportions = counts / counts.sum()  # [0.6, 0.4]
gini = 1 - np.sum(proportions**2)    # 0.48
```

Для числовых массивов при `axis=None` параметр `equal_nan=True` (по умолчанию
с NumPy 1.24) объединяет повторяющиеся `NaN`. С NumPy 2.3 доступен параметр
`sorted=False`, при котором порядок результата не гарантируется.

[Документация NumPy](https://numpy.org/doc/stable/reference/generated/numpy.unique.html)
