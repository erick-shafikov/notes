# sklearn.tree

## DecisionTreeClassifier

Решающее дерево для бинарной и многоклассовой классификации. В каждом внутреннем узле объект идёт в левую ветвь при выполнении условия $x_j \leq t$ и в правую при $x_j > t$. В листе модель оценивает вероятность класса по доле его объектов в обучающей выборке, попавших в этот лист.

Если при обучении заданы веса, вероятность класса $k$ для объекта $x$ равна

$$\hat p(y=k \mid x)=\frac{\sum_{i \in L(x),\; y_i=k} w_i}{\sum_{i \in L(x)} w_i},$$

где $L(x)$ — обучающие объекты в листе, в который попал $x$, а $w_i$ — их веса. При равных весах лист с 8 объектами класса 0 и 2 объектами класса 1 вернёт вероятности `[0.8, 0.2]`. Если максимальные вероятности совпадают, `predict` выбирает первый из этих классов в порядке `classes_`.

```python
from sklearn.tree import DecisionTreeClassifier

clf = DecisionTreeClassifier(
    criterion='gini',              # 'gini' или энтропийные 'entropy' и 'log_loss'
    splitter='best',               # 'best' или поиск лучшего среди случайных разбиений
    max_depth=None,                # предел глубины, корень на глубине 0
    min_samples_split=2,           # минимум объектов в узле, чтобы его можно было разбить
    min_samples_leaf=1,            # минимум объектов в каждом из двух дочерних узлов
    min_weight_fraction_leaf=0.0,  # минимальная доля суммарного веса выборки в листе
    max_features=None,             # число, доля, 'sqrt', 'log2' или None (все)
    random_state=None,             # целое число делает обучение воспроизводимым
    max_leaf_nodes=None,           # максимум листьев
    min_impurity_decrease=0.0,      # порог взвешенного уменьшения неоднородности
    class_weight=None,             # словарь {класс: вес}, 'balanced' или None
    ccp_alpha=0.0,                 # параметр обрезки; 0.0 — без обрезки
    monotonic_cst=None,            # монотонность по признакам: 1, 0, -1
)
```

- Для `min_samples_split` и `min_samples_leaf` можно задать целое число или долю всей обучающей выборки. Первый параметр разрешает или запрещает разбиение текущего узла, второй задаёт минимум объектов в каждом его потомке.
- При `class_weight='balanced'` вес класса обратно пропорционален его частоте. Если передать `sample_weight` в `fit`, вес объекта умножается на вес его класса.
- Глубину, размер листьев и `ccp_alpha` подбирают по валидации. Метод `cost_complexity_pruning_path` возвращает кандидаты `ccp_alphas` для обрезки. Чем больше `ccp_alpha`, тем сильнее обрезка.
- `monotonic_cst` доступен для бинарной классификации с одной целевой переменной. Значение `1` задаёт неубывание вероятности положительного класса по признаку, `-1` — невозрастание, `0` — отсутствие ограничения.

```python
# Методы и атрибуты для одной целевой переменной
clf.fit(X_train, y_train)          # X_train: (n_samples, n_features), y_train: (n_samples,)
clf.predict(X_test)                # метки классов, shape (n_test,)
clf.predict_proba(X_test)          # вероятности, shape (n_test, n_classes)
clf.classes_                      # метки классов в порядке столбцов predict_proba
clf.score(X_test, y_test)          # accuracy
clf.apply(X_test)                  # индекс листа для каждого объекта
clf.decision_path(X_test)          # посещённые узлы, shape (n_test, n_nodes), sparse
clf.get_depth()                    # фактическая глубина
clf.get_n_leaves()                 # фактическое число листьев
clf.tree_                          # структура дерева: дочерние узлы, признаки и пороги
clf.feature_importances_           # важность признаков по снижению неоднородности
```

### Пример на Iris

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42,
)

clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, random_state=42)
clf.fit(X_train, y_train)

print(clf.score(X_test, y_test))  # accuracy на тестовой выборке
print(clf.predict(X_test[:3]))
print(clf.classes_)
print(clf.predict_proba(X_test[:3]))
print(export_text(clf))         # пороги и классы в листьях
```

[Теория и практика решающих деревьев](../../ml/logic-classification/1-decision-trees.md) · [Документация scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)

## DecisionTreeRegressor

Решающее дерево для регрессии. При `criterion='squared_error'` прогноз в листе равен среднему целевых значений попавших в него объектов. При `criterion='absolute_error'` используется медиана.

```python
from sklearn.tree import DecisionTreeRegressor

regr = DecisionTreeRegressor(
    criterion='squared_error',     # критерий разбиения: 'squared_error', 'absolute_error', 'poisson'
    splitter='best',               # 'best' — лучшее разбиение, 'random' — лучшее из случайных кандидатов
    max_depth=None,                # предел глубины, корень на глубине 0
    min_samples_split=2,           # минимум объектов в узле для разбиения; int или доля выборки
    min_samples_leaf=1,            # минимум объектов в листе; int или доля выборки
    min_weight_fraction_leaf=0.0,  # минимальная доля суммарного веса выборки в листе
    max_features=None,             # признаки для поиска разбиения: int, доля, 'sqrt', 'log2', None — все
    random_state=None,             # целое число фиксирует случайность при обучении
    max_leaf_nodes=None,           # предел числа листьев
    min_impurity_decrease=0.0,      # минимальное взвешенное уменьшение неоднородности для разбиения
    ccp_alpha=0.0,                 # параметр обрезки дерева; 0.0 — без обрезки
    monotonic_cst=None,            # по одному ограничению на признак: 1 — рост, 0 — любое, -1 — убывание
)
```

```python
# методы
regr.fit(X, y)              # X: (n_samples, n_features), y: (n_samples,) для одной целевой переменной
regr.predict(X_test)        # прогнозы, shape (n_test,) для одной целевой переменной
regr.score(X_test, y_test)  # коэффициент детерминации R²
regr.apply(X_test)          # индекс конечного узла для каждого объекта, shape (n_test,)
regr.decision_path(X_test)  # разреженная матрица (n_test, n_nodes): какие узлы прошёл каждый объект
regr.get_depth()            # фактическая глубина дерева
regr.get_n_leaves()         # фактическое число листьев
```

```python
# атрибуты после fit
regr.tree_                  # структура дерева: дочерние узлы, признаки и пороги
regr.feature_importances_   # важность признаков по снижению неоднородности, shape (n_features,)
regr.n_features_in_         # число признаков при обучении
regr.feature_names_in_      # имена признаков, если все имена столбцов — строки
regr.max_features_          # число признаков, рассчитанное из max_features
regr.n_outputs_             # число целевых переменных
```

[Числовой пример CART с разбиениями синусоиды](../../ml/logic-classification/2-cart.md) · [Документация scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html)
