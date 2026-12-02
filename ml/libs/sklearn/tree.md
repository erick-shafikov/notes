# sklearn.tree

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
