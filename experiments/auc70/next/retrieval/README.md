# TabICLv2, XGBoost и клики похожих объявлений

На официальной val лучшая из новых смесей дала **0,66150736**. Ансамбль из `21727cb` дал **0,66141215**, эксперимент с кусочно-линейными признаками дал **0,66152037**. Разница с ансамблем из форка +0,00009521. 95% интервал по 300 парным выборкам сессий от −0,00006095 до +0,00026571. Для замены готовой версии требовались прирост от +0,001, положительные результаты на обоих периодах train и интервал выше нуля.

## Модели

- TabICLv2 получила до 16 384 примеров train на категорию и 55 признаков. Использовал по два варианта преобразования признаков. [TabICLv2](https://proceedings.mlr.press/v306/qu26a.html)
- XGBoost обрабатывает категории напрямую. Сделал прогон на исходных признаках и второй с добавлением статистик прошлых кликов похожих объявлений. LightGBM с теми же статистиками сравнил с контрольным деревом. [Категориальные признаки в XGBoost](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html)
- MLP с вниманием к 32 соседям по эмбеддингам каталога. По каждому соседу модель получает число показов, CTR и их оценки с учетом давности и активности устройства. Отдельно проверил уменьшение веса старых обучающих строк вдвое за каждые 18 часов. [Идея модели с поиском соседей](https://arxiv.org/abs/2307.14338)

Каталог нужен для поиска сходства. Метки для статистик соседей берутся из обучающей части строго раньше границы блока с запасом еще 180 минут. Срезы проверки непересекающиеся, общие сессии и запросы из обучения исключены. Отдельно проверил, что метки после отсечки не меняют признаки. Для TabICLv2 с кешем train сравнил прогноз одной строки отдельно и в группе с другими строками. Разница в FP32 на контрольном примере 0,00000030.

## Внутри train

Для каждой модели проверил замену одного компонента веса 18,75% на всех показах, на новых устройствах без истории и прошлых показов и на объединении двух слабых срезов. В таблице отдельные ROC-AUC моделей и результат замены по всем строкам.

| Модель | 24–36 ч, отдельно | 36–48 ч, отдельно | 24–36 ч, смесь | 36–48 ч, смесь |
| --- | ---: | ---: | ---: | ---: |
| Контрольный ансамбль | — | — | 0,659939 | 0,658860 |
| TabICLv2 | 0,611541 | 0,630615 | 0,655047 | 0,657357 |
| XGBoost | 0,650076 | 0,650439 | 0,659415 | 0,658336 |
| XGBoost с кликами соседей | 0,650262 | 0,650668 | 0,659436 | 0,658363 |
| LightGBM с кликами соседей | 0,656018 | 0,655065 | 0,660049 | 0,658827 |
| MLP с вниманием к соседям | 0,657303 | 0,655321 | **0,660234** | **0,658890** |
| Та же MLP с большим весом свежих показов | 0,657012 | 0,654735 | 0,660196 | 0,658864 |

Клики соседей дали небольшую прибавку для самого XGBoost на обоих периодах. Лучшей смеси в этой серии помогло обучаемое взвешивание соседей. Менять модель только для устройств без истории оказалось нестабильно. На официальную val до расчета выбрал MLP с вниманием и замену по всем строкам.

## Официальная val

| Срез | Показов | Контроль | Новая смесь |
| --- | ---: | ---: | ---: |
| Все | 200 000 | 0,661412 | 0,661507 |
| Новые устройства | 103 505 | 0,632321 | 0,632419 |
| Новые устройства без истории и прошлых показов | 67 769 | 0,601537 | 0,601578 |
| Знакомые устройства без повтора товара | 72 587 | 0,667247 | 0,667442 |

## Воспроизведение

Нужны [признаки и прогнозы контроля](../errors/README.md). Прогоны выполнены на M4 Max. Команды из корня проекта.

```sh
uv venv artifacts/auc70/extra-model-env --python .venv/bin/python
uv pip install --python artifacts/auc70/extra-model-env/bin/python -r experiments/auc70/requirements-extra.txt
source artifacts/auc70/extra-model-env/bin/activate
export PYTHONPATH=.:experiments/auc70 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTORCH_ENABLE_MPS_FALLBACK=1
python experiments/auc70/next/retrieval/check.py
python experiments/auc70/next/retrieval/neighbors.py
for cut in 24 36; do
  python experiments/auc70/next/retrieval/foundation.py --cut "$cut"
  python experiments/auc70/next/retrieval/fit.py --cut "$cut"
  python experiments/auc70/next/retrieval/fit.py --cut "$cut" --half-life 18
  python experiments/auc70/next/retrieval/trees.py --cut "$cut"
  python experiments/auc70/next/retrieval/trees.py --cut "$cut" --neighbors
  python experiments/auc70/next/retrieval/trees.py --cut "$cut" --neighbors --learner lightgbm
done
python experiments/auc70/next/retrieval/assess.py select
python experiments/auc70/next/retrieval/assess.py official
python -m src.compare artifacts/auc70/errors_val_predictions.csv artifacts/auc70/retrieval_val_predictions.csv
```

[Все 18 смесей и показатели по срезам](../../recorded/retrieval-selection.json) · [Результат на val](../../recorded/retrieval-official.json) · [Сравнение по сессиям](../../recorded/retrieval-compare.txt)
