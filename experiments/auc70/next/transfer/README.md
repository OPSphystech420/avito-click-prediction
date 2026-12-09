# Признаки похожих товаров и новые головы MLP

Контрольный ансамбль получил 0,66141 на официальной val. Проверили перенос CTR между похожими товарами, доступные прошлые показы таких товаров и четыре прогноза MLP с общими весами. Последний вариант использует идею BatchEnsemble из работы о TabM. [Контроль](../errors/README.md) · [TabM](https://arxiv.org/abs/2410.24210)

Текст и фото разбили отдельно на 96 групп по первым 24 координатам PCA. Для показов считаем, как часто похожие товары встречались в прошлых минутах среди всех устройств, у текущего устройства и в текущей сессии. CTR сглаживаем по доступной части train. Снимок строится на начало трехчасового блока с дополнительной задержкой меток 180 минут. Варианты CTR учитывают группу товара, стадию сессии, наличие истории и время суток.

## Два периода внутри train

После обучения на первых 24 часах оценили строки с 24 до 36 часов. После обучения до 36 часов проверили строки с 36 до 48. В каждом прогоне сессии и запросы из проверки удалены из обучения. В таблице меняется только одно дерево или одна MLP с их исходным весом 18,75%.

| Вариант | 24–36 ч | 36–48 ч |
| --- | ---: | ---: |
| Контроль | 0,65994 | 0,65886 |
| Показы похожих товаров | 0,65977 | 0,65886 |
| CTR похожих товаров | 0,65988 | 0,65876 |
| Показы и CTR | 0,65975 | 0,65883 |
| MLP с четырьмя прогнозами | 0,66017 | 0,65867 |
| MLP с перемножением признаков | 0,65993 | 0,65852 |
| MLP с парной функцией потерь | 0,66000 | 0,65882 |

Замена компонента только на холодном срезе или объединении двух слабых срезов тоже дала разные знаки прироста или ухудшение. Ни одна из 18 проверенных замен не улучшила общий ROC-AUC на обоих периодах. [Первые 12 сравнений](../../recorded/transfer-selection.json) · [Еще шесть сравнений](../../recorded/transfer-net-selection.json)

До расчета на официальной val зафиксировали MLP с четырьмя прогнозами по среднему приросту первых 12 сравнений. Получили **0,66146237** против **0,66141215** у контроля. 95% интервал разницы по сессиям от −0,00013 до +0,00024. В новой выгрузке оставили контрольный ансамбль. Для вариантов с перемножением признаков и парной функцией потерь достаточно результатов внутри train. [Официальные метрики](../../recorded/transfer-official.json) · [Бутстрэп](../../recorded/transfer-compare.txt)

## Воспроизведение

Сначала нужны [признаки и прогнозы контроля](../errors/README.md). Дальше из корня проекта.

```sh
export PYTHONPATH=.:experiments/auc70 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python experiments/auc70/next/transfer/check.py
for split in train val; do
  python experiments/auc70/next/transfer/peers.py --split "$split"
done
for cut in 24 36; do
  python experiments/auc70/next/transfer/bench.py fit --cut "$cut"
  python experiments/auc70/sequence_net.py --features errors_both_net --variant multi --cut "$cut"
done
python experiments/auc70/next/transfer/bench.py select
python experiments/auc70/next/transfer/bench.py evaluate
python -m src.compare artifacts/auc70/errors_val_predictions.csv artifacts/auc70/transfer_val_predictions.csv
for cut in 24 36; do
  python experiments/auc70/sequence_net.py --features errors_both_net --variant cross --cut "$cut"
  python experiments/auc70/sequence_net.py --features errors_both_net --variant current --rank --cut "$cut"
done
python experiments/auc70/next/transfer/bench.py select --net
```
