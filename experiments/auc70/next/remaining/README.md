# FFM, FT-Transformer, LightGCN и TabPFN

Лучший новый результат на официальной val дает смесь с FT-Transformer. ROC-AUC **0,66165107** при **0,66141215** у ансамбля из форка. Прибавка +0,00023892. Предыдущая смесь с кусочно-линейной MLP дала 0,66152037. Для замены готовой версии требовались +0,001 к опубликованному ансамблю, прирост на обоих периодах train и 95% интервал выше нуля.

## Модели

- FFM учит отдельные взаимодействия полей. Например, представление бренда для пары с ценой отличается от его представления для пары с состоянием. Числовые поля для этих пар разбиты по квантилям train. Еще одна конфигурация ослабляет вклад пар и чаще скрывает категории при обучении. [Работа про FFM](https://scholars.lib.ntu.edu.tw/entities/publication/a712a96c-8f97-43ef-8e3d-2a16b3066a61)
- FT-Transformer превращает числовые и категориальные поля в токены. Два слоя внимания обрабатывают поля одного показа. В голове есть общая ветка для числовых признаков и эмбеддинга объявления. [Работа про FT-Transformer](https://arxiv.org/abs/2106.11959)
- LightGCN учит эмбеддинги устройств и объявлений на графе прошлых просмотров и кликов. В качестве отрицательных примеров использует прошлые показы без клика и случайные объявления из уже известной части графа. Для LightGBM сравнили набор графовых сходств и тот же набор с 24 координатами эмбеддинга товара. [Работа про LightGCN](https://arxiv.org/abs/2002.02126)
- TabPFN v2 использует по 6 144 размеченных примера train из соответствующей товарной категории и 43 признака. Проверили один вариант с локальным публичным чекпойнтом Prior Labs. [Веса TabPFN v2](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) · [Статья](https://doi.org/10.1038/s41586-024-08328-6)

Для графа обращения к объявлениям идут из строго более ранних минут. Для меток добавили запас 180 минут до начала блока. Границы квантилей, словари и примеры TabPFN взяты из соответствующего префикса train. Тесты проверяют пары FFM, независимость строк в FT-Transformer и границу доступности в LightGCN.

## Два периода внутри train

Обучение заканчивалось до начала каждого периода проверки. Общие сессии и запросы исключили из обучения. Проверили замену компонента весом 18,75% на всех строках, на новых устройствах без истории и прошлых показов и на знакомых устройствах. Добавили варианты с одновременной заменой MLP и дерева. Всего 26 сравнений.

| Модель | 24–36 ч, отдельно | 36–48 ч, отдельно | 24–36 ч, смесь | 36–48 ч, смесь |
| --- | ---: | ---: | ---: | ---: |
| Контрольный ансамбль | — | — | 0,659939 | 0,658860 |
| FFM | 0,650522 | 0,648666 | 0,659925 | 0,658652 |
| FFM с регуляризацией | 0,653267 | 0,651331 | 0,659931 | 0,658792 |
| FT-Transformer | 0,657418 | 0,655863 | **0,660253** | **0,659015** |
| LightGBM с эмбеддингами LightGCN | 0,654324 | 0,655086 | 0,659818 | 0,658809 |
| LightGBM с графовыми сходствами | 0,654052 | 0,654539 | 0,659724 | 0,658743 |
| TabPFN v2 | 0,597804 | 0,604607 | 0,658476 | 0,657325 |

В слабом срезе у 92,5% и 94,0% показов объявление уже имело связи в графе. Графовые признаки при таком покрытии не улучшили ансамбль. FFM с регуляризацией подобралась ближе к контрольной MLP. FT-Transformer прибавил +0,000314 и +0,000155 в смеси. На официальную val заранее выбрали его с заменой по всем строкам.

## Официальная val

| Срез | Показов | Ансамбль из форка | Смесь с FT-Transformer |
| --- | ---: | ---: | ---: |
| Все | 200 000 | 0,661412 | 0,661651 |
| Новые устройства | 103 505 | 0,632321 | 0,632603 |
| Новые устройства без истории и прошлых показов | 67 769 | 0,601537 | 0,601996 |
| Знакомые устройства | 96 495 | 0,688842 | 0,688986 |

Парный бутстрэп по 138 808 сессиям дал 95% интервал разницы с ансамблем из форка от +0,00003836 до +0,00044376. Для новых устройств без истории и прошлых показов прибавка +0,00045827, 95% интервал от +0,00008297 до +0,00087447. Разница с предыдущей локальной смесью +0,00013071, интервал от −0,00006766 до +0,00034880. Прогноз FT-Transformer из сохраненных весов совпал со снимком обучения на всех 200 000 строках.

## Как повторить

Нужны [признаки и прогнозы контрольного ансамбля](../errors/README.md). На M4 Max FFM, FT-Transformer и TabPFN работали на MPS, LightGCN и LightGBM на CPU. Команды из корня проекта.

```sh
uv venv artifacts/auc70/remaining-model-env --python .venv/bin/python
uv pip install --python artifacts/auc70/remaining-model-env/bin/python -r experiments/auc70/requirements-extra.txt
source artifacts/auc70/remaining-model-env/bin/activate
export PYTHONPATH=.:experiments/auc70 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export TABPFN_NO_BROWSER=1 TABPFN_MAX_BATCHED_TEST_ROWS=2048 PYTORCH_ENABLE_MPS_FALLBACK=1
curl -fLsS https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/main/tabpfn-v2-classifier.ckpt \
  -o artifacts/auc70/tabpfn-v2-classifier.ckpt
printf '%s\n' 'f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f  artifacts/auc70/tabpfn-v2-classifier.ckpt' | shasum -a 256 -c -
python experiments/auc70/next/remaining/check.py
for cut in 24 36; do
  python experiments/auc70/next/remaining/tabular.py --cut "$cut"
  python experiments/auc70/next/remaining/graph.py --cut "$cut"
  python experiments/auc70/next/remaining/graph_head.py --cut "$cut"
  python experiments/auc70/next/remaining/graph_head.py --cut "$cut" --affinity-only
  python experiments/auc70/next/remaining/pfn.py --cut "$cut"
done
python experiments/auc70/next/remaining/assess.py select
python experiments/auc70/next/remaining/assess.py official
python -m src.compare artifacts/auc70/errors_val_predictions.csv artifacts/auc70/remaining_val_predictions.csv
python -m src.compare artifacts/auc70/session_val_predictions.csv artifacts/auc70/remaining_val_predictions.csv
```

[Все 26 смесей и разрезы](../../recorded/remaining-selection.json) · [Официальная val](../../recorded/remaining-official.json) · [Разница с форком](../../recorded/remaining-compare-base.txt) · [Разница с предыдущей смесью](../../recorded/remaining-compare-spline.txt) · [Проверка весов](../../recorded/remaining-reload.txt)
