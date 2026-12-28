# Jupyter research workflow

Run notebooks in numeric order:

1. `01_dataset_preparation.ipynb` — inventory, feature extraction and splits.
2. `02_feature_exploration.ipynb` — descriptive analysis.
3. `03_baseline_experiment.ipynb` — default SCIP baseline.
4. `04_grid_and_random_search.ipynb` — non-adaptive search baselines.
5. `05_optuna_optimization.ipynb` — TPE optimization on train.
6. `06_adaptive_configuration.ipynb` — configuration portfolio and Random Forest selector.
7. `07_final_evaluation.ipynb` — held-out evaluation.

Solver runs are disabled by default inside notebooks. Review resource limits and set the corresponding `RUN_*` flag to `True` deliberately.

Ноутбуки предыдущей версии, использовавшие `data/metadata.csv` и `exp1.csv`, перенесены в `notebooks/archive/` и не входят в актуальную последовательность.

В первых ячейках каждого актуального ноутбука автоматически определяется корень
проекта и добавляется `src/` в `sys.path`. Поэтому пакет `milp_tuner` импортируется
без отдельной установки проекта, если Jupyter запущен из корня репозитория,
из `notebooks/` или из вложенного каталога проекта. Для работы вне дерева проекта
установите пакет в активное окружение командой `python -m pip install -e .`.
