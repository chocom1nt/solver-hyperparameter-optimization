.DEFAULT_GOAL := help

# Используется встроенный Windows PowerShell 5.1.
# При необходимости можно переопределить:
# make test POWERSHELL=pwsh.exe
POWERSHELL ?= powershell.exe
PS_ARGS := -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File
TASK_SCRIPT := scripts/tasks.ps1
BUILD_ARGS ?=

.PHONY: help install install-dev test test-cov lint format \
        docs-build docs-build-full docs-build-body docs-clean \
        download dataset catalog baseline grid optuna build clean

help: ## Показать доступные команды
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Help

install: ## Установить основные зависимости
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Install

install-dev: ## Установить зависимости для разработки, SCIP и HiGHS
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task InstallDev

test: ## Запустить тесты
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Test

test-cov: ## Запустить тесты и сформировать отчёт о покрытии
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task TestCoverage

lint: ## Проверить стиль исходного кода
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Lint

format: ## Исправить форматирование исходного кода
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Format

docs-build: ## Собрать PDF начиная с оглавления
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task DocsBuild

docs-build-full: ## Собрать полный PDF с титульными листами
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task DocsBuildFull

docs-build-body: ## Собрать основной текст без оглавления и вводных листов
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task DocsBuildBody

docs-clean: ## Удалить временные файлы LaTeX и PDF
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task DocsClean

download: ## Скачать и распаковать экземпляры MIPLIB 2017
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Download

dataset: ## Подготовить набор задач и извлечь признаки
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Dataset

catalog: ## Выгрузить параметры установленной версии SCIP
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Catalog

baseline: ## Выполнить базовые запуски решателя
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Baseline

grid: ## Выполнить ограниченный перебор параметров
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Grid

optuna: ## Выполнить подбор параметров с помощью Optuna
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Optuna

build: ## Скачать задачи, подготовить данные и выполнить эксперименты
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Build $(BUILD_ARGS)

clean: ## Удалить временные файлы и кэши
	$(POWERSHELL) $(PS_ARGS) "$(TASK_SCRIPT)" -Task Clean
