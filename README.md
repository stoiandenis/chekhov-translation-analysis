# chekhov-translation-analysis
# Анализ перевода «Дамы с собачкой» (Чехов, перевод C. Garnett, RU→EN)

Приложение выравнивает оригинал и перевод по предложениям, считает метрики (NLLB-200, LaBSE, chrF, BLEU)
и ранжирует пары по подозрительности. Результаты — кандидаты на проверку, а не доказанные ошибки.

## Установка
```
pip install -r requirements.txt
```

## Данные
Положите `ru.txt` и `en.txt` (UTF-8) в `data/raw/`. Источники и издание указываются в `data/processed/corpus_card.json`.

## Конвейер
```
python run_pipeline.py
```
Выполняет по порядку: `corpus_align.py` → `translation_metrics.py` → `segment_ranking.py`.
Результаты в `data/processed/`: `aligned.csv`, `metrics.csv`, `ranking.csv`, `top_suspicious.csv`, `summary.txt`, `plots/`.
Файлы `.py` должны лежать в одной папке (запуск из неё). Для `translation_metrics.py` желателен GPU (Colab T4).

## Классификация сегментов
```
python llm_classify.py select     # выбор 30 сегментов
python llm_classify.py prompts    # подготовка запросов для языковой модели
python llm_classify.py import     # разбор ответов в llm_results.csv
```
Предварительная классификация выполнена языковой моделью (LLM) с последующей ручной проверкой. Независимая разметка не проводилась.

## Приложение
```
python -m streamlit run app.py
```
Режим «Готовые результаты» читает файлы из `data/processed`.
