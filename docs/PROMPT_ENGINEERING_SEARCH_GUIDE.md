# 🎯 Руководство по поиску материалов по Prompt Engineering и In-Context Learning

## Обновление от 30.08.2025: Решение проблемы релевантности

### Выявленная проблема
Использование составных терминов как точных фраз (`"prompt engineering"`, `"in-context learning"`) дает низкую релевантность, так как ArXiv содержит мало статей с ТОЧНЫМИ фразами в заголовках.

### Решение: Умный поиск + постфильтрация
1. **Широкий поиск с `all:`** для максимального охвата
2. **Автоматическая постфильтрация** по релевантности (встроена в код)
3. **Использование отдельных слов** вместо фраз

## ✅ РЕКОМЕНДУЕМЫЕ запросы (с автофильтрацией)

### 🎯 Оптимальные запросы для высокой релевантности:

#### Prompt Engineering:
```bash
# Широкий охват с отдельными словами (100% релевантность после фильтрации)
./run_collector.sh --keywords "prompt OR prompting OR prompts" --days 30 --max-papers 50

# Комбинированный поиск
./run_collector.sh --keywords "(prompt OR prompting) AND (optimization OR tuning OR design)" --days 30
```

#### In-Context Learning:
```bash
# Специфические термины (высокая точность)
./run_collector.sh --keywords "in-context OR few-shot OR zero-shot OR CoT" --days 30

# Альтернативный вариант
./run_collector.sh --keywords "ICL OR demonstration OR exemplar" --days 30
```

#### Chain-of-Thought:
```bash
# Используйте вариации и аббревиатуры
./run_collector.sh --keywords "CoT OR chain-of-thought" --days 30
```

### 2. Комбинированные запросы с AND

```bash
# Prompt engineering в контексте LLM
./run_collector.sh --keywords '(ti:"prompt" OR abs:"prompt") AND (ti:"LLM" OR ti:"language model" OR abs:"large language model")' --days 30

# Chain-of-thought с конкретными моделями
./run_collector.sh --keywords '(ti:"chain of thought" OR ti:"COT" OR abs:"chain-of-thought") AND (ti:"GPT" OR ti:"Claude" OR ti:"LLaMA")' --days 30
```

### 3. Исключение нерелевантных тем с ANDNOT

```bash
# Prompt engineering, но не для изображений
./run_collector.sh --keywords '(ti:"prompt engineering" OR abs:"prompt engineering") ANDNOT (ti:"image" OR ti:"visual" OR ti:"diffusion")' --days 30
```

### 4. Узкие категории для точности

```bash
# Только NLP категория для prompt engineering
./run_collector.sh --keywords 'cat:cs.CL AND (ti:"prompt" OR abs:"prompting" OR ti:"in-context")' --days 30

# Только Machine Learning для few-shot
./run_collector.sh --keywords 'cat:cs.LG AND (ti:"few-shot" OR ti:"zero-shot" OR abs:"few-shot learning")' --days 30
```

## 📊 Оптимальные запросы для разных тем

### Prompt Engineering (общий):
```bash
./run_collector.sh --keywords '(ti:"prompt engineering" OR ti:"prompt design" OR ti:"prompt optimization" OR abs:"prompt engineering" OR abs:"prompt tuning") AND cat:cs.CL' --days 30 --max-papers 50
```

### In-Context Learning:
```bash
./run_collector.sh --keywords '(ti:"in-context learning" OR ti:"ICL" OR abs:"in-context learning" OR ti:"contextual learning") AND (cat:cs.CL OR cat:cs.LG)' --days 30 --max-papers 50
```

### Few-Shot Learning:
```bash
./run_collector.sh --keywords '(ti:"few-shot" OR ti:"one-shot" OR ti:"zero-shot" OR abs:"few-shot learning") AND (ti:"prompt" OR ti:"language model")' --days 30 --max-papers 50
```

### Chain-of-Thought:
```bash
./run_collector.sh --keywords '(ti:"chain of thought" OR ti:"chain-of-thought" OR ti:"COT" OR abs:"chain of thought reasoning") AND cat:cs.CL' --days 30 --max-papers 50
```

### Prompt Optimization:
```bash
./run_collector.sh --keywords '(ti:"prompt optimization" OR ti:"prompt tuning" OR ti:"soft prompts" OR abs:"automatic prompt") AND cat:cs.LG' --days 30 --max-papers 50
```

## 🔍 Дополнительные техники

### 1. Поиск по авторам-экспертам
```bash
# Известные исследователи в области prompt engineering
./run_collector.sh --keywords 'au:"Tom Brown" OR au:"Percy Liang" OR au:"Timo Schick"' --days 365
```

### 2. Поиск по конкретным конференциям
```bash
# Papers из NeurIPS/ICML по теме
./run_collector.sh --keywords 'co:"NeurIPS" AND (ti:"prompt" OR ti:"in-context")' --days 365
```

### 3. Временные окна для трендов
```bash
# Последние исследования (7 дней)
./run_collector.sh --keywords 'ti:"prompt engineering"' --days 7 --max-papers 20

# Фундаментальные работы (последний год)
./run_collector.sh --keywords 'ti:"prompt engineering" AND (ti:"survey" OR ti:"comprehensive")' --days 365 --max-papers 30
```

## ⚠️ Важные замечания

1. **Кавычки для точных фраз**: Используйте `"` для multi-word фраз
2. **Скобки для группировки**: Обязательны при сложных OR/AND комбинациях
3. **Регистр не важен**: ArXiv API не чувствителен к регистру
4. **Лимиты**: Максимум 30,000 результатов на запрос

## 📈 Метрики для оценки качества

После сбора статей оцените релевантность по:
1. **Заголовок** содержит ключевые термины (высокий приоритет)
2. **Абстракт** описывает методы prompt engineering (средний приоритет)
3. **Категории** соответствуют cs.CL, cs.LG, cs.AI (дополнительный сигнал)

## 🚀 Пример полного workflow

```bash
# 1. Сначала широкий поиск для понимания области
./run_collector.sh --keywords 'ti:"prompt" AND cat:cs.CL' --days 7 --max-papers 10

# 2. Анализ результатов и уточнение
./run_collector.sh --keywords '(ti:"prompt engineering" OR ti:"prompt design") AND abs:"large language model"' --days 30 --max-papers 30

# 3. Глубокий поиск по конкретной теме
./run_collector.sh --keywords '(ti:"chain of thought" OR ti:"COT") AND (abs:"reasoning" OR abs:"step-by-step") AND cat:cs.CL' --days 60 --max-papers 50

# 4. Проверка статистики
./venv/bin/python main.py --stats
```

---

*Последнее обновление: 30 августа 2025*