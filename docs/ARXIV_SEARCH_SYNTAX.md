# 📚 ArXiv API Search Syntax Guide

## ✅ ПРАВИЛЬНЫЙ синтаксис ArXiv API

### Основные правила:
1. **Используйте префиксы полей:**
   - `abs:` - поиск в абстрактах
   - `ti:` - поиск в заголовках
   - `au:` - поиск по авторам
   - `cat:` - поиск по категориям
   - `all:` - поиск везде (включая ссылки - осторожно!)

2. **Операторы (ЗАГЛАВНЫМИ буквами):**
   - `AND` - оба условия
   - `OR` - любое из условий
   - `ANDNOT` - исключить

3. **НЕ используйте кавычки для фраз** - используйте AND между словами

4. **Группируйте скобками** для сложных запросов

5. **⚠️ ВАЖНО: Дефисы с префиксами НЕ РАБОТАЮТ!**
   - ❌ `abs:chain-of-thought` - НЕ НАЙДЕТ!
   - ✅ `abs:chain AND abs:thought` - правильно
   - ✅ `chain-of-thought` (без префикса) - тоже работает

## 🎯 РАБОЧИЕ примеры для Prompt Engineering

### Prompt Engineering (общий поиск):
```bash
# ✅ ПРАВИЛЬНО - AND между словами для фразы
./run_collector.sh --keywords "abs:prompt AND abs:engineering" --days 30

# ✅ ПРАВИЛЬНО - расширенный поиск
./run_collector.sh --keywords "abs:prompt AND (abs:engineering OR abs:optimization OR abs:design OR abs:tuning)" --days 30

# ❌ НЕПРАВИЛЬНО - кавычки не работают как ожидается
./run_collector.sh --keywords 'abs:"prompt engineering"' --days 30
```

### In-Context Learning:
```bash
# ✅ ПРАВИЛЬНО - разделять слова через AND
./run_collector.sh --keywords "abs:in AND abs:context AND abs:learning" --days 30

# ✅ ПРАВИЛЬНО - без префиксов (для терминов с дефисами)
./run_collector.sh --keywords "in-context learning OR ICL" --days 30
```

### Few-Shot Learning:
```bash
# ✅ ПРАВИЛЬНО
./run_collector.sh --keywords "abs:few-shot AND (abs:learning OR abs:prompting)" --days 30

# ✅ ПРАВИЛЬНО - включая zero-shot и one-shot
./run_collector.sh --keywords "(abs:few-shot OR abs:zero-shot OR abs:one-shot) AND abs:learning" --days 30
```

### Chain-of-Thought:
```bash
# ✅ ПРАВИЛЬНО - отдельные слова с AND
./run_collector.sh --keywords "abs:chain AND abs:thought" --days 30

# ✅ ПРАВИЛЬНО - с аббревиатурой
./run_collector.sh --keywords "(abs:chain AND abs:thought) OR ti:CoT OR abs:CoT" --days 30

# ✅ ПРАВИЛЬНО - без префикса для терминов с дефисами
./run_collector.sh --keywords "chain-of-thought OR chain of thought" --days 30
```

## 📊 Комбинированные запросы

### Поиск статей с экспериментами:
```bash
./run_collector.sh --keywords "abs:prompt AND abs:engineering AND (abs:experiment OR abs:evaluation OR abs:benchmark)" --days 30
```

### Поиск статей про конкретные модели:
```bash
./run_collector.sh --keywords "abs:prompt AND (abs:GPT OR abs:Claude OR abs:LLaMA OR abs:Gemini)" --days 30
```

### Исключение нерелевантных тем:
```bash
./run_collector.sh --keywords "abs:prompt AND abs:engineering ANDNOT (abs:image OR abs:visual OR abs:diffusion)" --days 30
```

## 🔍 Расширенные техники

### Поиск по категориям:
```bash
# Только NLP статьи
./run_collector.sh --keywords "cat:cs.CL AND abs:prompt" --days 30

# NLP или Machine Learning
./run_collector.sh --keywords "(cat:cs.CL OR cat:cs.LG) AND abs:prompt" --days 30
```

### Поиск по авторам:
```bash
# Статьи конкретного автора про prompting
./run_collector.sh --keywords "au:Brown AND abs:prompt" --days 30
```

### Временные фильтры (обрабатываются автоматически через параметр --days):
```bash
# Последние 7 дней
./run_collector.sh --keywords "abs:prompt AND abs:optimization" --days 7

# Последний месяц
./run_collector.sh --keywords "abs:prompt AND abs:optimization" --days 30
```

## ⚠️ Частые ошибки

### ❌ НЕПРАВИЛЬНО:
```bash
# Кавычки не создают точную фразу
--keywords '"prompt engineering"'

# Строчные операторы не работают
--keywords "prompt and engineering"  

# Пробелы вместо AND
--keywords "prompt engineering"
```

### ✅ ИСПРАВЛЕННЫЕ версии:
```bash
# Используйте AND между словами
--keywords "abs:prompt AND abs:engineering"

# Операторы заглавными
--keywords "abs:prompt AND abs:engineering"

# Явный AND для связи
--keywords "abs:prompt AND abs:engineering"
```

## 💡 Советы для лучших результатов

1. **Начните с широкого поиска**, затем уточняйте:
   ```bash
   # Шаг 1: Широкий поиск
   --keywords "abs:prompt"
   
   # Шаг 2: Уточнение
   --keywords "abs:prompt AND abs:optimization"
   
   # Шаг 3: Еще более точный
   --keywords "abs:prompt AND abs:optimization AND abs:LLM"
   ```

2. **Используйте OR для синонимов:**
   ```bash
   --keywords "abs:prompt AND (abs:optimize OR abs:optimization OR abs:tuning)"
   ```

3. **Комбинируйте поля для точности:**
   ```bash
   --keywords "ti:prompt AND abs:engineering"  # Prompt в заголовке, engineering в абстракте
   ```

4. **Проверяйте результаты постепенно** - ArXiv API имеет лимиты и особенности

---

*Последнее обновление: 30.08.2025*
*Основано на реальном тестировании ArXiv API*