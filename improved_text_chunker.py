#!/usr/bin/env python3
"""
Improved Text Chunker for ArXiv Papers
Улучшенная сегментация текста с учётом секций и фильтрацией мусора
"""

import re
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class ImprovedTextChunker:
    """Улучшенный чанкер для научных статей"""
    
    def __init__(
        self,
        chunk_size: int = 2500,  # Увеличен размер чанка
        chunk_overlap: int = 400,  # Увеличено перекрытие
        min_chunk_size: int = 500,  # Минимальный размер чанка
        filter_references: bool = True,
        filter_author_lists: bool = True,
        add_section_context: bool = True
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.filter_references = filter_references
        self.filter_author_lists = filter_author_lists
        self.add_section_context = add_section_context
        
        # Паттерны для определения секций
        self.section_patterns = [
            r'^#+\s+(.+)$',  # Markdown headers
            r'^(\d+\.?\d*)\s+(.+)$',  # Numbered sections
            r'^(Abstract|Introduction|Methods?|Results?|Discussion|Conclusion|References)',
            r'^(Related Work|Background|Experiments?|Evaluation|Implementation)',
        ]
        
        # Паттерны для фильтрации библиографии (расширенные)
        self.reference_patterns = [
            r'\[\d+\].*et al\.',  # [1] Author et al.
            r'References\s*$',
            r'Bibliography\s*$',
            r'\([A-Z][a-z]+(?:\s+et\s+al\.?)?,\s*\d{4}[a-z]?\)',  # (Author, 2024) или (Author et al., 2024a)
            r'\([A-Z][a-z]+\s+and\s+[A-Z][a-z]+,\s*\d{4}\)',  # (Author and Author, 2024)
            r'doi:\s*10\.\d+/[\w.-]+',  # DOI patterns
            r'arXiv:\d{4}\.\d{4,5}',  # arXiv IDs
            r'https?://[\w.-]+(?:\.[\w.-]+)+[\w/]',  # URLs in references
            r'In\s+\*[^*]+\*[^*]+,\s+\d+:?\s*\d*[-–]\d+',  # In *Journal Name*, 35: 24824-24837
            r'Preprint,?\s+arXiv:',  # Preprint mentions
            r'Advances\s+in\s+[\w\s]+,\s+\d+:',  # Journal citations
        ]
        
        self.author_patterns = [
            r'^[A-Z][a-z]+\s+[A-Z][a-z]+\s*,\s*[A-Z][a-z]+\s+[A-Z][a-z]+',
            r'^\d+[A-Z][a-z]+\s+[A-Z][a-z]+\d+',
        ]
    
    def extract_sections(self, text: str) -> List[Tuple[str, str, int, int]]:
        """
        Извлекает секции из текста
        Returns: List[(section_title, content, start_pos, end_pos)]
        """
        sections = []
        current_section = "Introduction"  # По умолчанию
        current_content = []
        current_start = 0
        
        lines = text.split('\n')
        position = 0
        
        for line in lines:
            # Проверяем, является ли строка заголовком секции
            is_section = False
            for pattern in self.section_patterns:
                match = re.match(pattern, line, re.IGNORECASE)
                if match:
                    # Сохраняем предыдущую секцию
                    if current_content:
                        content = '\n'.join(current_content)
                        sections.append((
                            current_section,
                            content,
                            current_start,
                            position
                        ))
                    
                    # Начинаем новую секцию
                    if len(match.groups()) > 1:
                        current_section = match.group(2)
                    else:
                        current_section = match.group(1) if match.groups() else line
                    current_section = current_section.strip()
                    current_content = []
                    current_start = position + len(line) + 1
                    is_section = True
                    break
            
            if not is_section:
                current_content.append(line)
            
            position += len(line) + 1
        
        # Добавляем последнюю секцию
        if current_content:
            content = '\n'.join(current_content)
            sections.append((
                current_section,
                content,
                current_start,
                position
            ))
        
        return sections
    
    def should_filter_chunk(self, text: str, section_title: str) -> bool:
        """Определяет, нужно ли фильтровать чанк"""
        
        # Фильтруем секции с мусором
        if self.filter_references:
            section_lower = section_title.lower()
            # Расширенный список секций для фильтрации
            if any(keyword in section_lower for keyword in [
                'reference', 'bibliography', 'acknowledgment', 'appendix',
                'author contribution', 'funding', 'conflict of interest',
                'supplementary', 'ethical', 'data availability'
            ]):
                return True
            
            # Проверяем паттерны ссылок
            reference_count = 0
            for pattern in self.reference_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
                reference_count += len(matches)
            
            # Снижен порог: если больше 5 ссылок в чанке - вероятно это список литературы
            if reference_count > 5:
                return True
        
        # Фильтруем списки авторов
        if self.filter_author_lists:
            author_count = 0
            for pattern in self.author_patterns:
                matches = re.findall(pattern, text, re.MULTILINE)
                author_count += len(matches)
            
            # Если больше 5 паттернов авторов - вероятно это список авторов
            if author_count > 5:
                return True
        
        # Фильтруем слишком короткие чанки
        if len(text.strip()) < self.min_chunk_size:
            return True
        
        return False
    
    def calculate_quality_score(self, text: str, section_title: str) -> float:
        """
        Вычисляет оценку качества чанка (0.0 - 1.0)
        Высокое качество = основной контент
        Низкое качество = библиография, списки авторов и т.д.
        """
        score = 1.0
        
        # Проверяем плотность ссылок
        reference_count = 0
        for pattern in self.reference_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
            reference_count += len(matches)
        
        # Вычисляем плотность ссылок (ссылки на 100 символов)
        text_length = len(text)
        if text_length > 0:
            reference_density = (reference_count * 100) / text_length
            # Снижаем score пропорционально плотности ссылок
            if reference_density > 2:  # Больше 2 ссылок на 100 символов
                score *= max(0.1, 1.0 - (reference_density / 10))
        
        # Проверяем среднюю длину предложений
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if sentences:
            avg_sentence_len = sum(len(s) for s in sentences) / len(sentences)
            # Короткие предложения (< 50 символов) часто в списках литературы
            if avg_sentence_len < 50:
                score *= 0.5
            # Очень длинные (> 300) тоже подозрительны
            elif avg_sentence_len > 300:
                score *= 0.7
        
        # Бонус для хороших секций
        section_lower = section_title.lower()
        if any(good in section_lower for good in ['introduction', 'method', 'result', 'discussion', 'abstract']):
            score *= 1.2
        
        # Штраф для плохих секций
        if any(bad in section_lower for bad in ['reference', 'acknowledgment', 'appendix', 'supplementary']):
            score *= 0.3
        
        # Проверяем наличие математических формул (признак технического контента)
        math_patterns = [
            r'\$[^$]+\$',  # Inline math
            r'\\[a-zA-Z]+',  # LaTeX commands
            r'\d+\s*[+\-*/=<>]\s*\d+',  # Basic math operations
            r'[a-zA-Z]_\{[^}]+\}',  # Subscripts
            r'[a-zA-Z]\^\{[^}]+\}',  # Superscripts
        ]
        
        math_count = 0
        for pattern in math_patterns:
            matches = re.findall(pattern, text)
            math_count += len(matches)
        
        if math_count > 3:  # Есть математика - вероятно технический контент
            score *= 1.1
        
        # Нормализуем score в диапазон [0.0, 1.0]
        return min(1.0, max(0.0, score))
    
    def clean_text(self, text: str) -> str:
        """Очищает текст от лишних символов"""
        # Удаляем множественные пробелы и переносы
        text = re.sub(r'\s+', ' ', text)
        # Удаляем специальные символы LaTeX
        text = re.sub(r'\\[a-zA-Z]+\{([^}]*)\}', r'\1', text)
        # Нормализуем пробелы вокруг знаков препинания
        text = re.sub(r'\s+([.,;!?])', r'\1', text)
        text = re.sub(r'([.,;!?])\s*', r'\1 ', text)
        return text.strip()
    
    def create_smart_chunks(
        self,
        text: str,
        section_title: str,
        start_position: int = 0
    ) -> List[Dict]:
        """Создаёт умные чанки с учётом параграфов и предложений"""
        chunks = []
        
        # Разбиваем на параграфы
        paragraphs = re.split(r'\n\n+', text)
        
        current_chunk = []
        current_length = 0
        chunk_start = start_position
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_length = len(para)
            
            # Если параграф сам по себе больше chunk_size
            if para_length > self.chunk_size:
                # Сохраняем текущий чанк, если он не пустой
                if current_chunk:
                    chunk_text = ' '.join(current_chunk)
                    if not self.should_filter_chunk(chunk_text, section_title):
                        cleaned_text = self.clean_text(chunk_text)
                        quality_score = self.calculate_quality_score(cleaned_text, section_title)
                        chunks.append({
                            'text': cleaned_text,
                            'section': section_title,
                            'char_start': chunk_start,
                            'char_end': chunk_start + len(chunk_text),
                            'quality_score': quality_score
                        })
                    current_chunk = []
                    current_length = 0
                    chunk_start = start_position + len(' '.join(paragraphs[:paragraphs.index(para)]))
                
                # Разбиваем большой параграф по предложениям
                sentences = re.split(r'(?<=[.!?])\s+', para)
                for sent in sentences:
                    if len(sent) > self.chunk_size:
                        # Очень длинное предложение - добавляем как есть
                        if not self.should_filter_chunk(sent, section_title):
                            cleaned_text = self.clean_text(sent)
                            quality_score = self.calculate_quality_score(cleaned_text, section_title)
                            chunks.append({
                                'text': cleaned_text,
                                'section': section_title,
                                'char_start': chunk_start,
                                'char_end': chunk_start + len(sent),
                                'quality_score': quality_score
                            })
                        chunk_start += len(sent) + 1
                    else:
                        if current_length + len(sent) > self.chunk_size:
                            # Сохраняем текущий чанк
                            if current_chunk:
                                chunk_text = ' '.join(current_chunk)
                                if not self.should_filter_chunk(chunk_text, section_title):
                                    chunks.append({
                                        'text': self.clean_text(chunk_text),
                                        'section': section_title,
                                        'char_start': chunk_start,
                                        'char_end': chunk_start + len(chunk_text)
                                    })
                            current_chunk = [sent]
                            current_length = len(sent)
                            chunk_start += len(chunk_text) + 1 if current_chunk else 0
                        else:
                            current_chunk.append(sent)
                            current_length += len(sent) + 1
            
            # Параграф умещается в размер чанка
            elif current_length + para_length > self.chunk_size:
                # Сохраняем текущий чанк
                if current_chunk:
                    chunk_text = ' '.join(current_chunk)
                    if not self.should_filter_chunk(chunk_text, section_title):
                        cleaned_text = self.clean_text(chunk_text)
                        quality_score = self.calculate_quality_score(cleaned_text, section_title)
                        chunks.append({
                            'text': cleaned_text,
                            'section': section_title,
                            'char_start': chunk_start,
                            'char_end': chunk_start + len(chunk_text),
                            'quality_score': quality_score
                        })
                current_chunk = [para]
                current_length = para_length
                chunk_start = start_position + len(' '.join(paragraphs[:paragraphs.index(para)]))
            else:
                current_chunk.append(para)
                current_length += para_length + 1
        
        # Добавляем последний чанк
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            if not self.should_filter_chunk(chunk_text, section_title):
                chunks.append({
                    'text': self.clean_text(chunk_text),
                    'section': section_title,
                    'char_start': chunk_start,
                    'char_end': chunk_start + len(chunk_text)
                })
        
        return chunks
    
    def chunk_text(self, text: str, paper_title: str = "", arxiv_id: str = "") -> List[Dict]:
        """
        Основной метод для создания чанков
        """
        all_chunks = []
        
        # Извлекаем секции
        sections = self.extract_sections(text)
        
        if not sections:
            # Если секции не найдены, обрабатываем как единый текст
            sections = [("Full Text", text, 0, len(text))]
        
        # Обрабатываем каждую секцию
        for section_title, section_content, start_pos, end_pos in sections:
            # Пропускаем пустые секции
            if not section_content.strip():
                continue
            
            # Создаём чанки для секции
            section_chunks = self.create_smart_chunks(
                section_content,
                section_title,
                start_pos
            )
            
            # Добавляем контекст, если нужно
            if self.add_section_context and paper_title:
                for chunk in section_chunks:
                    # Добавляем заголовок статьи и секции в начало чанка
                    context = f"[{paper_title}] Section: {section_title}\n\n"
                    chunk['text'] = context + chunk['text']
                    chunk['has_context'] = True
            
            all_chunks.extend(section_chunks)
        
        # Добавляем метаданные
        for i, chunk in enumerate(all_chunks):
            chunk['chunk_index'] = i
            chunk['total_chunks'] = len(all_chunks)
            if arxiv_id:
                chunk['arxiv_id'] = arxiv_id
        
        logger.info(f"Created {len(all_chunks)} chunks for paper {arxiv_id}")
        return all_chunks


def test_chunker():
    """Тестирование улучшенного чанкера"""
    
    # Пример текста
    sample_text = """
# Introduction

Deep learning has revolutionized many fields of artificial intelligence. 
Recent advances in transformer architectures have led to significant improvements.

The attention mechanism allows models to focus on relevant parts of the input.
This has proven particularly effective for natural language processing tasks.

## Methods

We propose a new architecture based on multi-head attention.
Our model consists of several encoder and decoder layers.

Each layer applies self-attention followed by a feed-forward network.
We use layer normalization and residual connections throughout.

### Training Details

The model was trained on 8 NVIDIA A100 GPUs for 7 days.
We used the AdamW optimizer with a learning rate of 1e-4.

## References

[1] Vaswani et al. Attention is all you need. NeurIPS 2017.
[2] Devlin et al. BERT: Pre-training of deep bidirectional transformers. 2018.
"""
    
    chunker = ImprovedTextChunker(
        chunk_size=500,  # Маленький размер для теста
        chunk_overlap=100,
        min_chunk_size=100
    )
    
    chunks = chunker.chunk_text(
        sample_text,
        paper_title="Test Paper",
        arxiv_id="test.001"
    )
    
    print(f"Created {len(chunks)} chunks:")
    for chunk in chunks:
        print(f"\nChunk {chunk['chunk_index']}:")
        print(f"  Section: {chunk['section']}")
        print(f"  Length: {len(chunk['text'])}")
        print(f"  Preview: {chunk['text'][:100]}...")


if __name__ == "__main__":
    test_chunker()