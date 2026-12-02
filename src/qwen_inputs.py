"""Formatos de entrada Qwen: documento y descripciones de categorías."""

from src.data_split import LABELS

DESCRIPTIONS = dict(zip(LABELS, [
    'Artificial intelligence: reasoning and planning',
    'Language: natural language processing',
    'Cryptography and security',
    'Vision: visual recognition',
    'Computers and society: ethics and policy',
    'Distributed and parallel computing',
    'Graphics: rendering and animation',
    'Human-computer interaction: interfaces',
    'Information retrieval: search and indexing',
    'Information theory: coding and communication',
    'Machine learning: learning algorithms',
    'Multiagent systems: interacting agents',
    'Multimedia: multimodal content',
    'Neural and evolutionary computing',
    'Robotics: autonomous machines',
    'Social and information networks',
    'Systems and control: dynamical systems',
    'Image and video processing',
    'Signal processing: estimation and filtering',
    'Systems and control: dynamical systems',
    'Information theory: coding and communication',
    'Optimization and control',
    'Statistics theory: mathematical foundations',
    'Chemical physics: molecules and materials',
    'Applied statistics: data applications',
    'Statistical methodology: inference methods',
    'Statistical machine learning',
    'Statistics theory: mathematical foundations',
]))

INSTRUCTION = ('Task: classify the paper into all relevant arXiv categories. '
               'Several categories may apply. Category guide:\n' +
               '\n'.join(f'{key}: {value}' for key, value in DESCRIPTIONS.items()) +
               '\n\nPaper:\n')

FOOTER = '\n\nClassification:'

def encode_texts(tokenizer, texts, config):
    # El artículo conserva EXACTAMENTE los mismos IDs truncados a 512 que el control.
    encoded = tokenizer(texts, truncation=True, max_length=config['article_max_length'],
                        padding=False, return_attention_mask=True)
    if config['input_format'] == 'plain_title_abstract':
        return encoded
    assert config['input_format'] == 'category_guide_v1'
    prefix = tokenizer.encode(INSTRUCTION, add_special_tokens=False)
    suffix = tokenizer.encode(FOOTER, add_special_tokens=False)
    ids = [prefix + article + suffix for article in encoded['input_ids']]
    assert max(map(len, ids)) <= config['max_length'], 'El prompt excede el límite: no truncar el marcador'
    return {'input_ids': ids, 'attention_mask': [[1] * len(row) for row in ids]}
