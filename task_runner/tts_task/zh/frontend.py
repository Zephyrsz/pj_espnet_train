"""Chinese text contract: normalize_text, then phonemes, for training and synthesis.

Readings come from three sources, in this order:

1. pypinyin's phrase dictionary, for characters inside a matched phrase;
2. g2pW, which reads the whole sentence, for other polyphonic characters;
3. pypinyin's single-character dictionary, for everything else.

The public g2pW model follows Taiwanese readings for some characters, so a
g2pW reading is used only when pypinyin also lists it for that character.
Phones keep the initial + tone-bearing final inventory of ESPnet's
pypinyin_g2p_phone. The text handed to ESPnet is already phones (g2p: null).
"""
from collections import Counter
import os
import re
import unicodedata

G2P = 'g2pw_phrases_v1'
NORMALIZER_VERSION = 1
FRONTEND_VERSION = 2
G2PW_VERSION = '0.1.2'
# Decisions made since import, for the frontend report.
STATS = Counter()
_converter = None


def normalize_text(text):
    text = unicodedata.normalize('NFKC', text).strip()
    if re.search(r'[A-Za-z]', text):
        raise ValueError('Unsupported Latin word: supply a reviewed Chinese transcript')
    if re.search(r'\d',text):
        import cn2an
        # cn2an treats every number before 年 as a digit-by-digit year.
        # Short expressions such as 40年 / 40年代 need cardinal readings.
        text = re.sub(r'(?<!\d)(\d{1,3})(?=年)',
                      lambda match: cn2an.an2cn(match.group(1)), text)
        text = cn2an.transform(text, 'an2cn')
    text = text.translate(str.maketrans({',':'，','.':'。','?':'？','!':'！',
                                       ';':'，',':':'，',';':'，','；':'，','：':'，',
                                       '、':'，','…':'，','—':'，','-':'，'}))
    text = re.sub(r'[\s“”‘’"\'《》〈〉（）()【】\[\]]', '',text)
    text = re.sub(r'，+','，',text)
    if not re.search(r'[㐀-鿿]',text):
        raise ValueError('No Chinese characters')
    if re.search(r'[^㐀-鿿，。？！·]',text):
        raise ValueError('Unsupported symbols after Chinese normalization')
    return text


def g2pw_converter():
    """The shared g2pW session. Its model lives outside the recipe."""
    global _converter
    if _converter is None:
        # tts-runner sets both variables for the Mandarin task.
        root = os.environ.get('JP_TTS_ROOT', '/app/jp_tts_tr/task_runner')
        model = os.environ.get('G2PW_MODEL_DIR', os.path.join(root, 'cache/g2pw/G2PWModel'))
        if not os.path.exists(os.path.join(model, 'version')):
            # The library would otherwise download 600 MB into this directory.
            raise FileNotFoundError(f'g2pW model not found at {model}; install it as LIUFEI_PLAN.md describes or set G2PW_MODEL_DIR')
        from g2pw import G2PWConverter
        _converter = G2PWConverter(model_dir=model, style='pinyin', enable_non_tradional_chinese=True)
        # Worker processes are not needed and hang where they are spawned.
        _converter.num_workers = 0
    return _converter


def _is_han(character):
    return '㐀' <= character <= '鿿'


def _dictionary(run):
    """pypinyin readings for a run of Han characters, and which came from a phrase.

    The longest phrase at each position wins. pypinyin's own segmentation is
    not used: it reads 银行行长 as yin2 xing2 xing2 zhang3.
    """
    from pypinyin import Style, pinyin
    from pypinyin.constants import PHRASES_DICT
    readings, phrase = [], []
    start = 0
    while start < len(run):
        for end in range(min(len(run), start+8), start, -1):
            if end == start+1 or run[start:end] in PHRASES_DICT:
                found = [item[0] for item in pinyin(run[start:end], style=Style.TONE3)]
                if len(found) == end-start:
                    readings += found
                    phrase += [end > start+1]*(end-start)
                    start = end
                    break
        else:
            raise ValueError('pypinyin did not return one reading per character')
    return readings, phrase


def syllables_batch(texts, converter=None):
    """Tone-numbered pinyin for each character; a run of punctuation is one item."""
    from pypinyin import Style, pinyin
    texts = [normalize_text(text) for text in texts]
    contextual = (converter or g2pw_converter())(texts) if texts else []
    results = []
    for text, predicted in zip(texts, contextual):
        if len(predicted) != len(text):
            raise ValueError('g2pW changed the sentence length')
        sentence = []
        for run in re.finditer(r'[\u3400-\u9fff]+|[^\u3400-\u9fff]+', text):
            if not _is_han(run.group()[0]):
                # As pypinyin does, which gives repeated marks their own symbol.
                sentence.append(run.group())
                continue
            base, phrase = _dictionary(run.group())
            for offset, character in enumerate(run.group()):
                # g2pW marks the neutral tone with 5; pypinyin omits the digit.
                reading = (predicted[run.start()+offset] or '').rstrip('5')
                if phrase[offset]:
                    STATS['phrase dictionary'] += 1
                elif not reading or reading == base[offset]:
                    STATS['agreed'] += 1
                elif reading in pinyin(character, style=Style.TONE3, heteronym=True)[0]:
                    STATS['g2pW'] += 1
                    base[offset] = reading
                else:
                    STATS['g2pW reading unknown to pypinyin'] += 1
            sentence += base
        results.append(sentence)
    return results


def _split(syllable):
    """Initial and final of one syllable, as in ESPnet's pypinyin_g2p_phone."""
    from pypinyin.style._utils import get_finals, get_initials
    final = (get_finals(syllable[:-1], strict=True)+syllable[-1] if syllable[-1].isdigit()
             else get_finals(syllable, strict=True) if syllable[-1].isalnum() else syllable)
    return [p for p in (get_initials(syllable, strict=True), final) if p and not p.isdigit()]


def phonemes_batch(texts, converter=None):
    return [[phone for syllable in sentence for phone in _split(syllable)]
            for sentence in syllables_batch(texts, converter)]


def phonemes(text, converter=None):
    return phonemes_batch([text], converter)[0]


def phoneme_text(text, converter=None):
    """The string to pass to Text2Speech for a model trained by this recipe."""
    return ' '.join(phonemes(text, converter))
