"""Chinese text contract. Use normalize_text before training and synthesis."""
import re
import unicodedata

G2P = 'pypinyin_g2p_phone'
NORMALIZER_VERSION = 1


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
    if not re.search(r'[\u3400-\u9fff]',text):
        raise ValueError('No Chinese characters')
    if re.search(r'[^\u3400-\u9fff，。？！·]',text):
        raise ValueError('Unsupported symbols after Chinese normalization')
    return text


def phonemes(text):
    from espnet2.text.phoneme_tokenizer import PhonemeTokenizer
    return PhonemeTokenizer(g2p_type=G2P).text2tokens(normalize_text(text))
