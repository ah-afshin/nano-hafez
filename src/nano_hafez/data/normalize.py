import re
import unicodedata


def normalize_text(
            text: str,
            config: dict,
    ) -> str:
    """
    this function operates on an individual verse text.
    """

    text = unicodedata.normalize(config['unicode_form'], text)
    # char_map = str.maketrans(config['character_mapping'])
    char_map = {ord(k): v for k, v in config['character_mapping'].items()}
    text = text.translate(char_map)

    norm_chars = []
    for char in text:
        if char in config['remove_characters']:
            continue

        category = unicodedata.category(char)
        if any(category.startswith(i) for i in config['remove_categories']):
            continue

        if category.startswith("P"):
            if config['punctuation'] == 'replace_with_space':
                norm_chars.append(" ")
                continue
            elif config['punctuation'] == 'remove':
                continue
            elif config['punctuation'] == 'preserve':
                norm_chars.append(char)
                continue
            else:
                raise ValueError(f'undefind value for punctuation action: {config["punctuation"]}')

        norm_chars.append(char)
    text = "".join(norm_chars)
    
    if config['line_breaks'] == 'replace_with_space':
        text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    elif config["line_breaks"] == 'remove':
        text = text.replace("\r\n", "").replace("\r", "").replace("\n", "")
    elif config['line_breaks'] == 'preserve':
        pass
    else:
        raise ValueError(f'undefind value for line breaks action: {config["line_breaks"]}')
    
    if config['nobreak_space'] == 'replace_with_space':
        text = text = text.replace("\u00a0", " ")
    elif config["nobreak_space"] == 'remove':
        text = text.replace("\u00a0", "")
    elif config['nobreak_space'] == 'preserve':
        pass
    else:
        raise ValueError(f'undefind value for no-break space action: {config["nobreak_space"]}')

    if config['zero_width_nonjoiner'] == 'replace_with_space':
        text = text = text.replace("\u200C", " ")
    elif config["zero_width_nonjoiner"] == 'remove':
        text = text.replace("\u200C", "")
    elif config['zero_width_nonjoiner'] == 'preserve':
        pass
    else:
        raise ValueError(f'undefind value for zero-width non-joiner action: {config["zero_width_nonjoiner"]}')

    
    # text = re.sub(r"\s+", " ", text).strip()
    if config["whitespace"]["collapse_consecutive"]:
        text = re.sub(r"[^\S\r\n\u00a0]+", " ", text)
    if config["whitespace"]["strip"]:
        text = text.strip(" \t\f\v")
    
    return text

def normalize_verses(verses, config):
    normalized = []
    for verse in verses:
        normalized.append(normalize_text(verse['Text'], config))
    return "\n".join(normalized)
