"""Configuration parsing (same ``key = value`` format as the SSAF release)."""


def parse_conf(conf_path):
    """Read a ``.conf`` file into a dict.

    * ``#`` starts a comment, ``[section]`` lines are ignored;
    * comma separated values become lists;
    * ``True``/``T`` and ``False``/``F`` become booleans;
    * everything else stays a string, so callers cast with ``int()``/``float()``.
    """
    conf = {}
    with open(conf_path, 'r', encoding='utf-8') as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line[0] in '#[':
                continue
            line = line.split('#')[0].strip()
            if not line or '=' not in line:
                continue
            key, value = line.split('=', 1)
            value = value.strip()
            if ',' in value:
                value = [item.strip() for item in value.split(',') if item.strip()]
            elif value in ('True', 'T'):
                value = True
            elif value in ('False', 'F'):
                value = False
            conf[key.strip()] = value
    return conf
