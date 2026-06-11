from pathlib import Path


class ConfigDict(dict):
    """Dictionary with dot-style access for nested config values."""

    def __init__(self, data):
        super().__init__()
        for key, value in data.items():
            self[key] = self._wrap(value)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"Config has no field: {name}") from exc

    def __setattr__(self, name, value):
        self[name] = self._wrap(value)

    @classmethod
    def _wrap(cls, value):
        if isinstance(value, dict):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(item) for item in value]
        return value


def load_config(config_path):
    """Load a YAML config file.

    Args:
        config_path: path to a YAML file, such as configs/config.yaml.

    Returns:
        ConfigDict object. It behaves like a dict and also supports dot access.
    """
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "Please check the path, for example: --config configs/config.yaml"
        )

    with config_path.open("r", encoding="utf-8") as file:
        text = file.read()

    try:
        import yaml

        config = yaml.safe_load(text)
    except ImportError:
        # Fallback for simple project configs when PyYAML is unavailable.
        # PyYAML is still the preferred parser and is listed in requirements.txt.
        config = _simple_yaml_load(text)

    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {config_path}")

    return ConfigDict(config)


def to_plain_dict(value):
    """Convert ConfigDict/list trees to plain Python containers."""
    if isinstance(value, dict):
        return {key: to_plain_dict(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_plain_dict(item) for item in value]
    return value


def _simple_yaml_load(text):
    """Parse a small subset of YAML used by configs/config.yaml.

    This fallback supports nested dictionaries with two-space indentation and
    scalar values. It is intentionally small; install PyYAML for full YAML.
    """
    root = {}
    stack = [(-1, root)]

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if ":" not in line:
            raise ValueError(f"Unsupported YAML line without ':': {raw_line}")

        indent = len(line) - len(line.lstrip(" "))
        key, value = line.strip().split(":", 1)
        key = key.strip()
        value = value.strip()

        while stack and indent <= stack[-1][0]:
            stack.pop()

        parent = stack[-1][1]
        if value == "":
            node = {}
            parent[key] = node
            stack.append((indent, node))
        else:
            parent[key] = _parse_scalar(value)

    return root


def _parse_scalar(value):
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none"}:
        return None

    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]

    try:
        return int(value)
    except ValueError:
        pass

    try:
        return float(value)
    except ValueError:
        return value
