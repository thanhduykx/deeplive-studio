import json
import re
from pathlib import Path
from string import Formatter


class LanguageManager:
    def __init__(self, default_language="en"):
        self.current_language = "en"
        self.translations = {}
        self._templates = []
        self.load_language(default_language)

    def load_language(self, language_code) -> bool:
        """Load a locale atomically, retaining the previous one on failure."""
        if language_code == "en":
            self.current_language = "en"
            self.translations = {}
            self._templates = []
            return True
        if not isinstance(language_code, str) or not re.fullmatch(r"[a-z]{2}(?:-[a-z]{2})?", language_code):
            return False
        try:
            file_path = Path(__file__).parent.parent / f"locales/{language_code}.json"
            with open(file_path, "r", encoding="utf-8") as file:
                translations = json.load(file)
            if not isinstance(translations, dict) or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in translations.items()
            ):
                return False
            templates = []
            for key, translation in translations.items():
                if "{" not in key:
                    continue
                fields = []
                parts = []
                for literal, field, _, _ in Formatter().parse(key):
                    parts.append(re.escape(literal))
                    if field is not None:
                        fields.append(field)
                        parts.append("(.*?)")
                if fields:
                    templates.append((re.compile("".join(parts), re.DOTALL), fields, translation))
            self.translations = translations
            self._templates = templates
            self.current_language = language_code
            return True
        except (OSError, ValueError):
            print(f"Could not load language: {language_code}")
            return False

    def _(self, key, default=None) -> str:
        """Translate labels or status messages containing runtime values."""
        if key in self.translations:
            return self.translations[key]
        for pattern, fields, translation in self._templates:
            match = pattern.fullmatch(key)
            if match:
                try:
                    return translation.format_map(dict(zip(fields, match.groups())))
                except (KeyError, ValueError):
                    break
        return key if default is None else default
