"""CLI-пайплайн наполнения `cards_catalog` (DINOv2-base + pgvector) и оценки Top-1 / Top-3."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psycopg
from dotenv import load_dotenv
from PIL import Image, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.catalog import (  # noqa: E402
    CatalogCardRecord,
    count_catalog_cards,
    fetch_existing_external_ids,
    register_pgvector,
    search_similar_cards,
    upsert_cards_batch,
)
from backend.app.db import get_db_connection, load_database_settings  # noqa: E402
from backend.app.embeddings import DINOV2_BASE_DIM, DINOv2Embedder  # noqa: E402

DEFAULT_TCGDEX_DIR = REPO_ROOT / "data" / "raw" / "tcgdex-cards-database" / "data"
DEFAULT_IMAGES_DIR = REPO_ROOT / "data" / "raw" / "cards-images"
DEFAULT_API_CACHE_DIR = REPO_ROOT / "data" / "raw" / "tcgdex-api-cache"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "processed" / "cards_catalog_manifest.json"
TCGDEX_API_BASE = "https://api.tcgdex.net/v2"
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")

# Явные соответствия папок cards-images к set_code в tcgdex-cards-database
SET_DIR_ALIASES: dict[str, str] = {
    "black-white-promos": "bwp",
    "diamond-pearl-promos": "dpp",
    "heartgold-soulsilver-promos": "hgssp",
    "mega-evolution-promos": "mep",
    "scarlet-violet-promos": "svp",
    "sun-moon-promos": "smp",
    "sword-shield-promos": "swshp",
    "xy-promos": "xyp",
    "expedition": "ecard1",
    "champions-path": "swsh3.5",
    "pokemon-go": "swsh10.5",
    "rumble": "ru1",
    "pokemon-futsal-promos-2020": "fut2020",
    "mcdonalds-collection-2011": "2011bw",
    "mcdonalds-collection-2012": "2012bw",
    "mcdonalds-collection-2016": "2016xy",
    "mcdonalds-collection-2019": "2019sm",
    "mcdonalds-collection-2021": "2021swsh",
    "mcdonalds-collection-2022": "2022swsh",
    "mcdonalds-match-battle-2023": "2023sv",
    "black-white-trainer-kit-excadrill": "tk-bw-e",
    "black-white-trainer-kit-zoroark": "tk-bw-z",
    "diamond-pearl-trainer-kit-lucario": "tk-dp-l",
    "diamond-pearl-trainer-kit-manaphy": "tk-dp-m",
    "ex-trainer-kit-minun": "tk-ex-m",
    "ex-trainer-kit-plusle": "tk-ex-p",
    "sun-moon-trainer-kit-alolan-raichu": "tk-sm-r",
    "sun-moon-trainer-kit-lycanroc": "tk-sm-l",
}

# Подсеты tcgdex, чьи сканы лежат в общей папке родительского сета в cards-images
SUBSET_DIR_ALIASES: dict[str, str] = {
    "swsh4.5sv": "shining-fates",
    "swsh9tg": "brilliant-stars",
    "swsh10tg": "astral-radiance",
    "swsh11tg": "lost-origin",
    "swsh12tg": "silver-tempest",
    "swsh12.5gg": "crown-zenith",
    "cel25cc": "celebrations",
    "exu": "unseen-forces",
    "miscp": "miscellaneous",
}


@dataclass(frozen=True)
class ParsedSet:
    """Метаданные сета из локального tcgdex-cards-database."""

    set_code: str
    set_name: str
    stem: str
    serie_name: str
    official_count: int
    tcg_online: str | None
    official_abbr: str | None
    ts_path: Path
    cards_dir: Path


@dataclass(frozen=True)
class ParsedCard:
    """Метаданные карты из локального tcgdex-cards-database или TCGdex API."""

    external_id: str
    local_id: str
    name: str
    set_code: str
    set_name: str
    card_number: str
    language: str
    rarity: str | None
    is_holo: bool
    image_path: Path | None = None
    reference_url: str | None = None


@dataclass(frozen=True)
class VerificationMetrics:
    """Итоги проверки точности поиска (Top-1 / Top-3) на аугментированных фото."""

    sample_size: int
    top1_hits: int
    top3_hits: int
    top1_accuracy: float
    top3_accuracy: float
    mean_confidence: float
    mean_query_ms: float


def slugify(value: str) -> str:
    """Нормализует строку в ASCII-slug для сопоставления имен сетов и карт."""
    ascii_like = value.replace("é", "e").replace("É", "E").replace("’", "'").replace("'", "")
    return re.sub(r"[^a-z0-9]+", "-", ascii_like.lower()).strip("-")


def strip_ts_comments(text: str) -> str:
    """Удаляет `//` и `/* ... */` комментарии из TypeScript, не трогая строковые литералы."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str: str | None = None
    escaped = False

    while i < n:
        ch = text[i]
        if in_str is not None:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            i += 1
            continue

        if ch in ('"', "'", "`"):
            in_str = ch
            out.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] not in ("\n", "\r"):
                i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _extract_ts_block(text: str, key: str) -> str | None:
    match = re.search(rf"(?:^|[\s,{{]){re.escape(key)}\s*:\s*\{{", text)
    if not match:
        return None
    start = match.end() - 1
    depth = 0
    in_str: str | None = None
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escaped:
            escaped = False
            continue
        if in_str is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'", "`"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def _extract_ts_string(text: str, key: str) -> str | None:
    pattern = rf"(?:^|[\s,{{]){re.escape(key)}\s*:\s*([\"'])((?:\\.|(?!\1).)*)\1"
    match = re.search(pattern, text, flags=re.S)
    if not match:
        return None
    raw = match.group(2)
    return raw.replace("\\'", "'").replace('\\"', '"').strip()


def _extract_ts_int(text: str, key: str) -> int | None:
    match = re.search(rf"(?:^|[\s,{{]){re.escape(key)}\s*:\s*(\d+)", text)
    return int(match.group(1)) if match else None


def _extract_localized_name(
    text: str,
    preferred_lang: str = "en",
    fallback: str | None = None,
) -> tuple[str | None, str]:
    block = _extract_ts_block(text, "name")
    if block:
        lang_order = [preferred_lang, "en", "fr", "ja", "es", "de", "it", "pt"]
        seen: set[str] = set()
        for lang in lang_order:
            if lang in seen:
                continue
            seen.add(lang)
            val = _extract_ts_string(block, lang)
            if val:
                return val, lang
    direct = _extract_ts_string(text, "name")
    if direct:
        return direct, preferred_lang
    return fallback, preferred_lang


def _detect_is_holo(cleaned_ts: str, rarity: str | None) -> bool:
    if re.search(r"\bholo\s*:\s*true\b", cleaned_ts):
        return True
    if re.search(r'\btype\s*:\s*["\']holo["\']', cleaned_ts):
        return True
    if rarity and any(
        token in rarity.lower()
        for token in (
            "holo",
            "illustration",
            "ultra",
            "hyper",
            "secret",
            "amazing",
            "radiant",
            "shiny",
            "ace spec",
            "double rare",
            "triple rare",
            "legend",
            "prime",
            "shining",
        )
    ):
        return True
    return False


def parse_tcgdex_set(ts_path: Path, language: str = "en") -> ParsedSet:
    """Парсит файл сета `<Serie>/<Set>.ts` из локального tcgdex-cards-database."""
    raw = ts_path.read_text(encoding="utf-8", errors="replace")
    cleaned = strip_ts_comments(raw)

    set_code = _extract_ts_string(cleaned, "id") or slugify(ts_path.stem)
    set_name, _ = _extract_localized_name(cleaned, preferred_lang=language, fallback=ts_path.stem)
    tcg_online = _extract_ts_string(cleaned, "tcgOnline")

    abbr_block = _extract_ts_block(cleaned, "abbreviations")
    official_abbr = _extract_ts_string(abbr_block, "official") if abbr_block else None

    count_block = _extract_ts_block(cleaned, "cardCount")
    official_count = _extract_ts_int(count_block, "official") if count_block else None

    return ParsedSet(
        set_code=set_code,
        set_name=set_name or ts_path.stem,
        stem=ts_path.stem,
        serie_name=ts_path.parent.name,
        official_count=official_count or 0,
        tcg_online=tcg_online,
        official_abbr=official_abbr,
        ts_path=ts_path,
        cards_dir=ts_path.parent / ts_path.stem,
    )


def format_card_number(local_id: str, official_count: int) -> str:
    """Форматирует номер карты (`4/102`, `001/165` или `SWSH001` для промо без count)."""
    if official_count > 0:
        return f"{local_id}/{official_count}"
    return local_id


def parse_tcgdex_card(
    card_path: Path,
    parsed_set: ParsedSet,
    language: str = "en",
) -> ParsedCard | None:
    """Парсит один файл карты `<Serie>/<Set>/<localId>.ts`."""
    raw = card_path.read_text(encoding="utf-8", errors="replace")
    cleaned = strip_ts_comments(raw)

    local_id = card_path.stem
    name, detected_lang = _extract_localized_name(cleaned, preferred_lang=language)
    if not name:
        return None

    rarity = _extract_ts_string(cleaned, "rarity")
    is_holo = _detect_is_holo(cleaned, rarity)
    external_id = f"{parsed_set.set_code}-{local_id}"

    return ParsedCard(
        external_id=external_id,
        local_id=local_id,
        name=name,
        set_code=parsed_set.set_code,
        set_name=parsed_set.set_name,
        card_number=format_card_number(local_id, parsed_set.official_count),
        language=detected_lang,
        rarity=rarity,
        is_holo=is_holo,
    )


def discover_local_sets(tcgdex_dir: Path, language: str = "en") -> list[ParsedSet]:
    """Находит и парсит все сеты в `data/raw/tcgdex-cards-database/data/`."""
    if not tcgdex_dir.is_dir():
        return []
    parsed: list[ParsedSet] = []
    for serie_dir in sorted(p for p in tcgdex_dir.iterdir() if p.is_dir()):
        for ts_file in sorted(serie_dir.glob("*.ts")):
            parsed.append(parse_tcgdex_set(ts_file, language=language))
    return parsed


def _canonical_number_keys(token: str) -> set[str]:
    cleaned = token.strip().lower()
    if not cleaned:
        return set()
    keys = {cleaned}
    match = re.fullmatch(r"([a-z]*?)0*(\d+)([a-z]*)", cleaned)
    if match:
        prefix, digits, suffix = match.groups()
        keys.add(f"{prefix}{digits}{suffix}")
        keys.add(f"{prefix}{digits.zfill(3)}{suffix}")
    return keys


def _extract_image_number_tokens(filename_stem: str) -> list[str]:
    stem = filename_stem.strip()
    tokens: list[str] = []

    # Pattern 1: sv3-5_en_001_std / me2-5_en_001_std / sv1_en_001-1 / sv2_en_001 / svbsp_en_005
    m_std = re.search(
        r"_[a-z]{2}_([A-Za-z0-9]+)(?:-\d+)?(?:_(?:std|alt|hi))?$",
        stem,
        flags=re.I,
    )
    if m_std:
        tokens.append(m_std.group(1))

    # Pattern 2: SVP_209_R_EN
    m_svp = re.search(r"_([A-Za-z0-9]+)_[A-Z]_[A-Z]{2}$", stem)
    if m_svp:
        tokens.append(m_svp.group(1))

    # Pattern 3: en_US-SWSH10-001-beedrill_v / en_US-SWSH10-TG026-melony / en_US-Promo_BW-BW01-snivy
    m_enus = re.match(r"^[a-z]{2}_[A-Z]{2}-[^-]+-([A-Za-z0-9]+)-", stem)
    if m_enus:
        tokens.append(m_enus.group(1))

    # Pattern 4: clc_en_001-charmander
    m_clc = re.match(r"^clc_[a-z]{2}_([A-Za-z0-9]+)-", stem, flags=re.I)
    if m_clc:
        tokens.append(m_clc.group(1))

    # Pattern 5: p01-box-topper-alakazam / h01-ampharos-expedition / 30th-Anniversary-Card-List-10
    m_box = re.match(r"^p(\d+)-", stem, flags=re.I)
    if m_box:
        tokens.append(m_box.group(1))

    m_holo = re.match(r"^(h\d+)-", stem, flags=re.I)
    if m_holo:
        tokens.append(m_holo.group(1))

    m_30th = re.match(r"^30th-Anniversary-Card-List-(\d+)-", stem, flags=re.I)
    if m_30th:
        tokens.append(m_30th.group(1))

    # Pattern 6: 30C+victini+013 / 30c+70+espeon
    if "+" in stem:
        for part in stem.split("+"):
            if re.fullmatch(r"[A-Za-z]{0,4}\d+[A-Za-z]{0,2}", part):
                tokens.append(part)

    # Pattern 7: abra-base-set-bs-43 / arceus-darkness-arceus-ar-ar1 / unown-unseen-forces-uf-a
    if (
        "-" in stem
        and not m_std
        and not m_enus
        and not m_clc
        and not m_box
        and not m_holo
        and not m_30th
    ):
        last_part = stem.rsplit("-", 1)[-1]
        if re.search(r"\d", last_part) or (len(last_part) == 1 and last_part.isalpha()):
            tokens.append(last_part)

    return tokens


def index_local_image_sets(
    images_dir: Path,
    parsed_sets: list[ParsedSet],
) -> dict[str, Path]:
    """Сопоставляет `set_code` с директориями сканов в `data/raw/cards-images/`."""
    if not images_dir.is_dir():
        return {}

    image_dirs = sorted({p.parent for p in images_dir.rglob("*") if p.is_file()})
    by_slug: dict[str, list[ParsedSet]] = {}
    by_code: dict[str, ParsedSet] = {}

    for pset in parsed_sets:
        by_code[pset.set_code.lower()] = pset
        for candidate in (pset.set_name, pset.stem, pset.set_code):
            key = slugify(candidate)
            if key:
                by_slug.setdefault(key, []).append(pset)

    matched: dict[str, Path] = {}
    dir_by_slug: dict[str, Path] = {}
    for img_dir in image_dirs:
        dir_slug = slugify(img_dir.name)
        if dir_slug:
            dir_by_slug.setdefault(dir_slug, img_dir)
        alias_code = SET_DIR_ALIASES.get(dir_slug)
        if alias_code and alias_code.lower() in by_code:
            matched.setdefault(by_code[alias_code.lower()].set_code, img_dir)
            continue

        candidates = by_slug.get(dir_slug, [])
        if len(candidates) == 1:
            matched.setdefault(candidates[0].set_code, img_dir)
        elif len(candidates) > 1:
            # Предпочитаем не-французский сет с самым большим числом карт
            preferred = sorted(
                candidates,
                key=lambda s: (s.set_code.endswith("-fr"), -s.official_count),
            )[0]
            matched.setdefault(preferred.set_code, img_dir)

    for subset_code, folder_slug in SUBSET_DIR_ALIASES.items():
        pset_opt = by_code.get(subset_code.lower())
        target_dir = dir_by_slug.get(folder_slug)
        if pset_opt is not None and target_dir is not None:
            matched.setdefault(pset_opt.set_code, target_dir)
    return matched


def build_image_lookup_for_dir(image_dir: Path) -> tuple[dict[str, Path], dict[str, list[Path]]]:
    """Индексирует изображения одной директории сета по номеру карты и имени файла."""
    by_number_key: dict[str, Path] = {}
    all_files: list[Path] = []
    by_slug_name: dict[str, list[Path]] = {}

    for path in sorted(image_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        all_files.append(path)
        for token in _extract_image_number_tokens(path.stem):
            for key in _canonical_number_keys(token):
                by_number_key.setdefault(key, path)
        by_slug_name.setdefault(slugify(path.stem), []).append(path)

    return by_number_key, by_slug_name


def match_card_image(
    card: ParsedCard,
    by_number_key: dict[str, Path],
    all_image_files: list[Path] | None = None,
) -> Path | None:
    """Находит локальный скан карты по `local_id`, а при отсутствии номера — по имени карты."""
    for key in _canonical_number_keys(card.local_id):
        found = by_number_key.get(key)
        if found is not None:
            return found

    if all_image_files:
        name_slug = slugify(card.name)
        if name_slug:
            name_matches = [p for p in all_image_files if name_slug in slugify(p.stem)]
            if len(name_matches) == 1:
                return name_matches[0]
    return None


def _relative_reference_url(image_path: Path) -> str:
    try:
        return image_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return image_path.as_posix()


def fetch_tcgdex_api_card(
    external_id: str,
    language: str = "en",
    cache_dir: Path = DEFAULT_API_CACHE_DIR,
    client: httpx.Client | None = None,
) -> tuple[ParsedCard, Path] | None:
    """Опциональный фоллбек/источник: загружает карту и скан через TCGdex REST API."""
    own_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        resp = http.get(f"{TCGDEX_API_BASE}/{language}/cards/{external_id}")
        if resp.status_code != 200:
            return None
        data: dict[str, Any] = resp.json()
        image_base = data.get("image")
        if not image_base:
            return None

        set_info = data.get("set") or {}
        set_code = str(set_info.get("id") or external_id.split("-")[0])
        set_name = str(set_info.get("name") or set_code)
        local_id = str(data.get("localId") or external_id.split("-", 1)[-1])
        official_count = int((set_info.get("cardCount") or {}).get("official") or 0)
        rarity = data.get("rarity")
        variants = data.get("variants") or {}
        is_holo = bool(variants.get("holo")) if isinstance(variants, dict) else False

        high_url = f"{image_base}/high.webp"
        img_resp = http.get(high_url)
        if img_resp.status_code != 200:
            high_url = f"{image_base}/low.webp"
            img_resp = http.get(high_url)
            if img_resp.status_code != 200:
                return None

        local_file = cache_dir / set_code / f"{local_id}.webp"
        local_file.parent.mkdir(parents=True, exist_ok=True)
        local_file.write_bytes(img_resp.content)

        card = ParsedCard(
            external_id=str(data.get("id") or external_id),
            local_id=local_id,
            name=str(data.get("name") or local_id),
            set_code=set_code,
            set_name=set_name,
            card_number=format_card_number(local_id, official_count),
            language=language,
            rarity=str(rarity) if rarity is not None else None,
            is_holo=is_holo,
            image_path=local_file,
            reference_url=high_url,
        )
        return card, local_file
    finally:
        if own_client:
            http.close()


def fetch_tcgdex_api_sets(
    set_codes: list[str] | None,
    language: str = "en",
    limit: int | None = None,
    cache_dir: Path = DEFAULT_API_CACHE_DIR,
) -> list[ParsedCard]:
    """Загружает карты напрямую из TCGdex REST API (режим `--source api`)."""
    cards: list[ParsedCard] = []
    with httpx.Client(timeout=15.0) as http:
        target_sets = set_codes
        if not target_sets:
            resp = http.get(f"{TCGDEX_API_BASE}/{language}/sets")
            resp.raise_for_status()
            target_sets = [str(item["id"]) for item in resp.json() if "id" in item]

        for set_code in target_sets:
            set_resp = http.get(f"{TCGDEX_API_BASE}/{language}/sets/{set_code}")
            if set_resp.status_code != 200:
                continue
            set_data = set_resp.json()
            for item in set_data.get("cards", []):
                card_id = str(item.get("id", ""))
                if not card_id:
                    continue
                fetched = fetch_tcgdex_api_card(
                    card_id,
                    language=language,
                    cache_dir=cache_dir,
                    client=http,
                )
                if fetched is not None:
                    cards.append(fetched[0])
                    if limit is not None and len(cards) >= limit:
                        return cards
    return cards


def collect_local_catalog_cards(
    tcgdex_dir: Path = DEFAULT_TCGDEX_DIR,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    language: str = "en",
    set_filter: set[str] | None = None,
    limit: int | None = None,
    api_fallback: bool = False,
    api_cache_dir: Path = DEFAULT_API_CACHE_DIR,
) -> tuple[list[ParsedCard], dict[str, Any]]:
    """Собирает локальный каталог карт и сопоставляет им сканы из `cards-images`."""
    parsed_sets = discover_local_sets(tcgdex_dir, language=language)
    if set_filter:
        lowered = {s.lower() for s in set_filter}
        parsed_sets = [s for s in parsed_sets if s.set_code.lower() in lowered]

    set_image_dirs = index_local_image_sets(images_dir, parsed_sets)

    matched_cards: list[ParsedCard] = []
    total_cards_scanned = 0
    sets_without_images: list[str] = []
    unmatched_sample: list[str] = []

    http_client: httpx.Client | None = httpx.Client(timeout=15.0) if api_fallback else None
    try:
        for pset in parsed_sets:
            if not pset.cards_dir.is_dir():
                continue

            img_dir = set_image_dirs.get(pset.set_code)
            if img_dir is None:
                sets_without_images.append(pset.set_code)
                if not api_fallback:
                    continue
                by_number_key: dict[str, Path] = {}
                all_files: list[Path] = []
            else:
                by_number_key, _ = build_image_lookup_for_dir(img_dir)
                all_files = sorted(
                    p
                    for p in img_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                )

            for card_ts in sorted(pset.cards_dir.glob("*.ts")):
                parsed_card = parse_tcgdex_card(card_ts, pset, language=language)
                if parsed_card is None:
                    continue
                total_cards_scanned += 1

                img_path = match_card_image(parsed_card, by_number_key, all_files)
                ref_url: str | None = _relative_reference_url(img_path) if img_path else None

                if img_path is None and api_fallback and http_client is not None:
                    fetched = fetch_tcgdex_api_card(
                        parsed_card.external_id,
                        language=language,
                        cache_dir=api_cache_dir,
                        client=http_client,
                    )
                    if fetched is not None:
                        parsed_card, img_path = fetched
                        ref_url = parsed_card.reference_url

                if img_path is None or ref_url is None:
                    if len(unmatched_sample) < 200:
                        unmatched_sample.append(parsed_card.external_id)
                    continue

                matched_cards.append(
                    ParsedCard(
                        external_id=parsed_card.external_id,
                        local_id=parsed_card.local_id,
                        name=parsed_card.name,
                        set_code=parsed_card.set_code,
                        set_name=parsed_card.set_name,
                        card_number=parsed_card.card_number,
                        language=parsed_card.language,
                        rarity=parsed_card.rarity,
                        is_holo=parsed_card.is_holo,
                        image_path=img_path,
                        reference_url=ref_url,
                    )
                )

                if limit is not None and len(matched_cards) >= limit:
                    report = {
                        "sets_considered": len(parsed_sets),
                        "sets_with_images": len(set_image_dirs),
                        "sets_without_images_sample": sets_without_images[:50],
                        "cards_scanned": total_cards_scanned,
                        "cards_matched": len(matched_cards),
                        "unmatched_sample": unmatched_sample,
                        "limit_reached": True,
                    }
                    return matched_cards, report
    finally:
        if http_client is not None:
            http_client.close()

    report = {
        "sets_considered": len(parsed_sets),
        "sets_with_images": len(set_image_dirs),
        "sets_without_images_sample": sets_without_images[:50],
        "cards_scanned": total_cards_scanned,
        "cards_matched": len(matched_cards),
        "unmatched_sample": unmatched_sample,
        "limit_reached": False,
    }
    return matched_cards, report


def augment_card_image(image: Image.Image, rng: random.Random) -> Image.Image:
    """Синтетически аугментирует скан карты (поворот, кроп, свет, легкое сжатие)."""
    rgb = image.convert("RGB")
    w, h = rgb.size

    # Небольшой поворот на темном фоне (имитация съемки под углом)
    angle = rng.uniform(-7.0, 7.0)
    augmented = rgb.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=(18, 18, 22),
    )

    # Небольшой кроп краев (2%..6%)
    crop_frac = rng.uniform(0.02, 0.06)
    dx = int(w * crop_frac)
    dy = int(h * crop_frac)
    if w - 2 * dx > 32 and h - 2 * dy > 32:
        augmented = augmented.crop((dx, dy, w - dx, h - dy))

    # Сдвиг яркости и контраста
    augmented = ImageEnhance.Brightness(augmented).enhance(rng.uniform(0.84, 1.16))
    augmented = ImageEnhance.Contrast(augmented).enhance(rng.uniform(0.88, 1.14))

    # Легкое размытие и JPEG-пережатие как со смартфона
    if rng.random() < 0.5:
        augmented = augmented.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.6)))
    buf = BytesIO()
    augmented.save(buf, format="JPEG", quality=rng.randint(72, 92))
    buf.seek(0)
    with Image.open(buf) as reopened:
        return reopened.convert("RGB")


def embed_cards_resilient(
    embedder: DINOv2Embedder,
    cards: Sequence[ParsedCard],
    batch_size: int | None = None,
) -> tuple[list[ParsedCard], np.ndarray, list[tuple[str, str]]]:
    """Извлекает эмбеддинги для батча карт, безопасно пропуская битые изображения."""
    if not cards:
        return [], np.empty((0, DINOV2_BASE_DIM), dtype=np.float32), []

    img_paths: list[Path] = []
    for card in cards:
        if card.image_path is None:
            raise RuntimeError("Обнаружена запись без локального пути изображения.")
        img_paths.append(card.image_path)

    try:
        vectors = embedder.embed_images(img_paths, batch_size=batch_size)
        return list(cards), vectors, []
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as batch_exc:
        # Не глотаем ошибки размерности модели, проверяем декодирование файлов по одному
        valid_cards: list[ParsedCard] = []
        valid_images: list[Image.Image] = []
        skipped: list[tuple[str, str]] = []
        for card, img_path in zip(cards, img_paths, strict=True):
            try:
                with Image.open(img_path) as img:
                    img.load()
                    valid_images.append(img.convert("RGB"))
                valid_cards.append(card)
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as img_exc:
                skipped.append((card.external_id, f"{img_path}: {img_exc}"))

        if not skipped:
            # Все файлы открылись корректно — ошибка не в битом файле (напр. shape mismatch)
            raise batch_exc

        if not valid_cards:
            return [], np.empty((0, DINOV2_BASE_DIM), dtype=np.float32), skipped

        vectors = embedder.embed_images(valid_images, batch_size=batch_size)
        return valid_cards, vectors, skipped


def _search_fresh_with_retry(
    connection_factory: Callable[[], psycopg.Connection[Any]],
    query_vec: np.ndarray,
    top_k: int,
    max_retries: int = 3,
) -> tuple[list[Any], float]:
    """Выполняет `search_similar_cards` в новом соединении с ретраями и замером времени."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            with connection_factory() as qconn:
                t0 = time.perf_counter()
                hits = search_similar_cards(qconn, query_vec, top_k=top_k, register=False)
                return hits, (time.perf_counter() - t0) * 1000.0
        except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(0.5 * (attempt + 1))

    assert last_exc is not None
    raise last_exc


def verify_catalog_search(
    conn: Any,
    embedder: DINOv2Embedder,
    cards: list[ParsedCard],
    sample_size: int = 100,
    seed: int = 42,
    connection_factory: Callable[[], psycopg.Connection[Any]] | None = None,
    fresh_per_query: bool = False,
) -> VerificationMetrics:
    """Оценивает Top-1 и Top-3 точность векторного поиска на аугментированной выборке."""
    candidates = [c for c in cards if c.image_path is not None and c.image_path.is_file()]
    if not candidates:
        raise ValueError("Нет локальных изображений для проверки (--verify-sample).")

    rng = random.Random(seed)
    n = min(sample_size, len(candidates))
    chosen_pool = rng.sample(candidates, n)
    remaining_pool = [c for c in candidates if c not in set(chosen_pool)]
    rng.shuffle(remaining_pool)

    chosen: list[ParsedCard] = []
    augmented_imgs: list[Image.Image] = []
    for card in chosen_pool + remaining_pool:
        if len(chosen) >= n:
            break
        assert card.image_path is not None
        try:
            with Image.open(card.image_path) as img:
                img.load()
                augmented_imgs.append(augment_card_image(img, rng))
            chosen.append(card)
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            continue

    if not chosen:
        raise ValueError("Все выбранные изображения для --verify-sample оказались нечитаемыми.")

    query_embeddings = embedder.embed_images(augmented_imgs)

    top1_hits = 0
    top3_hits = 0
    confidences: list[float] = []
    query_times_ms: list[float] = []

    use_fresh = bool(fresh_per_query and connection_factory is not None)
    for card, query_vec in zip(chosen, query_embeddings, strict=True):
        if use_fresh and connection_factory is not None:
            hits, query_ms = _search_fresh_with_retry(connection_factory, query_vec, top_k=3)
        else:
            try:
                t0 = time.perf_counter()
                hits = search_similar_cards(conn, query_vec, top_k=3, register=False)
                query_ms = (time.perf_counter() - t0) * 1000.0
            except (psycopg.OperationalError, psycopg.InterfaceError):
                if connection_factory is None:
                    raise
                use_fresh = True
                hits, query_ms = _search_fresh_with_retry(connection_factory, query_vec, top_k=3)

        query_times_ms.append(query_ms)

        hit_ids = [h.external_id for h in hits]
        if hit_ids and hit_ids[0] == card.external_id:
            top1_hits += 1
        if card.external_id in hit_ids:
            top3_hits += 1
        if hits:
            confidences.append(hits[0].match_confidence)

    total_checked = len(chosen)
    return VerificationMetrics(
        sample_size=total_checked,
        top1_hits=top1_hits,
        top3_hits=top3_hits,
        top1_accuracy=top1_hits / total_checked,
        top3_accuracy=top3_hits / total_checked,
        mean_confidence=float(np.mean(confidences)) if confidences else 0.0,
        mean_query_ms=float(np.mean(query_times_ms)) if query_times_ms else 0.0,
    )


def save_manifest(
    manifest_path: Path,
    report: dict[str, Any],
    cards: list[ParsedCard],
) -> None:
    """Сохраняет промежуточный манифест сопоставления в `data/processed/`."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": report,
        "cards": [
            {
                "external_id": c.external_id,
                "name": c.name,
                "set_code": c.set_code,
                "set_name": c.set_name,
                "card_number": c.card_number,
                "language": c.language,
                "rarity": c.rarity,
                "is_holo": c.is_holo,
                "reference_url": c.reference_url,
                "image_path": c.image_path.as_posix() if c.image_path else None,
            }
            for c in cards
        ],
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Наполнение таблицы `cards_catalog` (Supabase/pgvector) эталонными картами "
            "с 768-мерными эмбеддингами DINOv2-base и проверкой Top-1/Top-3 поиска."
        ),
    )
    parser.add_argument(
        "--source",
        choices=["local", "hybrid", "api"],
        default="local",
        help=(
            "Источник каталога: local (по умолчанию), hybrid (local + TCGdex API фоллбек) или api."
        ),
    )
    parser.add_argument("--tcgdex-dir", type=Path, default=DEFAULT_TCGDEX_DIR)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--language", default="en", help="Язык метаданных карт (по умолчанию en).")
    parser.add_argument(
        "--sets",
        default=None,
        help="Фильтр по set_code через запятую (например: base1,sv03.5).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Максимум карт для обработки.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Пропускать карты, для которых в `cards_catalog` уже есть embedding.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Размер батча для DINOv2.")
    parser.add_argument(
        "--db-batch-size",
        type=int,
        default=200,
        help="Размер батча для upsert в БД.",
    )
    parser.add_argument(
        "--db-subchunk-size",
        type=int,
        default=2,
        help="Размер мини-чанка при фоллбеке / работе через Supabase Session pooler.",
    )
    parser.add_argument(
        "--db-workers",
        type=int,
        default=None,
        help="Число потоков для мини-чанкового upsert (авто: 12 для Supabase pooler).",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--amp-dtype", default="auto", choices=["auto", "fp16", "bf16"])
    parser.add_argument("--no-amp", action="store_true", help="Отключить AMP на CUDA.")
    parser.add_argument("--dry-run", action="store_true", help="Не записывать данные в БД.")
    parser.add_argument(
        "--verify-sample",
        type=int,
        default=0,
        help="Прогнать проверку Top-1/Top-3 на N аугментированных фото после загрузки.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed для --verify-sample.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path)

    set_filter = {s.strip() for s in args.sets.split(",") if s.strip()} if args.sets else None

    if args.source == "api":
        cards = fetch_tcgdex_api_sets(
            sorted(set_filter) if set_filter else None,
            language=args.language,
            limit=args.limit,
        )
        report: dict[str, Any] = {
            "source": "api",
            "cards_matched": len(cards),
        }
    else:
        cards, report = collect_local_catalog_cards(
            tcgdex_dir=args.tcgdex_dir,
            images_dir=args.images_dir,
            language=args.language,
            set_filter=set_filter,
            limit=args.limit,
            api_fallback=(args.source == "hybrid"),
        )
        report["source"] = args.source

    save_manifest(args.manifest_path, report, cards)
    print(
        f"[CATALOG] Сопоставлено карт: {len(cards)} "
        f"(отчет сохранен в {_relative_reference_url(args.manifest_path)})"
    )

    if not cards:
        print("[WARN] Нет сопоставленных карт для загрузки.")
        return 0

    embedder = DINOv2Embedder(
        device=args.device,
        use_amp=not args.no_amp,
        amp_dtype=args.amp_dtype,
        batch_size=args.batch_size,
    )
    print(
        f"[MODEL]   DINOv2-base: device={embedder.device}, "
        f"amp={embedder.use_amp}, batch_size={embedder.batch_size}"
    )

    if args.dry_run:
        sample_cards = cards[: min(len(cards), args.batch_size)]
        sample_paths = [c.image_path for c in sample_cards if c.image_path is not None]
        embeddings = embedder.embed_images(sample_paths)
        print(f"[DRY-RUN] Вычислено эмбеддингов (пробный срез): shape={embeddings.shape}")
        return 0

    db_settings = load_database_settings()
    is_supabase_pooler = "pooler.supabase.com" in db_settings.database_url
    db_workers = (
        args.db_workers if args.db_workers is not None else (12 if is_supabase_pooler else 1)
    )

    def make_conn() -> psycopg.Connection[Any]:
        return get_db_connection(database_url=db_settings.database_url, connect_timeout=10)

    existing_ids: set[str] = set()
    if args.skip_existing:
        with make_conn() as conn:
            id_filter = [c.external_id for c in cards] if len(cards) <= 500 else None
            existing_ids = fetch_existing_external_ids(
                conn,
                external_ids=id_filter,
                require_embedding=True,
            )
        print(f"[DB]      Уже в каталоге (пропуск): {len(existing_ids)}", flush=True)

    to_process = [c for c in cards if c.external_id not in existing_ids]
    print(f"[DB]      К обработке и загрузке: {len(to_process)}", flush=True)

    uploaded_total = 0
    skipped_corrupt: list[tuple[str, str]] = []
    t_start = time.perf_counter()
    flush_size = max(args.db_batch_size * 2, args.batch_size, 128)
    fallback_subchunk = max(1, min(args.db_batch_size, args.db_subchunk_size))
    prefer_fresh = is_supabase_pooler

    upsert_conn = make_conn() if (to_process and not prefer_fresh) else None
    try:
        for start in range(0, len(to_process), flush_size):
            chunk = to_process[start : start + flush_size]
            valid_cards, vectors, skipped = embed_cards_resilient(
                embedder,
                chunk,
                batch_size=args.batch_size,
            )
            if skipped:
                skipped_corrupt.extend(skipped)
                for bad_id, reason in skipped:
                    print(f"[WARN]    Пропущено битое изображение {bad_id}: {reason}", flush=True)
            if not valid_cards:
                continue

            records = [
                CatalogCardRecord(
                    external_id=card.external_id,
                    name=card.name,
                    set_code=card.set_code,
                    set_name=card.set_name,
                    card_number=card.card_number,
                    language=card.language,
                    rarity=card.rarity,
                    is_holo=card.is_holo,
                    reference_url=card.reference_url or _relative_reference_url(card.image_path),  # type: ignore[arg-type]
                    embedding=vec,
                )
                for card, vec in zip(valid_cards, vectors, strict=True)
            ]

            if prefer_fresh:
                uploaded_total += upsert_cards_batch(
                    None,
                    records,
                    batch_size=args.db_batch_size,
                    register=False,
                    connection_factory=make_conn,
                    fallback_subchunk_size=fallback_subchunk,
                    prefer_fresh_connections=True,
                    max_workers=db_workers,
                )
            else:
                assert upsert_conn is not None
                if upsert_conn.closed:
                    upsert_conn = make_conn()
                try:
                    uploaded_total += upsert_cards_batch(
                        upsert_conn,
                        records,
                        batch_size=args.db_batch_size,
                        register=False,
                        connection_factory=make_conn,
                        fallback_subchunk_size=fallback_subchunk,
                        max_workers=db_workers,
                    )
                except (psycopg.OperationalError, psycopg.InterfaceError):
                    prefer_fresh = True
                    upsert_conn.close()
                    upsert_conn = None
                    uploaded_total += upsert_cards_batch(
                        None,
                        records,
                        batch_size=args.db_batch_size,
                        register=False,
                        connection_factory=make_conn,
                        fallback_subchunk_size=fallback_subchunk,
                        prefer_fresh_connections=True,
                        max_workers=db_workers,
                    )
            elapsed = time.perf_counter() - t_start
            print(
                f"[UPSERT]  {uploaded_total}/{len(to_process)} карт загружено ({elapsed:.1f}s)",
                flush=True,
            )
    finally:
        if upsert_conn is not None and not upsert_conn.closed:
            upsert_conn.close()

    if skipped_corrupt:
        print(f"[WARN]    Всего пропущено битых изображений: {len(skipped_corrupt)}", flush=True)

    with make_conn() as conn:
        total_in_db = count_catalog_cards(conn, with_embedding_only=True)
        print(f"[DB]      Всего карт с эмбеддингами в cards_catalog: {total_in_db}", flush=True)

        if args.verify_sample > 0:
            register_pgvector(conn)
            metrics = verify_catalog_search(
                conn=conn,
                embedder=embedder,
                cards=cards,
                sample_size=args.verify_sample,
                seed=args.seed,
                connection_factory=make_conn,
                fresh_per_query=is_supabase_pooler,
            )
            print(f"[VERIFY]  {json.dumps(asdict(metrics), ensure_ascii=False)}")
            print(
                f"[VERIFY]  Top-1: {metrics.top1_hits}/{metrics.sample_size} "
                f"({metrics.top1_accuracy * 100:.1f}%), "
                f"Top-3: {metrics.top3_hits}/{metrics.sample_size} "
                f"({metrics.top3_accuracy * 100:.1f}%), "
                f"avg_conf={metrics.mean_confidence:.3f}, "
                f"avg_query={metrics.mean_query_ms:.1f}ms"
            )
            if metrics.top3_accuracy < 0.90:
                print("[WARN]    Top-3 точность ниже целевого порога Фазы 1 (90%).")
                return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
