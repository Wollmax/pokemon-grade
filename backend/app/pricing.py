"""Модуль рыночных цен карт и расчета экономической выгоды грейдинга (GradingROI)."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx
import psycopg
from pydantic import BaseModel, Field

from backend.app.db import get_db_connection
from shared.contracts import GradingROI, IdentifiedCard

logger = logging.getLogger(__name__)

DEFAULT_PRICE_API_TIMEOUT_SEC = 3.0
DEFAULT_PRICE_CACHE_TTL_SEC = 3600.0
DEFAULT_PRICECHARTING_URL = "https://www.pricecharting.com/api"
DEFAULT_JUSTTCG_URL = "https://api.justtcg.com/v1"


class CardPrices(BaseModel):
    """Рыночные цены карты (USD) в состоянии Raw, PSA 9 и PSA 10."""

    raw_price_usd: float | None = Field(default=None, ge=0.0)
    psa9_price_usd: float | None = Field(default=None, ge=0.0)
    psa10_price_usd: float | None = Field(default=None, ge=0.0)
    source: str = "catalog"

    def is_complete(self) -> bool:
        """Проверяет, что заполнены все три ценовых ориентира (raw, PSA 9, PSA 10)."""
        return (
            self.raw_price_usd is not None
            and self.psa9_price_usd is not None
            and self.psa10_price_usd is not None
        )


class PriceProvider(Protocol):
    """Протокол источника рыночных цен для идентифицированной карты."""

    def fetch_prices(self, card: IdentifiedCard) -> CardPrices | None: ...


class CatalogPriceProvider:
    """Читает кэшированные цены (`price_raw_usd`, `price_psa9_usd`, `price_psa10_usd`)."""

    def __init__(
        self,
        connection_factory: Callable[[], psycopg.Connection[Any]] = get_db_connection,
        *,
        max_retries: int = 2,
        retry_backoff_sec: float = 0.25,
    ) -> None:
        self._connection_factory = connection_factory
        self._max_retries = max_retries
        self._retry_backoff_sec = retry_backoff_sec

    def fetch_prices(self, card: IdentifiedCard) -> CardPrices | None:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                with self._connection_factory() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT price_raw_usd, price_psa9_usd, price_psa10_usd
                            FROM cards_catalog
                            WHERE external_id = %s
                            LIMIT 1
                            """,
                            (card.external_id,),
                        )
                        row = cur.fetchone()
                if row is None:
                    return None
                raw_p, psa9_p, psa10_p = row
                return CardPrices(
                    raw_price_usd=float(raw_p) if raw_p is not None else None,
                    psa9_price_usd=float(psa9_p) if psa9_p is not None else None,
                    psa10_price_usd=float(psa10_p) if psa10_p is not None else None,
                    source="cards_catalog",
                )
            except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
                last_exc = exc
                if attempt + 1 < self._max_retries and self._retry_backoff_sec > 0:
                    time.sleep(self._retry_backoff_sec * (attempt + 1))
            except Exception as exc:
                logger.warning(
                    "Ошибка чтения цен из cards_catalog для %s: %s", card.external_id, exc
                )
                return None

        logger.warning("БД недоступна при чтении цен для %s: %s", card.external_id, last_exc)
        return None


class HttpPriceProvider:
    """Подключаемый HTTP-провайдер рыночных цен (PriceCharting / JustTCG) с TTL-кэшем."""

    def __init__(
        self,
        *,
        provider: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_sec: float = DEFAULT_PRICE_API_TIMEOUT_SEC,
        cache_ttl_sec: float = DEFAULT_PRICE_CACHE_TTL_SEC,
        http_client: httpx.Client | None = None,
    ) -> None:
        raw_provider = (
            (provider if provider is not None else os.getenv("PRICE_API_PROVIDER", "none"))
            .strip()
            .lower()
        )
        self.provider = raw_provider if raw_provider in {"pricecharting", "justtcg"} else "none"
        self.api_key = (api_key if api_key is not None else os.getenv("PRICE_API_KEY", "")).strip()
        env_base = os.getenv("PRICE_API_BASE_URL", "").strip()
        if base_url is not None:
            self.base_url = base_url.rstrip("/")
        elif env_base:
            self.base_url = env_base.rstrip("/")
        elif self.provider == "justtcg":
            self.base_url = DEFAULT_JUSTTCG_URL
        else:
            self.base_url = DEFAULT_PRICECHARTING_URL

        self.timeout_sec = timeout_sec
        self.cache_ttl_sec = cache_ttl_sec
        self._http_client = http_client
        self._cache: dict[str, tuple[float, CardPrices | None]] = {}

    @property
    def is_enabled(self) -> bool:
        return self.provider != "none" and bool(self.api_key)

    def _get_cached(self, key: str) -> tuple[bool, CardPrices | None]:
        entry = self._cache.get(key)
        if entry is None:
            return False, None
        expires_at, prices = entry
        if time.monotonic() >= expires_at:
            self._cache.pop(key, None)
            return False, None
        return True, prices

    def _set_cached(self, key: str, prices: CardPrices | None) -> None:
        if self.cache_ttl_sec > 0:
            self._cache[key] = (time.monotonic() + self.cache_ttl_sec, prices)

    def _request_json(self, card: IdentifiedCard) -> dict[str, Any]:
        query = f"{card.name} {card.set_name} {card.card_number}".strip()
        if self.provider == "pricecharting":
            url = f"{self.base_url}/products"
            params: dict[str, str] = {"t": self.api_key, "q": query}
            headers: dict[str, str] = {}
        else:
            url = f"{self.base_url}/cards"
            params = {"q": query}
            headers = {"x-api-key": self.api_key}

        if self._http_client is not None:
            resp = self._http_client.get(
                url, params=params, headers=headers, timeout=self.timeout_sec
            )
            resp.raise_for_status()
            return dict(resp.json())

        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.get(url, params=params, headers=headers)
            resp.raise_for_status()
            return dict(resp.json())

    def _parse_response(self, payload: dict[str, Any]) -> CardPrices | None:
        if self.provider == "pricecharting":
            products = payload.get("products") or []
            if not products:
                return None
            item = products[0]
            return CardPrices(
                raw_price_usd=_cents_to_usd(item.get("loose-price")),
                psa9_price_usd=_cents_to_usd(item.get("graded-price")),
                psa10_price_usd=_cents_to_usd(
                    item.get("manual-only-price") or item.get("bgs-10-price")
                ),
                source="pricecharting",
            )

        data = payload.get("data") or []
        if not data:
            return None
        item = data[0]
        return CardPrices(
            raw_price_usd=_to_positive_float(item.get("raw_price_usd") or item.get("market_price")),
            psa9_price_usd=_to_positive_float(item.get("psa9_price_usd")),
            psa10_price_usd=_to_positive_float(item.get("psa10_price_usd")),
            source="justtcg",
        )

    def fetch_prices(self, card: IdentifiedCard) -> CardPrices | None:
        if not self.is_enabled:
            return None

        hit, cached = self._get_cached(card.external_id)
        if hit:
            return cached

        try:
            payload = self._request_json(card)
            parsed = self._parse_response(payload)
        except Exception as exc:
            logger.warning(
                "Ошибка внешнего ценового API (%s) для %s: %s",
                self.provider,
                card.external_id,
                exc,
            )
            return None

        self._set_cached(card.external_id, parsed)
        return parsed


class CompositePriceProvider:
    """Объединяет кэш `cards_catalog` и внешний HTTP-провайдер с безопасной деградацией."""

    def __init__(
        self,
        catalog_provider: PriceProvider | None = None,
        external_provider: HttpPriceProvider | None = None,
    ) -> None:
        self._catalog = catalog_provider or CatalogPriceProvider()
        self._external = external_provider or HttpPriceProvider()

    def fetch_prices(self, card: IdentifiedCard) -> CardPrices | None:
        catalog_prices = self._catalog.fetch_prices(card)
        if catalog_prices is not None and catalog_prices.is_complete():
            return catalog_prices

        external_prices = self._external.fetch_prices(card)
        if catalog_prices is None:
            return external_prices
        if external_prices is None:
            return catalog_prices

        return CardPrices(
            raw_price_usd=catalog_prices.raw_price_usd or external_prices.raw_price_usd,
            psa9_price_usd=catalog_prices.psa9_price_usd or external_prices.psa9_price_usd,
            psa10_price_usd=catalog_prices.psa10_price_usd or external_prices.psa10_price_usd,
            source=f"{catalog_prices.source}+{external_prices.source}",
        )


def _cents_to_usd(value: object) -> float | None:
    if value is None:
        return None
    try:
        cents = float(str(value))
    except ValueError:
        return None
    if cents <= 0:
        return None
    return round(cents / 100.0, 2)


def _to_positive_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        val = float(str(value))
    except ValueError:
        return None
    return round(val, 2) if val > 0 else None


def calculate_grading_roi(
    prices: CardPrices | None,
    grade_probabilities: dict[str, float],
    grading_fee_usd: float = 25.0,
) -> GradingROI:
    """Считает ожидаемую выгоду отправки карты в грейдинг (`GradingROI`).

    `expected_value_usd` отражает чистый прирост ожидаемой стоимости относительно продажи raw:
    `E[graded_price] - grading_fee_usd - raw_price_usd`.
    """
    fee = max(0.0, float(grading_fee_usd))
    if prices is None or not prices.is_complete():
        return GradingROI(
            raw_price_usd=prices.raw_price_usd if prices is not None else None,
            psa9_price_usd=prices.psa9_price_usd if prices is not None else None,
            psa10_price_usd=prices.psa10_price_usd if prices is not None else None,
            grading_fee_usd=fee,
            expected_value_usd=None,
            recommendation="insufficient_price_data",
        )

    assert prices.raw_price_usd is not None
    assert prices.psa9_price_usd is not None
    assert prices.psa10_price_usd is not None

    total_prob = sum(max(0.0, float(p)) for p in grade_probabilities.values())
    if total_prob <= 0.0:
        return GradingROI(
            raw_price_usd=prices.raw_price_usd,
            psa9_price_usd=prices.psa9_price_usd,
            psa10_price_usd=prices.psa10_price_usd,
            grading_fee_usd=fee,
            expected_value_usd=None,
            recommendation="insufficient_price_data",
        )

    p10 = 0.0
    p9 = 0.0
    p_other = 0.0
    for grade_str, raw_prob in grade_probabilities.items():
        prob = max(0.0, float(raw_prob)) / total_prob
        try:
            grade_val = float(grade_str)
        except ValueError:
            p_other += prob
            continue
        if grade_val >= 9.75:
            p10 += prob
        elif grade_val >= 8.75:
            p9 += prob
        else:
            p_other += prob

    expected_graded_sale = (
        p10 * prices.psa10_price_usd
        + p9 * prices.psa9_price_usd
        + p_other * (prices.raw_price_usd * 0.85)
    )
    net_gain = round(expected_graded_sale - fee - prices.raw_price_usd, 2)
    recommendation = "send_to_grade" if net_gain > 0.0 else "sell_raw"

    return GradingROI(
        raw_price_usd=prices.raw_price_usd,
        psa9_price_usd=prices.psa9_price_usd,
        psa10_price_usd=prices.psa10_price_usd,
        grading_fee_usd=fee,
        expected_value_usd=net_gain,
        recommendation=recommendation,
    )
