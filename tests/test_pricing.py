"""Юнит-тесты модуля рыночных цен и расчета GradingROI (`backend/app/pricing.py`)."""

from __future__ import annotations

import httpx
import pytest

from backend.app.pricing import (
    CardPrices,
    CompositePriceProvider,
    HttpPriceProvider,
    calculate_grading_roi,
)
from shared.contracts import IdentifiedCard


def _sample_card() -> IdentifiedCard:
    return IdentifiedCard(
        external_id="base1-4",
        name="Charizard",
        set_name="Base Set",
        card_number="4/102",
        match_confidence=0.97,
    )


def test_calculate_grading_roi_send_to_grade() -> None:
    prices = CardPrices(raw_price_usd=100.0, psa9_price_usd=250.0, psa10_price_usd=800.0)
    probs = {"10": 0.40, "9": 0.50, "8": 0.10}
    roi = calculate_grading_roi(prices, probs, grading_fee_usd=25.0)

    # E[sale] = 0.4*800 + 0.5*250 + 0.1*(100*0.85) = 320 + 125 + 8.5 = 453.5
    # net_gain = 453.5 - 25 - 100 = 328.5
    assert roi.recommendation == "send_to_grade"
    assert roi.expected_value_usd == pytest.approx(328.5, abs=1e-2)


def test_calculate_grading_roi_sell_raw() -> None:
    prices = CardPrices(raw_price_usd=20.0, psa9_price_usd=25.0, psa10_price_usd=60.0)
    probs = {"10": 0.05, "9": 0.65, "8": 0.30}
    roi = calculate_grading_roi(prices, probs, grading_fee_usd=25.0)

    assert roi.recommendation == "sell_raw"
    assert roi.expected_value_usd is not None
    assert roi.expected_value_usd <= 0.0


@pytest.mark.parametrize(
    "prices",
    [
        None,
        CardPrices(raw_price_usd=None, psa9_price_usd=50.0, psa10_price_usd=150.0),
        CardPrices(raw_price_usd=20.0, psa9_price_usd=None, psa10_price_usd=150.0),
        CardPrices(raw_price_usd=20.0, psa9_price_usd=50.0, psa10_price_usd=None),
    ],
)
def test_calculate_grading_roi_insufficient_price_data(prices: CardPrices | None) -> None:
    roi = calculate_grading_roi(prices, {"10": 0.5, "9": 0.5}, grading_fee_usd=25.0)
    assert roi.recommendation == "insufficient_price_data"
    assert roi.expected_value_usd is None


def test_http_price_provider_pricecharting_and_cache() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path.endswith("/products")
        return httpx.Response(
            200,
            json={
                "products": [
                    {
                        "loose-price": 4500,
                        "graded-price": 12000,
                        "manual-only-price": 35000,
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = HttpPriceProvider(
        provider="pricecharting",
        api_key="test-key",
        http_client=client,
    )
    card = _sample_card()

    first = provider.fetch_prices(card)
    second = provider.fetch_prices(card)

    assert calls == 1
    assert first is not None
    assert first.raw_price_usd == 45.0
    assert first.psa9_price_usd == 120.0
    assert first.psa10_price_usd == 350.0
    assert second == first


def test_http_price_provider_graceful_on_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(503, json={"error": "unavailable"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = HttpPriceProvider(provider="justtcg", api_key="test-key", http_client=client)
    assert provider.fetch_prices(_sample_card()) is None


def test_composite_price_provider_merges_partial_catalog() -> None:
    class _PartialCatalog:
        def fetch_prices(self, card: IdentifiedCard) -> CardPrices | None:
            _ = card
            return CardPrices(raw_price_usd=30.0, psa9_price_usd=None, psa10_price_usd=None)

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(
            200,
            json={
                "data": [{"raw_price_usd": 32.0, "psa9_price_usd": 95.0, "psa10_price_usd": 290.0}]
            },
        )

    ext = HttpPriceProvider(
        provider="justtcg",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    composite = CompositePriceProvider(catalog_provider=_PartialCatalog(), external_provider=ext)
    merged = composite.fetch_prices(_sample_card())

    assert merged is not None
    assert merged.raw_price_usd == 30.0
    assert merged.psa9_price_usd == 95.0
    assert merged.psa10_price_usd == 290.0
