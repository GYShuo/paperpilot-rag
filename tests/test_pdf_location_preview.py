from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from paper_rag.api.main import create_app
from paper_rag.api.pdf_location import (
    _PAGE_CACHE,
    _PAGE_CACHE_LOCK,
    MAX_PAGE_CACHE_ENTRIES,
    MAX_PAGE_IMAGE_EDGE,
    _rect_to_region,
    locate_pdf_quote,
    normalize_page_scale,
    render_pdf_page_png,
)
from paper_rag.schemas import PageRegion

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(autouse=True)
def _clear_page_cache() -> None:
    with _PAGE_CACHE_LOCK:
        _PAGE_CACHE.clear()
    yield
    with _PAGE_CACHE_LOCK:
        _PAGE_CACHE.clear()


def _build_pdf(
    pages: list[dict[str, object]],
    *,
    encrypt_user_pw: str | None = None,
) -> bytes:
    with pymupdf.open() as document:
        for spec in pages:
            width = float(spec.get("width", 595))
            height = float(spec.get("height", 842))
            page = document.new_page(width=width, height=height)
            for item in spec.get("texts", []):
                pos, text = item[0], item[1]
                fontsize = item[2] if len(item) > 2 else 11
                page.insert_text(pos, text, fontsize=fontsize)
            for box, html in spec.get("htmlboxes", []):
                page.insert_htmlbox(box, html)
            cropbox = spec.get("cropbox")
            if cropbox is not None:
                page.set_cropbox(cropbox)
        if encrypt_user_pw is not None:
            return document.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw=f"{encrypt_user_pw}-owner",
                user_pw=encrypt_user_pw,
            )
        return document.tobytes()


def _create_test_app_with_paper(
    tmp_path: Path, pdf_bytes: bytes, *, filename: str = "paper.pdf", title: str = "Test Paper"
):
    app = create_app(
        tmp_path / "library.db",
        tmp_path / "indexes",
        tmp_path / "pdfs",
        process_imports=False,
    )
    digest = sha256(pdf_bytes).hexdigest()
    paper_id = f"pdf-{digest}"
    pdf_path = tmp_path / "pdfs" / digest / filename
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(pdf_bytes)
    index_dir = tmp_path / "indexes" / paper_id
    index_dir.mkdir(parents=True, exist_ok=True)

    with app.state.runtime.library._connect() as connection:
        connection.execute(
            """
            INSERT INTO papers (paper_id, title, sha256, pdf_path, index_dir, status)
            VALUES (?, ?, ?, ?, ?, 'ready')
            """,
            (paper_id, title, digest, str(pdf_path), str(index_dir)),
        )
    return app, paper_id, pdf_path, digest


def _assert_valid_regions(regions: list[PageRegion]) -> None:
    assert regions
    for region in regions:
        assert isinstance(region, PageRegion)
        assert 0.0 <= region.left < region.right <= 1.0
        assert 0.0 <= region.top < region.bottom <= 1.0


# ---------------------------------------------------------------------------
# 1. Page Image Rendering & LRU Cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_scale", "expected"),
    [
        (1.0, 1.5),
        (1.5, 1.5),
        (1.75, 1.5),
        (1.76, 2.0),
        (2.0, 2.0),
        (2.25, 2.0),
        (2.26, 2.5),
        (2.5, 2.5),
        (3.0, 2.5),
        (float("nan"), 2.0),
        (float("inf"), 2.0),
    ],
)
def test_normalize_page_scale_buckets(raw_scale: float, expected: float) -> None:
    assert normalize_page_scale(raw_scale) == expected


def test_render_pdf_page_png_caps_oversized_poster_at_max_edge() -> None:
    poster_pdf = _build_pdf(
        [
            {
                "width": 2000,
                "height": 1200,
                "texts": [((120, 120), "Oversized poster page content.")],
            }
        ]
    )
    digest = sha256(poster_pdf).hexdigest()
    png_bytes, width, height, page_count = render_pdf_page_png(
        poster_pdf, digest, 1, scale=2.5
    )

    assert png_bytes.startswith(PNG_MAGIC)
    assert page_count == 1
    assert max(width, height) <= MAX_PAGE_IMAGE_EDGE
    assert width == MAX_PAGE_IMAGE_EDGE
    assert height == round(1200 * (MAX_PAGE_IMAGE_EDGE / 2000))


def test_render_pdf_page_png_lru_cache_hit_promotion_and_eviction() -> None:
    assert MAX_PAGE_CACHE_ENTRIES == 24
    pdf_bytes = _build_pdf(
        [{"texts": [((72, 72), f"Page {idx}")]} for idx in range(1, 26)]
    )
    digest = sha256(pdf_bytes).hexdigest()

    first = render_pdf_page_png(pdf_bytes, digest, 1, scale=2.0)
    for page_num in range(2, 25):
        render_pdf_page_png(pdf_bytes, digest, page_num, scale=2.0)

    with _PAGE_CACHE_LOCK:
        assert len(_PAGE_CACHE) == 24
        oldest_key = next(iter(_PAGE_CACHE))
        assert oldest_key == (digest, 1, 2.0)

    # Hit entry 1 with invalid PDF bytes to prove cache hit skips PDF parsing
    # and promotes entry 1 to MRU.
    cached_hit = render_pdf_page_png(b"corrupted-not-reopened", digest, 1, scale=2.0)
    assert cached_hit == first

    with _PAGE_CACHE_LOCK:
        keys = list(_PAGE_CACHE.keys())
        assert keys[-1] == (digest, 1, 2.0)
        assert keys[0] == (digest, 2, 2.0)

    # Adding a 25th distinct entry evicts entry 2 (now oldest) and keeps entry 1.
    render_pdf_page_png(pdf_bytes, digest, 25, scale=2.0)
    with _PAGE_CACHE_LOCK:
        assert len(_PAGE_CACHE) == 24
        assert (digest, 2, 2.0) not in _PAGE_CACHE
        assert (digest, 1, 2.0) in _PAGE_CACHE
        assert (digest, 25, 2.0) in _PAGE_CACHE


def test_render_pdf_page_png_thread_safe_concurrent_access() -> None:
    pdf_bytes = _build_pdf(
        [{"texts": [((72, 72), f"Concurrent page {idx}")]} for idx in range(1, 11)]
    )
    digest = sha256(pdf_bytes).hexdigest()

    def task(idx: int) -> tuple[bytes, int, int, int]:
        page_num = (idx % 10) + 1
        scale = (1.5, 2.0, 2.5)[idx % 3]
        return render_pdf_page_png(pdf_bytes, digest, page_num, scale=scale)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(task, range(60)))

    assert len(results) == 60
    assert all(res[0].startswith(PNG_MAGIC) and res[3] == 10 for res in results)
    with _PAGE_CACHE_LOCK:
        assert len(_PAGE_CACHE) <= MAX_PAGE_CACHE_ENTRIES


def test_render_pdf_page_png_out_of_bounds_and_invalid_pdfs() -> None:
    pdf_bytes = _build_pdf([{"texts": [((72, 72), "Single page")]}])
    digest = sha256(pdf_bytes).hexdigest()

    with pytest.raises(IndexError):
        render_pdf_page_png(pdf_bytes, digest, 0)
    with pytest.raises(IndexError):
        render_pdf_page_png(pdf_bytes, digest, 2)

    with pytest.raises(RuntimeError):
        render_pdf_page_png(b"", "empty", 1)
    with pytest.raises(RuntimeError):
        render_pdf_page_png(b"not a valid pdf payload", "bad", 1)

    encrypted = _build_pdf(
        [{"texts": [((72, 72), "Secret page")]}], encrypt_user_pw="secret123"
    )
    with pytest.raises(RuntimeError):
        render_pdf_page_png(encrypted, sha256(encrypted).hexdigest(), 1)


# ---------------------------------------------------------------------------
# 2. HTTP GET /papers/{paper_id}/pages/{page_number}/image & concurrency
# ---------------------------------------------------------------------------


def test_http_page_image_etag_304_errors_and_non_blocking_lock(tmp_path: Path) -> None:
    pdf_bytes = _build_pdf(
        [
            {"texts": [((72, 72), "Page one introductory text.")]},
            {"texts": [((72, 72), "Page two methodology details.")]},
        ]
    )
    app, paper_id, pdf_path, digest = _create_test_app_with_paper(tmp_path, pdf_bytes)

    with TestClient(app) as client:
        # 200 image response with ETag and Cache-Control
        res = client.get(f"/papers/{paper_id}/pages/2/image?scale=1.7")
        assert res.status_code == 200
        assert res.headers["content-type"] == "image/png"
        assert res.headers["cache-control"] == "private, max-age=3600"
        expected_etag = f'"{digest[:16]}-p2-s1.5"'
        assert res.headers["etag"] == expected_etag
        assert res.content.startswith(PNG_MAGIC)

        # If-None-Match: strong, weak, comma-separated, wildcard -> 304 empty body
        for header_val in (
            expected_etag,
            f"W/{expected_etag}",
            f"w/{expected_etag}",
            f'"other-etag", W/{expected_etag}',
            "*",
        ):
            cached_res = client.get(
                f"/papers/{paper_id}/pages/2/image?scale=1.7",
                headers={"If-None-Match": header_val},
            )
            assert cached_res.status_code == 304
            assert cached_res.content == b""
            assert cached_res.headers["etag"] == expected_etag
            assert cached_res.headers["cache-control"] == "private, max-age=3600"

        # Non-matching If-None-Match -> 200
        miss_res = client.get(
            f"/papers/{paper_id}/pages/2/image?scale=1.7",
            headers={"If-None-Match": '"different-etag"'},
        )
        assert miss_res.status_code == 200
        assert miss_res.content.startswith(PNG_MAGIC)

        # Out-of-range page numbers & invalid scale
        assert client.get(f"/papers/{paper_id}/pages/0/image").status_code == 422
        assert client.get(f"/papers/{paper_id}/pages/99/image").status_code == 404
        assert client.get(f"/papers/{paper_id}/pages/1/image?scale=4.0").status_code == 422
        assert client.get("/papers/missing-paper/pages/1/image").status_code == 404

        # Non-blocking concurrent read while runtime.import_lock is held
        with (
            app.state.runtime.import_lock,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            img_future = pool.submit(
                client.get, f"/papers/{paper_id}/pages/1/image"
            )
            loc_future = pool.submit(
                client.get,
                f"/papers/{paper_id}/pages/1/locate",
                params={"quote": "Page one introductory text"},
            )
            img_concurrent = img_future.result(timeout=5.0)
            loc_concurrent = loc_future.result(timeout=5.0)
        assert img_concurrent.status_code == 200
        assert img_concurrent.content.startswith(PNG_MAGIC)
        assert loc_concurrent.status_code == 200
        assert loc_concurrent.json()["strategy"] == "exact"

        # Tampered PDF -> 409
        pdf_path.write_bytes(b"%PDF-1.4 tampered")
        assert client.get(f"/papers/{paper_id}/pages/1/image").status_code == 409
        assert (
            client.get(
                f"/papers/{paper_id}/pages/1/locate", params={"quote": "test"}
            ).status_code
            == 409
        )

        # Missing PDF -> 404
        pdf_path.unlink()
        assert client.get(f"/papers/{paper_id}/pages/1/image").status_code == 404
        assert (
            client.get(
                f"/papers/{paper_id}/pages/1/locate", params={"quote": "test"}
            ).status_code
            == 404
        )


# ---------------------------------------------------------------------------
# 3. 4-Level Progressive Quote Location (unit + HTTP)
# ---------------------------------------------------------------------------


def test_locate_pdf_quote_level0_box_and_quad(tmp_path: Path) -> None:
    pdf_bytes = _build_pdf([{"texts": [((72, 72), "Table cell value 112.")]}])

    result = locate_pdf_quote(
        pdf_bytes,
        1,
        box="0.1,0.2,0.5,0.4",
        quad="0.1,0.2,0.5,0.2,0.5,0.4,0.1,0.4",
        quote="ignored when box is provided",
    )
    assert result.strategy == "box"
    assert result.page == 1
    assert result.page_count == 1
    assert len(result.matches) == 1
    region = result.matches[0]
    assert region.left == pytest.approx(0.1)
    assert region.top == pytest.approx(0.2)
    assert region.right == pytest.approx(0.5)
    assert region.bottom == pytest.approx(0.4)
    assert region.quad == ((0.1, 0.2), (0.5, 0.2), (0.5, 0.4), (0.1, 0.4))

    with pytest.raises(ValueError):
        locate_pdf_quote(pdf_bytes, 1, box="0.5,0.2,0.1,0.4")
    with pytest.raises(ValueError):
        locate_pdf_quote(pdf_bytes, 1, box="0.1,0.2,0.5,0.4", quad="0.1,0.2")

    app, paper_id, _, _ = _create_test_app_with_paper(tmp_path, pdf_bytes)
    with TestClient(app) as client:
        ok = client.get(
            f"/papers/{paper_id}/pages/1/locate",
            params={
                "box": "0.1,0.2,0.5,0.4",
                "quad": "0.1,0.2,0.5,0.2,0.5,0.4,0.1,0.4",
            },
        )
        assert ok.status_code == 200
        payload = ok.json()
        assert payload["paper_id"] == paper_id
        assert payload["strategy"] == "box"
        assert len(payload["matches"]) == 1
        assert payload["matches"][0]["quad"] == [
            [0.1, 0.2],
            [0.5, 0.2],
            [0.5, 0.4],
            [0.1, 0.4],
        ]

        bad_box = client.get(
            f"/papers/{paper_id}/pages/1/locate",
            params={"box": "0.8,0.2,0.2,0.4"},
        )
        assert bad_box.status_code == 422


def test_locate_pdf_quote_level1_exact_with_curly_quotes_ligatures_ellipses() -> None:
    pdf_bytes = _build_pdf(
        [
            {
                "htmlboxes": [
                    (
                        (72, 100, 520, 200),
                        "Our ef\ufb01cient work\ufb02ow improves stability.",
                    )
                ]
            }
        ]
    )

    result = locate_pdf_quote(
        pdf_bytes,
        1,
        quote='... “efﬁcient workﬂow improves stability” …',
    )
    assert result.strategy == "exact"
    _assert_valid_regions(result.matches)


def test_locate_pdf_quote_level2_words_cross_line_hyphenation_and_variance() -> None:
    # Line 1 ends with a hyphenated word split across lines; the quote also omits
    # one filler word so PyMuPDF's exact search_for misses and falls back to
    # Level 2 word-window matching (which merges "cross-" + "disciplinary").
    pdf_bytes = _build_pdf(
        [
            {
                "texts": [
                    ((72, 120), "Experiments demonstrate cross-"),
                    ((72, 138), "disciplinary alignment across benchmarks."),
                ]
            }
        ]
    )

    result = locate_pdf_quote(
        pdf_bytes,
        1,
        quote="Experiments clearly demonstrate crossdisciplinary alignment across benchmarks",
    )
    assert result.strategy == "words"
    _assert_valid_regions(result.matches)
    assert len(result.matches) == 2
    assert result.matches[0].top < result.matches[1].top


def test_locate_pdf_quote_spaced_hyphen_wrap_highlights_both_lines() -> None:
    pdf_bytes = _build_pdf(
        [
            {
                "texts": [
                    ((72, 120), "A total of 28 participants attended the exper-"),
                    ((72, 138), "iment in our virtual reality studio."),
                ]
            }
        ]
    )

    result = locate_pdf_quote(
        pdf_bytes,
        1,
        quote="A total of 28 participants attended the exper- iment.",
    )
    assert result.strategy in {"exact", "words"}
    _assert_valid_regions(result.matches)
    assert len(result.matches) == 2
    assert result.matches[0].top < result.matches[1].top


def test_locate_pdf_quote_level3_clause_and_fallback_text() -> None:
    pdf_bytes = _build_pdf(
        [
            {
                "texts": [
                    (
                        (72, 160),
                        "Retrieval latency drops by forty percent under batched caching.",
                    ),
                    (
                        (72, 200),
                        "Secondary fallback sentence verified on the same target page.",
                    ),
                ]
            }
        ]
    )

    # Unmatchable prefix + valid long clause (>= 18 chars) separated by ellipsis/period
    clause_res = locate_pdf_quote(
        pdf_bytes,
        1,
        quote="Completely absent opening remark... Retrieval latency drops by forty percent under batched caching.",
    )
    assert clause_res.strategy == "clause"
    _assert_valid_regions(clause_res.matches)

    # Short/unmatched quote falling back to fallback_text clauses
    fallback_res = locate_pdf_quote(
        pdf_bytes,
        1,
        quote="missing short snippet",
        fallback_text="Noise prefix! Secondary fallback sentence verified on the same target page.",
    )
    assert fallback_res.strategy == "clause"
    _assert_valid_regions(fallback_res.matches)


def test_locate_pdf_quote_level4_none_and_http_locate_responses(tmp_path: Path) -> None:
    pdf_bytes = _build_pdf(
        [
            {
                "texts": [
                    ((72, 100), "Standard academic prose about neural retrieval."),
                ]
            }
        ]
    )

    none_res = locate_pdf_quote(
        pdf_bytes, 1, quote="completely unrelated quantum flamingo theorem"
    )
    assert none_res.strategy == "none"
    assert none_res.matches == []

    empty_res = locate_pdf_quote(pdf_bytes, 1)
    assert empty_res.strategy == "none"
    assert empty_res.matches == []

    app, paper_id, _, _ = _create_test_app_with_paper(tmp_path, pdf_bytes)
    with TestClient(app) as client:
        res = client.get(
            f"/papers/{paper_id}/pages/1/locate",
            params={"quote": "completely unrelated quantum flamingo theorem"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["paper_id"] == paper_id
        assert body["page"] == 1
        assert body["page_count"] == 1
        assert body["strategy"] == "none"
        assert body["matches"] == []

        assert client.get(f"/papers/{paper_id}/pages/0/locate").status_code == 422
        assert client.get(f"/papers/{paper_id}/pages/5/locate").status_code == 404


def test_rect_to_region_handles_nonzero_origin_cropped_page_and_edge_glyphs(
    tmp_path: Path,
) -> None:
    # Direct _rect_to_region edge/origin checks
    bounds = pymupdf.Rect(100, 150, 500, 700)  # width=400, height=550
    assert _rect_to_region(pymupdf.Rect(100, 150, 500, 700), pymupdf.Rect(0, 0, 0, 0)) is None
    assert _rect_to_region(pymupdf.Rect(0, 0, 50, 50), bounds) is None
    assert _rect_to_region(pymupdf.Rect(100, 150, 100, 200), bounds) is None

    # Overshooting edge glyph rect gets clipped & normalized relative to (bounds.x0, bounds.y0)
    edge_region = _rect_to_region(pymupdf.Rect(95, 145, 200, 260), bounds)
    assert edge_region is not None
    assert edge_region.left == pytest.approx(0.0)
    assert edge_region.top == pytest.approx(0.0)
    assert edge_region.right == pytest.approx((200 - 100) / 400)
    assert edge_region.bottom == pytest.approx((260 - 150) / 550)

    # Cropped PDF page with text inserted near (100, 150) before cropbox is applied,
    # placing the glyph right against the top-left edge (with slight overhang).
    cropped_pdf = _build_pdf(
        [
            {
                "width": 600,
                "height": 800,
                "cropbox": pymupdf.Rect(100, 150, 500, 700),
                "texts": [
                    ((101, 159), "Edge origin text inside cropped bounds."),
                ],
            }
        ]
    )

    located = locate_pdf_quote(
        cropped_pdf, 1, quote="Edge origin text inside cropped bounds."
    )
    assert located.strategy == "exact"
    assert located.width == pytest.approx(400)
    assert located.height == pytest.approx(550)
    _assert_valid_regions(located.matches)
    assert located.matches[0].left < 0.05
    assert located.matches[0].top < 0.05

    app, paper_id, _, _ = _create_test_app_with_paper(tmp_path, cropped_pdf)
    with TestClient(app) as client:
        res = client.get(
            f"/papers/{paper_id}/pages/1/locate",
            params={"quote": "Edge origin text inside cropped bounds."},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["strategy"] == "exact"
        assert data["width"] == pytest.approx(400)
        assert data["height"] == pytest.approx(550)
        assert len(data["matches"]) == 1
        assert 0.0 <= data["matches"][0]["left"] < 0.05
        assert 0.0 <= data["matches"][0]["top"] < 0.05
