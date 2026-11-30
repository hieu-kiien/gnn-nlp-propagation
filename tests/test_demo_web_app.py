"""Tests for the offline-first local SBi-FAGAT Demo Web MVP."""

from __future__ import annotations

import http.client
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from scripts.demo_web_app import create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web_demo"
PAPER_DIR = REPO_ROOT / "results"
DATA_VN_DIR = REPO_ROOT / "data" / "processed" / "vn"
CKPT_VN_PATH = REPO_ROOT / "checkpoints" / "best_sbifagat_vn.pt"
CE_VN_DIR = REPO_ROOT / "checkpoints" / "dual_ce_vn"


def _start_server(
    *,
    data_dir: Path,
    ckpt_path: Path,
    ce_dir: Path,
    paper_dir: Path = PAPER_DIR,
    web_dir: Path = WEB_DIR,
):
    server = create_server(
        host="127.0.0.1",
        port=0,
        data_dir=data_dir,
        ckpt_path=ckpt_path,
        ce_dir=ce_dir,
        paper_dir=paper_dir,
        web_dir=web_dir,
        preload=False,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _raw_http_get(port: int, path: str) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


def _http_json_post(port: int, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, str], dict[str, Any]]:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request(
            "POST",
            path,
            body=raw,
            headers={"Content-Type": "application/json", "Content-Length": str(len(raw))},
        )
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


def test_loopback_bind_guard_rejects_non_local_hosts(tmp_path: Path) -> None:
    """Server must refuse 0.0.0.0 and external interfaces to protect local data."""
    for bad_host in ("0.0.0.0", "192.168.1.10", "example.com"):
        with pytest.raises(ValueError, match="loopback"):
            create_server(
                host=bad_host,
                port=0,
                data_dir=tmp_path / "absent",
                ckpt_path=tmp_path / "absent.pt",
                ce_dir=tmp_path / "absent_ce",
                paper_dir=PAPER_DIR,
                web_dir=WEB_DIR,
            )


def test_static_allowlist_traversal_and_security_headers(tmp_path: Path) -> None:
    """Allowlisted routes serve 200; traversal and disallowed paths return 403/404 with hardened headers."""
    server, thread = _start_server(
        data_dir=tmp_path / "no_data",
        ckpt_path=tmp_path / "no_ckpt.pt",
        ce_dir=tmp_path / "no_ce",
    )
    port = server.server_address[1]
    try:
        for route, expected_ct in (
            ("/", "text/html"),
            ("/styles.css", "text/css"),
            ("/app.js", "application/javascript"),
            ("/assets/fig5_vn.svg", "image/svg+xml"),
            ("/assets/fig5_pheme.svg", "image/svg+xml"),
        ):
            status, hdrs, body = _raw_http_get(port, route)
            assert status == 200, f"Failed static route {route}: {status}"
            assert expected_ct in hdrs["content-type"]
            assert hdrs.get("cache-control") == "no-store"
            assert hdrs.get("x-content-type-options") == "nosniff"
            assert "default-src 'self'" in hdrs.get("content-security-policy", "")
            assert len(body) > 20

        for blocked_path in (
            "/../paper/main.tex",
            "/../archive/docs_v1/paper/main.tex",
            "/assets/../../.env",
            "/%2e%2e/src/models/sbi_fagat.py",
            "/assets/other.svg",
            "/paper/results_macro_network_vn.json",
            "/results/results_macro_network_vn.json",
            "/archive/docs_v1/paper/results_macro_network_vn.json",
        ):
            status, hdrs, _ = _raw_http_get(port, blocked_path)
            assert status in (403, 404), f"Expected 403/404 on {blocked_path}, got {status}"
            assert status == 403
            assert hdrs.get("cache-control") == "no-store"
            assert hdrs.get("x-content-type-options") == "nosniff"

        status_404, hdrs_404, _ = _raw_http_get(port, "/does_not_exist")
        assert status_404 == 404
        assert hdrs_404.get("cache-control") == "no-store"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_ci_synthetic_fallback_when_data_and_checkpoint_absent(tmp_path: Path) -> None:
    """When local VN parquet/checkpoint files are missing, serve 2 clearly labeled synthetic presets."""
    server, thread = _start_server(
        data_dir=tmp_path / "missing_vn",
        ckpt_path=tmp_path / "missing_ckpt.pt",
        ce_dir=tmp_path / "missing_ce",
    )
    port = server.server_address[1]
    try:
        st_h, _, raw_h = _raw_http_get(port, "/api/health")
        assert st_h == 200
        health = json.loads(raw_h.decode("utf-8"))
        assert health["status"] == "ok"
        assert health["real_vn_data_available"] is False
        assert health["gnn_checkpoint_loaded"] is False
        assert health["cross_encoder_loaded"] is False
        assert set(health["regime_thresholds"].keys()) == {"q50", "q75", "q90"}

        st_l, _, raw_l = _raw_http_get(port, "/api/tier1/threads")
        assert st_l == 200
        listing = json.loads(raw_l.decode("utf-8"))
        assert listing["is_synthetic_fallback"] is True
        assert listing["count"] == 2
        assert len(listing["threads"]) == 2
        for item in listing["threads"]:
            assert "[Mẫu tổng hợp]" in item["title_snippet"]

        first_id = listing["threads"][0]["cascade_id"]
        st_d, _, raw_d = _raw_http_get(port, f"/api/tier1/thread?id={first_id}")
        assert st_d == 200
        detail = json.loads(raw_d.decode("utf-8"))
        assert detail["meta"]["is_synthetic_fallback"] is True
        assert detail["meta"]["cross_encoder_loaded"] is False
        assert detail["forecast"]["confidence_score"] is None
        assert detail["forecast"]["uncertainty_available"] is False
        assert "early_y_polar" in detail["forecast"]
        assert "irrational_fallacy" not in detail["forecast"]["behavior_counts"]
        assert detail["tree"]["nodes"][0]["stance_class"] == "root"
        assert len(detail["tree"]["nodes"]) >= 10
        assert len(detail["user_graph"]["nodes"]) >= 3
        assert len(detail["user_graph"]["edges"]) >= 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_sandbox_path_contraction_and_custom_input(tmp_path: Path) -> None:
    """Sandbox mode demonstrates Path Contraction, preserves short stances, and flags cross_encoder_loaded=False."""
    server, thread = _start_server(
        data_dir=tmp_path / "missing_vn",
        ckpt_path=CKPT_VN_PATH if CKPT_VN_PATH.is_file() else (tmp_path / "missing_ckpt.pt"),
        ce_dir=tmp_path / "missing_ce",
    )
    port = server.server_address[1]
    try:
        st, _, body = _http_json_post(
            port,
            "/api/tier1/sandbox",
            {"mode": "preset_junk_1", "junk_mode": "contract"},
        )
        assert st == 200
        stats = body["junk_filter_stats"]
        assert stats["mode"] == "contract"
        assert stats["contracted_nodes"] >= 2
        assert stats["dropped_leaves"] >= 1
        assert stats["relinked_edges"] >= 2
        assert body["meta"]["cross_encoder_loaded"] is False
        kept_texts = [n["text"] for n in body["kept_nodes"]]
        assert "Đồng ý" in kept_texts
        assert "Phản đối" in kept_texts
        assert any(e["relinked"] is True for e in body["tree"]["edges"])
        assert len(body["user_graph"]["nodes"]) >= 4
        assert len(body["user_graph"]["edges"]) >= 3

        # Compare against prune mode: Path Contraction preserves descendants of [deleted]
        st_p, _, body_p = _http_json_post(
            port,
            "/api/tier1/sandbox",
            {"mode": "preset_junk_1", "junk_mode": "prune"},
        )
        assert st_p == 200
        assert body_p["junk_filter_stats"]["mode"] == "prune"
        assert body_p["junk_filter_stats"]["contracted_nodes"] == 0
        assert stats["kept_comments"] >= body_p["junk_filter_stats"]["kept_comments"]

        # Preset 2 also runs cleanly and contracts middle-chain junk
        st_2, _, body_2 = _http_json_post(
            port,
            "/api/tier1/sandbox",
            {"mode": "preset_junk_2", "junk_mode": "contract"},
        )
        assert st_2 == 200
        assert body_2["junk_filter_stats"]["contracted_nodes"] >= 2
        assert body_2["junk_filter_stats"]["relinked_edges"] >= 2

        # Custom multi-line pasted text with middle-chain junk
        raw_lines = (
            "c1 (trả lời root): Ủng hộ thử nghiệm từng bước.\n"
            "c2 (trả lời c1): [deleted]\n"
            "c3 (trả lời c2): Đồng ý\n"
            "c4 (trả lời root): Không đồng ý vì thiếu hạ tầng.\n"
            "c5 (trả lời c4): Phản đối\n"
            "c6 (trả lời c1): hóng\n"
        )
        st_c, _, body_c = _http_json_post(
            port,
            "/api/tier1/sandbox",
            {
                "mode": "custom",
                "title": "Thử nghiệm cây hội thoại nhập tay",
                "root_text": "Nội dung bài đăng thử nghiệm",
                "raw_indented_text": raw_lines,
                "junk_mode": "contract",
            },
        )
        assert st_c == 200
        assert body_c["junk_filter_stats"]["contracted_nodes"] >= 1
        assert body_c["junk_filter_stats"]["relinked_edges"] >= 1
        assert body_c["meta"]["cross_encoder_loaded"] is False
        assert "Đồng ý" in [n["text"] for n in body_c["kept_nodes"]]

        # Malformed Reddit URL returns 400 cleanly
        st_bad, _, body_bad = _http_json_post(
            port,
            "/api/tier1/sandbox",
            {"mode": "reddit_url", "reddit_url": "https://reddit.com/../bad", "junk_mode": "contract"},
        )
        assert st_bad == 400
        assert "error" in body_bad

        # Custom structured comments with author_raw="AutoModerator" must be dropped by M6 bot filter
        st_bot, _, body_bot = _http_json_post(
            port,
            "/api/tier1/sandbox",
            {
                "mode": "custom",
                "title": "Kiểm tra lọc bot AutoModerator qua author_raw",
                "root_text": "Thảo luận chính sách công",
                "comments": [
                    {"id": "c1", "parent_id": "root", "text": "Bình luận hợp lệ ủng hộ.", "author": "user_ok"},
                    {"id": "c_bot", "parent_id": "root", "text": "Bình luận tự động của bot cần lọc.", "author_raw": "AutoModerator"},
                    {"id": "c2", "parent_id": "c1", "text": "Phản đối phương án này.", "author_raw": "user_2"},
                ],
                "junk_mode": "contract",
            },
        )
        assert st_bot == 200
        kept_bot_texts = [n["text"] for n in body_bot["kept_nodes"]]
        assert not any("bot cần lọc" in t for t in kept_bot_texts)
        assert any("Bình luận hợp lệ ủng hộ." in t for t in kept_bot_texts)
        assert body_bot["forecast"]["confidence_score"] is None
        assert body_bot["forecast"]["uncertainty_available"] is False
        assert body_bot["forecast"]["has_future_replies"] is False
        assert body_bot["forecast"]["actual_y_polar"] is None
        assert "early_y_polar" in body_bot["forecast"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_real_vn_test_threads_when_local_artifacts_present() -> None:
    """Verify real local VN Test-split loading when data/processed/vn & checkpoint exist."""
    if not (
        (DATA_VN_DIR / "nodes.parquet").is_file()
        and (DATA_VN_DIR / "edges.parquet").is_file()
        and (DATA_VN_DIR / "nlp_features.pt").is_file()
        and (DATA_VN_DIR / "topic_splits.json").is_file()
        and CKPT_VN_PATH.is_file()
    ):
        # Fresh clone / CI without gitignored real parquet: verify helper still passed fallback contract above
        assert not (DATA_VN_DIR / "nlp_features.pt").is_file()
        return

    server, thread = _start_server(
        data_dir=DATA_VN_DIR,
        ckpt_path=CKPT_VN_PATH,
        ce_dir=CE_VN_DIR,
    )
    port = server.server_address[1]
    try:
        st_h, _, raw_h = _raw_http_get(port, "/api/health")
        assert st_h == 200
        health = json.loads(raw_h.decode("utf-8"))
        assert health["real_vn_data_available"] is True
        assert health["gnn_checkpoint_loaded"] is True
        assert health["preextracted_2d_ce_available"] is True

        st_l, _, raw_l = _raw_http_get(port, "/api/tier1/threads")
        assert st_l == 200
        listing = json.loads(raw_l.decode("utf-8"))
        assert listing["is_synthetic_fallback"] is False
        assert listing["count"] == 10
        for item in listing["threads"]:
            assert "[REDACTED" not in item["title_snippet"]
            assert item.get("story_label")
        polars = [t["actual_y_polar"] for t in listing["threads"]]
        assert max(polars) > min(polars)

        first_thread = listing["threads"][0]
        first_id = first_thread["cascade_id"]
        assert first_id != "vn_1nkddei"
        assert first_thread["predicted_total_replies"] > 0
        st_d, _, raw_d = _raw_http_get(port, f"/api/tier1/thread?id={first_id}")
        assert st_d == 200
        detail = json.loads(raw_d.decode("utf-8"))
        assert detail["meta"]["is_synthetic_fallback"] is False
        assert detail["meta"]["cross_encoder_loaded"] is True
        assert detail["meta"]["nlp_backend"] == "preextracted_full_2d_ce"
        assert detail["forecast"]["confidence_score"] is None
        assert detail["forecast"]["uncertainty_available"] is False
        if (Path(__file__).resolve().parents[1] / "checkpoints" / "best_sbifagat_vn_unc.pt").is_file():
            assert detail["forecast"]["unc_model_available"] is True
            assert detail["forecast"]["unc_sigma_size"] > 0.0
            assert detail["forecast"]["unc_sigma_polar"] > 0.0
            assert detail["forecast"]["confidence_band"] in {
                "Tin cậy cao",
                "Tin cậy trung bình",
                "Ca khó — nên xem tay",
            }
        assert "early_y_polar" in detail["forecast"]
        assert "irrational_fallacy" not in detail["forecast"]["behavior_counts"]
        assert detail["tree"]["nodes"][0]["stance_class"] == "root"
        assert len(detail["tree"]["nodes"]) == 21
        assert len(detail["tree"]["edges"]) == 20
        assert len(detail["top_trigger_edges"]) == 5
        assert len(detail["user_graph"]["nodes"]) >= 2
        for node in detail["tree"]["nodes"]:
            assert len(node["author_hash"]) <= 16
            assert "[REDACTED" not in node["text"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_tier2_macro_metrics_match_paper_jsons(tmp_path: Path) -> None:
    """GET /api/tier2/macro serves exact verified results/ VN and PHEME metrics and caveats."""
    server, thread = _start_server(
        data_dir=tmp_path / "no_data",
        ckpt_path=tmp_path / "no_ckpt.pt",
        ce_dir=tmp_path / "no_ce",
    )
    port = server.server_address[1]
    try:
        st, _, raw = _raw_http_get(port, "/api/tier2/macro")
        assert st == 200
        data = json.loads(raw.decode("utf-8"))
        vn = data["corpora"]["vn"]
        pheme = data["corpora"]["pheme"]

        assert round(vn["macro"]["polarization"]["signed_modularity"], 4) == pytest.approx(0.1988, abs=1e-4)
        assert round(pheme["macro"]["polarization"]["signed_modularity"], 4) == pytest.approx(0.4000, abs=1e-4)
        assert vn["macro"]["structural_balance"]["balance_z_score"] == pytest.approx(-15.1737, abs=1e-3)
        assert pheme["macro"]["structural_balance"]["balance_z_score"] == pytest.approx(-4.2971, abs=1e-3)

        vn_tgn_p = PAPER_DIR / "results_signed_link_vn_tgn_v1.json"
        vn_src = json.loads((vn_tgn_p if vn_tgn_p.is_file() else PAPER_DIR / "results_signed_link_vn.json").read_text(encoding="utf-8"))
        ph_tgn_p = PAPER_DIR / "results_signed_link_pheme_tgn_v1.json"
        ph_src = json.loads((ph_tgn_p if ph_tgn_p.is_file() else PAPER_DIR / "results_signed_link_pheme.json").read_text(encoding="utf-8"))

        vn_rows = {r["model"]: r for r in vn["signed_link"]["rows"]}
        pheme_rows = {r["model"]: r for r in pheme["signed_link"]["rows"]}
        assert vn_rows["PriorPairSignPersistence"]["trans_roc_auc"]["mean"] == pytest.approx(
            vn_src["summary_stats"]["PriorPairSignPersistence"]["trans_roc_auc"][0], abs=1e-4
        )
        assert vn_rows["SGCN"]["trans_roc_auc"]["mean"] == pytest.approx(
            vn_src["summary_stats"]["SGCN"]["trans_roc_auc"][0], abs=1e-4
        )
        assert vn_rows["SBiFAGAT-Link"]["trans_roc_auc"]["mean"] == pytest.approx(
            vn_src["summary_stats"]["SBiFAGAT-Link"]["trans_roc_auc"][0], abs=1e-4
        )
        if vn_tgn_p.is_file():
            assert "CausalTGN-Link" in vn_rows
        assert pheme_rows["SiGAT"]["trans_roc_auc"]["mean"] == pytest.approx(
            ph_src["summary_stats"]["SiGAT"]["trans_roc_auc"][0], abs=1e-4
        )
        assert pheme_rows["SBiFAGAT-Link"]["trans_roc_auc"]["mean"] == pytest.approx(
            ph_src["summary_stats"]["SBiFAGAT-Link"]["trans_roc_auc"][0], abs=1e-4
        )
        assert any("212" in c for c in data["caveats"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # Verify fallback to 10-model results_signed_link_{vn,pheme}.json when tgn_v1 JSONs are absent
    fb_paper = tmp_path / "paper_fallback"
    fb_paper.mkdir()
    for fname in (
        "results_macro_network_vn.json",
        "results_macro_network_pheme.json",
        "results_signed_link_vn.json",
        "results_signed_link_pheme.json",
    ):
        (fb_paper / fname).write_text((PAPER_DIR / fname).read_text(encoding="utf-8"), encoding="utf-8")
    srv_fb, th_fb = _start_server(
        data_dir=tmp_path / "no_data_fb",
        ckpt_path=tmp_path / "no_ckpt_fb.pt",
        ce_dir=tmp_path / "no_ce_fb",
        paper_dir=fb_paper,
    )
    try:
        st_fb, _, raw_fb = _raw_http_get(srv_fb.server_address[1], "/api/tier2/macro")
        assert st_fb == 200
        fb_data = json.loads(raw_fb.decode("utf-8"))
        fb_vn_rows = {r["model"]: r for r in fb_data["corpora"]["vn"]["signed_link"]["rows"]}
        assert len(fb_vn_rows) == 10
        assert fb_vn_rows["SGCN"]["trans_roc_auc"]["mean"] == pytest.approx(0.6101, abs=1e-4)
    finally:
        srv_fb.shutdown()
        srv_fb.server_close()
        th_fb.join(timeout=2)


def test_static_web_assets_are_offline_and_clean() -> None:
    """Verify zero CDN links, zero emojis, accessible ARIA tabs, and default-off profanity toggle."""
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    css = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")

    for content in (html, css, js):
        assert "fonts.googleapis.com" not in content
        assert "unpkg.com" not in content
        assert "cdn.jsdelivr.net" not in content
        assert "-13.4%" not in content
        assert "-16.3%" not in content
        for emoji in ("🚀", "✨", "🎨", "⚙️", "🔥"):
            assert emoji not in content

    assert 'role="tablist"' in html
    assert html.count('role="tabpanel"') == 3
    assert 'id="tab-v2"' in html
    assert 'id="panel-v2"' in html
    assert 'id="toggle-profanity-badge">' in html
    assert 'id="kpi-early-polar"' in html
    assert "innerHTML" not in js
    assert "insertAdjacentHTML" not in js
    assert "eval(" not in js
    assert "Ngụy biện / Bẻ lái" not in js
    assert "irrational_fallacy" not in js
    assert "active_graph_users" in js
    assert "largest_signed_wcc_ratio_active" in js
    assert "N/A (disabled)" in js
    assert 'createNode("div", "topic-bar-row")' not in js
    assert 'createNode("li", "topic-bar-row")' in js
    assert 'state.tier1Mode === "sandbox"' in js
    assert 'id="mega-scan-panel"' in html
    assert 'id="mega-comments-section"' in html
    assert 'id="hotspot-branch-bar"' in html
    assert 'id="btn-mega-clear-file"' in html
    assert 'value="unscored"' in html
    assert "MAX_SVG_NODES = 120" in js
    assert "megaCommentsReqSeq" in js


def test_parse_facebook_and_threads_copy_paste_cleanly() -> None:
    """Verify Facebook and Threads UI chrome is stripped while author names hash cleanly and stances survive."""
    from scripts.demo_web_app import (
        _detect_unsupported_social_url,
        _split_root_and_comments_from_raw,
        parse_sandbox_raw_text,
    )

    fb_raw = (
        "Đề xuất lắp camera AI phạt nguội xe máy\n"
        "Nguyễn Minh Tuấn\n"
        "Ủng hộ mạnh, chứ vượt đèn đỏ nguy hiểm quá.\n"
        "Thích · Phản hồi · 2 giờ\n"
        "Xem tất cả 3 phản hồi\n"
        "Trần Thu Hà\n"
        "Đồng ý\n"
        "Thích · Phản hồi · 1 giờ\n"
        "Lê Quốc Bảo\n"
        "hóng\n"
        "12\n"
        "Thích · Phản hồi · 30 phút\n"
    )
    title, root_text, remaining = _split_root_and_comments_from_raw(fb_raw)
    assert "camera AI" in title
    assert "camera AI" in root_text
    fb_comments = parse_sandbox_raw_text(remaining, post_id="fb_test", base_ts=1763400000.0)
    bodies = [c["body"] for c in fb_comments]
    assert bodies == ["Ủng hộ mạnh, chứ vượt đèn đỏ nguy hiểm quá.", "Đồng ý", "hóng"]
    assert all("Thích" not in b and "Nguyễn Minh Tuấn" not in b for b in bodies)
    assert len({c["author_hash"] for c in fb_comments}) == 3

    threads_raw = (
        "minhanh.99 · 3 giờ\n"
        "Không đồng ý tăng học phí đột ngột khi chưa nâng chất lượng.\n"
        "12 lượt thích · 4 phản hồi\n"
        "tuan_dev · 2 giờ\n"
        "Phản đối\n"
        "Thích · Trả lời · 1 giờ\n"
    )
    th_comments = parse_sandbox_raw_text(threads_raw, post_id="th_test", base_ts=1763400000.0)
    assert [c["body"] for c in th_comments] == [
        "Không đồng ý tăng học phí đột ngột khi chưa nâng chất lượng.",
        "Phản đối",
    ]
    assert th_comments[0]["author_hash"] != th_comments[1]["author_hash"]

    assert _detect_unsupported_social_url("https://www.facebook.com/groups/123/posts/456") == "Facebook"
    assert _detect_unsupported_social_url("https://www.threads.net/@user/post/C9abc") == "Threads"
    assert _detect_unsupported_social_url("https://www.reddit.com/r/vozforums/comments/1o02m18") is None


def test_sandbox_and_scan_jobs_social_url_guard_and_auto_split(tmp_path: Path) -> None:
    """FB/Threads URLs fail with honest 400 copy-paste guidance; auto_split_root runs end-to-end."""
    server, thread = _start_server(
        data_dir=tmp_path / "no_data",
        ckpt_path=tmp_path / "no_ckpt.pt",
        ce_dir=tmp_path / "no_ce",
    )
    port = server.server_address[1]
    try:
        for url in (
            "https://www.facebook.com/groups/demo/posts/12345",
            "https://www.threads.com/@demo/post/ABC123",
        ):
            st1, _, b1 = _http_json_post(
                port,
                "/api/tier1/sandbox",
                {"mode": "reddit_url", "reddit_url": url, "junk_mode": "contract"},
            )
            assert st1 == 400
            assert "Ctrl+C" in b1["error"]

            st2, _, b2 = _http_json_post(
                port,
                "/api/tier1/scan_jobs",
                {"mode": "reddit_url", "reddit_url": url, "junk_mode": "contract"},
            )
            assert st2 == 400
            assert "Ctrl+C" in b2["error"]

        fb_paste = (
            "Thử nghiệm bỏ làm việc từ xa để quay lại văn phòng toàn thời gian\n"
            "Nguyễn Văn An\n"
            "Đồng ý quay lại văn phòng để trao đổi nhanh hơn.\n"
            "Thích · Phản hồi · 2 giờ\n"
            "Trần Thị Bình\n"
            "hóng\n"
            "Thích · Phản hồi · 1 giờ\n"
            "Lê Văn Cường\n"
            "Phản đối, tốn thời gian kẹt xe lắm.\n"
            "Thích · Phản hồi · 30 phút\n"
        )
        st_auto, _, body_auto = _http_json_post(
            port,
            "/api/tier1/sandbox",
            {
                "mode": "custom",
                "title": "",
                "root_text": "",
                "raw_indented_text": fb_paste,
                "auto_split_root": True,
                "junk_mode": "contract",
            },
        )
        assert st_auto == 200
        assert "quay lại văn phòng" in body_auto["meta"]["root_title"]
        kept = [n["text"] for n in body_auto["kept_nodes"]]
        assert "Đồng ý quay lại văn phòng để trao đổi nhanh hơn." in kept
        assert "Phản đối, tốn thời gian kẹt xe lắm." in kept
        assert not any("Thích · Phản hồi" in t for t in kept)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_reddit_shortlink_and_arctic_posts_ids_primary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify redd.it shortlinks parse cleanly and Arctic Shift fetches via /posts/ids first."""
    from scripts import predict_live_thread as plt_mod

    assert plt_mod._extract_post_id_from_url("https://redd.it/1ndfgzf") == "1ndfgzf"
    called_urls: list[str] = []

    class _Resp:
        status_code = 200
        headers: dict[str, str] = {}

        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    def _mock_get(url: str, params: Any = None, headers: Any = None, timeout: int = 20):
        del params, headers, timeout
        called_urls.append(url)
        if url.endswith("/posts/ids"):
            return _Resp({"data": [{"id": "1ndfgzf", "title": "Bai VN lon", "selftext": "Noi dung", "author": "op", "created_utc": 1760000000}]})
        if url.endswith("/comments/search"):
            return _Resp({"data": [{"id": "c1", "parent_id": "t3_1ndfgzf", "body": "Dong y", "author": "u1", "created_utc": 1760000010}]})
        return _Resp({"data": []})

    monkeypatch.setattr(plt_mod.requests, "get", _mock_get)
    post, comments = plt_mod.fetch_reddit_thread_paginated("1ndfgzf", max_comments=200)
    assert any(u.endswith("/posts/ids") for u in called_urls)
    assert not any(u.endswith("/posts/search") for u in called_urls)
    assert post["title"] == "Bai VN lon"
    assert len(comments) == 1


def test_vnexpress_live_adapter_reddit_share_and_gnn_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify VnExpress multi-level reply parser, Reddit /s/ redirect + SSRF guard, @mention recovery, and GNN probe."""
    import torch
    from scripts import predict_live_thread as plt_mod
    from scripts.demo_web_app import parse_sandbox_raw_text
    from src.models.sbi_fagat import SBiFAGAT

    assert plt_mod.is_vnexpress_url("https://vnexpress.net/dau-tu-chung-khoan-5149672.html") is True
    assert plt_mod.is_vnexpress_url("https://www.reddit.com/r/vozforums/comments/1ndfgzf/") is False

    # 1. Mock Reddit /s/ redirect resolver (302 -> /comments/1ndfgzf/ + SSRF rejection)
    class _RedirectResp:
        def __init__(self, status_code: int, headers: dict[str, str] | None = None, text: str = "") -> None:
            self.status_code = status_code
            self.headers = headers or {}
            self.text = text

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {}

    def _mock_share_ok(url: str, allow_redirects: bool = False, timeout: int = 8, headers: Any = None):
        del allow_redirects, timeout, headers
        if "/s/htBgMuGWSv" in url:
            return _RedirectResp(302, {"location": "/r/vozforums/comments/1ndfgzf/title_slug/"})
        return _RedirectResp(200)

    monkeypatch.setattr(plt_mod.requests, "get", _mock_share_ok)
    assert plt_mod._extract_post_id_from_url("https://www.reddit.com/r/vozforums/s/htBgMuGWSv") == "1ndfgzf"

    def _mock_share_ssrf(url: str, allow_redirects: bool = False, timeout: int = 8, headers: Any = None):
        del url, allow_redirects, timeout, headers
        return _RedirectResp(302, {"location": "http://127.0.0.1:8765/internal"})

    monkeypatch.setattr(plt_mod.requests, "get", _mock_share_ssrf)
    with pytest.raises(ValueError):
        plt_mod._extract_post_id_from_url("https://www.reddit.com/r/vozforums/s/htBgMuGWSv")

    # 2. Mock VnExpress nested article + get + getreplay
    def _mock_vne_get(url: str, params: Any = None, headers: Any = None, timeout: int = 15, allow_redirects: bool = True):
        del headers, timeout, allow_redirects

        class _VneResp:
            status_code = 200
            headers: dict[str, str] = {}

            def __init__(self, text: str = "", json_data: Any = None) -> None:
                self.text = text
                self._json = json_data or {}

            def raise_for_status(self) -> None:
                return None

            def json(self) -> Any:
                return self._json

        if "index/getreplay" in url:
            return _VneResp(
                json_data={
                    "data": {
                        "items": [
                            {
                                "comment_id": 202,
                                "parent_id": 101,
                                "content": "Phản đối ý kiến trên vì chưa hợp lý.",
                                "userid": 9902,
                                "creation_time": 1760000200,
                            }
                        ]
                    }
                }
            )
        if "usi-saas.vnexpress.net/index/get" in url:
            return _VneResp(
                json_data={
                    "data": {
                        "total": 1,
                        "totalitem": 2,
                        "items": [
                            {
                                "comment_id": 101,
                                "parent_id": 101,
                                "content": "Đồng ý nên thử nghiệm trước.",
                                "userid": 9901,
                                "creation_time": 1760000100,
                                "replys": {"total": 1, "items": []},
                            }
                        ],
                    }
                }
            )
        return _VneResp(text='<title>Tranh luận chính sách mới - VnExpress</title><meta name="description" content="Mô tả bài viết thử nghiệm."/>')

    monkeypatch.setattr(plt_mod.requests, "get", _mock_vne_get)
    vne_post, vne_cmts = plt_mod.fetch_url_thread("https://vnexpress.net/tranh-luan-chinh-sach-moi-5149672.html")
    assert vne_post["title"] == "Tranh luận chính sách mới"
    assert len(vne_cmts) == 2
    assert vne_cmts[0]["parent_id"] == "t3_vne_5149672"
    assert vne_cmts[1]["parent_id"] == "t1_101"

    # 3. Deterministic explicit @mention reply recovery in parse_sandbox_raw_text
    raw_fb = (
        "minhanh.99 · 3 giờ\n"
        "Không đồng ý tăng phí gửi xe.\n"
        "tuan_dev · 2 giờ\n"
        "@minhanh.99 Đồng ý với bạn ở điểm này.\n"
        "hong_ha · 1 giờ\n"
        "Tôi thấy bình thường.\n"
    )
    parsed = parse_sandbox_raw_text(raw_fb, post_id="p1", base_ts=1763400000.0)
    assert len(parsed) == 3
    assert parsed[0]["parent_id"] == "t3_p1"
    assert parsed[1]["parent_id"] == parsed[0]["fullname"]
    assert parsed[2]["parent_id"] == "t3_p1"

    # 4. GNN counterfactual structural probe on real tensor
    from torch_geometric.data import Data

    d_probe = Data(
        x=torch.zeros((3, 778), dtype=torch.float32),
        edge_index_td=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        edge_index_bu=torch.tensor([[1, 2], [0, 1]], dtype=torch.long),
        edge_attr=torch.tensor([[0.6, 0.1], [-0.8, 0.2]], dtype=torch.float32),
        cascade_stats=torch.zeros((1, 8), dtype=torch.float32),
    )
    gnn = SBiFAGAT(in_dim=778, hidden_dim=16, edge_dim=2, use_cascade_stats=True, predict_uncertainty=False)
    probe_res = plt_mod.compute_gnn_structural_probe(gnn, d_probe, checkpoint_loaded=True)
    assert probe_res["available"] is True
    assert probe_res["has_multi_hop"] is True
    assert probe_res["multi_hop_edges"] == 1
    assert "delta_polar_structure" in probe_res and "delta_polar_stance" in probe_res
    assert plt_mod.compute_gnn_structural_probe(gnn, d_probe, checkpoint_loaded=False)["available"] is False


def test_vn_news_adapters_stance_consistency_and_full_comments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify Dan Tri / Tuoi Tre / VnExpress pagination, SSRF generic meta, probe leakage fix, quote consistency & default all-comments."""
    import scripts.predict_live_thread as plt_mod
    from src.nlp.topic_post_analyzer import analyze_large_thread_dynamics, extract_hotspot_branches

    class _MockResp:
        def __init__(self, *, text: str = "", json_data: Any = None, status_code: int = 200) -> None:
            self.text = text
            self._json = json_data
            self.status_code = status_code
            self.encoding = "utf-8"

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise requests.HTTPError(f"HTTP {self.status_code}")

        def json(self) -> Any:
            return self._json

        def iter_content(self, chunk_size: int = 32768):
            del chunk_size
            yield self.text.encode("utf-8")

    # 1. Dan Tri nested adapter + 0-comment friendly error
    def _mock_dt_get(url: str, params: dict[str, Any] | None = None, headers: Any = None, timeout: int = 15, **kwargs: Any) -> _MockResp:
        del headers, timeout, kwargs
        if "listcomment" in url:
            if (params or {}).get("isReply") == "true":
                return _MockResp(
                    json_data={
                        "count": 1,
                        "items": [
                            {
                                "commentId": "9002",
                                "parentId": "9001",
                                "commentContent": "Đúng vậy, đồng tình với ý kiến này.",
                                "userId": "u2",
                                "createdDate": "2026-11-28T08:34:57",
                            }
                        ],
                    }
                )
            if str((params or {}).get("objectId")) == "20261128152439984":
                return _MockResp(json_data={"count": 0, "items": []})
            return _MockResp(
                json_data={
                    "count": 1,
                    "items": [
                        {
                            "commentId": "9001",
                            "parentId": None,
                            "commentContent": "Bình luận gốc trên Dân Trí.",
                            "userId": "u1",
                            "replyCount": 1,
                            "createdDate": "2026-11-28T08:05:28",
                        }
                    ],
                }
            )
        return _MockResp(
            text='<title>Tin thử nghiệm | Báo Dân trí</title><meta name="description" content="Mô tả Dân Trí."/><meta property="article:published_time" content="2026-11-28T07:00:00+07:00"/>'
        )

    monkeypatch.setattr(plt_mod.requests, "get", _mock_dt_get)
    dt_post, dt_cmts = plt_mod.fetch_url_thread("https://dantri.com.vn/xa-hoi/bai-thu-nghiem-20261127105443160.htm")
    assert dt_post["source_platform"] == "dantri"
    assert dt_post["has_real_publish_time"] is True
    assert len(dt_cmts) == 2
    assert dt_cmts[1]["parent_id"] == "t1_9001"
    with pytest.raises(ValueError, match="0 bình luận"):
        plt_mod.fetch_url_thread("https://dantri.com.vn/noi-vu/bai-0-cmt-20261128152439984.htm")

    # 2. Tuoi Tre recursive child_comments adapter
    def _mock_tt_get(url: str, params: dict[str, Any] | None = None, headers: Any = None, timeout: int = 15, **kwargs: Any) -> _MockResp:
        del headers, timeout, kwargs
        if "getlist-comment.api" in url:
            if int((params or {}).get("pageindex") or 1) > 1:
                return _MockResp(json_data={"Success": True, "Data": "[]"})
            items = [
                {
                    "id": "501",
                    "parent_id": "0",
                    "content": "Ý kiến mở đầu Tuổi Trẻ.",
                    "user_id": "tt_u1",
                    "published_date": "2026-11-28T09:00:00",
                    "child_comments": [
                        {
                            "id": "502",
                            "parent_id": "501",
                            "content": "Phản hồi tầng 2 Tuổi Trẻ.",
                            "user_id": "tt_u2",
                            "published_date": "2026-11-28T09:10:00",
                            "child_comments": [],
                        }
                    ],
                }
            ]
            return _MockResp(json_data={"Success": True, "Data": json.dumps(items, ensure_ascii=False)})
        return _MockResp(text='<title>Bài báo mẫu - Tuổi Trẻ Online</title><meta name="description" content="Mô tả Tuổi Trẻ."/>')

    monkeypatch.setattr(plt_mod.requests, "get", _mock_tt_get)
    tt_post, tt_cmts = plt_mod.fetch_url_thread("https://tuoitre.vn/bai-bao-mau-100261128095247352.htm")
    assert tt_post["source_platform"] == "tuoitre"
    assert len(tt_cmts) == 2 and tt_cmts[1]["parent_id"] == "t1_501"

    # 3. VnExpress continues past server-capped <50 page and uses article:published_time
    def _mock_vne_paged(url: str, params: dict[str, Any] | None = None, headers: Any = None, timeout: int = 15, **kwargs: Any) -> _MockResp:
        del headers, timeout, kwargs
        if "index/getreplay" in url:
            return _MockResp(json_data={"data": {"items": []}})
        if "usi-saas.vnexpress.net/index/get" in url:
            off = int((params or {}).get("offset") or 0)
            if off == 0:
                return _MockResp(
                    json_data={
                        "data": {
                            "total": 25,
                            "totalitem": 25,
                            "items": [
                                {"comment_id": str(i), "content": f"Bình luận VNE {i}", "userid": f"u{i}", "creation_time": 1760000100 + i}
                                for i in range(1, 21)
                            ],
                        }
                    }
                )
            return _MockResp(
                json_data={
                    "data": {
                        "total": 25,
                        "totalitem": 25,
                        "items": [
                            {"comment_id": str(i), "content": f"Bình luận VNE {i}", "userid": f"u{i}", "creation_time": 1760000100 + i}
                            for i in range(21, 26)
                        ],
                    }
                }
            )
        return _MockResp(
            text='<title>Tin VnExpress nhiều trang - VnExpress</title><meta property="article:published_time" content="2025-10-09T09:00:00+07:00"/>'
        )

    monkeypatch.setattr(plt_mod.requests, "get", _mock_vne_paged)
    vne_p2, vne_c2 = plt_mod.fetch_url_thread("https://vnexpress.net/tin-nhieu-trang-5149999.html")
    assert len(vne_c2) == 25
    assert vne_p2["has_real_publish_time"] is True

    # 4. Generic SSRF block + No depth-2 double-negation fake pro quotes + hotspot oppose matches s_uv
    with pytest.raises(ValueError):
        plt_mod.fetch_generic_article_meta("http://127.0.0.1:8765/api/health")

    root_n = {"node_id": "r0", "author_hash": "op", "text": "Bài viết thử nghiệm."}
    n1 = {"node_id": "c1", "parent_id": "r0", "author_hash": "u1", "text": "Tôi không đồng tình chút nào với bài viết này.", "created_at_utc": 10.0}
    n2 = {"node_id": "c2", "parent_id": "c1", "author_hash": "u2", "text": "Tôi cũng phản đối mạnh mẽ bình luận trên vì vô lý.", "created_at_utc": 20.0}
    e1 = {"edge_id": "r0->c1", "source_id": "r0", "target_id": "c1", "s_uv": -0.35, "h_uv": 0.1}
    e2 = {"edge_id": "c1->c2", "source_id": "c1", "target_id": "c2", "s_uv": -0.40, "h_uv": 0.2}
    dyn = analyze_large_thread_dynamics(
        root_node=root_n,
        all_nodes=[root_n, n1, n2],
        all_edges=[e1, e2],
        edge_scores={"r0->c1": {"s_uv": -0.35, "h_uv": 0.1}, "c1->c2": {"s_uv": -0.40, "h_uv": 0.2}},
        depth_map={"r0": 0, "c1": 1, "c2": 2},
        lang="vi",
    )
    assert dyn["semantic_understanding"]["top_pro_arguments"] == []
    hbs = extract_hotspot_branches(
        root_id="r0",
        all_nodes=[root_n, n1, n2],
        all_edges=[e1, e2],
        edge_scores={"r0->c1": {"s_uv": -0.35, "h_uv": 0.1}, "c1->c2": {"s_uv": -0.40, "h_uv": 0.2}},
        depth_map={"r0": 0, "c1": 1, "c2": 2},
    )
    assert hbs[0]["oppose_ratio"] == pytest.approx(1.0)

    # 5. Server returns full comment_rows for sandbox and defaults scan_jobs branch to _all_top
    server, thread = _start_server(data_dir=tmp_path / "missing_vn", ckpt_path=tmp_path / "missing.pt", ce_dir=tmp_path / "missing_ce")
    port = server.server_address[1]
    try:
        st_l, _, raw_l = _raw_http_get(port, "/api/tier1/threads")
        assert st_l == 200
        first_cid = json.loads(raw_l.decode("utf-8"))["threads"][0]["cascade_id"]
        st_tc, _, raw_tc = _raw_http_get(port, f"/api/tier1/thread/comments?id={first_cid}&page=1")
        assert st_tc == 200
        tc_body = json.loads(raw_tc.decode("utf-8"))
        assert tc_body["total_items"] >= 10
        assert "stance_totals" in tc_body

        st_sb, _, sb_body = _http_json_post(port, "/api/tier1/sandbox", {"mode": "preset_junk_1", "junk_mode": "contract"})
        assert st_sb == 200
        assert len(sb_body.get("comment_rows") or []) >= 5
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_vnexpress_component_config_fallback_probe_and_ui_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify VnExpress data-component-input/ot probe, interleaved replies, Tuoi Tre pagination, and UI state separation."""
    import scripts.predict_live_thread as plt_mod

    class _Resp:
        def __init__(self, *, text: str = "", json_data: Any = None, status_code: int = 200) -> None:
            self.text = text
            self._json = json_data
            self.status_code = status_code

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._json

    # 1. VnExpress object_type=8 parsed from data-component-input (mirrors 5117416) + interleaved getreplay + userid=0 fallback
    seen_ots: list[int] = []

    def _mock_vne_ot8(url: str, params: Any = None, headers: Any = None, timeout: int = 15, **kwargs: Any) -> _Resp:
        del headers, timeout, kwargs
        if "index/getreplay" in url:
            assert int((params or {}).get("objecttype") or 0) == 8
            return _Resp(
                json_data={
                    "data": {
                        "items": [
                            {
                                "comment_id": 64405901,
                                "parent_id": 64405812,
                                "content": "Cảm ơn em rất nhiều.",
                                "userid": 0,
                                "full_name": "Lan Anh",
                                "creation_time": 1788829000,
                            },
                            {
                                "comment_id": 64405902,
                                "parent_id": 64405812,
                                "content": "Mong các em vững bước.",
                                "userid": 0,
                                "full_name": "Minh Tuấn",
                                "creation_time": 1788829100,
                            },
                        ]
                    }
                }
            )
        if "usi-saas.vnexpress.net/index/get" in url:
            ot = int((params or {}).get("objecttype") or 1)
            seen_ots.append(ot)
            if ot != 8:
                return _Resp(json_data={"data": {"total": 0, "totalitem": 0, "items": []}})
            return _Resp(
                json_data={
                    "data": {
                        "total": 1,
                        "totalitem": 3,
                        "items": [
                            {
                                "comment_id": 64405812,
                                "parent_id": 64405812,
                                "content": "Bài viết xúc động.",
                                "userid": 1062756791,
                                "full_name": "thuyquynhsg318",
                                "creation_time": 1788828547,
                                "replys": {"total": 2, "items": []},
                            }
                        ],
                    }
                }
            )
        html_doc = (
            '<title>Lời hứa trưởng thành - VnExpress</title>'
            '<div class="box_comment_vne" id="box_comment_vne" '
            'data-component-input=\'{"type":"comment","article_id":5117416,"article_type":8,"site_id":1000000,"category_id":1001005,"sign":"abc"}\'></div>'
        )
        return _Resp(text=html_doc)

    monkeypatch.setattr(plt_mod.requests, "get", _mock_vne_ot8)
    post8, cmts8 = plt_mod.fetch_url_thread(
        "https://vnexpress.net/loi-hua-truong-thanh-cua-nhung-dua-tre-mo-coi-5117416.html",
        max_comments=3,
    )
    assert post8["id"] == "vne_5117416"
    assert seen_ots and all(ot == 8 for ot in seen_ots)
    assert len(cmts8) == 3
    assert cmts8[1]["parent_id"] == "t1_64405812"
    assert cmts8[1]["author_hash"] != cmts8[2]["author_hash"]  # userid=0 must not collapse users

    # 2. VnExpress empty box config falls back cleanly across (objecttype, siteid=1000000) pairs
    def _mock_vne_probe(url: str, params: Any = None, headers: Any = None, timeout: int = 15, **kwargs: Any) -> _Resp:
        del headers, timeout, kwargs
        if "index/getreplay" in url:
            return _Resp(json_data={"data": {"items": []}})
        if "usi-saas.vnexpress.net/index/get" in url:
            ot = int((params or {}).get("objecttype") or 1)
            sid = str((params or {}).get("siteid") or "")
            if ot == 3 and sid == "1000000":
                return _Resp(
                    json_data={
                        "data": {
                            "total": 1,
                            "totalitem": 1,
                            "items": [
                                {"comment_id": 7001, "content": "Ảnh quá đẹp.", "userid": 88, "creation_time": 1788830000}
                            ],
                        }
                    }
                )
            return _Resp(json_data={"data": {"total": 0, "totalitem": 0, "items": []}})
        return _Resp(text='<title>Video mẫu - VnExpress</title><meta name="tt_site_id" content="1003834"/>')

    monkeypatch.setattr(plt_mod.requests, "get", _mock_vne_probe)
    _, cmts_probe = plt_mod.fetch_url_thread("https://video.vnexpress.net/video-mau-5149640.html")
    assert len(cmts_probe) == 1 and cmts_probe[0]["body"] == "Ảnh quá đẹp."

    # 3. Tuoi Tre pagination continues past <50 only when page_size (50) is filled, not stopped at 20
    tt_pages_called: list[int] = []

    def _mock_tt_pages(url: str, params: Any = None, headers: Any = None, timeout: int = 15, **kwargs: Any) -> _Resp:
        del headers, timeout, kwargs
        if "getlist-comment.api" in url:
            pidx = int((params or {}).get("pageindex") or 1)
            tt_pages_called.append(pidx)
            if pidx == 1:
                items = [
                    {"id": f"tt{i}", "parent_id": "0", "content": f"Ý kiến số {i}", "user_id": f"u{i}", "published_date": "2026-11-28T09:00:00"}
                    for i in range(1, 51)
                ]
                return _Resp(json_data={"Success": True, "Data": json.dumps(items)})
            items2 = [
                {"id": f"tt{i}", "parent_id": "0", "content": f"Ý kiến số {i}", "user_id": f"u{i}", "published_date": "2026-11-28T09:01:00"}
                for i in range(51, 57)
            ]
            return _Resp(json_data={"Success": True, "Data": json.dumps(items2)})
        return _Resp(text="<title>Tin nhiều trang - Tuổi Trẻ Online</title>")

    monkeypatch.setattr(plt_mod.requests, "get", _mock_tt_pages)
    _, tt_cmts = plt_mod.fetch_url_thread("https://tuoitre.vn/tin-nhieu-trang-100261128095247352.htm")
    assert tt_pages_called == [1, 2]
    assert len(tt_cmts) == 56

    # 4. Static checks: frontend separates pendingScanJobId from activeScanJobId, zoom/modal controls, and CSS scroll containment
    app_js = (Path(__file__).resolve().parents[1] / "web_demo" / "app.js").read_text(encoding="utf-8")
    index_html = (Path(__file__).resolve().parents[1] / "web_demo" / "index.html").read_text(encoding="utf-8")
    styles_css = (Path(__file__).resolve().parents[1] / "web_demo" / "styles.css").read_text(encoding="utf-8")
    assert "pendingScanJobId" in app_js and "scanRunSeq" in app_js and "clearPrefilledNewsMeta" in app_js
    assert "setGraphZoom" in app_js and "fitGraphZoom" in app_js
    assert 'id="prefilled-meta-bar"' in index_html and 'id="btn-clear-prefilled-meta"' in index_html
    assert 'id="btn-graph-zoom-in"' in index_html and 'id="btn-graph-fullscreen"' in index_html
    assert 'id="graph-fullscreen-dialog"' in index_html and 'id="forecast-explain-note"' in index_html
    assert "overscroll-behavior: contain" in styles_css


def test_fetch_generic_article_meta_blocks_ssrf_redirects_and_closes_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fetch_generic_article_meta blocks SSRF redirects across hops and always closes streaming responses."""
    import scripts.predict_live_thread as plt_mod

    def _mock_getaddrinfo(host: str, port: Any = None, *args: Any, **kwargs: Any) -> list[Any]:
        del port, args, kwargs
        if host == "public.example.com":
            return [(2, 1, 6, "", ("93.184.216.34", 0))]
        if host == "internal.example":
            return [(2, 1, 6, "", ("169.254.169.254", 0))]
        if host in {"127.0.0.1", "localhost"}:
            return [(2, 1, 6, "", ("127.0.0.1", 0))]
        raise OSError(f"unexpected host {host}")

    opened: list[Any] = []

    class _StreamResp:
        def __init__(self, *, status_code: int = 200, headers: dict[str, str] | None = None, body: bytes = b"") -> None:
            self.status_code = status_code
            self.headers = headers or {}
            self._body = body
            self.encoding = "utf-8"
            self.closed = False

        def __enter__(self) -> "_StreamResp":
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            del exc_type, exc, tb
            self.closed = True

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def iter_content(self, chunk_size: int = 32768):
            for i in range(0, len(self._body), chunk_size):
                yield self._body[i : i + chunk_size]

    monkeypatch.setattr(plt_mod.socket, "getaddrinfo", _mock_getaddrinfo)

    # Case A: 302 redirect to loopback 127.0.0.1 must be blocked with allow_redirects=False and closed
    def _mock_redirect_loopback(url: str, **kwargs: Any) -> _StreamResp:
        assert kwargs.get("allow_redirects") is False
        r = _StreamResp(status_code=302, headers={"Location": "http://127.0.0.1:8765/api/health"})
        opened.append(r)
        return r

    monkeypatch.setattr(plt_mod.requests, "get", _mock_redirect_loopback)
    with pytest.raises(ValueError, match="nội bộ"):
        plt_mod.fetch_generic_article_meta("https://public.example.com/news")
    assert len(opened) == 1 and opened[0].closed is True

    # Case B: 302 redirect to domain resolving to link-local 169.254.169.254 must be blocked
    opened.clear()

    def _mock_redirect_linklocal(url: str, **kwargs: Any) -> _StreamResp:
        assert kwargs.get("allow_redirects") is False
        r = _StreamResp(status_code=302, headers={"Location": "http://internal.example/latest/meta-data/"})
        opened.append(r)
        return r

    monkeypatch.setattr(plt_mod.requests, "get", _mock_redirect_linklocal)
    with pytest.raises(ValueError, match="IP nội bộ"):
        plt_mod.fetch_generic_article_meta("https://public.example.com/news")
    assert len(opened) == 1 and opened[0].closed is True

    # Case C: 200 public HTML parses title and closes streaming response
    opened.clear()

    def _mock_ok(url: str, **kwargs: Any) -> _StreamResp:
        assert kwargs.get("allow_redirects") is False
        r = _StreamResp(
            status_code=200,
            body="<html><head><title>Bài báo công khai</title></head><body>Nội dung</body></html>".encode("utf-8"),
        )
        opened.append(r)
        return r

    monkeypatch.setattr(plt_mod.requests, "get", _mock_ok)
    meta = plt_mod.fetch_generic_article_meta("https://public.example.com/ok")
    assert meta["title"] == "Bài báo công khai"
    assert len(opened) == 1 and opened[0].closed is True


def test_international_news_adapters_entities_language_and_polarization_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify HTML entity loop, Guardian & HN adapters, EN detection, K=10 routing, and bipolar depth-2 summary."""
    import scripts.predict_live_thread as plt_mod
    from src.nlp.topic_post_analyzer import analyze_large_thread_dynamics

    # 1. Double-escaped HTML entity decoding
    assert plt_mod._strip_html_text("&amp;#039;trăm phần trăm&amp;#039;") == "'trăm phần trăm'"

    # 2. URL matchers for The Guardian & Hacker News
    assert plt_mod.is_guardian_url("https://www.theguardian.com/commentisfree/2026/nov/28/test-slug")
    assert plt_mod.is_guardian_url("https://gu.com/p/x6xhyq")
    assert plt_mod.is_hackernews_url("https://news.ycombinator.com/item?id=50670757")
    assert plt_mod.is_supported_news_url("https://www.theguardian.com/world/2026/nov/28/a-b")
    assert plt_mod.is_supported_news_url("https://news.ycombinator.com/item?id=50670757")
    assert not plt_mod.is_guardian_url("https://evil.example.com/theguardian.com/x")
    assert not plt_mod.is_hackernews_url("https://news.ycombinator.com/newest")

    class _Resp:
        def __init__(self, *, status_code: int = 200, json_data: Any = None, text: str = "") -> None:
            self.status_code = status_code
            self._json = json_data
            self.text = text

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> Any:
            return self._json

    # 3. Mocked The Guardian NextGen JSON + Discussion API (multi-level depth-3 responseTo chaining + ms timestamp)
    def _mock_guardian_get(url: str, **kwargs: Any) -> _Resp:
        del kwargs
        if "api.nextgen.guardianapps.co.uk" in url and "closed-article" in url:
            return _Resp(
                json_data={
                    "config": {
                        "page": {
                            "headline": "Closed comments story",
                            "shortUrlId": "/p/x9clos",
                            "webPublicationDate": 1795860036000,
                            "commentable": False,
                        }
                    }
                }
            )
        if "api.nextgen.guardianapps.co.uk" in url:
            return _Resp(
                json_data={
                    "config": {
                        "page": {
                            "headline": "Cheques debate title",
                            "trailText": "Reader debate summary",
                            "shortUrlId": "/p/x6test",
                            "webPublicationDate": 1795860036000,
                            "commentable": True,
                        }
                    }
                }
            )
        if "discussion.theguardian.com/discussion-api/discussion/p/x6test" in url:
            return _Resp(
                json_data={
                    "status": "ok",
                    "currentPage": 1,
                    "pages": 1,
                    "discussion": {
                        "key": "/p/x6test",
                        "title": "Cheques debate title",
                        "commentCount": 3,
                        "comments": [
                            {
                                "id": "1001",
                                "body": "<p>Cheques are outdated and slow.</p>",
                                "isoDateTime": "2026-11-28T10:05:00Z",
                                "userProfile": {"userId": "u1", "displayName": "Alice"},
                                "responses": [
                                    {
                                        "id": "1002",
                                        "body": "<p>I disagree, older citizens rely on them.</p>",
                                        "isoDateTime": "2026-11-28T10:06:00Z",
                                        "userProfile": {"userId": "u2", "displayName": "Bob"},
                                        "responseTo": {"commentId": "1001"},
                                    },
                                    {
                                        "id": "1003",
                                        "body": "<p>Not true, banks offer free debit cards.</p>",
                                        "isoDateTime": "2026-11-28T10:07:00Z",
                                        "userProfile": {"userId": "u3", "displayName": "Carol"},
                                        "responseTo": {"commentId": "1002"},
                                    },
                                ],
                            }
                        ],
                    },
                }
            )
        raise AssertionError(f"Unexpected Guardian GET {url}")

    monkeypatch.setattr(plt_mod.requests, "get", _mock_guardian_get)
    with pytest.raises(ValueError, match="đóng mục bình luận"):
        plt_mod.fetch_url_thread("https://www.theguardian.com/commentisfree/2026/nov/28/closed-article")

    gd_post, gd_cmts = plt_mod.fetch_url_thread("https://www.theguardian.com/commentisfree/2026/nov/28/cheques-open")
    assert gd_post["source_platform"] == "theguardian"
    assert gd_post["lang_hint"] == "en"
    assert gd_post["created_utc"] == pytest.approx(1795860036.0)
    by_cid = {c["id"]: c for c in gd_cmts}
    assert by_cid["1001"]["parent_id"] == "t3_gd_x6test"
    assert by_cid["1002"]["parent_id"] == "t1_1001"
    assert by_cid["1003"]["parent_id"] == "t1_1002"  # depth-3 chaining preserved

    # 4. Mocked Hacker News Algolia API with deleted intermediate parent preserved
    def _mock_hn_get(url: str, **kwargs: Any) -> _Resp:
        del kwargs
        assert "hn.algolia.com/api/v1/items/50670757" in url
        return _Resp(
            json_data={
                "id": 50670757,
                "title": "Neural networks book taken offline",
                "text": "",
                "author": "hn_submitter",
                "created_at_i": 1795850000,
                "children": [
                    {
                        "id": 2001,
                        "author": None,
                        "text": "",
                        "created_at_i": 1795850100,
                        "children": [
                            {
                                "id": 2002,
                                "author": "reader_a",
                                "text": "<p>I agree this archive is valuable.</p>",
                                "created_at_i": 1795850200,
                                "children": [],
                            }
                        ],
                    }
                ],
            }
        )

    monkeypatch.setattr(plt_mod.requests, "get", _mock_hn_get)
    hn_post, hn_cmts = plt_mod.fetch_url_thread("https://news.ycombinator.com/item?id=50670757")
    assert hn_post["source_platform"] == "hackernews"
    assert hn_post["lang_hint"] == "en"
    hn_map = {c["id"]: c for c in hn_cmts}
    assert hn_map["2001"]["body"] == "[deleted]"
    assert hn_map["2002"]["parent_id"] == "t1_2001"

    # 5. Language detection
    assert plt_mod.detect_thread_language(gd_post, gd_cmts) == "en"
    assert plt_mod.detect_thread_language(hn_post, hn_cmts) == "en"
    assert plt_mod.detect_thread_language({"source_platform": "vnexpress_en", "title": "Economy note"}, []) == "en"
    assert plt_mod.detect_thread_language(
        {"title": "World news debate on energy policy"},
        [{"body": "I strongly disagree with this sudden regulation shift across Europe."}],
    ) == "en"
    assert plt_mod.detect_thread_language(
        {"source_platform": "vnexpress", "title": "Tranh luận về giao thông nội đô"},
        [{"body": "Tôi đồng ý với đề xuất này vì giảm kẹt xe."}],
    ) == "vi"

    # 6. Depth-2 mutual opposition summary must NOT claim one-sided consensus when aligned stances are balanced
    root_row = {"node_id": "root", "is_root": True, "created_at_utc": 100.0, "text": "Bài viết gốc"}
    syn_nodes = [root_row]
    syn_edges = []
    syn_scores: dict[str, dict[str, Any]] = {}
    depth_map = {"root": 0}
    for idx in range(1, 13):
        c1 = f"c{idx}"
        c2 = f"r{idx}"
        syn_nodes.append({"node_id": c1, "parent_id": "root", "is_root": False, "created_at_utc": 100.0 + idx * 10, "author_hash": f"a{idx}", "text": f"Phản đối đề xuất này vì chưa hợp lý ở điểm {idx}"})
        syn_nodes.append({"node_id": c2, "parent_id": c1, "is_root": False, "created_at_utc": 250.0 + idx * 10, "author_hash": f"b{idx}", "text": f"Không đồng ý với bạn, phương án gốc có lý do thực tế {idx}"})
        depth_map[c1] = 1
        depth_map[c2] = 2
        e1 = f"root->{c1}"
        e2 = f"{c1}->{c2}"
        syn_edges.append({"edge_id": e1, "source_id": "root", "target_id": c1, "s_uv": -0.5, "h_uv": 0.1})
        syn_edges.append({"edge_id": e2, "source_id": c1, "target_id": c2, "s_uv": -0.5, "h_uv": 0.1})
        syn_scores[e1] = {"s_uv": -0.5, "h_uv": 0.1, "is_scored": True}
        syn_scores[e2] = {"s_uv": -0.5, "h_uv": 0.1, "is_scored": True}
    lt_res = analyze_large_thread_dynamics(
        root_node=root_row,
        all_nodes=syn_nodes,
        all_edges=syn_edges,
        edge_scores=syn_scores,
        depth_map=depth_map,
        lang="vi",
    )
    assert lt_res["full_y_polar"] >= 0.15
    assert "một chiều" not in lt_res["semantic_understanding"]["summary_vi"].lower()
    assert "nhiều tầng" in lt_res["semantic_understanding"]["summary_vi"].lower()

    # 7. DemoBackend auto-detects EN language & K=10 horizon cleanly in custom sandbox
    from scripts.demo_web_app import DemoBackend

    backend = DemoBackend(
        data_dir=tmp_path / "missing_vn",
        ckpt_path=tmp_path / "missing_vn.pt",
        ce_dir=tmp_path / "missing_ce_vn",
        en_ckpt_path=tmp_path / "missing_en.pt",
        en_ce_dir=tmp_path / "missing_ce_en",
        paper_dir=tmp_path / "results",
        web_dir=Path(__file__).resolve().parents[1] / "web_demo",
        preload=False,
    )
    try:
        sb_en = backend.run_sandbox(
            {
                "mode": "custom",
                "title": "Should cities adopt mandatory congestion pricing?",
                "root_text": "Urban planners propose rush-hour tolls for private vehicles.",
                "raw_indented_text": "\n".join(
                    [f"Commenter {i}: I think this policy needs transparent public transit funding first." for i in range(1, 15)]
                ),
            }
        )
        assert sb_en["meta"]["lang"] == "en"
        assert sb_en["meta"]["model_lang"] == "vi"
        assert sb_en["meta"]["lang_fallback_used"] is True
        assert "Tiếng Việt" in sb_en["meta"]["lang_fallback_warning"]
        assert sb_en["forecast"]["gnn_k_horizon"] == 10
    finally:
        backend.close()


def test_gate1_csrf_lru_section_fastpath_and_tier2_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Gate 1 hardening: CSRF guard, LRU cache, 0ms editorial section, aligned hotspots, and Tab 2 live APIs."""
    import scripts.predict_live_thread as plt_mod
    from src.nlp.topic_post_analyzer import classify_post_topics, extract_hotspot_branches

    # 1. HTML editorial section extraction & 0 ms fast-path (bypassed for custom taxonomy)
    html_doc = '<html><head><meta property="article:section" content="Kinh doanh"><title>Gia vang</title></head></html>'
    sec = plt_mod._extract_html_article_section(html_doc)
    assert sec == "Kinh doanh"

    t_sec = classify_post_topics("Gia vang tang manh", "Phan tich thi truong", article_section=sec, lang="vi")
    assert t_sec["topic_backend"] == "metadata_editorial_section"
    assert t_sec["primary_topic_id"] == "economy_finance"
    assert t_sec["primary_confidence"] == pytest.approx(0.95)

    t_custom = classify_post_topics(
        "Gia vang tang manh",
        "Phan tich thi truong",
        article_section=sec,
        custom_topics="Vang, Chung khoan",
        lang="vi",
    )
    assert t_custom["topic_backend"] != "metadata_editorial_section"

    # 2. extract_hotspot_branches populates root-aligned counts when node_orientations are provided
    branches = extract_hotspot_branches(
        root_id="root",
        all_nodes=[
            {"node_id": "root", "text": "Root"},
            {"node_id": "c1", "text": "Oppose root"},
            {"node_id": "c2", "text": "Oppose c1"},
        ],
        all_edges=[
            {"edge_id": "e1", "source_id": "root", "target_id": "c1", "s_uv": -0.6, "h_uv": 0.1},
            {"edge_id": "e2", "source_id": "c1", "target_id": "c2", "s_uv": -0.6, "h_uv": 0.1},
        ],
        edge_scores={
            "e1": {"s_uv": -0.6, "h_uv": 0.1, "is_scored": True},
            "e2": {"s_uv": -0.6, "h_uv": 0.1, "is_scored": True},
        },
        depth_map={"root": 0, "c1": 1, "c2": 2},
        node_orientations={"root": 1.0, "c1": -0.6, "c2": 0.36},
    )
    assert len(branches) == 1
    assert branches[0]["oppose_count"] == 2
    assert branches[0]["aligned_support_count"] == 1
    assert branches[0]["aligned_oppose_count"] == 1

    # 3. Localhost CSRF, /api/tier2/thread_bridge, /api/tier2/live_session_network, extract_features AMP guard, LRU & cap
    import inspect
    import scripts.demo_web_app as dwa_mod
    import src.nlp.extract_features as ef_mod
    assert "_should_use_fp16_amp" in inspect.getsource(ef_mod.encode_node_embeddings)
    assert "_should_use_fp16_amp" in inspect.getsource(ef_mod.encode_edges_with_cross_encoder)
    assert 'map_location="cpu"' in inspect.getsource(dwa_mod.DemoBackend._get_cached_cross_encoder)

    # Verify news fetcher cap=10000 and truncated_at_cap metadata via mock
    class _VneMockResp:
        def __init__(self, *, text: str = "", json_data: Any = None) -> None:
            self.status_code = 200
            self.text = text
            self._json = json_data
        def raise_for_status(self) -> None:
            return None
        def json(self) -> Any:
            return self._json

    def _mock_vne_cap(url: str, **kwargs: Any) -> _VneMockResp:
        if "usi-saas.vnexpress.net/index/get" in url:
            return _VneMockResp(
                json_data={
                    "error": 0,
                    "data": {
                        "total": 500,
                        "totalitem": 500,
                        "items": [
                            {"comment_id": "901", "content": "Ung ho y kien nay", "creation_time": 1795860100, "full_name": "A"},
                            {"comment_id": "902", "content": "Phan doi de xuat", "creation_time": 1795860200, "full_name": "B"},
                            {"comment_id": "903", "content": "Trung lap", "creation_time": 1795860300, "full_name": "C"},
                        ],
                    },
                }
            )
        return _VneMockResp(text='<html><head><meta property="article:section" content="Thời sự"><title>Tin nong</title></head></html>')

    monkeypatch.setattr(plt_mod.requests, "get", _mock_vne_cap)
    vne_post, vne_cmts = plt_mod.fetch_vnexpress_thread(
        "https://vnexpress.net/tin-nong-4999999.html",
        max_comments=2,
    )
    assert len(vne_cmts) == 2
    assert vne_post["api_total_reported"] == 500
    assert vne_post["truncated_at_cap"] is True
    assert vne_post["article_section"] == "Thời sự"
    assert "cap = max(1, min(10000" in inspect.getsource(plt_mod.fetch_vnexpress_thread)

    srv, th = _start_server(
        data_dir=tmp_path / "missing_vn",
        ckpt_path=tmp_path / "missing_vn.pt",
        ce_dir=tmp_path / "missing_ce_vn",
        paper_dir=PAPER_DIR,
        web_dir=WEB_DIR,
    )
    # Bounded LRU eviction check on DemoBackend._sandbox_preset_cache
    be_ref = srv._backend
    assert be_ref._max_sandbox_preset_cache == 32
    for i_lru in range(36):
        res_lru = be_ref.run_sandbox(
            {"mode": "preset_junk_1", "junk_mode": "contract", "k_horizon": 2 + i_lru}
        )
        assert isinstance(res_lru, dict)
    assert len(be_ref._sandbox_preset_cache) <= 32
    port = srv.server_address[1]
    try:
        # Cross-site Origin must be rejected with HTTP 403
        req_evil = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/tier1/sandbox",
            data=json.dumps({"mode": "preset_junk_1"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_origin:
            urllib.request.urlopen(req_evil, timeout=5)
        assert exc_origin.value.code == 403

        # Sec-Fetch-Site: cross-site must also be rejected with HTTP 403
        req_sfs = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/tier1/sandbox",
            data=json.dumps({"mode": "preset_junk_1"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_sfs:
            urllib.request.urlopen(req_sfs, timeout=5)
        assert exc_sfs.value.code == 403

        # Thread bridge gracefully reports unavailable on offline CI without local VN parquet
        st_b, hdr_b, raw_b = _raw_http_get(port, "/api/tier2/thread_bridge?id=vn_demo_01")
        assert st_b == 200
        assert hdr_b.get("x-frame-options") == "DENY"
        b_data = json.loads(raw_b.decode("utf-8"))
        assert b_data["available"] is False

        # Live Tier 2 endpoint builds signed graph metrics directly from Tab 1 analyzed threads
        live_nodes = [
            {"node_id": "r", "author_hash": "u_op"},
            {"node_id": "c1", "author_hash": "u_a"},
            {"node_id": "c2", "author_hash": "u_b"},
            {"node_id": "c3", "author_hash": "u_c"},
            {"node_id": "c4", "author_hash": "u_d"},
        ]
        live_edges = [
            {"source_id": "r", "target_id": "c1", "s_uv": 0.7, "h_uv": 0.0},
            {"source_id": "r", "target_id": "c2", "s_uv": -0.8, "h_uv": 0.2},
            {"source_id": "c1", "target_id": "c3", "s_uv": 0.6, "h_uv": 0.0},
            {"source_id": "c2", "target_id": "c3", "s_uv": -0.7, "h_uv": 0.3},
            {"source_id": "c1", "target_id": "c4", "s_uv": -0.5, "h_uv": 0.1},
        ]
        st_l, hdr_l, l_data = _http_json_post(
            port,
            "/api/tier2/live_session_network",
            {"threads": [{"cascade_id": "live_test_1", "tree": {"nodes": live_nodes, "edges": live_edges}}]},
        )
        assert st_l == 200
        assert hdr_l.get("x-frame-options") == "DENY"
        assert l_data.get("insufficient_graph") is not True
        assert l_data["signed_strong_pairs"] >= 3
        assert l_data["largest_signed_wcc_nodes"] >= 3
        assert isinstance(l_data.get("top_edges"), list) and len(l_data["top_edges"]) >= 3
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)
        monkeypatch.undo()


def test_v2_walkthrough_ppi_sim_and_async_preload(tmp_path: Path) -> None:
    """Verify GET /api/v2/walkthrough, POST /api/v2/simulate_ppi, and fast non-blocking preload lifecycle."""
    import scripts.demo_web_app as dwa_mod

    # 1. Fast startup lifecycle: preload=False defers heavy load until preload_heavy_assets runs
    backend_fast = dwa_mod.DemoBackend(
        data_dir=tmp_path / "no_data",
        ckpt_path=tmp_path / "no_ckpt.pt",
        ce_dir=tmp_path / "no_ce",
        paper_dir=PAPER_DIR,
        web_dir=WEB_DIR,
        preload=False,
    )
    assert backend_fast._threads_ready is False
    backend_fast._warming_up = True
    assert backend_fast.get_health()["warming_up"] is True
    backend_fast.preload_heavy_assets()
    assert backend_fast._threads_ready is True
    assert backend_fast.get_health()["warming_up"] is False

    # 2. HTTP endpoints /api/v2/walkthrough and /api/v2/simulate_ppi
    srv, th = _start_server(
        data_dir=tmp_path / "no_data_v2",
        ckpt_path=tmp_path / "no_ckpt_v2.pt",
        ce_dir=tmp_path / "no_ce_v2",
        paper_dir=PAPER_DIR,
        web_dir=WEB_DIR,
    )
    port = srv.server_address[1]
    try:
        st_w, _, raw_w = _raw_http_get(port, "/api/v2/walkthrough")
        assert st_w == 200
        raw_w_text = raw_w.decode("utf-8")
        assert "-13.4%" not in raw_w_text
        assert "-16.3%" not in raw_w_text
        walk = json.loads(raw_w_text)
        assert len(walk["pipeline_steps"]) == 4
        assert len(walk["v1_vs_v2_cases"]) == 3
        gcn_cmp = walk["gcn_vs_sbifagat"]
        assert gcn_cmp["distance_sbifagat"] > gcn_cmp["distance_gcn"]
        assert walk["verified_metrics"]["en_qwen3b_lora"]["test_kappa"] == pytest.approx(0.3253, abs=1e-4)
        assert walk["verified_metrics"]["vn_qwen3b_lora"]["val_kappa"] == pytest.approx(0.5440, abs=1e-4)
        assert walk["verified_metrics"]["vn_qwen3b_lora"]["test_120_kappa"] == pytest.approx(0.3640, abs=1e-4)
        assert walk["verified_metrics"]["vn_qwen3b_lora"]["tree_30_pearson_r"] == pytest.approx(0.3500, abs=1e-4)
        assert walk["verified_metrics"]["vn_mdeberta_6k_control"]["test_120_kappa"] == pytest.approx(0.1354, abs=1e-4)

        st_p, _, ppi = _http_json_post(
            port,
            "/api/v2/simulate_ppi",
            {"n_gold": 120, "n_unlabeled": 2000, "teacher_corr": 0.72, "true_bias": 0.25},
        )
        assert st_p == 200
        assert ppi["is_simulation"] is True
        assert ppi["n_gold"] == 120
        assert ppi["n_unlabeled"] == 2000
        assert ppi["ci_width_classical"] > ppi["ci_width_ppi"]
        assert ppi["ci_width_reduction_pct"] > 0.0
        assert len(ppi["classical_ci"]) == 2
        assert len(ppi["ppi_ci"]) == 2
        assert ppi["ppi_ci"][0] <= ppi["true_population_mean"] <= ppi["ppi_ci"][1] + 0.15

        # Invalid n_gold must return HTTP 400
        req_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v2/simulate_ppi",
            data=json.dumps({"n_gold": 5, "n_unlabeled": 500}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_bad:
            urllib.request.urlopen(req_bad, timeout=5)
        assert exc_bad.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)





