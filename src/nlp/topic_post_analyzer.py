"""Zero-shot AI topic classification and full-thread large-post discourse analyzer.

Extends SBi-FAGAT beyond the fixed early-horizon (`K=20` / `K=10`) snapshot so both
research evaluations and the interactive Demo Web MVP can:
  1. Classify arbitrary posts and discussions under either standard Vietnamese/English
     topic taxonomies or user-specified custom topics (`mDeBERTa` zero-shot NLI when
     available, Transformer cosine embedding over `ViSoBERT`/`Twitter-RoBERTa`, or an
     honest deterministic lexical n-gram fallback offline).
  2. Analyze full large discussion trees (`N >> 20`, up to hundreds of replies): track
     how polarization `y_polar` evolves across milestones (`K=5, 10, 20, ..., N`),
     assign quantitative discourse archetypes grounded in VN-Train quantiles, and surface
     key arguments on both sides plus top conflict flashpoints without violating the
     frozen Tier-1 early-horizon evaluation benchmark.
"""

from __future__ import annotations

import math
import re
import threading
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch
import torch.nn.functional as F

from src.data.pyg_dataset import (
    _compute_full_tree_polarization,
    _compute_root_aligned_stances_and_orientations,
)
from src.nlp.dual_edge_scorer import (
    MDEBERTA_NLI_MODEL_NAME,
    _cuda_autocast,
    _resolve_teacher_amp_policy,
)
from src.nlp.extract_features import compute_masked_mean_pooling
from src.utils.text import normalize_nfc

# Canonical empirical future_only y_polar quantiles computed strictly on Train splits
# (zero Val/Test leakage).
# VN: N = 1,050 cascades, K = 20, min_total_replies = 25, topic_splits.json train split only.
VN_POLAR_Q50: float = 0.0927623026072979
VN_POLAR_Q75: float = 0.12019770219922066
VN_POLAR_Q90: float = 0.15035123974084857
# PHEME: N = 1,786 cascades, K = 10, min_total_replies = 15, topic_splits.json train split only.
PHEME_POLAR_Q50: float = 0.06384398415684700
PHEME_POLAR_Q75: float = 0.09671241976320744
PHEME_POLAR_Q90: float = 0.13436114042997360


def get_polar_quantiles(lang: Literal["vi", "en"] = "vi") -> tuple[float, float, float]:
    """Return Train-calibrated `(q50, q75, q90)` polarization thresholds for `vi` or `en`."""
    if str(lang).lower() == "en":
        return (PHEME_POLAR_Q50, PHEME_POLAR_Q75, PHEME_POLAR_Q90)
    return (VN_POLAR_Q50, VN_POLAR_Q75, VN_POLAR_Q90)

DEFAULT_TOPICS_VI: tuple[dict[str, str], ...] = (
    {
        "id": "policy_traffic",
        "label": "Chính sách & Giao thông",
        "description": "Chính sách công, pháp luật, quy định nhà nước, thuế phí và giao thông đô thị đường bộ xe cộ phạt nguội",
    },
    {
        "id": "economy_finance",
        "label": "Kinh tế & Tài chính",
        "description": "Kinh tế, tài chính cá nhân, đầu tư, chứng khoán, ngân hàng, lương giá cả và bất động sản",
    },
    {
        "id": "tech_ai",
        "label": "Công nghệ & AI",
        "description": "Công nghệ thông tin, lập trình phần mềm, trí tuệ nhân tạo AI, dữ liệu, bảo mật và thiết bị số",
    },
    {
        "id": "education_career",
        "label": "Giáo dục & Nghề nghiệp",
        "description": "Giáo dục, đại học, sinh viên, tuyển dụng, việc làm IT, môi trường công sở, hybrid WFH và lương thưởng",
    },
    {
        "id": "society_life",
        "label": "Đời sống & Xã hội",
        "description": "Đời sống xã hội, gia đình, tâm lý, ứng xử cộng đồng, văn hóa tranh luận và các mối quan hệ",
    },
    {
        "id": "health_lifestyle",
        "label": "Sức khỏe & Lối sống",
        "description": "Sức khỏe, y tế, bệnh viện, dinh dưỡng, luyện tập thể thao và thói quen sinh hoạt",
    },
    {
        "id": "entertainment_media",
        "label": "Giải trí & Truyền thông",
        "description": "Giải trí, phim ảnh, âm nhạc, trò chơi điện tử, mạng xã hội và văn hóa đại chúng",
    },
    {
        "id": "news_controversy",
        "label": "Thời sự & Tranh cãi",
        "description": "Tin tức thời sự nóng, sự kiện dư luận, tin đồn kiểm chứng và tranh cãi đa chiều trên mạng",
    },
)

DEFAULT_TOPICS_EN: tuple[dict[str, str], ...] = (
    {
        "id": "policy_traffic",
        "label": "Policy, Law & Governance",
        "description": "Public policy, law, government regulation, policing, civic infrastructure and urban transit",
    },
    {
        "id": "economy_finance",
        "label": "Economy & Finance",
        "description": "Economics, personal finance, markets, inflation, taxation, business and housing",
    },
    {
        "id": "tech_ai",
        "label": "Technology & AI",
        "description": "Software engineering, artificial intelligence, computing hardware, cybersecurity and digital platforms",
    },
    {
        "id": "education_career",
        "label": "Education & Career",
        "description": "Universities, learning, hiring, workplace culture, remote work, engineering teams and careers",
    },
    {
        "id": "society_life",
        "label": "Society & Community",
        "description": "Social norms, family, daily life, interpersonal ethics and community discourse",
    },
    {
        "id": "health_lifestyle",
        "label": "Health & Lifestyle",
        "description": "Public health, medicine, nutrition, mental wellbeing and fitness",
    },
    {
        "id": "entertainment_media",
        "label": "Entertainment & Media",
        "description": "Movies, music, gaming, social media trends and pop culture",
    },
    {
        "id": "news_controversy",
        "label": "Breaking News & Rumors",
        "description": "Breaking news, crisis events, rumor verification, misinformation and public controversy",
    },
)

_SCALE_LABELS_VI: dict[str, str] = {
    "small": "Bài nhỏ / Khởi phát",
    "medium": "Bài trung bình",
    "large": "Bài lớn",
    "mega": "Bài rất lớn / Bùng nổ",
}

_SCALE_LABELS_EN: dict[str, str] = {
    "small": "Small / Early Thread",
    "medium": "Medium Thread",
    "large": "Large Thread",
    "mega": "Mega / Viral Thread",
}

_ARCHETYPE_LABELS_VI: dict[str, str] = {
    "hostile_flamewar": "Xung đột gay gắt / Bùng nổ",
    "bipolar_debate": "Phân cực lưỡng cực rõ rệt",
    "consensus_support": "Đồng thuận tích cực",
    "constructive_critique": "Phản biện ôn hòa / Đa chiều",
    "exploratory_neutral": "Thảo luận trung lập / Trao đổi thông tin",
}

_ARCHETYPE_LABELS_EN: dict[str, str] = {
    "hostile_flamewar": "High-Hostility Flamewar",
    "bipolar_debate": "Bipolar Debate",
    "consensus_support": "Supportive Consensus",
    "constructive_critique": "Constructive Critique",
    "exploratory_neutral": "Exploratory / Neutral Exchange",
}

_TREND_LABELS_VI: dict[str, str] = {
    "escalating": "Gia tăng phân cực theo thời gian",
    "de_escalating": "Hạ nhiệt / Hội tụ dần",
    "stable": "Ổn định quanh ngưỡng ban đầu",
    "single_window": "Chưa đủ bình luận hậu K để đo xu hướng",
}

_TREND_LABELS_EN: dict[str, str] = {
    "escalating": "Escalating polarization over time",
    "de_escalating": "De-escalating / Converging",
    "stable": "Stable around early baseline",
    "single_window": "Insufficient post-K replies for trend",
}

_SPLIT_CUSTOM_TOPICS_RE = re.compile(r"[,;\r\n]+")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_JUNK_LIKE_RE = re.compile(r"^[\W_0-9]+$", re.UNICODE)
_VI_STOPWORDS: frozenset[str] = frozenset(
    {
        "và",
        "là",
        "của",
        "có",
        "cho",
        "với",
        "trong",
        "trên",
        "này",
        "kia",
        "đó",
        "thì",
        "mà",
        "nhưng",
        "nên",
        "vì",
        "nếu",
        "như",
        "khi",
        "đã",
        "đang",
        "sẽ",
        "bị",
        "được",
        "còn",
        "cũng",
        "các",
        "những",
        "một",
        "không",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "about",
        "into",
    }
)

_NLI_LOCK = threading.Lock()
_NLI_CACHE: dict[str, tuple[Any, Any, int, int] | None] = {}
_ENC_CAND_LOCK = threading.Lock()
_ENC_CAND_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")


def _slugify_topic_id(label: str, idx: int) -> str:
    ascii_str = _strip_accents(label).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_str).strip("_")
    return slug[:40] if slug else f"custom_topic_{idx}"


def parse_custom_topics(raw_topics: str | Sequence[str] | None) -> list[dict[str, str]]:
    """Parse user-defined custom topics from comma/newline string or list, deduplicated <= 16."""
    if raw_topics is None:
        return []
    if isinstance(raw_topics, str):
        raw_items = _SPLIT_CUSTOM_TOPICS_RE.split(raw_topics)
    elif isinstance(raw_topics, Sequence):
        raw_items = []
        for item in raw_topics:
            if item is not None:
                raw_items.extend(_SPLIT_CUSTOM_TOPICS_RE.split(str(item)))
    else:
        raise ValueError(f"Unsupported custom_topics type: {type(raw_topics).__name__}")

    topics: list[dict[str, str]] = []
    seen_low: set[str] = set()
    used_ids: set[str] = set()
    for item in raw_items:
        cleaned = " ".join(normalize_nfc(str(item)).split()).strip()
        if not cleaned or len(cleaned) > 120:
            continue
        low = cleaned.lower()
        if low in seen_low:
            continue
        seen_low.add(low)
        tid = _slugify_topic_id(cleaned, len(topics) + 1)
        if tid in used_ids:
            tid = f"{tid}_{len(topics) + 1}"
        used_ids.add(tid)
        topics.append({"id": tid, "label": cleaned, "description": cleaned})
        if len(topics) >= 16:
            break
    return topics


def _build_topic_context_text(
    title: str,
    body: str,
    reply_snippets: Sequence[str],
    *,
    max_chars: int = 1200,
) -> str:
    clean_title = " ".join(normalize_nfc(title or "").split())
    clean_body = " ".join(normalize_nfc(body or "").split())
    parts: list[str] = []
    if clean_title:
        parts.append(clean_title)
    if clean_body and clean_body.lower() != clean_title.lower():
        parts.append(clean_body)
    valid_replies = [
        " ".join(normalize_nfc(str(r)).split())
        for r in reply_snippets
        if r and len(" ".join(str(r).split())) >= 8
    ]
    if valid_replies:
        parts.append(" | ".join(valid_replies[:5]))
    joined = ". ".join(parts).strip()
    return joined[:max_chars] if len(joined) > max_chars else joined


def _resolve_nli_indices(config: Any) -> tuple[int, int]:
    """Extract `(entailment_idx, contradiction_idx)` from HF NLI `config.label2id`."""
    label2id = getattr(config, "label2id", None) or {}
    norm_map = {str(k).strip().lower(): int(v) for k, v in label2id.items()}
    ent_idx = norm_map.get("entailment", 0)
    con_idx = norm_map.get("contradiction", 2)
    return int(ent_idx), int(con_idx)


def _get_cached_nli_model(
    model_name: str = MDEBERTA_NLI_MODEL_NAME,
    *,
    allow_download: bool = False,
) -> tuple[Any, Any, int, int] | None:
    """Lazy-load NLI classifier strictly from local cache unless `allow_download=True`."""
    with _NLI_LOCK:
        if model_name in _NLI_CACHE and (_NLI_CACHE[model_name] is not None or not allow_download):
            return _NLI_CACHE[model_name]

        local_only = not allow_download
        if local_only and not Path(model_name).exists():
            import os

            hf_hub_env = os.environ.get("HF_HUB_CACHE")
            hf_home_env = os.environ.get("HF_HOME")
            if hf_hub_env:
                hf_hub = Path(hf_hub_env)
            elif hf_home_env:
                hf_hub = Path(hf_home_env) / "hub"
            else:
                hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
            snap_dir = hf_hub / f"models--{model_name.replace('/', '--')}" / "snapshots"
            if not snap_dir.is_dir() or not any(snap_dir.iterdir()):
                _NLI_CACHE[model_name] = None
                return None
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, local_files_only=local_only
            )
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            ent_idx, con_idx = _resolve_nli_indices(model.config)
            bundle = (model, tok, ent_idx, con_idx)
            _NLI_CACHE[model_name] = bundle
            return bundle
        except Exception:
            if not allow_download:
                _NLI_CACHE[model_name] = None
            return None


def _score_topics_with_nli(
    context_text: str,
    candidates: Sequence[Mapping[str, str]],
    *,
    nli_bundle: tuple[Any, Any, int, int],
    lang: str,
    device: torch.device,
) -> tuple[list[float], list[float]]:
    model, tok, ent_idx, con_idx = nli_bundle
    if lang == "en":
        hypotheses = [f"This text is about {c['label']}." for c in candidates]
    else:
        hypotheses = [f"Văn bản này nói về {c['label']}." for c in candidates]

    with _NLI_LOCK:
        use_amp, amp_dtype = _resolve_teacher_amp_policy(model, device)
        try:
            model = model.to(device)
            enc = tok(
                [context_text] * len(candidates),
                hypotheses,
                padding=True,
                truncation=True,
                max_length=192,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad(), _cuda_autocast(use_amp, dtype=amp_dtype):
                logits = model(**enc).logits.float()
            diff = logits[:, ent_idx] - logits[:, con_idx]
            relevances = torch.sigmoid(diff).detach().cpu().tolist()
            scores = F.softmax(diff / 1.5, dim=0).detach().cpu().tolist()
        finally:
            if device.type == "cuda" and torch.cuda.is_available():
                try:
                    model.to("cpu")
                except Exception:
                    pass
                torch.cuda.empty_cache()
    return [float(s) for s in scores], [float(r) for r in relevances]


def _score_topics_with_encoder(
    context_text: str,
    candidates: Sequence[Mapping[str, str]],
    *,
    node_encoder: Any,
    node_tokenizer: Any,
    device: torch.device,
) -> tuple[list[float], list[float]]:
    try:
        target_dev = next(node_encoder.parameters()).device
    except StopIteration:
        target_dev = device

    cand_texts = [f"{c['label']}: {c['description']}" for c in candidates]
    cache_key = (id(node_encoder), str(target_dev), tuple(cand_texts))
    with _ENC_CAND_LOCK:
        cached_cand_vecs = _ENC_CAND_CACHE.get(cache_key)

    node_encoder.eval()
    if cached_cand_vecs is not None:
        enc_ctx = node_tokenizer(
            [context_text],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        enc_ctx = {k: v.to(target_dev) for k, v in enc_ctx.items()}
        with torch.no_grad():
            out = node_encoder(**enc_ctx)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            ctx_vec = F.normalize(compute_masked_mean_pooling(hidden, enc_ctx["attention_mask"]), p=2, dim=-1)
        cand_vecs = cached_cand_vecs.to(target_dev)
    else:
        all_texts = [context_text] + cand_texts
        enc = node_tokenizer(
            all_texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        enc = {k: v.to(target_dev) for k, v in enc.items()}
        with torch.no_grad():
            out = node_encoder(**enc)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            pooled = compute_masked_mean_pooling(hidden, enc["attention_mask"])
            pooled = F.normalize(pooled, p=2, dim=-1)
        ctx_vec = pooled[0:1]
        cand_vecs = pooled[1:]
        with _ENC_CAND_LOCK:
            if len(_ENC_CAND_CACHE) >= 64:
                _ENC_CAND_CACHE.clear()
            _ENC_CAND_CACHE[cache_key] = cand_vecs.detach().cpu()

    sims = torch.matmul(cand_vecs, ctx_vec.squeeze(0))
    relevances = ((sims + 1.0) * 0.5).clamp(0.0, 1.0).detach().cpu().tolist()
    scores = F.softmax(sims / 0.08, dim=0).detach().cpu().tolist()
    return [float(s) for s in scores], [float(r) for r in relevances]


def _lexical_feature_weights(text: str) -> Counter[str]:
    norm = normalize_nfc(text).lower()
    raw_tokens = [t for t in _WORD_RE.findall(norm) if len(t) >= 2 and t not in _VI_STOPWORDS]
    ascii_tokens = [_strip_accents(t) for t in raw_tokens]

    weights: Counter[str] = Counter()
    for t in raw_tokens:
        weights[f"w:{t}"] += 2.2
    for t in ascii_tokens:
        weights[f"a:{t}"] += 1.4
    for a, b in zip(ascii_tokens, ascii_tokens[1:]):
        weights[f"bi:{a}_{b}"] += 2.5

    compact = " ".join(ascii_tokens)
    for n in (3, 4):
        if len(compact) >= n:
            for i in range(len(compact) - n + 1):
                gram = compact[i : i + n]
                if " " not in gram:
                    weights[f"c{n}:{gram}"] += 0.35
    return weights


def _score_topics_lexical(
    context_text: str,
    candidates: Sequence[Mapping[str, str]],
) -> tuple[list[float], list[float]]:
    ctx_w = _lexical_feature_weights(context_text)
    ctx_norm = math.sqrt(sum(v * v for v in ctx_w.values()))
    ctx_ascii = _strip_accents(context_text.lower())
    sims: list[float] = []
    for c in candidates:
        c_desc = f"{c['label']} {c['description']}"
        cand_w = _lexical_feature_weights(c_desc)
        cand_norm = math.sqrt(sum(v * v for v in cand_w.values()))
        if ctx_norm <= 1e-8 or cand_norm <= 1e-8:
            sim = 0.0
        else:
            dot = sum(val * cand_w[k] for k, val in ctx_w.items() if k in cand_w)
            sim = dot / (ctx_norm * cand_norm)
        label_ascii = _strip_accents(c["label"].lower()).strip()
        if label_ascii and len(label_ascii) >= 2:
            if re.search(rf"(?<![a-z0-9]){re.escape(label_ascii)}(?![a-z0-9])", ctx_ascii):
                sim += 0.35
        sims.append(float(sim))

    max_sim = max(sims) if sims else 0.0
    logits = [10.0 * (s - max_sim) for s in sims]
    exps = [math.exp(max(-30.0, min(0.0, lg))) for lg in logits]
    total = sum(exps) or 1.0
    scores = [e / total for e in exps]
    relevances = [min(1.0, max(0.0, s / 0.45)) for s in sims]
    return scores, relevances


_EDITORIAL_SECTION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("policy_traffic", ("xe", "o to", "xe may", "xe dien", "phuong tien", "phap luat", "giao thong", "chinh tri", "law", "politics", "policy", "us news", "uk news", "world news")),
    ("economy_finance", ("kinh doanh", "kinh te", "tai chinh", "chung khoan", "bat dong san", "business", "economy", "finance", "markets", "money")),
    ("tech_ai", ("cong nghe", "so hoa", "khoa hoc", "khoa hoc cong nghe", "tech", "technology", "science", "ai")),
    ("education_career", ("giao duc", "tuyen sinh", "du hoc", "viec lam", "education", "careers", "work")),
    ("health_lifestyle", ("suc khoe", "y te", "the thao", "health", "wellbeing", "sport", "sports")),
    ("entertainment_media", ("giai tri", "van hoa", "nghe thuat", "du lich", "entertainment", "culture", "film", "music", "games", "media", "travel")),
    ("news_controversy", ("thoi su", "the gioi", "goc nhin", "y kien", "binh luan", "news", "world", "opinion", "commentisfree")),
    ("society_life", ("doi song", "nhip song", "gia dinh", "ban doc", "tam su", "xa hoi", "life", "lifestyle", "society", "community")),
)


def _match_editorial_section(
    section: str | None,
    candidates: Sequence[Mapping[str, str]],
) -> str | None:
    """Map an editorial HTML/API section string to a standard taxonomy candidate ID in 0 ms."""
    raw = str(section or "").strip()
    if not raw:
        return None
    norm = re.sub(r"[^a-z0-9]+", " ", _strip_accents(raw.lower())).strip()
    if not norm:
        return None
    cand_ids = {str(c.get("id") or "") for c in candidates}
    tokens = set(norm.split())
    for topic_id, aliases in _EDITORIAL_SECTION_RULES:
        if topic_id not in cand_ids:
            continue
        for alias in aliases:
            if " " in alias:
                if alias in norm:
                    return topic_id
            elif alias in tokens:
                return topic_id
    return None


def classify_post_topics(
    title: str,
    body: str = "",
    *,
    reply_snippets: Sequence[str] = (),
    custom_topics: str | Sequence[str] | None = None,
    article_section: str | None = None,
    lang: Literal["vi", "en"] = "vi",
    backend: Literal["auto", "nli", "embedding", "lexical"] = "auto",
    node_encoder: Any = None,
    node_tokenizer: Any = None,
    allow_nli_download: bool = False,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Classify post & early replies across default or arbitrary user-defined topics.

    Explicitly records `topic_backend` and `transformer_topic_loaded` so callers and
    the UI never misrepresent offline lexical fallback as Transformer inference.
    """
    if lang not in {"vi", "en"}:
        raise ValueError(f"Unsupported lang={lang!r}; expected 'vi' or 'en'")
    if backend not in {"auto", "nli", "embedding", "lexical"}:
        raise ValueError(f"Unsupported topic backend={backend!r}")

    parsed_custom = parse_custom_topics(custom_topics)
    is_custom = len(parsed_custom) > 0
    candidates: list[dict[str, str]] = (
        parsed_custom
        if is_custom
        else [dict(t) for t in (DEFAULT_TOPICS_VI if lang == "vi" else DEFAULT_TOPICS_EN)]
    )

    matched_sec_id = _match_editorial_section(article_section, candidates) if not is_custom else None
    if matched_sec_id is not None and backend != "lexical":
        rem_n = max(1, len(candidates) - 1)
        rem_score = 0.05 / float(rem_n) if len(candidates) > 1 else 0.0
        ranked_sec: list[dict[str, Any]] = []
        for cand in candidates:
            is_hit = cand["id"] == matched_sec_id
            ranked_sec.append(
                {
                    "id": cand["id"],
                    "label": cand["label"],
                    "description": cand["description"],
                    "score": round(0.95 if is_hit else rem_score, 4),
                    "relevance": round(0.95 if is_hit else 0.1, 4),
                }
            )
        ranked_sec.sort(key=lambda item: (-item["score"], -item["relevance"], item["label"]))
        top_sec = ranked_sec[0]
        return {
            "primary_topic": top_sec["label"],
            "primary_topic_id": top_sec["id"],
            "primary_confidence": round(float(top_sec["score"]), 4),
            "secondary_topics": [],
            "is_custom_taxonomy": False,
            "topic_backend": "metadata_editorial_section",
            "editorial_section_raw": str(article_section or "").strip(),
            "transformer_topic_loaded": True,
            "topics": ranked_sec,
        }

    context_text = _build_topic_context_text(title, body, reply_snippets)
    target_device = device or torch.device("cpu")

    used_backend = "lexical_ngram_fallback"
    scores: list[float] | None = None
    relevances: list[float] | None = None

    if context_text and backend in {"auto", "nli"}:
        nli_bundle = _get_cached_nli_model(
            MDEBERTA_NLI_MODEL_NAME,
            allow_download=bool(allow_nli_download and backend in {"auto", "nli"}),
        )
        if nli_bundle is not None:
            try:
                scores, relevances = _score_topics_with_nli(
                    context_text,
                    candidates,
                    nli_bundle=nli_bundle,
                    lang=lang,
                    device=target_device,
                )
                used_backend = "mdeberta_zero_shot_nli"
            except Exception:
                scores = None

    if scores is None and context_text and backend in {"auto", "embedding"}:
        if node_encoder is not None and node_tokenizer is not None:
            try:
                scores, relevances = _score_topics_with_encoder(
                    context_text,
                    candidates,
                    node_encoder=node_encoder,
                    node_tokenizer=node_tokenizer,
                    device=target_device,
                )
                used_backend = "transformer_cosine_embedding"
            except Exception:
                scores = None

    if scores is None or relevances is None:
        if context_text:
            scores, relevances = _score_topics_lexical(context_text, candidates)
        else:
            uniform = 1.0 / float(len(candidates))
            scores = [uniform] * len(candidates)
            relevances = [0.0] * len(candidates)
        used_backend = "lexical_ngram_fallback"

    ranked: list[dict[str, Any]] = []
    for cand, sc, rel in zip(candidates, scores, relevances):
        ranked.append(
            {
                "id": cand["id"],
                "label": cand["label"],
                "description": cand["description"],
                "score": round(float(sc), 4),
                "relevance": round(float(rel), 4),
            }
        )
    ranked.sort(key=lambda item: (-item["score"], -item["relevance"], item["label"]))

    top = ranked[0]
    secondary = [item["label"] for item in ranked[1:3] if item["score"] >= 0.15]

    return {
        "primary_topic": top["label"],
        "primary_topic_id": top["id"],
        "primary_confidence": round(float(top["score"]), 4),
        "secondary_topics": secondary,
        "is_custom_taxonomy": is_custom,
        "topic_backend": used_backend,
        "transformer_topic_loaded": used_backend != "lexical_ngram_fallback",
        "topics": ranked,
    }


def _classify_scale_tier(total_replies: int) -> tuple[str, str]:
    if total_replies >= 300:
        return "mega", _SCALE_LABELS_VI["mega"]
    if total_replies >= 100:
        return "large", _SCALE_LABELS_VI["large"]
    if total_replies >= 25:
        return "medium", _SCALE_LABELS_VI["medium"]
    return "small", _SCALE_LABELS_VI["small"]


def _classify_post_archetype(
    full_polar: float,
    *,
    support_ratio: float,
    oppose_ratio: float,
    hostile_ratio: float,
    total_replies: int,
    lang: Literal["vi", "en"] = "vi",
) -> tuple[str, str, str]:
    _, q75, q90 = get_polar_quantiles(lang)
    q50, _, _ = get_polar_quantiles(lang)
    if total_replies == 0:
        key = "exploratory_neutral"
    elif hostile_ratio >= 0.20 or (full_polar >= q90 and hostile_ratio >= 0.12):
        key = "hostile_flamewar"
    elif full_polar >= q75 or (support_ratio >= 0.20 and oppose_ratio >= 0.20):
        key = "bipolar_debate"
    elif support_ratio >= 0.45 and oppose_ratio <= 0.15 and hostile_ratio < 0.10:
        key = "consensus_support"
    elif oppose_ratio >= 0.25 or full_polar >= q50:
        key = "constructive_critique"
    else:
        key = "exploratory_neutral"
    return key, _ARCHETYPE_LABELS_VI[key], _ARCHETYPE_LABELS_EN[key]


def extract_hotspot_branches(
    *,
    root_id: str,
    all_nodes: Sequence[Mapping[str, Any]],
    all_edges: Sequence[Mapping[str, Any]],
    edge_scores: Mapping[str, Mapping[str, Any]],
    depth_map: Mapping[str, int],
    node_orientations: Mapping[str, float] | None = None,
    top_k: int = 5,
    max_nodes_per_branch: int = 80,
) -> list[dict[str, Any]]:
    """Rank top-k depth-1 discussion branches by heated debate volume and cap subtree size for lag-free SVG."""
    if top_k < 1 or max_nodes_per_branch < 2:
        return []

    node_by_id: dict[str, Mapping[str, Any]] = {str(n["node_id"]): n for n in all_nodes}
    children_adj: dict[str, list[str]] = {str(n["node_id"]): [] for n in all_nodes}
    parent_of: dict[str, str] = {}
    edge_score_by_target: dict[str, tuple[float, float]] = {}
    scored_target_ids: set[str] = set()

    for e in all_edges:
        src = str(e["source_id"])
        dst = str(e["target_id"])
        eid = str(e.get("edge_id") or f"{src}->{dst}")
        children_adj.setdefault(src, []).append(dst)
        children_adj.setdefault(dst, [])
        parent_of[dst] = src
        sc = edge_scores.get(eid) or {}
        if sc.get("is_scored", True) is False:
            continue
        scored_target_ids.add(dst)
        s_uv = float(sc.get("s_uv", e.get("s_uv", 0.0)))
        h_uv = float(sc.get("h_uv", e.get("h_uv", 0.0)))
        edge_score_by_target[dst] = (s_uv, h_uv)

    root_children = list(dict.fromkeys(children_adj.get(root_id, ())))
    if not root_children:
        return []

    ori_map = node_orientations or {}
    from collections import deque

    branches: list[dict[str, Any]] = []
    for lead_id in root_children:
        if lead_id not in node_by_id:
            continue
        subtree_ids: list[str] = []
        seen_b: set[str] = {root_id, lead_id}
        q: deque[str] = deque([lead_id])
        max_b_depth = int(depth_map.get(lead_id, 1))
        while q:
            curr = q.popleft()
            subtree_ids.append(curr)
            d_val = int(depth_map.get(curr, 1))
            if d_val > max_b_depth:
                max_b_depth = d_val
            for ch in children_adj.get(curr, ()):
                if ch not in seen_b:
                    seen_b.add(ch)
                    q.append(ch)

        size = len(subtree_ids)
        if size == 0:
            continue

        sup_c = opp_c = neu_c = hos_c = 0
        aligned_sup_c = aligned_opp_c = aligned_neu_c = 0
        for nid in subtree_ids:
            if nid not in scored_target_ids:
                continue
            s_uv, h_uv = edge_score_by_target.get(nid, (0.0, 0.0))
            if s_uv > 0.1:
                sup_c += 1
            elif s_uv < -0.1:
                opp_c += 1
            else:
                neu_c += 1
            if h_uv >= 0.5:
                hos_c += 1
            ori_v = float(ori_map.get(nid, s_uv)) if nid in ori_map else s_uv
            if ori_v > 0.1:
                aligned_sup_c += 1
            elif ori_v < -0.1:
                aligned_opp_c += 1
            else:
                aligned_neu_c += 1

        scored_branch_n = sup_c + opp_c + neu_c
        ratio_denom = float(max(1, scored_branch_n))
        opp_ratio = opp_c / ratio_denom if scored_branch_n > 0 else 0.0
        hos_ratio = hos_c / ratio_denom if scored_branch_n > 0 else 0.0
        heat_score = float(size) * (0.5 + opp_ratio + hos_ratio)

        # Select connected representative nodes <= max_nodes_per_branch:
        # prioritize shallow BFS backbone + highest intensity nodes with ancestor closure.
        target_cap = max(2, int(max_nodes_per_branch))
        selected_set: set[str] = {root_id, lead_id}
        selected_order: list[str] = [root_id, lead_id]

        scored_desc = sorted(
            [nid for nid in subtree_ids if nid != lead_id],
            key=lambda nid: (
                nid not in scored_target_ids,
                int(depth_map.get(nid, 999)) > 3,
                -(edge_score_by_target.get(nid, (0.0, 0.0))[1] + abs(edge_score_by_target.get(nid, (0.0, 0.0))[0])),
                int(depth_map.get(nid, 999)),
                nid,
            ),
        )
        for nid in scored_desc:
            if len(selected_order) >= target_cap:
                break
            chain: list[str] = []
            curr = nid
            visited_chain: set[str] = set()
            while curr and curr not in selected_set and curr not in visited_chain:
                visited_chain.add(curr)
                chain.append(curr)
                curr = parent_of.get(curr, "")
            if curr in selected_set and len(selected_order) + len(chain) <= target_cap:
                for anc in reversed(chain):
                    if anc not in selected_set:
                        selected_set.add(anc)
                        selected_order.append(anc)

        lead_txt = " ".join(str(node_by_id[lead_id].get("text") or "").split())
        if len(lead_txt) > 140:
            lead_txt = lead_txt[:139].rstrip() + "…"

        branches.append(
            {
                "branch_id": lead_id,
                "lead_text": lead_txt,
                "size": size,
                "support_count": sup_c,
                "oppose_count": opp_c,
                "neutral_count": neu_c,
                "aligned_support_count": aligned_sup_c,
                "aligned_oppose_count": aligned_opp_c,
                "aligned_neutral_count": aligned_neu_c,
                "hostile_count": hos_c,
                "oppose_ratio": round(opp_ratio, 4),
                "hostile_ratio": round(hos_ratio, 4),
                "max_depth": max_b_depth,
                "heat_score": round(heat_score, 3),
                "node_ids": selected_order,
                "truncated_for_view": size > max(0, target_cap - 1),
            }
        )

    branches.sort(key=lambda b: (-float(b["heat_score"]), -int(b["size"]), str(b["branch_id"])))
    return branches[:top_k]


_COMP_SPLIT_RE = re.compile(
    r"^\s*([^:\n–—-]{3,60}?)\s+(?:và|với|vs\.?|versus|hay)\s+([^:\n–—-]{3,60}?)(?:\s*[-–—:,|]|$)",
    flags=re.IGNORECASE | re.UNICODE,
)
_COMP_TITLE_CUE_RE = re.compile(
    r"(?:cuộc chiến|đối đầu|so sánh|so găng|kẻ tám lạng|chọn\s+.+\s+hay|cạnh tranh|\bvs\.?\b|\bversus\b)",
    flags=re.IGNORECASE | re.UNICODE,
)
_POS_OPINION_RE = re.compile(
    r"(?<![a-z0-9])("
    r"thich|ung|dinh|ngon|tot|on|em|tuyet|hay|tien|tien loi|phu khap|rong|nhanh|linh hoat|toi uu|"
    r"tu hao|ung ho|chuan|dang|loi the|hon han|nhinh hon|do|gon|muot|ben|ok|tuyet voi|manh|khoe|"
    r"better|best|love|prefer|great|smooth|faster|reliable|superior"
    r")(?![a-z0-9])",
    flags=re.IGNORECASE,
)
_NEG_OPINION_RE = re.compile(
    r"(?<![a-z0-9])("
    r"kem|te|yeu|diem yeu|thieu|it qua|cho|mon moi|hao pin|kinh khung|ngai|chua|bat tien|cham|"
    r"dat|xau|loi|hong|kho canh tranh|che|do|lat nhat|thua|hoi nho|yeu hon|"
    r"worse|worst|bad|slow|weak|lack|overpriced|inferior|avoid"
    r")(?![a-z0-9])",
    flags=re.IGNORECASE,
)


def _build_entity_aliases(entity_name: str, other_name: str) -> list[str]:
    clean_self = normalize_nfc(entity_name).strip()
    norm_self = _strip_accents(clean_self.lower())
    norm_other = _strip_accents(normalize_nfc(other_name).lower())
    stop = {"xe", "may", "dien", "dong", "chiec", "mau", "phien", "ban", "the", "new", "vs"}
    aliases: list[str] = []
    if len(norm_self) >= 3:
        aliases.append(norm_self)
    raw_toks = re.findall(r"[A-Za-zÀ-ỹ0-9]+", clean_self)
    toks = [t for t in re.findall(r"[a-z0-9]+", norm_self) if len(t) >= 2 and t not in stop]
    other_toks = set(re.findall(r"[a-z0-9]+", norm_other))
    compact = "".join(toks)
    if len(compact) >= 4 and compact != norm_self:
        aliases.append(compact)
    for a_tok, b_tok in zip(toks, toks[1:]):
        aliases.append(f"{a_tok} {b_tok}")
        aliases.append(f"{a_tok}{b_tok}")
    if len(toks) >= 2:
        initials = "".join(t[0] for t in toks if t[0].isalpha())
        if len(initials) == 2 and initials not in {"xe", "va"}:
            aliases.append(initials)
        first2 = "".join(t[0] for t in toks[:2] if t[0].isalpha())
        if len(first2) == 2 and first2 not in {"xe", "va"}:
            aliases.append(first2)
    for rt in raw_toks:
        caps = "".join(ch.lower() for ch in _strip_accents(rt) if ch.isupper())
        if len(caps) == 2 and caps not in {"xe", "va"}:
            aliases.append(caps)
    for t in toks:
        if len(t) >= 3 and t not in other_toks:
            aliases.append(t)
    # Deduplicate preserving longest-first priority
    return sorted({a for a in aliases if len(a) >= 2}, key=len, reverse=True)


def detect_comparative_debate(
    title: str,
    nodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Detect two-entity comparative debates (e.g. 'X và Y - cuộc chiến ...') & compute two-camp polarization.

    Does not modify frozen Tier-1 cascade targets; provides an interpretable comparative
    camp breakdown when neutral news comparison headlines collapse root-aligned stance.
    """
    norm_title = normalize_nfc(str(title or "")).strip()
    if not norm_title:
        return {"detected": False}
    m = _COMP_SPLIT_RE.search(norm_title)
    if not m or not _COMP_TITLE_CUE_RE.search(norm_title):
        return {"detected": False}

    ent_a = m.group(1).strip(" -–—:,\"'")
    ent_b = m.group(2).strip(" -–—:,\"'")
    # Strip trailing comparison phrase accidentally captured into ent_b
    ent_b = re.sub(r"\s+(?:cuộc chiến|so sánh|đối đầu).*$", "", ent_b, flags=re.IGNORECASE).strip()
    if len(ent_a) < 2 or len(ent_b) < 2 or ent_a.lower() == ent_b.lower():
        return {"detected": False}

    aliases_a = _build_entity_aliases(ent_a, ent_b)
    aliases_b = _build_entity_aliases(ent_b, ent_a)
    if not aliases_a or not aliases_b:
        return {"detected": False}

    pat_a = re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(a) for a in aliases_a) + r")(?![a-z0-9])")
    pat_b = re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(b) for b in aliases_b) + r")(?![a-z0-9])")

    comp_stances: list[float] = []
    per_node_camp: dict[str, int] = {}
    camp_a_cnt = camp_b_cnt = neutral_cnt = 0

    for n in nodes:
        if bool(n.get("is_root")):
            continue
        nid = str(n.get("node_id") or "")
        txt_norm = _strip_accents(normalize_nfc(str(n.get("text") or "")).lower())
        if not txt_norm:
            continue
        clauses = [c.strip() for c in re.split(r"[.!?\n;]+|\bnhung\b|\bcon\b|\btuy\b|\bchu\b", txt_norm) if c.strip()]
        score_a = 0.0
        score_b = 0.0
        for cl in clauses or [txt_norm]:
            has_a = bool(pat_a.search(cl))
            has_b = bool(pat_b.search(cl))
            pos_hits = len(_POS_OPINION_RE.findall(cl))
            neg_hits = len(_NEG_OPINION_RE.findall(cl))
            net = float(pos_hits - neg_hits)
            if has_a and not has_b:
                score_a += 0.65 if net == 0.0 else (1.0 if net > 0 else -0.85)
            elif has_b and not has_a:
                score_b += 0.65 if net == 0.0 else (1.0 if net > 0 else -0.85)
            elif has_a and has_b:
                if "hon" in cl or "better" in cl or "chon" in cl:
                    pos_a = cl.find(pat_a.search(cl).group(0))  # type: ignore[union-attr]
                    pos_b = cl.find(pat_b.search(cl).group(0))  # type: ignore[union-attr]
                    if pos_a < pos_b:
                        score_a += 0.8
                    else:
                        score_b += 0.8

        diff = score_a - score_b
        if diff >= 0.45:
            val = 1.0
            camp_a_cnt += 1
            if nid:
                per_node_camp[nid] = 0
        elif diff <= -0.45:
            val = -1.0
            camp_b_cnt += 1
            if nid:
                per_node_camp[nid] = 1
        else:
            val = 0.0
            neutral_cnt += 1
            if nid:
                per_node_camp[nid] = 2
        comp_stances.append(val)

    if camp_a_cnt < 2 or camp_b_cnt < 2 or (camp_a_cnt + camp_b_cnt) < 6:
        return {"detected": False}

    comp_polar = _compute_full_tree_polarization(comp_stances)
    return {
        "detected": True,
        "entity_a": ent_a,
        "entity_b": ent_b,
        "camp_a_count": camp_a_cnt,
        "camp_b_count": camp_b_cnt,
        "neutral_count": neutral_cnt,
        "comparative_y_polar": round(float(comp_polar), 4),
        "per_node_camp": per_node_camp,
    }


def analyze_large_thread_dynamics(
    *,
    root_node: Mapping[str, Any],
    all_nodes: Sequence[Mapping[str, Any]],
    all_edges: Sequence[Mapping[str, Any]],
    edge_scores: Mapping[str, Mapping[str, Any]],
    depth_map: Mapping[str, int],
    topic_analysis: Mapping[str, Any] | None = None,
    trigger_importance_by_target: Mapping[str, float] | None = None,
    k_early_ref: int = 20,
    lang: Literal["vi", "en"] = "vi",
    scope: Literal["early_post_hoc", "full_analysis"] = "full_analysis",
    full_tree_nodes: Sequence[Mapping[str, Any]] | None = None,
    full_tree_edges: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute multi-milestone polarization trajectory and extractive discourse summary for a full post."""
    lang_norm: Literal["vi", "en"] = "en" if str(lang).lower() == "en" else "vi"
    root_id = str(root_node["node_id"])
    struct_nodes = list(full_tree_nodes) if full_tree_nodes is not None else list(all_nodes)
    struct_edges = list(full_tree_edges) if full_tree_edges is not None else list(all_edges)

    def _sort_key(node: Mapping[str, Any]) -> tuple[float, int, str]:
        ts = node.get("created_at_utc")
        if hasattr(ts, "timestamp"):
            ts_val = float(ts.timestamp())
        else:
            try:
                ts_val = float(ts) if ts is not None else 0.0
            except (TypeError, ValueError):
                ts_val = 0.0
        nid = str(node["node_id"])
        return (ts_val, int(depth_map.get(nid, 999)), nid)

    full_non_roots = [n for n in struct_nodes if str(n["node_id"]) != root_id]
    full_non_roots.sort(key=_sort_key)
    total_replies = len(full_non_roots)
    scale_tier, scale_label_vi = _classify_scale_tier(total_replies)
    scale_label_en = _SCALE_LABELS_EN[scale_tier]

    non_roots = [n for n in all_nodes if str(n["node_id"]) != root_id]
    non_roots.sort(key=_sort_key)

    children_adj: dict[str, list[str]] = {root_id: []}
    edge_lookup: dict[tuple[str, str], dict[str, str]] = {}
    stance_map: dict[str, float] = {}
    hostility_by_target: dict[str, float] = {}
    edge_score_by_target: dict[str, tuple[float, float]] = {}
    scored_target_ids: set[str] = set()

    for e in all_edges:
        src = str(e["source_id"])
        dst = str(e["target_id"])
        eid = str(e.get("edge_id") or f"{src}->{dst}")
        sc = edge_scores.get(eid) or {}
        if sc.get("is_scored", True) is False:
            continue
        scored_target_ids.add(dst)
        children_adj.setdefault(src, []).append(dst)
        children_adj.setdefault(dst, [])
        edge_lookup[(src, dst)] = {"edge_id": eid}
        s_uv = float(sc.get("s_uv", e.get("s_uv", 0.0)))
        h_uv = float(sc.get("h_uv", e.get("h_uv", 0.0)))
        stance_map[eid] = s_uv
        hostility_by_target[dst] = h_uv
        edge_score_by_target[dst] = (s_uv, h_uv)

    full_aligned, node_orientations = _compute_root_aligned_stances_and_orientations(
        root_id=root_id,
        children_adj=children_adj,
        edge_lookup=edge_lookup,
        stance_map=stance_map,
    )
    full_y_polar = (
        float(_compute_full_tree_polarization(full_aligned, lambda_polar=0.5))
        if len(full_aligned) >= 2
        else 0.0
    )

    # Bucket scored edges by max chronological node rank on the full tree for true-k O(N) incremental milestones.
    node_rank: dict[str, int] = {root_id: 0}
    for idx_r, n_r in enumerate(full_non_roots, start=1):
        node_rank[str(n_r["node_id"])] = idx_r
    edges_by_rank: dict[int, list[tuple[str, str, dict[str, str]]]] = {}
    for (src, dst), e_row in edge_lookup.items():
        r_src = node_rank.get(src)
        r_dst = node_rank.get(dst)
        if r_src is None or r_dst is None:
            continue
        r_max = r_src if r_src >= r_dst else r_dst
        edges_by_rank.setdefault(r_max, []).append((src, dst, e_row))

    max_scored_rank = max(edges_by_rank.keys(), default=0)
    # Use total_replies when stratified sampling spans the tree (>=50% span); cap only if strictly an early prefix was scored.
    traj_end_k = (
        max_scored_rank
        if (0 < max_scored_rank < int(0.5 * total_replies) and len(all_edges) < len(struct_edges))
        else total_replies
    )
    milestone_grid = (5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 500, 1000, 2000, 3500, 5000, 7500, 10000)
    milestones = [m for m in milestone_grid if m < traj_end_k]
    if traj_end_k > 0:
        milestones.append(traj_end_k)

    pref_adj: dict[str, list[str]] = {}
    pref_lookup: dict[tuple[str, str], dict[str, str]] = {}
    cur_rank_added = -1
    if 0 in edges_by_rank:
        for src, dst, e_row in edges_by_rank[0]:
            pref_adj.setdefault(src, []).append(dst)
            pref_lookup[(src, dst)] = e_row
        cur_rank_added = 0

    trajectory: list[dict[str, Any]] = []
    sup_c = opp_c = neu_c = hos_c = 0
    authors_k: set[str] = set()
    prev_k_step = 0
    for k_step in milestones:
        for r_idx in range(cur_rank_added + 1, k_step + 1):
            for src, dst, e_row in edges_by_rank.get(r_idx, ()):
                pref_adj.setdefault(src, []).append(dst)
                pref_lookup[(src, dst)] = e_row
        cur_rank_added = k_step

        pref_aligned, pref_orientations = _compute_root_aligned_stances_and_orientations(
            root_id=root_id,
            children_adj=pref_adj,
            edge_lookup=pref_lookup,
            stance_map=stance_map,
        )
        y_step = (
            float(_compute_full_tree_polarization(pref_aligned, lambda_polar=0.5))
            if len(pref_aligned) >= 2
            else 0.0
        )

        # Accumulate unique authors incrementally over full_non_roots[prev_k_step:k_step]
        for idx_n in range(prev_k_step, k_step):
            n_full = full_non_roots[idx_n]
            ah = n_full.get("author_hash") or n_full.get("user_id_hash") or f"anon_{idx_n}"
            authors_k.add(str(ah))
        prev_k_step = k_step

        # Stance ratios must reflect scored edges present in the prefix without 0.0 dilution from unscored nodes.
        sup_c = opp_c = neu_c = hos_c = 0
        for nid, ori in pref_orientations.items():
            if nid == root_id or nid not in scored_target_ids:
                continue
            _, h_uv = edge_score_by_target.get(nid, (0.0, 0.0))
            if ori > 0.1:
                sup_c += 1
            elif ori < -0.1:
                opp_c += 1
            else:
                neu_c += 1
            if h_uv >= 0.5:
                hos_c += 1

        scored_prefix_n = sup_c + opp_c + neu_c
        denom = float(max(1, scored_prefix_n))
        trajectory.append(
            {
                "k": int(k_step),
                "y_polar": round(y_step, 4),
                "support_ratio": round(sup_c / denom, 4) if scored_prefix_n > 0 else 0.0,
                "oppose_ratio": round(opp_c / denom, 4) if scored_prefix_n > 0 else 0.0,
                "neutral_ratio": round(neu_c / denom, 4) if scored_prefix_n > 0 else 0.0,
                "hostile_ratio": round(hos_c / denom, 4) if scored_prefix_n > 0 else 0.0,
                "scored_in_window": int(scored_prefix_n),
                "unique_authors": len(authors_k),
            }
        )

    final_pt = (
        trajectory[-1]
        if trajectory
        else {
            "support_ratio": 0.0,
            "oppose_ratio": 0.0,
            "neutral_ratio": 0.0,
            "hostile_ratio": 0.0,
            "unique_authors": 0,
        }
    )

    if total_replies <= k_early_ref or len(trajectory) < 2:
        evolution_trend = "single_window"
        ref_k = int(trajectory[0]["k"]) if trajectory else int(total_replies)
        early_ref_polar = float(trajectory[0]["y_polar"]) if trajectory else full_y_polar
        polar_delta = 0.0
    else:
        ref_pt = next((pt for pt in trajectory if pt["k"] >= k_early_ref), trajectory[0])
        ref_k = int(ref_pt["k"])
        early_ref_polar = float(ref_pt["y_polar"])
        polar_delta = full_y_polar - early_ref_polar
        if polar_delta >= 0.025:
            evolution_trend = "escalating"
        elif polar_delta <= -0.025:
            evolution_trend = "de_escalating"
        else:
            evolution_trend = "stable"

    archetype, archetype_label_vi, archetype_label_en = _classify_post_archetype(
        full_y_polar,
        support_ratio=float(final_pt["support_ratio"]),
        oppose_ratio=float(final_pt["oppose_ratio"]),
        hostile_ratio=float(final_pt["hostile_ratio"]),
        total_replies=total_replies,
        lang=lang_norm,
    )

    pro_candidates: list[tuple[float, dict[str, Any]]] = []
    anti_candidates: list[tuple[float, dict[str, Any]]] = []
    flash_candidates: list[tuple[float, dict[str, Any]]] = []
    imp_map = trigger_importance_by_target or {}
    full_children_count: Counter[str] = Counter()
    for fe in struct_edges:
        full_children_count[str(fe["source_id"])] += 1

    sup_edge_cnt = opp_edge_cnt = neu_edge_cnt = hos_edge_cnt = 0
    all_authors: set[str] = {
        str(root_node.get("author_hash") or root_node.get("user_id_hash") or "root")
    }
    node_author_map: dict[str, str] = {}

    for idx_n, n in enumerate(full_non_roots):
        nid = str(n["node_id"])
        txt = " ".join(str(n.get("text") or "").split())
        ah = str(n.get("author_hash") or n.get("user_id_hash") or f"anon_{idx_n}")
        all_authors.add(ah)
        node_author_map[nid] = ah
        if nid not in scored_target_ids:
            continue
        s_uv, h_uv = edge_score_by_target.get(nid, (0.0, 0.0))
        if s_uv > 0.1:
            sup_edge_cnt += 1
        elif s_uv < -0.1:
            opp_edge_cnt += 1
        else:
            neu_edge_cnt += 1
        if h_uv >= 0.5:
            hos_edge_cnt += 1
        if not txt or _JUNK_LIKE_RE.fullmatch(txt):
            continue
        ori = float(node_orientations.get(nid, 0.0))
        word_cnt = len(txt.split())
        if word_cnt < 4:
            continue
        len_factor = min(1.8, math.log1p(word_cnt) / 3.0)
        imp = float(imp_map.get(nid, 0.0))
        subtree_deg = int(full_children_count.get(nid, len(children_adj.get(nid, ()))))
        entry = {
            "node_id": nid,
            "author_hash": ah,
            "aligned_stance": round(ori, 4),
            "s_uv": round(s_uv, 4),
            "h_uv": round(h_uv, 4),
            "depth": int(depth_map.get(nid, 1)),
            "child_replies": subtree_deg,
            "text": txt[:240] + ("…" if len(txt) > 240 else ""),
        }
        # Depth-2 negative replies to an opposing parent must NOT appear as "Phe Tán thành nói gì?".
        if ori > 0.1 and s_uv > 0.0:
            pro_candidates.append((ori * len_factor * (1.0 + imp) * (1.0 - 0.35 * h_uv), entry))
        elif ori < -0.1 or (int(depth_map.get(nid, 1)) <= 1 and s_uv < -0.1):
            anti_candidates.append((max(abs(ori), abs(s_uv)) * len_factor * (1.0 + imp) * (1.0 - 0.25 * h_uv), entry))

        flash_score = 0.5 * h_uv + 0.3 * abs(s_uv) + 0.2 * min(1.0, math.log1p(subtree_deg) / 2.0)
        if h_uv >= 0.45 or (abs(s_uv) >= 0.35 and subtree_deg >= 1) or (int(depth_map.get(nid, 1)) >= 2 and s_uv < -0.1):
            flash_candidates.append((flash_score, entry))

    pro_candidates.sort(key=lambda pair: (-pair[0], pair[1]["depth"], pair[1]["node_id"]))
    anti_candidates.sort(key=lambda pair: (-pair[0], pair[1]["depth"], pair[1]["node_id"]))
    flash_candidates.sort(key=lambda pair: (-pair[0], pair[1]["depth"], pair[1]["node_id"]))

    def _pick_diverse(cands: Sequence[tuple[float, dict[str, Any]]], *, limit: int = 3, exclude_ids: set[str] | None = None) -> list[dict[str, Any]]:
        chosen_items: list[dict[str, Any]] = []
        seen_ids = set(exclude_ids or ())
        used_authors: set[str] = set()
        for _, item in cands:
            nid_c = str(item["node_id"])
            ah_c = str(item.get("author_hash") or "")
            if nid_c in seen_ids or (ah_c and ah_c in used_authors):
                continue
            chosen_items.append(item)
            seen_ids.add(nid_c)
            if ah_c:
                used_authors.add(ah_c)
            if len(chosen_items) >= limit:
                return chosen_items
        for _, item in cands:
            nid_c = str(item["node_id"])
            if nid_c in seen_ids:
                continue
            chosen_items.append(item)
            seen_ids.add(nid_c)
            if len(chosen_items) >= limit:
                break
        return chosen_items

    top_pro_list = _pick_diverse(pro_candidates, limit=3)
    top_anti_list = _pick_diverse(
        anti_candidates,
        limit=3,
        exclude_ids={str(x["node_id"]) for x in top_pro_list},
    )
    used_quote_ids = {str(x["node_id"]) for x in top_pro_list + top_anti_list}
    top_flash_list = _pick_diverse(flash_candidates, limit=3, exclude_ids=used_quote_ids)

    primary_topic = str((topic_analysis or {}).get("primary_topic") or "Chưa phân loại")
    primary_conf = float((topic_analysis or {}).get("primary_confidence") or 0.0)
    max_depth = max((int(depth_map.get(str(n["node_id"]), 0)) for n in full_non_roots), default=0)

    if total_replies == 0:
        summary_vi = (
            f"Bài viết thuộc chủ đề \"{primary_topic}\" hiện chưa có bình luận phản hồi hợp lệ."
        )
        summary_en = (
            f"Extractive synthesis: Post under topic \"{primary_topic}\" currently has no valid replies."
        )
    else:
        edge_scored_n = max(1, sup_edge_cnt + opp_edge_cnt + neu_edge_cnt)
        sup_pct = round(100.0 * sup_edge_cnt / float(edge_scored_n))
        opp_pct = round(100.0 * opp_edge_cnt / float(edge_scored_n))
        neu_pct = max(0, 100 - sup_pct - opp_pct)
        q50_ref, q75_ref, q90_ref = get_polar_quantiles(lang_norm)
        aligned_sup = float(final_pt.get("support_ratio", 0.0))
        aligned_opp = float(final_pt.get("oppose_ratio", 0.0))
        corpus_tag = "tập PHEME (EN)" if lang_norm == "en" else "tập VN"
        if opp_pct >= 60 and sup_pct <= 15:
            if full_y_polar >= q75_ref and aligned_sup >= 0.15 and aligned_opp >= 0.15:
                polar_desc_vi = (
                    "phản biện qua lại gay gắt giữa nhiều tầng bình luận "
                    f"(quy chiếu về bài gốc chia 2 chiều, chỉ số chia rẽ {full_y_polar:.3f})"
                )
            else:
                polar_desc_vi = "thảo luận nghiêng mạnh về phản biện / bức xúc một chiều"
        elif full_y_polar >= q90_ref:
            polar_desc_vi = f"mức chia rẽ 2 phe rất cao ({full_y_polar:.3f}, thuộc nhóm cao nhất {corpus_tag})"
        elif full_y_polar >= q75_ref:
            polar_desc_vi = f"mức chia rẽ 2 phe khá cao ({full_y_polar:.3f})"
        elif full_y_polar >= q50_ref:
            polar_desc_vi = f"mức tranh luận vừa ({full_y_polar:.3f})"
        else:
            polar_desc_vi = f"ít chia đôi 2 cực ({full_y_polar:.3f})"

        trend_phrase_vi = (
            f"Diễn biến mức chia rẽ {(_TREND_LABELS_VI.get(evolution_trend, evolution_trend)).lower()} "
            f"(từ {early_ref_polar:.3f} ở K={ref_k} bình luận đầu chuyển sang {full_y_polar:.3f} toàn bài)."
            if evolution_trend != "single_window"
            else f"Điểm chia rẽ quan sát trên bài: {full_y_polar:.3f}."
        )
        summary_vi = (
            f"Chủ đề \"{primary_topic}\" · {total_replies} bình luận từ {len(all_authors)} người tham gia "
            f"(sâu {max_depth} tầng). Trong số bình luận đã chấm: {sup_edge_cnt} tán thành ({sup_pct}%), "
            f"{opp_edge_cnt} phản đối ({opp_pct}%), {neu_edge_cnt} trung lập ({neu_pct}%) — {polar_desc_vi}. "
            f"{trend_phrase_vi}"
        )
        trend_phrase_en = (
            f"{_TREND_LABELS_EN.get(evolution_trend, evolution_trend).lower()} "
            f"(y_polar from {early_ref_polar:.3f} at K={ref_k} "
            f"to {full_y_polar:.3f} full-tree)"
            if evolution_trend != "single_window"
            else f"observed y_polar = {full_y_polar:.3f}"
        )
        summary_en = (
            f"Extractive synthesis — Primary topic: {primary_topic} ({primary_conf:.1%} confidence). "
            f"\"{scale_label_en}\" with {total_replies} replies from {len(all_authors)} authors "
            f"(max depth {max_depth}), pattern \"{archetype_label_en}\" "
            f"(Support {final_pt['support_ratio']:.0%}, Oppose {final_pt['oppose_ratio']:.0%}, "
            f"Hostile {final_pt['hostile_ratio']:.0%}), {trend_phrase_en}."
        )

    hotspot_branches = extract_hotspot_branches(
        root_id=root_id,
        all_nodes=struct_nodes,
        all_edges=struct_edges,
        edge_scores=edge_scores,
        depth_map=depth_map,
        node_orientations=node_orientations,
        top_k=5,
        max_nodes_per_branch=80,
    )
    comparative_debate = detect_comparative_debate(
        str(root_node.get("text") or ""),
        full_non_roots,
    )

    return {
        "lang": lang_norm,
        "scope": scope,
        "total_replies_analyzed": total_replies,
        "unique_authors_total": len(all_authors),
        "max_depth": max_depth,
        "scale_tier": scale_tier,
        "scale_label_vi": scale_label_vi,
        "scale_label_en": scale_label_en,
        "full_y_polar": round(full_y_polar, 4),
        "early_ref_k": ref_k,
        "early_ref_y_polar": round(float(early_ref_polar), 4),
        "polar_delta": round(float(polar_delta), 4),
        "evolution_trend": evolution_trend,
        "evolution_trend_label_vi": _TREND_LABELS_VI[evolution_trend],
        "evolution_trend_label_en": _TREND_LABELS_EN[evolution_trend],
        "post_archetype": archetype,
        "post_archetype_label_vi": archetype_label_vi,
        "post_archetype_label_en": archetype_label_en,
        "stance_ratios_full": {
            "support": float(final_pt["support_ratio"]),
            "oppose": float(final_pt["oppose_ratio"]),
            "neutral": float(final_pt["neutral_ratio"]),
            "hostile": float(final_pt["hostile_ratio"]),
        },
        "stance_counts_aligned": {
            "support": int(sum(1 for nid, ori in node_orientations.items() if nid != root_id and nid in scored_target_ids and ori > 0.1)),
            "oppose": int(sum(1 for nid, ori in node_orientations.items() if nid != root_id and nid in scored_target_ids and ori < -0.1)),
            "neutral": int(sum(1 for nid, ori in node_orientations.items() if nid != root_id and nid in scored_target_ids and -0.1 <= ori <= 0.1)),
        },
        "comparative_debate": comparative_debate,
        "polarization_trajectory": trajectory,
        "hotspot_branches": hotspot_branches,
        "semantic_understanding": {
            "synthesis_method": "extractive_quantitative",
            "summary": summary_en if lang_norm == "en" else summary_vi,
            "summary_vi": summary_vi,
            "summary_en": summary_en,
            "top_pro_arguments": top_pro_list,
            "top_anti_arguments": top_anti_list,
            "flashpoint_comments": top_flash_list,
        },
    }
