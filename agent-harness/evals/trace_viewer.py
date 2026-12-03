from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

from storage.blob_store import BlobStore
from storage.trace_store import TraceStore


def _embed_image_data_uri(ref: str, blob_store: BlobStore | None) -> str | None:
    if not ref or blob_store is None:
        return None
    if not blob_store.exists(ref):
        return None
    raw = blob_store.read_bytes(ref)
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_depth_map(events: list[dict[str, Any]]) -> dict[str, int]:
    parent_by_span: dict[str, str | None] = {}
    for ev in events:
        sid = ev.get("span_id")
        if sid and sid not in parent_by_span:
            parent_by_span[sid] = ev.get("parent_span_id")

    depth_cache: dict[str, int] = {}

    def get_depth(sid: str | None) -> int:
        if not sid:
            return 0
        if sid in depth_cache:
            return depth_cache[sid]
        p = parent_by_span.get(sid)
        d = 0 if not p or p == sid else min(6, get_depth(p) + 1)
        depth_cache[sid] = d
        return d

    for sid in parent_by_span:
        get_depth(sid)
    return depth_cache


def render_trace_html(
    trace_path: Path,
    output_html: Path,
    *,
    blobs_dir: Path | None = None,
) -> Path:
    """
    Phase 2 lightweight static HTML Trace Viewer (~100-line core renderer):
    Renders a single trace.jsonl + external PNG blobs into a self-contained HTML timeline
    showing nested spans, embedded screenshots, timing breakdowns, and decision rationales.
    """
    events = TraceStore.load_jsonl(trace_path)
    blob_store = BlobStore(blobs_dir) if blobs_dir is not None else None
    depth_map = _build_depth_map(events)

    trace_id = events[0].get("trace_id", trace_path.stem) if events else trace_path.stem
    t_start = events[0].get("ts", 0) if events else 0
    t_end = events[-1].get("ts", t_start) if events else 0
    total_ms = max(0, t_end - t_start)
    model_calls = sum(1 for e in events if e.get("type") == "model.completed")
    controller_steps = sum(1 for e in events if e.get("type") == "controller.step")
    total_cost = sum(float(e.get("cost_usd", 0.0) or 0.0) for e in events)

    cards_html: list[str] = []
    for idx, ev in enumerate(events):
        ev_type = str(ev.get("type", "event"))
        span_id = str(ev.get("span_id", ""))
        parent_id = ev.get("parent_span_id")
        depth = depth_map.get(span_id, 0)
        rel_ms = max(0, int(ev.get("ts", t_start)) - t_start)
        screenshot_ref = ev.get("screenshot_ref")
        img_uri = _embed_image_data_uri(str(screenshot_ref), blob_store) if screenshot_ref else None

        badge_cls = "badge"
        if "controller" in ev_type:
            badge_cls = "badge blue"
        elif "error" in ev_type or "denied" in ev_type:
            badge_cls = "badge red"
        elif "verified" in ev_type or "completed" in ev_type:
            badge_cls = "badge green"
        elif "model" in ev_type:
            badge_cls = "badge purple"

        timings = ev.get("timings_ms")
        timing_html = ""
        if isinstance(timings, dict) and timings:
            chips = " ".join(
                f"<span class='chip'>{html.escape(str(k))}: {html.escape(str(v))}ms</span>"
                for k, v in timings.items()
            )
            timing_html = f"<div class='timings'>{chips}</div>"

        meta_copy = {
            k: v
            for k, v in ev.items()
            if k not in ("trace_id", "span_id", "parent_span_id", "ts", "type", "timings_ms")
        }
        payload_pretty = html.escape(json.dumps(meta_copy, ensure_ascii=False, indent=2))
        img_block = (
            f"<div class='thumb'><img src='{img_uri}' alt='{html.escape(str(screenshot_ref))}'/>"
            f"<div class='cap'>{html.escape(str(screenshot_ref))}</div></div>"
            if img_uri
            else ""
        )

        cards_html.append(
            f"""
            <article class="card" data-type="{html.escape(ev_type)}" style="margin-left:{depth * 22}px">
              <div class="head">
                <span class="idx">#{idx + 1}</span>
                <span class="{badge_cls}">{html.escape(ev_type)}</span>
                <span class="meta">+{rel_ms}ms · span={html.escape(span_id)} · parent={html.escape(str(parent_id))}</span>
              </div>
              {timing_html}
              <div class="body">
                <pre class="payload">{payload_pretty}</pre>
                {img_block}
              </div>
            </article>
            """
        )

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Trace Viewer · {html.escape(str(trace_id))}</title>
<style>
:root{{--bg:#f4f7fb;--card:#fff;--ink:#162334;--muted:#5e6f84;--line:#dbe3ee;--blue:#245b91;--purple:#6c4c96;--green:#246a4f;--red:#a83333}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.6 -apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',sans-serif}}
header{{background:var(--card);border-bottom:1px solid var(--line);padding:18px 28px;position:sticky;top:0;z-index:10}}
h1{{margin:0 0 8px;font-size:20px}}
.stats{{display:flex;gap:14px;flex-wrap:wrap;font-size:12.5px;color:var(--muted)}}
.stats b{{color:var(--ink)}}
.filters{{margin-top:10px;display:flex;gap:8px;flex-wrap:wrap}}
.filters button{{border:1px solid var(--line);background:#fff;border-radius:6px;padding:4px 10px;cursor:pointer;font-size:12px}}
.filters button.active{{background:#eaf2fc;border-color:var(--blue);color:var(--blue);font-weight:600}}
main{{max-width:1180px;margin:20px auto;padding:0 20px 60px;display:grid;gap:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 15px}}
.head{{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:6px}}
.idx{{font:700 12px Consolas,monospace;color:var(--muted)}}
.badge{{padding:2px 8px;border-radius:999px;font:700 12px Consolas,monospace;background:#eef2f7;color:#33475e}}
.badge.blue{{background:#e7f1fc;color:var(--blue)}}
.badge.purple{{background:#f1eaf9;color:var(--purple)}}
.badge.green{{background:#e6f4ed;color:var(--green)}}
.badge.red{{background:#fdeaea;color:var(--red)}}
.meta{{font:12px Consolas,monospace;color:var(--muted)}}
.timings{{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0}}
.chip{{background:#f1f5fa;border:1px solid var(--line);border-radius:5px;padding:2px 7px;font:11.5px Consolas,monospace;color:var(--blue)}}
.body{{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:14px;align-items:start}}
pre.payload{{margin:0;background:#172334;color:#dce7f2;padding:10px 12px;border-radius:8px;overflow:auto;font:12px/1.5 Consolas,monospace;max-height:240px}}
.thumb img{{width:160px;border-radius:8px;border:1px solid var(--line);display:block}}
.cap{{font:11px Consolas,monospace;color:var(--muted);margin-top:4px;text-align:center}}
@media(max-width:720px){{.body{{grid-template-columns:1fr}}.thumb img{{width:100%;max-width:260px}}}}
</style>
</head>
<body>
<header>
  <h1>Agent Harness Trace Timeline · {html.escape(str(trace_id))}</h1>
  <div class="stats">
    <span>Events: <b>{len(events)}</b></span>
    <span>Wall Time: <b>{total_ms} ms</b></span>
    <span>System Two Model Calls: <b>{model_calls}</b></span>
    <span>System One Controller Steps: <b>{controller_steps}</b></span>
    <span>Total Cost: <b>${total_cost:.5f}</b></span>
  </div>
  <div class="filters">
    <button class="active" onclick="filterEvents('all', this)">All</button>
    <button onclick="filterEvents('model', this)">System Two Models</button>
    <button onclick="filterEvents('controller', this)">System One Controller</button>
    <button onclick="filterEvents('tool', this)">Tools</button>
    <button onclick="filterEvents('permission', this)">Guardrails</button>
  </div>
</header>
<main id="timeline">
{''.join(cards_html)}
</main>
<script>
function filterEvents(kind, btn) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(c => {{
    const t = c.getAttribute('data-type') || '';
    c.style.display = (kind === 'all' || t.includes(kind)) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    output_html = Path(output_html)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(doc, encoding="utf-8")
    return output_html
