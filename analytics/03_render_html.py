#!/usr/bin/env python3
"""Phase 4: Render standalone interactive ECharts HTML dashboard -> artifacts/blitz_report.html."""

from __future__ import annotations

import argparse
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape


def render_report(
    payload_path: Path,
    template_dir: Path,
    out_html: Path,
    vendor_echarts: Path,
) -> Path:
    payload_json = payload_path.read_text(encoding="utf-8").replace("</", "<\\/")
    echarts_js = (
        vendor_echarts.read_text(encoding="utf-8").replace("</script>", "<\\/script>")
        if vendor_echarts.exists()
        else ""
    )

    env = Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=select_autoescape(["html"]),
    )
    template = env.get_template("report.html.j2")
    html = template.render(
        payload_json=payload_json,
        echarts_js=echarts_js,
    )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    size_mb = out_html.stat().st_size / (1024 * 1024)
    print(f"Rendered standalone interactive report -> {out_html} ({size_mb:.2f} MB)")
    return out_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Render interactive ECharts blitz report HTML.")
    parser.add_argument("--payload", type=Path, default=Path("data/analytics_payload.json"))
    parser.add_argument("--template-dir", type=Path, default=Path("analytics/templates"))
    parser.add_argument("--vendor-echarts", type=Path, default=Path("analytics/templates/vendor/echarts.min.js"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/blitz_report.html"))
    args = parser.parse_args()
    render_report(args.payload, args.template_dir, args.out, args.vendor_echarts)


if __name__ == "__main__":
    main()
