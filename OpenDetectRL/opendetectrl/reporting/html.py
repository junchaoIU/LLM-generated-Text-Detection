"""无需绘图依赖的离线报告；全部动态内容进行 HTML 转义。"""

import html
import json

from opendetectrl.experiments.artifacts import json_safe


def watermark_section(entry):
    rows = entry.get("rows", [])
    if not rows:
        return ""
    result = [
        "<h2>水印成对质量与机制</h2><p>同 prompt、同初始 RNG；PPL 使用生成模型，不代表独立质量保证。BLEU 是词面指标；未配置的指标保持为空。</p>"
    ]
    for row in rows:
        result.append("<h3>样本 " + html.escape(str(row.get("index"))) + "</h3>")
        result.append("<table><tr><th>变体</th><th>检出／分数</th><th>质量</th></tr>")
        variants = [
            ("无水印", row.get("unwatermarked_detection"), {}),
            ("有水印", row.get("watermarked_detection"), row.get("paired_quality", {})),
        ] + [
            (name, data.get("detection"), data.get("quality", {}))
            for name, data in row.get("attacks", {}).items()
        ]
        for name, detection, quality in variants:
            result.append(
                "<tr>"
                + "".join(
                    "<td>" + html.escape(json.dumps(json_safe(v), ensure_ascii=False)) + "</td>"
                    for v in (name, detection, quality)
                )
                + "</tr>"
            )
        result.append("</table>")
        visualizations = [
            ("有水印", row.get("visualization")),
            ("无水印", row.get("unwatermarked_visualization")),
        ]
        visualizations += [
            (name, data.get("visualization")) for name, data in row.get("attacks", {}).items()
        ]
        for name, data in visualizations:
            if not data:
                continue
            tokens = data.get("decoded_tokens", [])
            highlights = data.get("highlight_values", [-1] * len(tokens))
            weights = data.get("weights", [None] * len(tokens))
            if len(tokens) != len(highlights) or len(tokens) != len(weights):
                raise ValueError("水印可视化 token 数据未对齐")
            result.append(
                "<details><summary>"
                + html.escape(name)
                + " token 标记（绿＝1，红＝0，灰＝未评分）</summary><p>"
            )
            for token, flag, weight in zip(tokens, highlights, weights):
                color = "#d4edda" if flag == 1 else "#f8d7da" if flag == 0 else "#eee"
                title = html.escape(str({"highlight": flag, "weight": weight}), quote=True)
                result.append(
                    f'<span style="background:{color}" title="{title}">'
                    + html.escape(str(token))
                    + "</span> "
                )
            result.append("</p></details>")
    return "".join(result)


def render_report(report):
    rows = []
    for name, entry in report.get("results", {}).items():
        if not isinstance(entry, dict):
            continue
        overall = entry.get("overall", {})
        values = [
            name,
            entry.get("status", "unknown"),
            overall.get("roc_auc"),
            overall.get("f1"),
            overall.get("calculation_coverage"),
            entry.get("validation_status", "unverified"),
        ]
        rows.append(
            "<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in values) + "</tr>"
        )
    encoded = html.escape(
        json.dumps(json_safe(report), indent=2, ensure_ascii=False, allow_nan=False)
    )
    return (
        """<!doctype html><html lang="zh"><meta charset="utf-8"><title>OpenDetectRL 实验报告</title>
<style>body{font-family:system-ui;margin:2rem;color:#222}table{border-collapse:collapse}td,th{padding:.6rem;border:1px solid #ccc}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>
<h1>OpenDetectRL 实验报告</h1><p>实现通过不等于真实模型验收；覆盖率与指标须一起解读。</p>
<table><thead><tr><th>方法</th><th>运行状态</th><th>AUROC</th><th>F1</th><th>有效覆盖率</th><th>验证状态</th></tr></thead><tbody>"""
        + "".join(rows)
        + "</tbody></table>"
        + watermark_section(report.get("results", {}).get("watermark", {}))
        + "<details><summary>完整结果与协议</summary><pre>"
        + encoded
        + "</pre></details></html>"
    )


def export_submission(report, path):
    """仅本地导出；不发起排行榜提交或外部 PR。"""
    from opendetectrl.experiments.artifacts import write_json

    write_json(
        path,
        {
            "schema_version": 1,
            "run_id": report["run_id"],
            "protocol": report["config"],
            "datasets": report["datasets"],
            "results": report["results"],
            "validation_status": "unverified",
        },
    )
