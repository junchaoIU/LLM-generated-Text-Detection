"""离线报告和可选绘图，不在导入时加载 matplotlib。"""

from .html import export_submission, render_report

__all__ = ["render_report", "export_submission"]
