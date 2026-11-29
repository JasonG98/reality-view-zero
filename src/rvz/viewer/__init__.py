"""实时交互预览子包（Tk 桌面端、Web 端与无头压测共用推理会话）。

只在此重导出不依赖 GUI/Web 栈的会话接口；`tk` 与 `web` 后端由 CLI 分支按需导入，
避免 Tk 预览拉入 FastAPI、无头压测拉入 Tk。
"""

from rvz.viewer.session import LiveInferenceSession, render_three_panel_snapshot, run_viewer_headless

__all__ = [
    "LiveInferenceSession",
    "render_three_panel_snapshot",
    "run_viewer_headless",
]
