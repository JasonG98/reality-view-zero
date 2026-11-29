"""Web Viewer 后端引擎、二进制协议、控制指令与 HTTP/WS 端点测试。"""

import io
import json
import struct
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from rvz.cli import main as cli_main
from rvz.config import Config, SimConfig
from rvz.sim.record import DronePoseOffset, LiveFrame
from rvz.viewer.web import (
    WebViewerEngine,
    compose_robot_grid,
    compute_psnr_mae,
    create_web_viewer_app,
    pack_binary_frame,
    render_diff_heatmap,
)


def _decode_binary_frame(packet: bytes) -> tuple[dict[str, object], dict[str, bytes]]:  # type: ignore[explicit-any]
    header_len = struct.unpack(">I", packet[:4])[0]
    header_end = 4 + header_len
    header = json.loads(packet[4:header_end].decode("utf-8"))
    images: dict[str, bytes] = {}
    cursor = header_end
    for item in header["images"]:
        end = cursor + int(item["length"])
        images[str(item["name"])] = packet[cursor:end]
        cursor = end
    assert cursor == len(packet)
    return header, images


class _FakeSimLoop:
    def __init__(self, seed: int, sim_cfg: SimConfig, drone_index: int) -> None:
        self.seed = seed
        self.sim_cfg = sim_cfg
        self.drone_index = drone_index
        self.step = -1
        self.closed = False
        self.render_calls = 0

    def next_frame(self, offset: DronePoseOffset | None = None, *, advance: bool = True) -> LiveFrame:
        self.render_calls += 1
        if self.step < 0:
            self.step = 0
        elif advance:
            self.step = (self.step + 1) % self.sim_cfg.steps
        active = offset if offset is not None else DronePoseOffset()
        base_val = (self.seed * 7 + self.step * 5 + self.drone_index * 19) % 200
        robot_rgb = np.full((4, 32, 32, 3), base_val, dtype=np.uint8)
        drone_rgb = np.full((32, 32, 3), (base_val + 20) % 255, dtype=np.uint8)
        eye4 = np.eye(4, dtype=np.float32)
        eye3 = np.eye(3, dtype=np.float32)
        return LiveFrame(
            step=self.step,
            robot_rgb=robot_rgb,
            drone_rgb=drone_rgb,
            T_W_B=eye4,
            T_B_Crobot=np.repeat(eye4[None], 4, axis=0),
            K_robot=np.repeat(eye3[None], 4, axis=0),
            T_W_Cdrone=eye4,
            K_drone=eye3,
            distance_m=1.5 + active.delta_distance,
            elevation_deg=-20.0 + active.delta_elevation_deg,
            azimuth_deg=10.0 + active.delta_azimuth_deg,
        )

    def close(self) -> None:
        self.closed = True


class _FakeSession:
    def __init__(self) -> None:
        self.reset_count = 0
        self.last_steps = 0

    def reset(self) -> None:
        self.reset_count += 1

    def predict(self, frame: LiveFrame, *, sample_steps: int = 4) -> tuple[np.ndarray, float]:
        self.last_steps = sample_steps
        pred = np.clip(frame.drone_rgb.astype(np.int16) + 12, 0, 255).astype(np.uint8)
        return pred, 5.5


def test_psnr_mae_diff_heatmap_and_grid() -> None:
    gt = np.full((32, 32, 3), 100, dtype=np.uint8)
    psnr_same, mae_same = compute_psnr_mae(gt, gt)
    assert psnr_same == pytest.approx(99.9)
    assert mae_same == pytest.approx(0.0)

    pred = np.full((16, 16, 3), 110, dtype=np.uint8)
    psnr_diff, mae_diff = compute_psnr_mae(gt, pred)
    assert mae_diff == pytest.approx(10.0)
    assert 27.0 < psnr_diff < 29.0

    heatmap = render_diff_heatmap(gt, pred)
    assert heatmap.shape == (16, 16, 3)
    assert heatmap.dtype == np.uint8

    grid = compose_robot_grid(np.zeros((4, 32, 32, 3), dtype=np.uint8))
    assert grid.shape == (66, 66, 3)

    packet = pack_binary_frame({"seq": 1}, [("robot", b"abc"), ("gt", b"defg")])
    header, segs = _decode_binary_frame(packet)
    assert header["seq"] == 1
    assert segs == {"robot": b"abc", "gt": b"defg"}


def test_web_viewer_ws_controls_diff_scene_and_snapshot() -> None:
    cfg = Config(sim=SimConfig(steps=20, dt=0.01, n_drones=3))
    created_loops: list[_FakeSimLoop] = []

    def factory(seed: int, sim_cfg: SimConfig, drone_index: int) -> _FakeSimLoop:
        loop = _FakeSimLoop(seed, sim_cfg, drone_index)
        created_loops.append(loop)
        return loop

    session = _FakeSession()
    engine = WebViewerEngine(cfg, seed=5, drone_index=0, sample_steps=4, session=session, sim_loop_factory=factory)
    app = create_web_viewer_app(engine)

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/style.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        # 尚未有客户端连接时工作线程挂起，不创建仿真循环也不返回快照。
        assert client.get("/api/snapshot.png").status_code == 503
        assert len(created_loops) == 0

        with client.websocket_connect("/ws") as ws:
            first_header, first_imgs = _decode_binary_frame(ws.receive_bytes())
            assert first_header["seed"] == 5
            assert first_header["has_pred"] is True
            assert set(first_imgs.keys()) == {"robot", "gt", "pred"}
            assert first_header["psnr_db"] is not None
            assert first_header["mae"] == pytest.approx(12.0, abs=0.5)

            # 暂停 + 开启差值热力图 + 切步数
            ws.send_json({"type": "set_paused", "paused": True})
            ws.send_json({"type": "set_show_diff", "show_diff": True})
            ws.send_json({"type": "set_steps", "steps": 2})

            diff_header = first_header
            diff_imgs = first_imgs
            for _ in range(10):
                diff_header, diff_imgs = _decode_binary_frame(ws.receive_bytes())
                if diff_header["paused"] and diff_header["show_diff"] and diff_header["sample_steps"] == 2:
                    break
            assert diff_header["paused"] is True
            assert diff_header["show_diff"] is True
            assert diff_header["sample_steps"] == 2
            assert set(diff_imgs.keys()) == {"robot", "gt", "pred", "diff"}

            # 暂停状态下调机位不推进 step；单步前进精确推进 1 步。
            paused_step = int(diff_header["step"])
            ws.send_json({"type": "adjust_pose", "d_dist": 0.4, "d_az": 15.0})
            pose_header, _ = _decode_binary_frame(ws.receive_bytes())
            assert pose_header["step"] == paused_step
            assert pose_header["distance_m"] == pytest.approx(1.9, abs=0.05)

            ws.send_json({"type": "step_once"})
            stepped_header, _ = _decode_binary_frame(ws.receive_bytes())
            assert stepped_header["step"] == (paused_step + 1) % cfg.sim.steps

            # 切换 seed 和 drone_index 重建仿真循环并重置推理会话。
            resets_before = session.reset_count
            ws.send_json({"type": "set_scene", "seed": 42, "drone_index": 2})
            scene_header = stepped_header
            for _ in range(10):
                scene_header, _ = _decode_binary_frame(ws.receive_bytes())
                if scene_header["seed"] == 42 and scene_header["drone_index"] == 2:
                    break
            assert scene_header["seed"] == 42
            assert scene_header["drone_index"] == 2
            assert session.reset_count > resets_before
            assert created_loops[0].closed is True

            # 重置偏移
            ws.send_json({"type": "reset"})
            reset_header = scene_header
            for _ in range(10):
                reset_header, _ = _decode_binary_frame(ws.receive_bytes())
                if reset_header["offset"] == {"d_dist": 0.0, "d_height": 0.0, "d_elev": 0.0, "d_az": 0.0}:
                    break
            assert reset_header["offset"] == {"d_dist": 0.0, "d_height": 0.0, "d_elev": 0.0, "d_az": 0.0}

            # 下载无损三栏快照 PNG
            snap = client.get("/api/snapshot.png")
            assert snap.status_code == 200
            assert snap.headers["content-type"] == "image/png"
            snap_img = Image.open(io.BytesIO(snap.content))
            assert snap_img.width > snap_img.height * 2

        # 断开所有客户端后自动挂起，不再继续渲染。
        time.sleep(0.05)
        assert engine.active_client_count() == 0
        calls_after_disconnect = created_loops[-1].render_calls
        time.sleep(0.06)
        assert created_loops[-1].render_calls == calls_after_disconnect


def test_web_viewer_sim_only_two_panel_snapshot() -> None:
    cfg = Config(sim=SimConfig(steps=10, dt=0.01, n_drones=2))
    engine = WebViewerEngine(
        cfg,
        seed=0,
        drone_index=0,
        session=None,
        sim_loop_factory=lambda s, c, d: _FakeSimLoop(s, c, d),
    )
    app = create_web_viewer_app(engine)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            header, imgs = _decode_binary_frame(ws.receive_bytes())
            assert header["has_pred"] is False
            assert set(imgs.keys()) == {"robot", "gt"}
            assert header["psnr_db"] is None
        snap = client.get("/api/snapshot.png")
        assert snap.status_code == 200
        snap_img = Image.open(io.BytesIO(snap.content))
        assert snap_img.width > snap_img.height


def test_cli_viewer_rejects_web_with_headless() -> None:
    with pytest.raises(ValueError, match="不能同时使用"):
        cli_main(["viewer", "--web", "--headless-steps", "5", "--checkpoint", "dummy.pt"])
