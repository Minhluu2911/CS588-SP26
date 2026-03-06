from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


BOARD_LAYOUT: list[tuple[tuple[int, int], int]] = [
    ((11, 7), 2),
    ((5, 7), 5),
    ((7, 5), 5),
    ((5, 15), 1),
]


def configure_opencv_runtime() -> None:
    # Some OpenCV builds can intermittently crash on heavy feature routines when
    # OpenCL/multithreading is enabled; keep runtime conservative for stability.
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass


def build_board_entries() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    board_index = 1
    for pattern, count in BOARD_LAYOUT:
        pw, ph = pattern
        pattern_name = f"{pw}x{ph}"
        for i in range(1, count + 1):
            entries.append(
                {
                    "board_id": f"b{board_index:02d}_{pattern_name}_{i:02d}",
                    "pattern_size": [pw, ph],
                    "cam2_quad": None,
                    "cam3_quad": None,
                }
            )
            board_index += 1
    return entries


def valid_quad(quad: Any) -> bool:
    if quad is None:
        return False
    arr = np.asarray(quad, dtype=np.float32)
    return arr.shape == (4, 2) and np.isfinite(arr).all()


def to_quad_array(quad: Any) -> np.ndarray:
    arr = np.asarray(quad, dtype=np.float32)
    if arr.shape != (4, 2):
        raise ValueError(f"Expected quad shape (4, 2), got {arr.shape}")
    return arr


def load_clicks(click_path: Path, board_entries: list[dict[str, Any]]) -> None:
    if not click_path.exists():
        raise FileNotFoundError(f"Clicks file not found: {click_path}")

    with click_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        loaded_boards = data.get("boards", [])
    elif isinstance(data, list):
        loaded_boards = data
    else:
        raise ValueError("Invalid clicks file schema. Expected dict or list.")

    by_id = {b["board_id"]: b for b in board_entries}
    for item in loaded_boards:
        board_id = item.get("board_id")
        if board_id not in by_id:
            continue
        dst = by_id[board_id]
        if valid_quad(item.get("cam2_quad")):
            dst["cam2_quad"] = item["cam2_quad"]
        if valid_quad(item.get("cam3_quad")):
            dst["cam3_quad"] = item["cam3_quad"]


def save_clicks(
    click_path: Path,
    board_entries: list[dict[str, Any]],
    square_size: float,
    image_size_wh: tuple[int, int],
) -> None:
    click_path.parent.mkdir(parents=True, exist_ok=True)

    serializable_boards: list[dict[str, Any]] = []
    for board in board_entries:
        record = {
            "board_id": board["board_id"],
            "pattern_size": board["pattern_size"],
            "cam2_quad": (
                np.asarray(board["cam2_quad"], dtype=np.float32).tolist()
                if valid_quad(board["cam2_quad"])
                else None
            ),
            "cam3_quad": (
                np.asarray(board["cam3_quad"], dtype=np.float32).tolist()
                if valid_quad(board["cam3_quad"])
                else None
            ),
        }
        serializable_boards.append(record)

    payload = {
        "square_size": square_size,
        "image_size": [int(image_size_wh[0]), int(image_size_wh[1])],
        "boards": serializable_boards,
    }
    with click_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def collect_quad_interactive(
    image_bgr: np.ndarray,
    board_id: str,
    pattern_size: tuple[int, int],
    cam_name: str,
    initial_quad: np.ndarray | None = None,
) -> np.ndarray:
    window_name = f"Select corners - {board_id} ({cam_name})"
    points: list[np.ndarray] = []
    if initial_quad is not None and valid_quad(initial_quad):
        points = [np.array(p, dtype=np.float32) for p in np.asarray(initial_quad, dtype=np.float32)]

    instructions = [
        f"{board_id} pattern={pattern_size[0]}x{pattern_size[1]} ({cam_name})",
        "Click outer corners in order: TL, TR, BR, BL",
        "Keys: Enter=accept (4 pts), r=reset, Backspace=undo, Esc=cancel",
    ]

    def draw_canvas() -> np.ndarray:
        canvas = image_bgr.copy()
        for line_idx, text in enumerate(instructions):
            y = 24 + line_idx * 24
            cv2.putText(
                canvas,
                text,
                (14, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                text,
                (14, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                1,
                lineType=cv2.LINE_AA,
            )
        if points:
            for i, p in enumerate(points):
                u, v = int(round(float(p[0]))), int(round(float(p[1])))
                cv2.circle(canvas, (u, v), 5, (0, 255, 0), -1, lineType=cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    str(i + 1),
                    (u + 8, v - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    lineType=cv2.LINE_AA,
                )
            if len(points) >= 2:
                pts_i = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts_i], isClosed=(len(points) == 4), color=(255, 255, 0), thickness=2)
        return canvas

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append(np.array([x, y], dtype=np.float32))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, on_mouse)
    except cv2.error as exc:
        raise RuntimeError(
            "OpenCV GUI window could not be created. Use --load-clicks with a prebuilt corners file."
        ) from exc

    while True:
        cv2.imshow(window_name, draw_canvas())
        key = cv2.waitKey(20) & 0xFF
        if key in (10, 13):
            if len(points) == 4:
                break
        elif key in (8, 127):  # backspace/delete
            if points:
                points.pop()
        elif key == ord("r"):
            points.clear()
        elif key == 27:  # ESC
            cv2.destroyWindow(window_name)
            raise RuntimeError(f"Corner selection canceled for {board_id} ({cam_name}).")

    cv2.destroyWindow(window_name)
    return np.array(points, dtype=np.float32)


def object_points_for_pattern(pattern_size: tuple[int, int], square_size: float) -> np.ndarray:
    pw, ph = pattern_size
    obj = np.zeros((pw * ph, 3), dtype=np.float32)
    grid = np.mgrid[0:pw, 0:ph].T.reshape(-1, 2).astype(np.float32)
    obj[:, :2] = grid * square_size
    return obj


def detect_corners_in_quad(
    gray: np.ndarray,
    pattern_size: tuple[int, int],
    quad: np.ndarray,
) -> tuple[np.ndarray | None, str]:
    pw, ph = pattern_size
    quad = to_quad_array(quad)

    top = float(np.linalg.norm(quad[1] - quad[0]))
    bottom = float(np.linalg.norm(quad[2] - quad[3]))
    left = float(np.linalg.norm(quad[3] - quad[0]))
    right = float(np.linalg.norm(quad[2] - quad[1]))

    board_squares_w = pw + 1
    board_squares_h = ph + 1
    est_cell_w = (top + bottom) / max(2.0, 2.0 * board_squares_w)
    est_cell_h = (left + right) / max(2.0, 2.0 * board_squares_h)
    cell = int(np.clip(round(0.5 * (est_cell_w + est_cell_h)), 24, 160))

    warp_w = max(80, int(board_squares_w * cell))
    warp_h = max(80, int(board_squares_h * cell))
    dst = np.array(
        [[0, 0], [warp_w - 1, 0], [warp_w - 1, warp_h - 1], [0, warp_h - 1]],
        dtype=np.float32,
    )

    H = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(gray, H, (warp_w, warp_h), flags=cv2.INTER_LINEAR)

    sb_flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
    try:
        ok_sb, corners_sb = cv2.findChessboardCornersSB(warped, pattern_size, sb_flags)
    except cv2.error:
        ok_sb, corners_sb = False, None
    if ok_sb and corners_sb is not None and corners_sb.shape[0] == pw * ph:
        H_inv = np.linalg.inv(H)
        mapped = cv2.perspectiveTransform(corners_sb.astype(np.float32), H_inv)
        return mapped, "SB"

    classic_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok_cl, corners_cl = cv2.findChessboardCorners(warped, pattern_size, classic_flags)
    if ok_cl and corners_cl is not None and corners_cl.shape[0] == pw * ph:
        term = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
        refined = cv2.cornerSubPix(warped, corners_cl, (7, 7), (-1, -1), term)
        H_inv = np.linalg.inv(H)
        mapped = cv2.perspectiveTransform(refined.astype(np.float32), H_inv)
        return mapped, "Classic"

    return None, "failed"


def collect_missing_quads(
    board_entries: list[dict[str, Any]],
    cam2_img: np.ndarray,
    cam3_img: np.ndarray,
    click_path: Path,
    save_clicks_enabled: bool,
    square_size: float,
    image_size_wh: tuple[int, int],
) -> None:
    for board in board_entries:
        pattern_size = tuple(board["pattern_size"])
        for cam_name, img in (("cam2", cam2_img), ("cam3", cam3_img)):
            quad_key = f"{cam_name}_quad"
            if valid_quad(board.get(quad_key)):
                continue
            quad = collect_quad_interactive(
                image_bgr=img,
                board_id=str(board["board_id"]),
                pattern_size=pattern_size,
                cam_name=cam_name,
            )
            board[quad_key] = quad.tolist()
            if save_clicks_enabled:
                save_clicks(click_path, board_entries, square_size, image_size_wh)


def detect_all_board_corners(
    board_entries: list[dict[str, Any]],
    gray_cam2: np.ndarray,
    gray_cam3: np.ndarray,
    bgr_cam2: np.ndarray,
    bgr_cam3: np.ndarray,
    click_path: Path,
    save_clicks_enabled: bool,
    square_size: float,
    image_size_wh: tuple[int, int],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray]]:
    max_retries = 3
    corners_cam2: dict[str, np.ndarray] = {}
    corners_cam3: dict[str, np.ndarray] = {}
    valid_boards: list[dict[str, Any]] = []

    for board in board_entries:
        board_id = str(board["board_id"])
        pattern_size = tuple(board["pattern_size"])
        expected_n = pattern_size[0] * pattern_size[1]

        board_ok = True
        for cam_name, gray, bgr in (
            ("cam2", gray_cam2, bgr_cam2),
            ("cam3", gray_cam3, bgr_cam3),
        ):
            quad_key = f"{cam_name}_quad"
            quad = board.get(quad_key)
            if not valid_quad(quad):
                board_ok = False
                print(f"[WARN] Skipping {board_id}: missing {quad_key}.")
                break

            corners = None
            for attempt in range(1, max_retries + 1):
                corners, _ = detect_corners_in_quad(
                    gray,
                    pattern_size,
                    to_quad_array(quad),
                )
                if corners is not None and corners.shape[0] == expected_n:
                    break
                corners = None
                print(
                    f"[WARN] {board_id} {cam_name}: corner detection failed (attempt {attempt}/{max_retries}). "
                    "Please re-click this board."
                )
                new_quad = collect_quad_interactive(
                    image_bgr=bgr,
                    board_id=board_id,
                    pattern_size=pattern_size,
                    cam_name=cam_name,
                    initial_quad=to_quad_array(quad),
                )
                quad = new_quad.tolist()
                board[quad_key] = quad
                if save_clicks_enabled:
                    save_clicks(click_path, board_entries, square_size, image_size_wh)

            if corners is None:
                board_ok = False
                print(f"[WARN] Skipping {board_id}: {cam_name} corner detection failed for {pattern_size}.")
                break

            if cam_name == "cam2":
                corners_cam2[board_id] = corners.astype(np.float32)
            else:
                corners_cam3[board_id] = corners.astype(np.float32)

        if board_ok and board_id in corners_cam2 and board_id in corners_cam3:
            valid_boards.append(board)

    if save_clicks_enabled:
        save_clicks(click_path, board_entries, square_size, image_size_wh)
    return valid_boards, corners_cam2, corners_cam3


def init_intrinsics(image_size_wh: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    w, h = image_size_wh
    focal = float(max(w, h))
    K = np.array(
        [
            [focal, 0.0, w / 2.0],
            [0.0, focal, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    D = np.zeros((5, 1), dtype=np.float64)
    return K, D


def flip_points_180(corners: np.ndarray, pattern_size: tuple[int, int]) -> np.ndarray:
    pw, ph = pattern_size
    reshaped = corners.reshape(ph, pw, 2)
    flipped = np.flip(np.flip(reshaped, axis=0), axis=1)
    return flipped.reshape(-1, 1, 2).astype(np.float32)


def sampson_errors(F: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    x1 = np.hstack([pts1, np.ones((pts1.shape[0], 1), dtype=np.float64)])
    x2 = np.hstack([pts2, np.ones((pts2.shape[0], 1), dtype=np.float64)])
    Fx1 = (F @ x1.T).T
    Ftx2 = (F.T @ x2.T).T
    num = np.sum(x2 * Fx1, axis=1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2 + 1e-12
    return num / den


def estimate_fundamental_matrix(
    image_points_cam2: list[np.ndarray],
    image_points_cam3: list[np.ndarray],
) -> np.ndarray | None:
    pts1 = np.concatenate([p.reshape(-1, 2) for p in image_points_cam2], axis=0).astype(np.float64)
    pts2 = np.concatenate([p.reshape(-1, 2) for p in image_points_cam3], axis=0).astype(np.float64)
    if pts1.shape[0] < 8:
        return None
    F, _mask = cv2.findFundamentalMat(
        pts1,
        pts2,
        method=cv2.FM_RANSAC,
        ransacReprojThreshold=1.5,
        confidence=0.999,
    )
    if F is None:
        return None
    if F.shape[0] > 3:
        F = F[:3, :3]
    if F.shape != (3, 3) or not np.isfinite(F).all():
        return None
    return F


def harmonize_cam3_orientations(
    board_ids: list[str],
    pattern_sizes: list[tuple[int, int]],
    image_points_cam2: list[np.ndarray],
    image_points_cam3: list[np.ndarray],
) -> tuple[list[np.ndarray], dict[str, bool]]:
    # Chessboard corner ordering can be 180-degree ambiguous between stereo views.
    # Use robust epipolar geometry to choose the lower-error orientation per board.
    corrected = [p.copy() for p in image_points_cam3]
    flipped: dict[str, bool] = {board_id: False for board_id in board_ids}

    for _ in range(2):
        F = estimate_fundamental_matrix(image_points_cam2, corrected)
        if F is None:
            break
        changed = False
        for idx, board_id in enumerate(board_ids):
            p2 = image_points_cam2[idx].reshape(-1, 2).astype(np.float64)
            p3 = corrected[idx].reshape(-1, 2).astype(np.float64)
            p3_flip = flip_points_180(corrected[idx], pattern_sizes[idx]).reshape(-1, 2).astype(np.float64)

            e_cur = float(np.median(sampson_errors(F, p2, p3)))
            e_flip = float(np.median(sampson_errors(F, p2, p3_flip)))
            if not np.isfinite(e_cur) or not np.isfinite(e_flip):
                continue

            # Require meaningful reduction to avoid oscillation on near-tie boards.
            if e_flip < e_cur * 0.5 and (e_cur - e_flip) > 0.5:
                corrected[idx] = flip_points_180(corrected[idx], pattern_sizes[idx])
                flipped[board_id] = not flipped[board_id]
                changed = True
        if not changed:
            break
    return corrected, flipped


def calibrate_bundle(
    object_points: list[np.ndarray],
    image_points_cam2: list[np.ndarray],
    image_points_cam3: list[np.ndarray],
    image_size_wh: tuple[int, int],
) -> dict[str, Any]:
    K1_init, D1_init = init_intrinsics(image_size_wh)
    K2_init, D2_init = init_intrinsics(image_size_wh)
    calib_flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    term_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9)

    mono_rms_cam2, K1, D1, _rvecs_cam2, _tvecs_cam2 = cv2.calibrateCamera(
        object_points,
        image_points_cam2,
        image_size_wh,
        K1_init,
        D1_init,
        flags=calib_flags,
        criteria=term_criteria,
    )
    mono_rms_cam3, K2, D2, _rvecs_cam3, _tvecs_cam3 = cv2.calibrateCamera(
        object_points,
        image_points_cam3,
        image_size_wh,
        K2_init,
        D2_init,
        flags=calib_flags,
        criteria=term_criteria,
    )

    stereo_flags = cv2.CALIB_FIX_INTRINSIC
    stereo_rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        object_points,
        image_points_cam2,
        image_points_cam3,
        K1,
        D1,
        K2,
        D2,
        image_size_wh,
        criteria=term_criteria,
        flags=stereo_flags,
    )
    return {
        "mono_rms_cam2": float(mono_rms_cam2),
        "mono_rms_cam3": float(mono_rms_cam3),
        "stereo_rms": float(stereo_rms),
        "K1": K1,
        "D1": D1,
        "K2": K2,
        "D2": D2,
        "R": R,
        "T": T,
        "E": E,
        "F": F,
    }


def colorize_scalar_map(values: np.ndarray, valid_mask: np.ndarray, invert: bool = False) -> np.ndarray:
    out_gray = np.zeros(values.shape, dtype=np.uint8)
    if np.any(valid_mask):
        vals = values[valid_mask]
        v_lo = float(np.percentile(vals, 5))
        v_hi = float(np.percentile(vals, 95))
        if not math.isfinite(v_lo) or not math.isfinite(v_hi) or v_hi <= v_lo:
            v_lo = float(np.min(vals))
            v_hi = float(np.max(vals) + 1e-6)
        norm = np.clip((values - v_lo) / (v_hi - v_lo), 0.0, 1.0)
        if invert:
            norm = 1.0 - norm
        out_gray[valid_mask] = np.round(255.0 * norm[valid_mask]).astype(np.uint8)
    return cv2.applyColorMap(out_gray, cv2.COLORMAP_TURBO)


def board_color(board_id: str) -> tuple[int, int, int]:
    # Stable deterministic color without relying on Python's randomized hash seed.
    seed = 0
    for i, ch in enumerate(board_id):
        seed += (i + 1) * ord(ch)
    b = int((37 * seed) % 256)
    g = int((67 * seed) % 256)
    r = int((97 * seed) % 256)
    return b, g, r


def draw_used_board_corners(
    image: np.ndarray,
    board_ids: list[str],
    image_points: list[np.ndarray],
) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    out = image.copy()
    centers: dict[str, tuple[float, float]] = {}
    for board_id, corners in zip(board_ids, image_points):
        pts = corners.reshape(-1, 2)
        color = board_color(board_id)
        step = max(1, len(pts) // 80)
        for p in pts[::step]:
            u, v = int(round(float(p[0]))), int(round(float(p[1])))
            cv2.circle(out, (u, v), 2, color, -1, lineType=cv2.LINE_AA)
        center = np.mean(pts, axis=0)
        centers[board_id] = (float(center[0]), float(center[1]))
        cv2.putText(
            out,
            board_id,
            (int(center[0]) + 4, int(center[1]) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            lineType=cv2.LINE_AA,
        )
    return out, centers


def draw_board_correspondence_side_by_side(
    cam2_img: np.ndarray,
    cam3_img: np.ndarray,
    board_ids: list[str],
    centers_cam2: dict[str, tuple[float, float]],
    centers_cam3: dict[str, tuple[float, float]],
) -> np.ndarray:
    h = max(cam2_img.shape[0], cam3_img.shape[0])
    w2 = cam2_img.shape[1]
    w3 = cam3_img.shape[1]
    gap = 40
    canvas = np.zeros((h, w2 + gap + w3, 3), dtype=np.uint8)
    canvas[: cam2_img.shape[0], :w2] = cam2_img
    canvas[: cam3_img.shape[0], w2 + gap : w2 + gap + w3] = cam3_img

    cv2.putText(
        canvas,
        "cam2",
        (20, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "cam3",
        (w2 + gap + 20, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        lineType=cv2.LINE_AA,
    )

    for board_id in board_ids:
        if board_id not in centers_cam2 or board_id not in centers_cam3:
            continue
        color = board_color(board_id)
        c2 = centers_cam2[board_id]
        c3 = centers_cam3[board_id]
        p2 = (int(round(c2[0])), int(round(c2[1])))
        p3 = (int(round(c3[0] + w2 + gap)), int(round(c3[1])))
        cv2.circle(canvas, p2, 4, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, p3, 4, color, -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, p2, p3, color, 1, lineType=cv2.LINE_AA)
        cv2.putText(
            canvas,
            board_id,
            (p2[0] + 6, p2[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            lineType=cv2.LINE_AA,
        )
    return canvas


def save_stereo_yaml(
    path: Path,
    image_size_wh: tuple[int, int],
    square_size: float,
    K1: np.ndarray,
    D1: np.ndarray,
    K2: np.ndarray,
    D2: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
    F: np.ndarray,
    R1: np.ndarray,
    R2: np.ndarray,
    P1: np.ndarray,
    P2: np.ndarray,
    Q: np.ndarray,
    T_cam3_cam2: np.ndarray,
    T_cam2_cam3: np.ndarray,
) -> None:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    if not fs.isOpened():
        raise RuntimeError(f"Failed to open YAML for writing: {path}")
    fs.write("image_width", int(image_size_wh[0]))
    fs.write("image_height", int(image_size_wh[1]))
    fs.write("square_size", float(square_size))
    fs.write("K2", K1)
    fs.write("D2", D1)
    fs.write("K3", K2)
    fs.write("D3", D2)
    fs.write("R", R)
    fs.write("T", T)
    fs.write("E", E)
    fs.write("F", F)
    fs.write("R1", R1)
    fs.write("R2", R2)
    fs.write("P1", P1)
    fs.write("P2", P2)
    fs.write("Q", Q)
    fs.write("T_cam3_cam2", T_cam3_cam2)
    fs.write("T_cam2_cam3", T_cam2_cam3)
    fs.release()


def solve_board_extrinsics(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    board_ids: list[str],
    K: np.ndarray,
    D: np.ndarray,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for obj, img, board_id in zip(object_points, image_points, board_ids):
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            out[board_id] = {"ok": False, "rvec": None, "tvec": None}
            continue
        out[board_id] = {
            "ok": True,
            "rvec": rvec.reshape(-1).astype(float).tolist(),
            "tvec": tvec.reshape(-1).astype(float).tolist(),
        }
    return out


def main() -> None:
    configure_opencv_runtime()

    parser = argparse.ArgumentParser(description="Manual-assisted multi-board stereo calibration for one stereo pair.")
    parser.add_argument("--left", default="data/extra_credit/cam2.png", help="Path to left image (cam2).")
    parser.add_argument("--right", default="data/extra_credit/cam3.png", help="Path to right image (cam3).")
    parser.add_argument("--square-size", type=float, default=0.0995, help="Checker square size in meters.")
    parser.add_argument("--output-dir", default="output/extra_credit", help="Directory for all outputs.")
    parser.add_argument(
        "--load-clicks",
        default=None,
        help="Optional path to existing corners_manual.json. If omitted and output/corners_manual.json exists, it is auto-loaded.",
    )
    parser.add_argument("--save-clicks", dest="save_clicks", action="store_true", help="Save click JSON updates.")
    parser.add_argument("--no-save-clicks", dest="save_clicks", action="store_false", help="Disable saving click JSON (default).")
    parser.set_defaults(save_clicks=False)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    left_img = cv2.imread(args.left, cv2.IMREAD_COLOR)
    right_img = cv2.imread(args.right, cv2.IMREAD_COLOR)
    if left_img is None:
        raise FileNotFoundError(f"Cannot read left image: {args.left}")
    if right_img is None:
        raise FileNotFoundError(f"Cannot read right image: {args.right}")
    if left_img.shape[:2] != right_img.shape[:2]:
        raise ValueError(f"Image size mismatch: left={left_img.shape[:2]}, right={right_img.shape[:2]}")

    h, w = left_img.shape[:2]
    image_size_wh = (w, h)
    gray_left = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)

    board_entries = build_board_entries()
    click_path = Path(args.load_clicks) if args.load_clicks else (output_dir / "corners_manual.json")
    if click_path.exists():
        print(f"[INFO] Loading click data from: {click_path}")
        load_clicks(click_path, board_entries)

    needs_quads = any(
        (not valid_quad(b.get("cam2_quad"))) or (not valid_quad(b.get("cam3_quad")))
        for b in board_entries
    )
    if needs_quads:
        print("[INFO] Starting interactive board quad collection.")
        collect_missing_quads(
            board_entries=board_entries,
            cam2_img=left_img,
            cam3_img=right_img,
            click_path=click_path,
            save_clicks_enabled=args.save_clicks,
            square_size=args.square_size,
            image_size_wh=image_size_wh,
        )

    if args.save_clicks:
        save_clicks(click_path, board_entries, args.square_size, image_size_wh)

    valid_boards, corners_cam2, corners_cam3 = detect_all_board_corners(
        board_entries=board_entries,
        gray_cam2=gray_left,
        gray_cam3=gray_right,
        bgr_cam2=left_img,
        bgr_cam3=right_img,
        click_path=click_path,
        save_clicks_enabled=args.save_clicks,
        square_size=args.square_size,
        image_size_wh=image_size_wh,
    )

    if len(valid_boards) < 3:
        raise RuntimeError(
            f"Only {len(valid_boards)} valid boards were detected. Need at least 3 to calibrate robustly."
        )

    object_points: list[np.ndarray] = []
    image_points_cam2: list[np.ndarray] = []
    image_points_cam3: list[np.ndarray] = []
    board_ids: list[str] = []
    pattern_sizes: list[tuple[int, int]] = []
    for board in valid_boards:
        board_id = str(board["board_id"])
        pattern_size = tuple(board["pattern_size"])
        obj = object_points_for_pattern(pattern_size, args.square_size)
        c2 = corners_cam2[board_id].astype(np.float32)
        c3 = corners_cam3[board_id].astype(np.float32)
        object_points.append(obj)
        image_points_cam2.append(c2)
        image_points_cam3.append(c3)
        board_ids.append(board_id)
        pattern_sizes.append(pattern_size)

    image_points_cam3, flipped_by_board = harmonize_cam3_orientations(
        board_ids,
        pattern_sizes,
        image_points_cam2,
        image_points_cam3,
    )
    flipped_count = int(sum(1 for is_flipped in flipped_by_board.values() if is_flipped))
    if flipped_count > 0:
        print(f"[INFO] Applied 180-degree corner-order correction on cam3 for {flipped_count} board(s).")

    used_object_points = object_points
    used_image_points_cam2 = image_points_cam2
    used_image_points_cam3 = image_points_cam3
    used_board_ids = board_ids
    calib_final = calibrate_bundle(used_object_points, used_image_points_cam2, used_image_points_cam3, image_size_wh)

    K1 = calib_final["K1"]
    D1 = calib_final["D1"]
    K2 = calib_final["K2"]
    D2 = calib_final["D2"]
    R = calib_final["R"]
    T = calib_final["T"]
    E = calib_final["E"]
    F = calib_final["F"]
    mono_rms_cam2 = float(calib_final["mono_rms_cam2"])
    mono_rms_cam3 = float(calib_final["mono_rms_cam3"])
    stereo_rms = float(calib_final["stereo_rms"])

    undist_cam2 = cv2.undistort(left_img, K1, D1)
    undist_cam3 = cv2.undistort(right_img, K2, D2)
    cv2.imwrite(str(output_dir / "cam2_undistorted.png"), undist_cam2)
    cv2.imwrite(str(output_dir / "cam3_undistorted.png"), undist_cam3)

    R1, R2, P1, P2, Q, _roi1, _roi2 = cv2.stereoRectify(
        K1,
        D1,
        K2,
        D2,
        image_size_wh,
        R,
        T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0.0,
    )
    map1x, map1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, image_size_wh, cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, image_size_wh, cv2.CV_32FC1)
    rect_cam2 = cv2.remap(left_img, map1x, map1y, interpolation=cv2.INTER_LINEAR)
    rect_cam3 = cv2.remap(right_img, map2x, map2y, interpolation=cv2.INTER_LINEAR)

    gray_rect_cam2 = cv2.cvtColor(rect_cam2, cv2.COLOR_BGR2GRAY)
    gray_rect_cam3 = cv2.cvtColor(rect_cam3, cv2.COLOR_BGR2GRAY)
    block_size = 5
    num_disparities = 16 * 12
    stereo_matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disparity = stereo_matcher.compute(gray_rect_cam2, gray_rect_cam3).astype(np.float32) / 16.0
    valid_disp = disparity > 0.0
    disp_color = colorize_scalar_map(disparity, valid_disp, invert=False)
    cv2.imwrite(str(output_dir / "disparity_map.png"), disp_color)

    baseline = float(abs(-P2[0, 3] / P2[0, 0]))

    T_cam3_cam2 = np.eye(4, dtype=np.float64)
    T_cam3_cam2[:3, :3] = R
    T_cam3_cam2[:3, 3] = T.reshape(3)
    T_cam2_cam3 = np.linalg.inv(T_cam3_cam2)

    save_stereo_yaml(
        path=output_dir / "stereo_params.yaml",
        image_size_wh=image_size_wh,
        square_size=args.square_size,
        K1=K1,
        D1=D1,
        K2=K2,
        D2=D2,
        R=R,
        T=T,
        E=E,
        F=F,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
        T_cam3_cam2=T_cam3_cam2,
        T_cam2_cam3=T_cam2_cam3,
    )

    cam2_extrinsics = solve_board_extrinsics(used_object_points, used_image_points_cam2, used_board_ids, K1, D1)
    cam3_extrinsics = solve_board_extrinsics(used_object_points, used_image_points_cam3, used_board_ids, K2, D2)

    corners_used_cam2, centers_cam2 = draw_used_board_corners(left_img, used_board_ids, used_image_points_cam2)
    corners_used_cam3, centers_cam3 = draw_used_board_corners(right_img, used_board_ids, used_image_points_cam3)
    cv2.imwrite(str(output_dir / "cam2_board_corners_used.png"), corners_used_cam2)
    cv2.imwrite(str(output_dir / "cam3_board_corners_used.png"), corners_used_cam3)
    correspondence_vis = draw_board_correspondence_side_by_side(
        cam2_img=left_img,
        cam3_img=right_img,
        board_ids=used_board_ids,
        centers_cam2=centers_cam2,
        centers_cam3=centers_cam3,
    )
    cv2.imwrite(str(output_dir / "board_correspondence_cam2_cam3_used.png"), correspondence_vis)

    expected_total = sum(count for _pattern, count in BOARD_LAYOUT)
    detected_total = len(valid_boards)
    failed_total = max(0, expected_total - detected_total)
    used_total = len(used_board_ids)
    valid_disp_vals = disparity[valid_disp]

    summary = {
        "detected_board_count": detected_total,
        "used_board_count": used_total,
        "orientation_flipped_board_count": flipped_count,
        "expected_board_count": expected_total,
        "failed_board_count": failed_total,
        "mono_rms_cam2": float(mono_rms_cam2),
        "mono_rms_cam3": float(mono_rms_cam3),
        "stereo_rms": float(stereo_rms),
        "baseline_m": baseline,
        "disparity_valid_ratio": float(np.mean(valid_disp.astype(np.float32))),
        "disparity_min": float(np.min(valid_disp_vals)) if valid_disp_vals.size else math.nan,
        "disparity_median": float(np.median(valid_disp_vals)) if valid_disp_vals.size else math.nan,
        "disparity_max": float(np.max(valid_disp_vals)) if valid_disp_vals.size else math.nan,
    }

    extras_path = output_dir / "per_board_extrinsics.json"
    with extras_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "board_ids": used_board_ids,
                "orientation_flipped_board_ids": [b for b, is_flipped in flipped_by_board.items() if is_flipped],
                "cam2_extrinsics": cam2_extrinsics,
                "cam3_extrinsics": cam3_extrinsics,
                "summary": summary,
            },
            f,
            indent=2,
        )

    print(
        "[DONE] Stereo calibration complete. "
        f"Detected/used boards: {detected_total}/{used_total} (expected {expected_total}), "
        f"flips: {flipped_count}, "
        f"stereo RMS: {stereo_rms:.6f}, baseline: {baseline:.6f} m, output: {output_dir}"
    )


if __name__ == "__main__":
    main()
