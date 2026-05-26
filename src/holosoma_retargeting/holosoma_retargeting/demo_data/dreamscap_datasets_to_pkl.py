#!/usr/bin/env python3
"""Convert DreamScap / pick*.csv (xrobot + unreal poses) to collect_mocap-style .pkl.

Output dict (pickle):
  - keypoints_3d:    float32 (T, J, 3)  world positions (meters, as in CSV)
  - joint_rotations: float32 (T, J, 4)  quaternions [w, x, y, z]
  - confidence:      float32 (T,)       default all 1.0

Joint order follows SMPL-H (J=52), same as ``convert_pick_csv_to_omomo_pt.py``.

Example:
  python dreamscap_datasets_to_pkl.py --input pick1.csv
  python dreamscap_datasets_to_pkl.py --input pick1.csv --output dreamscap_datasets/pick1.pkl
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from convert_pick_csv_to_omomo_pt import (  # noqa: E402
    FINGER_CHAINS,
    SMPLH_JOINT_NAMES,
    UNREAL_BODY_TO_SMPLH,
    XROBOT_BODY_MAP,
    _chain_positions,
    _interpolate_joints,
    _pos_from_columns,
    _pos_from_unreal,
    _pos_from_xrobot,
    _read_csv_rows,
    build_human_joints,
)

_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _quat_from_columns(row: dict[str, str], prefix: str) -> np.ndarray | None:
    qw, qx, qy, qz = f"{prefix}_qw", f"{prefix}_qx", f"{prefix}_qy", f"{prefix}_qz"
    if qw not in row or row[qw] == "":
        return None
    q = np.array([float(row[qw]), float(row[qx]), float(row[qy]), float(row[qz])], dtype=np.float32)
    n = float(np.linalg.norm(q))
    if n < 1e-8:
        return _IDENTITY_QUAT.copy()
    return q / n


def _quat_from_unreal(row: dict[str, str], unreal_body: str) -> np.ndarray | None:
    return _quat_from_columns(row, f"unreal_{unreal_body}")


def _quat_from_xrobot(row: dict[str, str], body: str) -> np.ndarray | None:
    return _quat_from_columns(row, f"xrobot_{body}")


def _slerp_quat(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between unit quaternions [w,x,y,z]."""
    q0 = q0 / (np.linalg.norm(q0) + 1e-8)
    q1 = q1 / (np.linalg.norm(q1) + 1e-8)
    dot = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + t * (q1 - q0)
        return out / (np.linalg.norm(out) + 1e-8)
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta = theta_0 * t
    s0 = np.sin(theta_0 - theta) / sin_theta_0
    s1 = np.sin(theta) / sin_theta_0
    return s0 * q0 + s1 * q1


def _interpolate_joint_quats(
    rots: np.ndarray,
    name_to_idx: dict[str, int],
    a: str,
    b: str,
    out: str,
    t: float,
) -> None:
    if out in name_to_idx and a in name_to_idx and b in name_to_idx:
        rots[:, name_to_idx[out]] = np.stack(
            [_slerp_quat(rots[f, name_to_idx[a]], rots[f, name_to_idx[b]], t) for f in range(rots.shape[0])],
            axis=0,
        )


def build_human_rotations(rows: list[dict[str, str]], *, prefer_unreal: bool = True) -> np.ndarray:
    """Build (T, 52, 4) quaternions in SMPLH_JOINT_NAMES order."""
    n_frames = len(rows)
    rots = np.tile(_IDENTITY_QUAT, (n_frames, len(SMPLH_JOINT_NAMES), 1))
    name_to_idx = {n: i for i, n in enumerate(SMPLH_JOINT_NAMES)}
    smplh_to_unreal = {v: k for k, v in UNREAL_BODY_TO_SMPLH.items()}

    for t, row in enumerate(rows):
        for smpl_name in SMPLH_JOINT_NAMES:
            quat = None
            if prefer_unreal and smpl_name in smplh_to_unreal:
                quat = _quat_from_unreal(row, smplh_to_unreal[smpl_name])
            if quat is None and smpl_name in XROBOT_BODY_MAP:
                quat = _quat_from_xrobot(row, XROBOT_BODY_MAP[smpl_name])
            if quat is not None:
                rots[t, name_to_idx[smpl_name]] = quat

        for j1, j2, j3, wrist_name, _tip_prefix in FINGER_CHAINS:
            wrist_q = rots[t, name_to_idx[wrist_name]].copy()
            rots[t, name_to_idx[j1]] = wrist_q
            rots[t, name_to_idx[j2]] = wrist_q
            rots[t, name_to_idx[j3]] = wrist_q

    _interpolate_joint_quats(rots, name_to_idx, "L_Knee", "L_Toe", "L_Ankle", 0.5)
    _interpolate_joint_quats(rots, name_to_idx, "R_Knee", "R_Toe", "R_Ankle", 0.5)

    return rots.astype(np.float32)


def convert_csv_to_pkl(
    csv_path: Path,
    output_pkl: Path,
    *,
    prefer_unreal: bool = True,
) -> None:
    rows = _read_csv_rows(csv_path)
    keypoints_3d = build_human_joints(rows, prefer_unreal=prefer_unreal)
    joint_rotations = build_human_rotations(rows, prefer_unreal=prefer_unreal)
    confidence = np.ones(len(rows), dtype=np.float32)

    payload = {
        "keypoints_3d": keypoints_3d.astype(np.float32),
        "joint_rotations": joint_rotations,
        "confidence": confidence,
        "joint_names": list(SMPLH_JOINT_NAMES),
        "source_csv": str(csv_path.resolve()),
    }

    output_pkl.parent.mkdir(parents=True, exist_ok=True)
    with output_pkl.open("wb") as f:
        pickle.dump(payload, f)

    print(f"Wrote {output_pkl}")
    print(f"  keypoints_3d    {keypoints_3d.shape}  range [{keypoints_3d.min():.4f}, {keypoints_3d.max():.4f}]")
    print(f"  joint_rotations {joint_rotations.shape}")
    print(f"  confidence      {confidence.shape}  (all 1.0)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert DreamScap pick CSV to .pkl mocap bundle")
    parser.add_argument("--input", type=Path, default=_HERE / "pick1.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .pkl (default: dreamscap_datasets/<stem>.pkl)",
    )
    parser.add_argument(
        "--xrobot-only",
        action="store_true",
        help="Use xrobot_* columns only (skip unreal_* priority)",
    )
    args = parser.parse_args()

    output = args.output or (_HERE / "dreamscap_datasets" / f"{args.input.stem}.pkl")
    convert_csv_to_pkl(
        args.input,
        output,
        prefer_unreal=not args.xrobot_only,
    )


if __name__ == "__main__":
    main()
