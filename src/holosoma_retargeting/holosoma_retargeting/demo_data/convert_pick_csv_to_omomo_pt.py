#!/usr/bin/env python3
"""Convert pick*.csv (xrobot / unreal body poses) to InterMimic / OMOMO_new .pt layout.

Output tensor shape: (T, 591), compatible with ``load_intermimic_data()``:
  - [:, 162:318]  human joint positions, 52 x 3 (world xyz)
  - [:, 318:325]  object pose [qx, qy, qz, qw, x, y, z] (zeros by default)
  - other columns left at 0

Priority: ``unreal_*`` positions (GMR / TWIST2 naming) with ``xrobot_*`` fallback.
Default normalization: subtract frame-0 pelvis, scale to target human height (meters).
"""

from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

# Allow importing GMR name table from holosoma_retargeting package root
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from data_utils.convert_gmr_ik_config import GMR_HUMAN_TO_SMPLH  # noqa: E402

# SMPL-H joint order used by holosoma (52 joints)
SMPLH_JOINT_NAMES: tuple[str, ...] = (
    "Pelvis",
    "L_Hip",
    "L_Knee",
    "L_Ankle",
    "L_Toe",
    "R_Hip",
    "R_Knee",
    "R_Ankle",
    "R_Toe",
    "Torso",
    "Spine",
    "Chest",
    "Neck",
    "Head",
    "L_Thorax",
    "L_Shoulder",
    "L_Elbow",
    "L_Wrist",
    "L_Index1",
    "L_Index2",
    "L_Index3",
    "L_Middle1",
    "L_Middle2",
    "L_Middle3",
    "L_Pinky1",
    "L_Pinky2",
    "L_Pinky3",
    "L_Ring1",
    "L_Ring2",
    "L_Ring3",
    "L_Thumb1",
    "L_Thumb2",
    "L_Thumb3",
    "R_Thorax",
    "R_Shoulder",
    "R_Elbow",
    "R_Wrist",
    "R_Index1",
    "R_Index2",
    "R_Index3",
    "R_Middle1",
    "R_Middle2",
    "R_Middle3",
    "R_Pinky1",
    "R_Pinky2",
    "R_Pinky3",
    "R_Ring1",
    "R_Ring2",
    "R_Ring3",
    "R_Thumb1",
    "R_Thumb2",
    "R_Thumb3",
)

OMOMO_FEATURE_DIM = 591
HUMAN_SLICE = slice(162, 162 + 52 * 3)

# unreal_{Body}_px columns -> SMPL-H (via GMR human names)
UNREAL_BODY_TO_SMPLH: dict[str, str] = {
    gmr_name: smplh_name for gmr_name, smplh_name in GMR_HUMAN_TO_SMPLH.items() if gmr_name[0].isupper()
}

# xrobot fallback for joints missing from unreal block in pick CSV
XROBOT_BODY_MAP: dict[str, str] = {
    "Pelvis": "Pelvis",
    "L_Hip": "Left_Hip",
    "L_Knee": "Left_Knee",
    "L_Ankle": "Left_Ankle",
    "L_Toe": "Left_Foot",
    "R_Hip": "Right_Hip",
    "R_Knee": "Right_Knee",
    "R_Ankle": "Right_Ankle",
    "R_Toe": "Right_Foot",
    "Torso": "Spine1",
    "Spine": "Spine",
    "Chest": "Spine2",
    "Neck": "Neck",
    "Head": "Head",
    "L_Thorax": "Left_Collar",
    "L_Shoulder": "Left_Shoulder",
    "L_Elbow": "Left_Elbow",
    "L_Wrist": "Left_Wrist",
    "R_Thorax": "Right_Collar",
    "R_Shoulder": "Right_Shoulder",
    "R_Elbow": "Right_Elbow",
    "R_Wrist": "Right_Wrist",
}

FINGER_CHAINS: tuple[tuple[str, str, str, str, str], ...] = (
    ("L_Thumb1", "L_Thumb2", "L_Thumb3", "L_Wrist", "left_LeftHandThumbTip"),
    ("L_Index1", "L_Index2", "L_Index3", "L_Wrist", "left_LeftHandIndexTip"),
    ("L_Middle1", "L_Middle2", "L_Middle3", "L_Wrist", "left_LeftHandMiddleTip"),
    ("L_Ring1", "L_Ring2", "L_Ring3", "L_Wrist", "left_LeftHandRingTip"),
    ("L_Pinky1", "L_Pinky2", "L_Pinky3", "L_Wrist", "left_LeftHandLittleTip"),
    ("R_Thumb1", "R_Thumb2", "R_Thumb3", "R_Wrist", "right_RightHandThumbTip"),
    ("R_Index1", "R_Index2", "R_Index3", "R_Wrist", "right_RightHandIndexTip"),
    ("R_Middle1", "R_Middle2", "R_Middle3", "R_Wrist", "right_RightHandMiddleTip"),
    ("R_Ring1", "R_Ring2", "R_Ring3", "R_Wrist", "right_RightHandRingTip"),
    ("R_Pinky1", "R_Pinky2", "R_Pinky3", "R_Wrist", "right_RightHandLittleTip"),
)


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"No header in {csv_path}")
        return list(reader)


def _pos_from_columns(row: dict[str, str], prefix: str) -> np.ndarray | None:
    px, py, pz = f"{prefix}_px", f"{prefix}_py", f"{prefix}_pz"
    if px not in row or row[px] == "":
        return None
    return np.array([float(row[px]), float(row[py]), float(row[pz])], dtype=np.float32)


def _pos_from_unreal(row: dict[str, str], unreal_body: str) -> np.ndarray | None:
    return _pos_from_columns(row, f"unreal_{unreal_body}")


def _pos_from_xrobot(row: dict[str, str], body: str) -> np.ndarray:
    return _pos_from_columns(row, f"xrobot_{body}")  # type: ignore[return-value]


def _chain_positions(wrist: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(wrist + (end - wrist) * t for t in (1.0 / 3.0, 2.0 / 3.0, 1.0))


def _interpolate_joints(human: np.ndarray, name_to_idx: dict[str, str], a: str, b: str, out: str, t: float) -> None:
    if out in name_to_idx and a in name_to_idx and b in name_to_idx:
        human[:, name_to_idx[out]] = (1.0 - t) * human[:, name_to_idx[a]] + t * human[:, name_to_idx[b]]


def build_human_joints(rows: list[dict[str, str]], *, prefer_unreal: bool = True) -> np.ndarray:
    """Build (T, 52, 3) in SMPLH_JOINT_NAMES order."""
    n_frames = len(rows)
    human = np.zeros((n_frames, len(SMPLH_JOINT_NAMES), 3), dtype=np.float32)
    name_to_idx = {n: i for i, n in enumerate(SMPLH_JOINT_NAMES)}

    # Build reverse map: smplh -> unreal body name
    smplh_to_unreal = {v: k for k, v in UNREAL_BODY_TO_SMPLH.items()}

    for t, row in enumerate(rows):
        for smpl_name in SMPLH_JOINT_NAMES:
            pos = None
            if prefer_unreal and smpl_name in smplh_to_unreal:
                pos = _pos_from_unreal(row, smplh_to_unreal[smpl_name])
            if pos is None and smpl_name in XROBOT_BODY_MAP:
                pos = _pos_from_xrobot(row, XROBOT_BODY_MAP[smpl_name])
            if pos is not None:
                human[t, name_to_idx[smpl_name]] = pos

        for j1, j2, j3, wrist_name, tip_prefix in FINGER_CHAINS:
            wrist = human[t, name_to_idx[wrist_name]].copy()
            tip = _pos_from_columns(row, tip_prefix)
            if tip is None:
                hand_body = "Left_Hand" if wrist_name.startswith("L_") else "Right_Hand"
                tip = _pos_from_xrobot(row, hand_body)
            p1, p2, p3 = _chain_positions(wrist, tip)
            human[t, name_to_idx[j1]] = p1
            human[t, name_to_idx[j2]] = p2
            human[t, name_to_idx[j3]] = p3

    # Ankles not in unreal pick CSV: mid-point knee <-> toe / foot
    _interpolate_joints(human, name_to_idx, "L_Knee", "L_Toe", "L_Ankle", 0.5)
    _interpolate_joints(human, name_to_idx, "R_Knee", "R_Toe", "R_Ankle", 0.5)

    return human


def normalize_human_joints(
    human: np.ndarray,
    *,
    subtract_pelvis_origin: bool = True,
    target_height: float = 1.75,
    ue_to_z_up: bool = False,
) -> np.ndarray:
    """Origin at pelvis + scale to target standing height (m)."""
    out = human.copy()
    pelvis_i = SMPLH_JOINT_NAMES.index("Pelvis")

    if ue_to_z_up:
        # UE: X forward, Y right, Z up -> holosoma Z-up (X, Y horizontal, Z up)
        # Apply only after centering if needed; common fix: swap Y/Z for world dumps
        perm = out[..., [0, 2, 1]].copy()
        perm[..., 2] *= -1.0
        out = perm

    if subtract_pelvis_origin:
        origin = out[0, pelvis_i].copy()
        out = out - origin
        # OMOMO clips keep an absolute pelvis height (~0.57 * human height) for smplh init;
        # all-zero pelvis breaks transform_from_human_to_world in robot_retarget.
        pelvis_anchor_z = target_height * 0.57
        out[:, pelvis_i] += np.array([0.0, 0.0, pelvis_anchor_z], dtype=np.float32)

    head_i = SMPLH_JOINT_NAMES.index("Head")
    toe_indices = [
        SMPLH_JOINT_NAMES.index("L_Toe"),
        SMPLH_JOINT_NAMES.index("R_Toe"),
    ]
    z_top = out[:, head_i, 2].max()
    z_bot = out[:, toe_indices, 2].min()
    measured_height = float(z_top - z_bot)
    if measured_height > 1e-4:
        scale = target_height / measured_height
        out = out * scale

    return out


def build_omomo_tensor(human_joints: np.ndarray) -> np.ndarray:
    n_frames = human_joints.shape[0]
    data = np.zeros((n_frames, OMOMO_FEATURE_DIM), dtype=np.float32)
    data[:, HUMAN_SLICE] = human_joints.reshape(n_frames, -1)
    return data


def load_target_height(
    height_dict_path: Path,
    subject_key: str,
    cli_height: float | None,
) -> float:
    if cli_height is not None:
        return cli_height
    if height_dict_path.is_file():
        with height_dict_path.open("rb") as f:
            height_dict = pickle.load(f)
        if subject_key in height_dict:
            return float(height_dict[subject_key])
    return 1.75


def update_height_dict(height_dict_path: Path, subject_key: str, height: float) -> None:
    height_dict: dict[str, float] = {}
    if height_dict_path.is_file():
        with height_dict_path.open("rb") as f:
            height_dict = pickle.load(f)
    height_dict[subject_key] = float(height)
    height_dict_path.parent.mkdir(parents=True, exist_ok=True)
    with height_dict_path.open("wb") as f:
        pickle.dump(height_dict, f)
    print(f"Updated {height_dict_path}: {subject_key} -> {height}")


def compare_to_reference(human: np.ndarray, reference_pt: Path) -> None:
    if not reference_pt.is_file():
        return
    ref = torch.load(reference_pt, map_location="cpu")
    arr = ref.detach().numpy() if hasattr(ref, "detach") else np.asarray(ref)
    ref_h = arr[:, 162 : 162 + 52 * 3].reshape(-1, 52, 3)
    print(
        f"  reference {reference_pt.name}: range [{ref_h.min():.3f}, {ref_h.max():.3f}] "
        f"pelvis0={ref_h[0, 0]}"
    )
    print(
        f"  converted range [{human.min():.3f}, {human.max():.3f}] pelvis0={human[0, 0]}"
    )


def convert_pick_csv_to_pt(
    csv_path: Path,
    output_pt: Path,
    *,
    subject_key: str = "pick1",
    human_height: float | None = None,
    height_dict_path: Path | None = None,
    subtract_pelvis_origin: bool = True,
    ue_to_z_up: bool = False,
    update_height_dict_entry: bool = False,
    reference_pt: Path | None = None,
) -> None:
    rows = _read_csv_rows(csv_path)
    human = build_human_joints(rows)

    here = Path(__file__).resolve().parent
    hdict = height_dict_path or (here / "height_dict.pkl")
    target_h = load_target_height(hdict, subject_key, human_height)

    human = normalize_human_joints(
        human,
        subtract_pelvis_origin=subtract_pelvis_origin,
        target_height=target_h,
        ue_to_z_up=ue_to_z_up,
    )

    if update_height_dict_entry:
        update_height_dict(hdict, subject_key, target_h)

    tensor = torch.from_numpy(build_omomo_tensor(human))
    output_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, output_pt)

    arr = tensor.numpy()
    hj = arr[:, 162 : 162 + 52 * 3].reshape(-1, 52, 3)
    print(f"Wrote {output_pt}")
    print(f"  shape={tuple(tensor.shape)} subject={subject_key} target_height={target_h}")
    print(f"  human_joints {hj.shape} range [{hj.min():.4f}, {hj.max():.4f}] pelvis0={hj[0, 0]}")
    if reference_pt:
        compare_to_reference(hj, reference_pt)


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Convert pick CSV to OMOMO_new .pt")
    parser.add_argument("--input", type=Path, default=here / "pick1.csv")
    parser.add_argument("--output", type=Path, default=here / "OMOMO_new" / "pick1.pt")
    parser.add_argument("--subject-key", type=str, default="pick1", help="height_dict key / task_name stem")
    parser.add_argument("--human-height", type=float, default=None, help="Target height in meters")
    parser.add_argument("--height-dict", type=Path, default=here / "height_dict.pkl")
    parser.add_argument(
        "--no-subtract-pelvis-origin",
        action="store_true",
        help="Disable subtracting frame-0 pelvis (not recommended)",
    )
    parser.add_argument("--ue-to-z-up", action="store_true", help="Apply UE Y-up to Z-up fix (if skeleton lies wrong)")
    parser.add_argument("--update-height-dict", action="store_true", help="Write subject-key height into height_dict.pkl")
    parser.add_argument(
        "--reference-pt",
        type=Path,
        default=here / "OMOMO_new" / "sub3_largebox_003.pt",
        help="Print stats vs this reference OMOMO clip",
    )
    args = parser.parse_args()
    convert_pick_csv_to_pt(
        args.input,
        args.output,
        subject_key=args.subject_key,
        human_height=args.human_height,
        height_dict_path=args.height_dict,
        subtract_pelvis_origin=not args.no_subtract_pelvis_origin,
        ue_to_z_up=args.ue_to_z_up,
        update_height_dict_entry=args.update_height_dict,
        reference_pt=args.reference_pt,
    )


if __name__ == "__main__":
    main()
