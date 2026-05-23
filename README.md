# OpenArmX DragLab: single-parcel demo with three scripted right-hand grasp priors (Isaac Lab)

This guide describes the **single-parcel** Isaac Lab demo: a **sort → handover → place** flow where you pick **one of three right-arm grasp priors** per run via the CLI. It shares the scene builder and library with the multi-parcel relay script, but only **one box** is spawned each time.

<span style="background:#E8F5E9;padding:2px 8px;border-radius:6px;"><b>✅ Success</b></span>
<span style="background:#FFF8E1;padding:2px 8px;border-radius:6px;"><b>⚠️ Note</b></span>
<span style="background:#FFEBEE;padding:2px 8px;border-radius:6px;"><b>🚨 Important</b></span>
<span style="background:#E3F2FD;padding:2px 8px;border-radius:6px;"><b>💡 Tip</b></span>

> <span style="background:#FFEBEE;color:#B71C1C;padding:2px 6px;border-radius:4px;"><b>🚨 Before you start:</b></span>  
> <b>1)</b> Configure Isaac Lab and `OPENARMX_USD_DIR` as in the root `README.md`.  
> <b>2)</b> Run `pip install -e source/openarmx_draglab`.  
> <b>3)</b> Each run selects **one** prior via **`--right-autonomy-grasp`** (modes are not rotated inside a single simulation).

## Contents

0. Open-source core files (three priors)  
1. Goal  
2. Scenario and prior behavior  
3. What the demo implements  
4. Scope  
5. High-level flow  
6. Code map  
7. How to run  
8. Key tunable parameters  
9. Debugging  
10. Future work  
11. Related documents  

Chinese version: [`README_CN.md`](README_CN.md).

---

## 📦 0. Open-source core files (three priors)

For publishing **single-parcel + three right-hand priors** (`opposing` / `perp_chest` / `z_minus`), treat these paths as the **maintained baseline**. Filenames containing `副本` are historical snapshots only—not the release line.

| Role | Path |
|------|------|
| **Simulation entry (single parcel, CLI prior)** | `scripts/demos/openarmx_drag_target_demo_single_parcel.py` |
| **Shared scene / state-machine library (priors + thresholds)** | `source/openarmx_draglab/openarmx_draglab/apps/drag_target_demo.py` |
| **OpenArmX USD / articulation (runtime)** | `source/openarmx_draglab/openarmx_draglab/assets/openarmx.py` |

**Lineage:** `openarmx_drag_target_demo_single_parcel.py` continues the former **`openarmx_drag_target_demo_副本5.7上午.py`**; behavior and tunables are defined primarily in **`drag_target_demo.py`**.

> <span style="background:#E3F2FD;color:#0D47A1;padding:2px 6px;border-radius:4px;"><b>💡 Note</b></span> `openarmx_drag_target_demo_single_parcel_three_grasps.py` is another single-parcel entry with the same patching idea; this doc standardizes on **`openarmx_drag_target_demo_single_parcel.py`**.

---

## 📋 1. Goal

Describe the **single-parcel** Isaac Lab demo that runs **three prior (scripted) right-arm grasp modes** in a simplified **sorting → handover → place** flow. It uses the **same scene builder and library** as the multi-parcel relay script `openarmx_drag_target_demo.py`, but spawns **one parcel** and selects the grasp prior **per run** via `--right-autonomy-grasp`.

---

## 🏭 2. Scenario and prior behavior

The scene models **parcel sorting with a cooperative takeover**: **green** areas denote (1) a **pick/sort zone** (infeed) and (2) a **place/sort zone** (outfeed), in a conveyor-line style layout. The left arm picks boxes in the grasp zone with **variable XY, yaw, and size** (within configured bounds), lifts, and moves to a **chest / handover pose** (translation and orientation are tunable). The right arm applies **one of three scripted priors**, takes over the parcel, and places it in the **green place zone**.

### 🎯 2.1 What each prior is for (expected behavior)

These are **fixed geometric priors** (tool pose rules from the left handover frame + parcel COM), not learned policies.

| Mode | Role of the prior |
|------|-------------------|
| **`opposing`** | Right approach **opposes** the left tool z-axis; jaws tend to **pinch across** the parcel. Useful for a counter-facing second grip after the left top grasp. |
| **`perp_chest`** | Right approach is **perpendicular** to the left z-axis, biased **outward from the chest** (world seed axis `RIGHT_AUTONOMY_CHEST_OUTWARD_WORLD`). **Side takeover** with different contact normals and more clearance from the left arm. |
| **`z_minus`** | Right tool z aligns with **world −Z**; inner-jaw normal is restricted to **±world X** to reduce clashes. **Underhand / lift-from-below** style grasp and a distinct path toward place. |

> <span style="background:#E3F2FD;color:#0D47A1;padding:2px 6px;border-radius:4px;"><b>💡 CLI aliases</b></span> `y_plus`, `x_plus`, `z-`, `bottom`, … are normalized in `drag_target_demo._normalize_right_grasp_mode`.

---

## ✅ 3. What the demo implements

- **Left arm (auto)**: top-down approach, hover/descend, parallel-jaw close, PhysX squeeze, optional **kinematic latch** on the left TCP, pre-handover lift, **mode-specific handover translation** + shared handover orientation.
- **Right arm (auto)**: scripted **wp1 → wp2** from **parcel COM + left TCP quaternion** (measurement path may use live left TCP for non-opposing modes), close, **grip settle / hold**, optional **right TCP kinematic carry**, **left open + lateral clearance**, **place hover**, open, **post-release lift**, homing.
- **CLI**: `--right-autonomy-grasp {opposing,perp_chest,z_minus,...}`.
- **Markers**: gray `/World/Target` (left IK), purple `/World/RightArmDragTarget` (right IK); script-synced in auto mode unless the user drags off the scripted pose (“breakout”).

---

## 📌 4. Scope

- **Multi-parcel relay**: separate entry `scripts/demos/openarmx_drag_target_demo.py`. The **single-parcel** script sets `DELIVERY_SCENE_PARCEL_COUNT = 1` before spawn.
- **Out of scope**: ROS, learned policies, real-robot drivers, vision-based label-face detection.

### 🔗 4.1 Multi-parcel / relay code still in the tree

The **single-parcel** entry only **patches** the shared module at import time (`DELIVERY_SCENE_PARCEL_COUNT = 1`, length-1 `AUTO_RELAY_RIGHT_GRASP_MODES`) so one parcel is spawned and one pick→handover→place cycle runs. It does **not** strip relay code from the library.

`drag_target_demo.py` still contains **defaults and helpers** for multi-parcel use (`DELIVERY_SCENE_PARCEL_COUNT = 3` before patch, `AUTO_RELAY_RIGHT_GRASP_MODES`, `auto_relay_right_grasp_mode`, `/World/Parcel_*` spawning, place XY exclusion, `MULTI_RELAY_HANDOVER_MERGE_POS_TOL_M`, …). The **sequential multi-parcel state machine** lives in `openarmx_drag_target_demo.py`.

> <span style="background:#FFF8E1;color:#8A6D3B;padding:2px 6px;border-radius:4px;"><b>⚠️ Readers</b></span> Multi-parcel behavior remains for the relay demo; **this document focuses on the single-parcel CLI workflow**.

---

## 🔄 5. High-level flow (`openarmx_drag_target_demo_single_parcel.py`)

State machine: `scripts/demos/openarmx_drag_target_demo_single_parcel.py`. Shared logic: `openarmx_draglab.apps.drag_target_demo`.

1. **Scene load**: robot, platforms, one parcel, green zones, draggable spheres.  
2. **Left pick**: approach → grasp → settle → optional left kinematic carry → pre-handover lift → **handover** (`handover_left_tcp_position_m(mode)` + `HANDOVER_LEFT_TCP_EULER_XYZ_DEG`).  
3. **Right autonomy prep**: tolerances; `compute_right_autonomy_scripted_goals_*`.  
4. **Right wp1 → wp2**: marker + IK until `RIGHT_AUTONOMY_*` stability passes.  
5. **Right grip settle**: close; optional early single-finger latch; after `RIGHT_AUTONOMY_GRASP_HOLD_S`, freeze; `parcel_carry_quality_ok_for_right_kinematic` (for `opposing`, `parcel_top_grasp_quality_ok_for_carry`) decides TCP carry vs friction-only.  
6. **Handoff**: open left; left TCP **+world Y** `LEFT_POST_OPEN_WORLD_Y_SHIFT_M`.  
7. **Place**: purple marker to hover; converge; open; settle; lift; homing.

---

## 🗂️ 6. Code map

| Role | Path |
|------|------|
| **Entry (single parcel, CLI prior)** | `scripts/demos/openarmx_drag_target_demo_single_parcel.py` |
| **Scene, constants, handover & right autonomy** | `source/openarmx_draglab/openarmx_draglab/apps/drag_target_demo.py` |
| **OpenArmX USD / articulation** | `source/openarmx_draglab/openarmx_draglab/assets/openarmx.py` |
| **Workspace clamps** | `source/openarmx_draglab/openarmx_draglab/utils/workspace.py` |

> <span style="background:#E3F2FD;color:#0D47A1;padding:2px 6px;border-radius:4px;"><b>💡 Variant</b></span> `scripts/demos/openarmx_drag_target_demo_single_parcel_three_grasps.py` uses the same patching idea with a longer module docstring.

---

## 🚀 7. How to run

Prerequisites: root `README.md` (Isaac Lab env, `pip install -e source/openarmx_draglab`, `OPENARMX_USD_DIR`). Replace `ISAACLAB` and `OPENARMX_DRAGLAB` with your paths.

```bash
cd ISAACLAB
./isaaclab.sh -p "OPENARMX_DRAGLAB/scripts/demos/openarmx_drag_target_demo_single_parcel.py" --right-autonomy-grasp opposing
./isaaclab.sh -p "OPENARMX_DRAGLAB/scripts/demos/openarmx_drag_target_demo_single_parcel.py" --right-autonomy-grasp perp_chest
./isaaclab.sh -p "OPENARMX_DRAGLAB/scripts/demos/openarmx_drag_target_demo_single_parcel.py" --right-autonomy-grasp z_minus
```

> <span style="background:#E3F2FD;color:#0D47A1;padding:2px 6px;border-radius:4px;"><b>💡 Useful flags</b></span> `--physics-device cuda:0`, `--debug-ik`, `--pure-physics-no-carry`, `--interactive`.

---

## 🛠️ 8. Key tunable parameters

Symbols live in `drag_target_demo.py` unless noted. Suggested order: **handover pose** → **wp1/wp2 distances** → **autonomy stability** → **grasp quality / carry** → **place hover/release**.

### 📍 8.1 Left handover pose (chest target)

| Symbol | Meaning |
|--------|---------|
| `HANDOVER_LEFT_TCP_POS_M_OPPOSING` | Left TCP translation (m) for `opposing`. |
| `HANDOVER_LEFT_TCP_POS_M_PERP_CHEST` | Same for `perp_chest` (often higher Z). |
| `HANDOVER_LEFT_TCP_POS_M_Z_MINUS` | Same for `z_minus` (often lower Z). |
| `HANDOVER_LEFT_TCP_EULER_XYZ_DEG` | Shared intrinsic Euler (deg); tune in small steps. |
| `handover_left_tcp_position_m(grasp_mode)` | Maps mode → position tuple. |

### 📥 8.2 Left pick / pre-handover gating

| Symbol | Meaning |
|--------|---------|
| `AUTO_APPROACH_MAX_XY_ERR_M`, `AUTO_APPROACH_MAX_Z_ERR_M`, `AUTO_APPROACH_STABLE_STEPS` | Hover gate. |
| `AUTO_DESCEND_POS_ERR_M`, `AUTO_DESCEND_STABLE_STEPS` | Descend convergence. |
| `GRASP_PHYSICAL_CLOSE_SETTLE_STEPS` | Hold after close before trusting contacts. |
| `GRASP_PARCEL_PRE_HANDOVER_MAX_DRIFT_M`, `GRASP_PARCEL_PRE_HANDOVER_STABLE_STEPS` | Parcel nearly still before handover. |
| `LEFT_POST_GRASP_PRE_HANDOVER_LIFT_*` | Post-grasp lift before handover. |
| `GRASP_KINEMATIC_CARRY_ON_QUALITY_OK` | If `True`, left latch gated by `parcel_top_grasp_quality_ok_for_carry`. |

### 🤖 8.3 Right scripted approach & convergence

| Symbol | Meaning |
|--------|---------|
| `RIGHT_AUTONOMY_STAGE1_APPROACH_DISTANCE_M`, `RIGHT_AUTONOMY_STAGE2_APPROACH_DISTANCE_M` | wp1/wp2 distances along tool z (COM-relative). |
| `RIGHT_AUTONOMY_POS_ERR_M`, `RIGHT_AUTONOMY_STABLE_STEPS`, `RIGHT_AUTONOMY_ORIENT_ERR_RAD` | Generic autonomy pose gate. |
| `RIGHT_AUTONOMY_WP1_TO_WP2_*` | Stricter gate for wp1→wp2 only. |
| `RIGHT_AUTONOMY_WP1_MARKER_ARM_DELAY_S` | Delay before snapping purple to wp1 while refreshing COM. |
| `RIGHT_AUTONOMY_CHEST_OUTWARD_WORLD` | `perp_chest` chest-outward seed (world). |

### ✊ 8.4 Right grasp / handover carry

| Symbol | Meaning |
|--------|---------|
| `RIGHT_AUTONOMY_SINGLE_FINGER_PARCEL_FORCE_MIN_N` | Force threshold for early partial finger latch. |
| `RIGHT_AUTONOMY_CONTACT_PARTIAL_LATCH_MAX_EE_COM_DIST_M` | Max TCP–COM for partial latch. |
| `RIGHT_AUTONOMY_GRASP_HOLD_S` | Hold before freeze + TCP carry decision. |
| `RIGHT_AUTONOMY_GRASP_CONTACT_MAX_STEPS` | Grip-settle timeout. |
| `GRASP_QUALITY_*` | Top-grasp heuristic; `opposing` uses `parcel_top_grasp_quality_ok_for_carry`. |
| `RIGHT_AUTONOMY_SIDE_MODE_CARRY_MAX_EE_COM_DIST_M` | `perp_chest` / `z_minus` COM–TCP gate. |

### 📦 8.5 Post-handover & place

| Symbol | Meaning |
|--------|---------|
| `LEFT_POST_OPEN_WORLD_Y_SHIFT_M`, `LEFT_POST_Y_SHIFT_GOAL_POS_TOL_M` | Left clearance after open. |
| `RIGHT_POST_LATCH_PLACE_MARKER_DELAY_S` | Delay before place hover after TCP carry. |
| `RIGHT_PLACE_HOVER_DZ_ABOVE_ZONE_M` | Hover height above place zone. |
| `RIGHT_PLACE_TCP_TO_IK_GOAL_RELEASE_*` | Open when TCP tracks place goal. |
| `RIGHT_PLACE_HOVER_RELEASE_FALLBACK_*` | Forced open if stuck. |
| `RIGHT_PLACE_POST_RELEASE_LIFT_*` | Post-drop lift before homing. |
| `RIGHT_PLACE_HOVER_INNER_PLANE_*`, `RIGHT_PLACE_HOVER_IK_*` | Place orientation and IK regularization. |

### 🗺️ 8.6 Scene / spawn geometry

| Symbol | Meaning |
|--------|---------|
| `GRASP_ZONE_CENTER`, `PLACE_ZONE_CENTER` | Zone centers (green props). |
| `GRASP_ZONE_SIZE`, `PLACE_ZONE_SIZE` | Footprints; see `sample_*` in `drag_target_demo.py`. |
| `GRASP_ZONE_YAW_DEG`, `PLACE_ZONE_YAW_DEG` | Zone yaw about +Z. |
| `PARCEL_*` / spawn helpers | Randomized box sizes within bounds. |

---

## 🔧 9. Debugging

- **“no kinematic carry”** after right hold: left released without right TCP latch—increase hold or tune `GRASP_QUALITY_*` for `opposing`, or trace `parcel_carry_quality_ok_for_right_kinematic`.  
- **Handover while the box slides**: increase `GRASP_PHYSICAL_CLOSE_SETTLE_STEPS` / `GRASP_PARCEL_PRE_HANDOVER_STABLE_STEPS`, or tighten `GRASP_PARCEL_PRE_HANDOVER_MAX_DRIFT_M`.  
- **Wrist flip at place**: adjust `RIGHT_PLACE_HOVER_IK_REF_QUAT_WEIGHT` and inner-plane relaxation.

> <span style="background:#E3F2FD;color:#0D47A1;padding:2px 6px;border-radius:4px;"><b>💡 Tuning</b></span> Change handover pose and wp distances before touching many thresholds at once.

---

## 🔭 10. Future work (brief)

Today: **three fixed priors + dual-arm IK + hybrid contact/kinematic carry** in simulation. Next: **reinforcement learning** for adaptive **flip-and-sort** (e.g. **label face up**), using these priors as baselines or structured actions.

---

## 📚 11. Related documents

- `README.md` — layout and Isaac Lab launch.  
- `docs/STEP_01_DRAG_TARGET.md` — drag-target foundation.  
- `docs/INSTALL_AND_PACKAGING.md` — install and packaging.  
- `scripts/demos/README.md` — demo folder notes.  
