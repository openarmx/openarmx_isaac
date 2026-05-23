# OpenArmX DragLab：单箱三先验抓取与交接演示（Isaac Lab）

本文档说明在 Isaac Lab 中运行的**单箱**演示：在**分拣 → 交接 → 放置**流程中，通过命令行切换**三种右手抓取先验**；与多箱接力脚本共用场景与库，但每次只生成一个包裹。

<span style="background:#E8F5E9;padding:2px 8px;border-radius:6px;"><b>✅ 成功提示</b></span>
<span style="background:#FFF8E1;padding:2px 8px;border-radius:6px;"><b>⚠️ 注意事项</b></span>
<span style="background:#FFEBEE;padding:2px 8px;border-radius:6px;"><b>🚨 高风险项</b></span>
<span style="background:#E3F2FD;padding:2px 8px;border-radius:6px;"><b>💡 实用建议</b></span>

> <span style="background:#FFEBEE;color:#B71C1C;padding:2px 6px;border-radius:4px;"><b>🚨 阅读本文档前请确认：</b></span>  
> <b>1)</b> 已按根目录 `README.md` 配置 Isaac Lab 环境与 `OPENARMX_USD_DIR`。  
> <b>2)</b> 已执行 `pip install -e source/openarmx_draglab`。  
> <b>3)</b> 三种模式通过 **`--right-autonomy-grasp`** 每次运行选一种，不是同一次仿真里轮换。

## 目录

0. 开源主干文件（三先验 · 正式路径）  
1. 目标  
2. 场景与先验效果  
3. 本演示实现了什么  
4. 范围说明  
5. 高层流程  
6. 代码索引  
7. 如何运行  
8. 关键可调参数  
9. 调试提示  
10. 后续工作  
11. 相关文档  

英文版见 [`README.md`](README.md)。

---

## 📦 0. 开源主干文件（三先验 · 正式路径）

对外发布 **单箱 + 三种右手抓取先验**（`opposing` / `perp_chest` / `z_minus`）时，以以下文件为**维护主线**。仓库中带 `副本` 字样的历史脚本/模块仅作本地留存参考，**不作为**开源交付主线。

| 角色 | 路径 |
|------|------|
| **仿真入口（单箱、CLI 选先验）** | `scripts/demos/openarmx_drag_target_demo_single_parcel.py` |
| **场景 / 状态机共用库（含三种先验数学与阈值）** | `source/openarmx_draglab/openarmx_draglab/apps/drag_target_demo.py` |
| **OpenArmX USD 与关节体配置（运行依赖）** | `source/openarmx_draglab/openarmx_draglab/assets/openarmx.py` |

**沿革说明：** `openarmx_drag_target_demo_single_parcel.py` 由原先的 **`openarmx_drag_target_demo_副本5.7上午.py`** 重命名并延续修改；三先验的行为与参数仍以 **`drag_target_demo.py`** 为单一事实来源。

> <span style="background:#E3F2FD;color:#0D47A1;padding:2px 6px;border-radius:4px;"><b>💡 补充</b></span> `scripts/demos/openarmx_drag_target_demo_single_parcel_three_grasps.py` 为同类的另一单箱入口（补丁方式相同），对外文档与命令示例以 **`openarmx_drag_target_demo_single_parcel.py`** 为准。

---

## 📋 1. 目标

说明在 Isaac Lab 中运行的**单箱**演示：在简化的**分拣 → 交接 → 放置**流程中，通过命令行在**三种右手抓取先验**之间切换。它与多箱接力脚本 `openarmx_drag_target_demo.py` 共用**同一场景构建与库代码**，但场景内只生成**一个包裹**，并在每次运行时用 `--right-autonomy-grasp` 选定先验。

---

## 🏭 2. 场景与先验效果

场景表达**分拣线与双臂协同接管**：**绿色**区域表示（1）上料侧**抓取/分拣区**、（2）下料侧**放置/分拣区**，对应传动带式布局。左臂在抓取区内对**可变 XY、偏航与尺寸**（在配置范围内）的箱体进行拾取、抬升，并运动到**胸前/交接位姿**（平移与姿态均可调）。右臂再施加**三种固定先验之一**，接管包裹并放置到**绿色放置区**。

下图为**真实仓储场景中双臂分拣软包/快递袋**的示意（与本文仿真在「双臂、分拣入格」层面概念相近；**非** Isaac Lab 录屏）。


### 🎯 2.1 各先验的作用（预期效果）

以下为**固定几何先验**（由左手交接系与包裹质心决定的工具位姿规则），**不是**学习得到的策略。

| 模式 | 先验作用 |
|------|----------|
| **`opposing`** | 右手接近方向与左手工具 z 轴**对向**，夹爪倾向于从两侧形成**对向夹持**。适合在左手顶抓之后，再形成「对面第二把夹持」的交接几何。 |
| **`perp_chest`** | 右手接近方向与左手 z 轴**垂直**，并朝**离胸向外**方向偏置（世界系种子轴 `RIGHT_AUTONOMY_CHEST_OUTWARD_WORLD`）。形成**侧向接管**，接触法向与对向模式不同，且与左臂包络更易错开。 |
| **`z_minus`** | 右手工具 z 与世界 **−Z** 对齐（世界系「自下而上」类接近）；内夹面法向限制在 **±世界 X**，以减轻与左臂干涉。提供**偏托举/自下支撑**类抓取，以及通往放置姿态的另一条运动学路径。 |

> <span style="background:#E3F2FD;color:#0D47A1;padding:2px 6px;border-radius:4px;"><b>💡 CLI 别名</b></span> `y_plus`、`x_plus`、`z-`、`bottom` 等由 `drag_target_demo._normalize_right_grasp_mode` 统一解析。

---

## ✅ 3. 本演示实现了什么

- **左臂（自动）**：顶视接近、悬停/下降、平行夹爪闭合、PhysX 挤压，可选左 TCP **运动学锁附**，交接前小抬升，再运动到**随模式变化的交接平移** + 共用交接姿态约定。
- **右臂（自动）**：由**质心 + 左 TCP 四元数**生成脚本化 **wp1 → wp2**（测量路径下非 opposing 可用实测左 TCP），闭合、**夹持稳定**，几何启发通过时可选**右 TCP 运动学携带**，**左手张开 + 侧向让位**，**放置悬停**，张开，**松爪后抬升**，回家。
- **命令行**：`--right-autonomy-grasp {opposing,perp_chest,z_minus,...}`。
- **标记球**：灰 `/World/Target`、紫 `/World/RightArmDragTarget`；自动模式下随脚本同步，除非用户把球拖离脚本位姿若干步触发「脱同步」。

---

## 📌 4. 范围说明

- **多箱接力**使用另一入口 `scripts/demos/openarmx_drag_target_demo.py`（多段、轮换先验）。**单箱**脚本在生成前将 `DELIVERY_SCENE_PARCEL_COUNT` 设为 `1`。
- **不包含**：ROS、学习策略、真机驱动、视觉判断「哪一面是单据」。

### 🔗 4.1 代码中仍保留的多箱/接力逻辑

**单箱**入口（`openarmx_drag_target_demo_single_parcel.py`）仅在导入时对共享模块做**运行时补丁**（`DELIVERY_SCENE_PARCEL_COUNT = 1`，以及长度为 1 的 `AUTO_RELAY_RIGHT_GRASP_MODES`），使场景只生成**一个**包裹并只跑**一趟**抓取→交接→放置。它**不会**从依赖里删除接力相关实现。

共享库 `drag_target_demo.py` 仍包含**多箱默认与辅助逻辑**：例如补丁前的 `DELIVERY_SCENE_PARCEL_COUNT = 3`、`AUTO_RELAY_RIGHT_GRASP_MODES`、`auto_relay_right_grasp_mode`、`design_scene` 中生成 `/World/Parcel_0` … `Parcel_{N-1}`、多箱放置时的放置区 XY 互斥，以及 `MULTI_RELAY_HANDOVER_MERGE_POS_TOL_M` 等常量。**三箱依次抓取、等待右臂、分段时间线、切换下一箱**等完整状态机在 `openarmx_drag_target_demo.py` 中。

> <span style="background:#FFF8E1;color:#8A6D3B;padding:2px 6px;border-radius:4px;"><b>⚠️ 对外读者</b></span> 多箱路径随主接力脚本保留在仓库中；**本文档以单箱 CLI 流程为主**，多箱行为请参考 `openarmx_drag_target_demo.py` 与库内常量。

---

## 🔄 5. 高层流程（`openarmx_drag_target_demo_single_parcel.py`）

状态机位于 `scripts/demos/openarmx_drag_target_demo_single_parcel.py`，共用逻辑与常量在 `openarmx_draglab.apps.drag_target_demo`。

1. **加载场景**：机器人、台面、单箱、绿色区域、可拖拽球。
2. **左手抓取**：接近 → 抓取 → 稳定 → 可选左运动学携带 → 交接前抬升 → **交接**（`handover_left_tcp_position_m(mode)` + `HANDOVER_LEFT_TCP_EULER_XYZ_DEG`）。
3. **右手自主准备**：容差与合并；`compute_right_autonomy_scripted_goals_*`。
4. **右手 wp1 → wp2**：标记与 IK 直至 `RIGHT_AUTONOMY_*` 稳定计数满足。
5. **右手夹持稳定**：闭合；可选早期单指锁附；`RIGHT_AUTONOMY_GRASP_HOLD_S` 后冻结手指；`parcel_carry_quality_ok_for_right_kinematic`（`opposing` 下用 `parcel_top_grasp_quality_ok_for_carry`）判定 TCP 运动学携带或纯摩擦。
6. **交接**：左手张开；左 TCP 沿 **+世界 Y** 平移 `LEFT_POST_OPEN_WORLD_Y_SHIFT_M`。
7. **放置**：紫球至悬停；收敛；张开；稳定；抬升目标；回家。

---

## 🗂️ 6. 代码索引

| 作用 | 路径 |
|------|------|
| **入口（单箱，CLI 选先验）** | `scripts/demos/openarmx_drag_target_demo_single_parcel.py` |
| **场景、常量、交接与右手自主** | `source/openarmx_draglab/openarmx_draglab/apps/drag_target_demo.py` |
| **OpenArmX USD / 关节体** | `source/openarmx_draglab/openarmx_draglab/assets/openarmx.py` |
| **工作空间限幅** | `source/openarmx_draglab/openarmx_draglab/utils/workspace.py` |

> <span style="background:#E3F2FD;color:#0D47A1;padding:2px 6px;border-radius:4px;"><b>💡 变体脚本</b></span> `scripts/demos/openarmx_drag_target_demo_single_parcel_three_grasps.py` 同样通过补丁固定单箱，文档串略不同。

---

## 🚀 7. 如何运行

前置条件见根目录 `README.md`（Isaac Lab 环境、`pip install -e source/openarmx_draglab`、`OPENARMX_USD_DIR`）。

将 `ISAACLAB`、`OPENARMX_DRAGLAB` 换成本地路径。

```bash
cd ISAACLAB
./isaaclab.sh -p "OPENARMX_DRAGLAB/scripts/demos/openarmx_drag_target_demo_single_parcel.py" --right-autonomy-grasp opposing
./isaaclab.sh -p "OPENARMX_DRAGLAB/scripts/demos/openarmx_drag_target_demo_single_parcel.py" --right-autonomy-grasp perp_chest
./isaaclab.sh -p "OPENARMX_DRAGLAB/scripts/demos/openarmx_drag_target_demo_single_parcel.py" --right-autonomy-grasp z_minus
```

> <span style="background:#E3F2FD;color:#0D47A1;padding:2px 6px;border-radius:4px;"><b>💡 常用参数</b></span> `--physics-device cuda:0`、`--debug-ik`、`--pure-physics-no-carry`、`--interactive`。

---

## 🛠️ 8. 关键可调参数

下列符号默认在 `drag_target_demo.py`。建议顺序：**交接位姿** → **wp1/wp2 距离** → **自主收敛** → **抓取质量/携带门控** → **放置悬停/释放**。

### 📍 8.1 左手交接位姿（胸前目标）

| 符号 | 含义 |
|------|------|
| `HANDOVER_LEFT_TCP_POS_M_OPPOSING` | `opposing` 交接时左 TCP 平移（m）。 |
| `HANDOVER_LEFT_TCP_POS_M_PERP_CHEST` | `perp_chest` 同上（常需更高 Z 留侧向间隙）。 |
| `HANDOVER_LEFT_TCP_POS_M_Z_MINUS` | `z_minus` 同上（自下接近时常更低 Z）。 |
| `HANDOVER_LEFT_TCP_EULER_XYZ_DEG` | 共用交接姿态内禀欧拉（度）；宜小步调整。 |
| `handover_left_tcp_position_m(grasp_mode)` | 模式 → 上述三元组之一。 |

### 📥 8.2 左手抓取 / 交接前门控

| 符号 | 含义 |
|------|------|
| `AUTO_APPROACH_MAX_XY_ERR_M`、`AUTO_APPROACH_MAX_Z_ERR_M`、`AUTO_APPROACH_STABLE_STEPS` | 悬停门控。 |
| `AUTO_DESCEND_POS_ERR_M`、`AUTO_DESCEND_STABLE_STEPS` | 下降收敛。 |
| `GRASP_PHYSICAL_CLOSE_SETTLE_STEPS` | 闭合后保持再信任接触。 |
| `GRASP_PARCEL_PRE_HANDOVER_MAX_DRIFT_M`、`GRASP_PARCEL_PRE_HANDOVER_STABLE_STEPS` | 交接运动前包裹近似静止。 |
| `LEFT_POST_GRASP_PRE_HANDOVER_LIFT_*` | 抓取后、去交接前小抬升。 |
| `GRASP_KINEMATIC_CARRY_ON_QUALITY_OK` | 为 `True` 时左锁附受 `parcel_top_grasp_quality_ok_for_carry` 门控。 |

### 🤖 8.3 右手脚本接近与收敛

| 符号 | 含义 |
|------|------|
| `RIGHT_AUTONOMY_STAGE1_APPROACH_DISTANCE_M`、`RIGHT_AUTONOMY_STAGE2_APPROACH_DISTANCE_M` | 沿工具 z 的 wp1/wp2 距离（相对质心）。 |
| `RIGHT_AUTONOMY_POS_ERR_M`、`RIGHT_AUTONOMY_STABLE_STEPS`、`RIGHT_AUTONOMY_ORIENT_ERR_RAD` | 通用自主位姿门控。 |
| `RIGHT_AUTONOMY_WP1_TO_WP2_*` | 仅 wp1→wp2 的更严门控。 |
| `RIGHT_AUTONOMY_WP1_MARKER_ARM_DELAY_S` | 交接后延迟，再贴紫球到 wp1 并刷新质心。 |
| `RIGHT_AUTONOMY_CHEST_OUTWARD_WORLD` | `perp_chest` 离胸向外种子轴（世界系）。 |

### ✊ 8.4 右手抓取 / 交接携带

| 符号 | 含义 |
|------|------|
| `RIGHT_AUTONOMY_SINGLE_FINGER_PARCEL_FORCE_MIN_N` | 早期部分指节锁附的力阈值。 |
| `RIGHT_AUTONOMY_CONTACT_PARTIAL_LATCH_MAX_EE_COM_DIST_M` | 部分锁附允许的 TCP–质心距离。 |
| `RIGHT_AUTONOMY_GRASP_HOLD_S` | 冻结手指与 TCP 携带判定前的保持时间。 |
| `RIGHT_AUTONOMY_GRASP_CONTACT_MAX_STEPS` | 夹持稳定超时。 |
| `GRASP_QUALITY_*` | 顶抓启发；`opposing` 的 TCP 携带用 `parcel_top_grasp_quality_ok_for_carry`。 |
| `RIGHT_AUTONOMY_SIDE_MODE_CARRY_MAX_EE_COM_DIST_M` | `perp_chest` / `z_minus` 的质心–TCP 携带门控。 |

### 📦 8.5 交接后运动与放置

| 符号 | 含义 |
|------|------|
| `LEFT_POST_OPEN_WORLD_Y_SHIFT_M`、`LEFT_POST_Y_SHIFT_GOAL_POS_TOL_M` | 左手张开后侧向让位。 |
| `RIGHT_POST_LATCH_PLACE_MARKER_DELAY_S` | 右 TCP 携带锁定后再去放置悬停的等待。 |
| `RIGHT_PLACE_HOVER_DZ_ABOVE_ZONE_M` | 相对放置区的悬停高度。 |
| `RIGHT_PLACE_TCP_TO_IK_GOAL_RELEASE_*` | TCP 跟踪放置目标后张开。 |
| `RIGHT_PLACE_HOVER_RELEASE_FALLBACK_*` | 卡住时强制张开。 |
| `RIGHT_PLACE_POST_RELEASE_LIFT_*` | 松爪后抬升再回家。 |
| `RIGHT_PLACE_HOVER_INNER_PLANE_*`、`RIGHT_PLACE_HOVER_IK_*` | 放置姿态族与 IK 正则。 |

### 🗺️ 8.6 场景 / 生成几何

| 符号 | 含义 |
|------|------|
| `GRASP_ZONE_CENTER`、`PLACE_ZONE_CENTER` | 分区中心（绿台）。 |
| `GRASP_ZONE_SIZE`、`PLACE_ZONE_SIZE` | 台面 footprint；见 `drag_target_demo.py` 中 `sample_*`。 |
| `GRASP_ZONE_YAW_DEG`、`PLACE_ZONE_YAW_DEG` | 绕 +Z 偏航。 |
| `PARCEL_*` / 生成辅助 | 随机箱体尺寸范围。 |

---

## 🔧 9. 调试提示

- **“no kinematic carry”**：左手已卸载体而右 TCP 未挂运动学携带——加长保持/接触置信度，或对 `opposing` 微调 `GRASP_QUALITY_*`，或跟踪 `parcel_carry_quality_ok_for_right_kinematic`。
- **箱体仍在滑动就进交接**：增大 `GRASP_PHYSICAL_CLOSE_SETTLE_STEPS` / `GRASP_PARCEL_PRE_HANDOVER_STABLE_STEPS`，或收紧 `GRASP_PARCEL_PRE_HANDOVER_MAX_DRIFT_M`。
- **放置阶段手腕翻转**：调节 `RIGHT_PLACE_HOVER_IK_REF_QUAT_WEIGHT` 与内夹面倾角松弛。

> <span style="background:#E3F2FD;color:#0D47A1;padding:2px 6px;border-radius:4px;"><b>💡 调参顺序</b></span> 先动交接位姿与 wp 距离，再动门控与放置释放，避免一次改太多变量。

---

## 🔭 10. 后续工作（简述）

当前实现是仿真中的**三种固定先验 + 双臂 IK + 接触/运动学混合携带**。后续可在此基础上做**强化学习**，面向自适应**翻面分拣**等目标（例如约束**运单面朝上**），把这些先验作为基线、初始化或结构化动作空间的一部分。

---

## 📚 11. 相关文档

- `README.md` — 工作区与 Isaac Lab 启动。
- `docs/STEP_01_DRAG_TARGET.md` — 拖拽目标基础。
- `docs/INSTALL_AND_PACKAGING.zh-CN.md` — 安装与打包。
- `scripts/demos/README.md` — demo 目录约定。
