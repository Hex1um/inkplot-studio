# 硬件闭环对准方案（对应手绘链路图 2）

> 图 2 链路：相机读取 → **YOLO + 光点检测** → GPU → **MCU** → **闭环步进电机**；笔上安装激光（laser），实时修正相对位置。
> 当前实现状态：软件侧已完成「单应矩阵 + 纸张四角检测 + 刀路投影 + 笔尖偏移」的离线闭环（`core/camera.py`）与红色激光光斑检测/偏差换算（`core/laser_spot.py`，合成图单测）；**MCU 与真实闭环步进硬件未接入、未实测**。

## 1. 两段式对准

| 阶段 | 做什么 | 当前状态 |
|---|---|---|
| 粗对准（打印前） | 相机拍纸 → 检测纸张四角 → 单应 H_paper→bed；G-code 坐标已按纸张旋转/透视变换 | 已完成（合成相机 CPU 实测四角平均误差约 0.5 mm） |
| 精对准（落笔中） | 笔上激光在纸面打出红点，相机实时检测光点与目标字格中心的偏差 → MCU 闭环修正 XY | 视觉检测模块完成；MCU 协议设计完成；硬件未接 |

## 2. 光点检测（`core/laser_spot.py`）

1. 颜色空间：`redness = R − max(G,B)`，阈值 `redness>55 且 R>150`，得红色候选像素；
2. 连通域取亮度加权面积最大的斑点，计算亮度加权质心（亚像素质心，返回 `x,y`）；
3. 用相机标定的单应矩阵 `H_img_to_bed` 把「光点像素 / 目标字格中心像素」都换算到热床 mm；
4. 输出 `error_mm = spot_bed − target_bed`、`suggest_move_mm = −error_mm`、`within_tolerance`（默认 ≤0.35 mm）；
5. YOLO 的角色：真实场景中先用轻量 YOLO（如 YOLOv8n/YOLO11n，自采 100–300 张含红点的纸面图）框出「激光点/笔尖」区域，再在 ROI 内做上述颜色质心，可抑制红色印章、彩色笔迹误检。

```python
from core.laser_spot import detect_laser_spot, laser_offset_mm
spot = detect_laser_spot(frame_bgr)             # {"found": True, "x": ..., "y": ...}
err = laser_offset_mm((spot["x"], spot["y"]), target_px, calibration["H_img_to_bed"])
```

## 3. GPU → MCU → 闭环步进

- 频率：光点检测 20–30 Hz；MCU 内环 1 kHz（步进闭环/编码器）；
- 数据帧（建议串口 115200 或 USB CDC，ASCII 便于调试）：
  ```
  # 上位机→MCU：相对位移增量（mm，热床坐标，限幅 ±2 mm/帧）
  MOVE dx=+0.12 dy=-0.08 F=600
  # 坐标查询 / 状态回报
  POS?
  → POS x=103.420 y=88.510 ok=1
  ```
- 控制律：`Δu = Kp·e + Kd·(e−e_prev)`（Kp≈0.6–0.9，限幅 ±0.5 mm/帧），连续 5 帧 |e|≤0.35 mm 判定对准；失锁（光点失踪 >0.3 s 或误差 >5 mm）立即暂停并报警；
- 安全：Z 轴抬落笔仍由原 G-code 的 Z 控制；闭环只修正 XY 的毫米级漂移（纸张翘曲/定位误差），不改写主运动轨迹；急停串在 MCU 侧。
- 与 G-code 的关系：粗对准后的 G-code 仍照常下发；MCU 在每段落笔前根据当前光点误差做零偏补偿（相当于动态更新笔尖偏移 `pen_offset`）。

## 4. 下一步

1. 接真实相机（MJPEG/USB），把 `detect_laser_spot` 接到 `/api/camera/snapshot` 后的同步帧；
2. 用 100–300 张自采图训练轻量 YOLO 红点检测模型，替换纯颜色阈值；
3. 约定 MCU 固件串口协议并在 `runtime/mcu_bridge.py` 实现收发、限幅与急停；
4. 在纸张四角固定后做 10 次「粗对准→闭环精对准」重复性测试，记录误差分布。
