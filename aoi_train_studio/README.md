# AOI 视觉模型统一训练与配置控制台

将 4 个独立的 PyTorch / Ultralytics 训练与导出脚本整合为本地零外网依赖的 Web 可视化训练控制台。

## 功能整合对照

| 原脚本 | 整合位置 | 核心增强 |
| :--- | :--- | :--- |
| 焊后难例增量 ViT 训练 + 导出 | **缺陷分类训练 (ViT)** | 新增「**整合为单个模型** vs **按大类分别训练导出**」切换、数据目录预检、实时多进度条与 Loss/Acc/漏判曲线 |
| 标准版多类别 ViT 训练 + 导出 | **缺陷分类训练 (ViT)** | 通过「**启用难例增量模式**」开关无缝切换，无需维护两套脚本 |
| `export_cls.py` 独立导出 | **分类权重独立导出 (PTH → ONNX)** | 自动扫描 `checkpoints/*.pth`、展示内部 `comp_names` 与推荐阈值、支持**固定 Batch=1（静态） / 动态 Batch** 切换 |
| YOLO-OBB 4 方向极性训练 + 导出 | **旋转框检测训练 (YOLO-OBB)** | 扫描类别/角度与 `last.pt` 断点状态、支持一键停止释放显存后无缝续训、训练完自动导出 ONNX 并展示 360° 角度融合抽检结果 |

## 快速启动

1. 安装依赖（若本机已配好 PyTorch/CUDA 环境，可跳过 `torch` 仅安装 Web 依赖 `pip install fastapi uvicorn pydantic`）：
   ```bash
   pip install -r requirements.txt
   ```
2. 启动控制台：
   - Windows：双击 `start.bat` 或运行 `python app.py`
   - 浏览器访问：`http://127.0.0.1:8000`
