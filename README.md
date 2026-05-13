# DC 3D Modeler

## 專案定位
Engineering-grade 3D scan to CAD/Revit MVP（第一版）。

> 目前不內建完整 Gaussian Splatting 訓練，只支援 adapter/provider pipeline。

## 目前能力
- 保留既有指令相容：`demo-all`、`run-reconstruction`、`scan-to-cad`、`video-to-cad`、`export-all`
- 新增 project-based MVP pipeline（project_id + manifest）
- 掃描檔 / 影片匯入
- local_stub provider（只搬運真實 .ply/.obj/.glb）
- calibration + CAD/IFC/OBJ/SVG/DXF export
- 靜態 viewer 生成

## 尚未完成能力
- 真正的 Luma AI API 重建
- 真正的 Nerfstudio pipeline
- 影片直接重建（目前只標記 waiting_for_reconstruction）
- 完整 Gaussian Splatting 訓練與優化

## Quick Start
```bash
pip install -r requirements.txt
python -m datacenter_modeler.cli demo-all
```

## CLI workflow (MVP)
```bash
python -m datacenter_modeler.cli create-project --name demo-room
python -m datacenter_modeler.cli import-scan --project <PROJECT_ID> --file path/to/model.ply
python -m datacenter_modeler.cli reconstruct --project <PROJECT_ID> --provider local_stub
python -m datacenter_modeler.cli calibrate --project <PROJECT_ID> --reference-type door-height --measured 1.72 --actual 2.10
python -m datacenter_modeler.cli export-project --project <PROJECT_ID>
python -m datacenter_modeler.cli build-viewer --project <PROJECT_ID>
```

一鍵流程：
```bash
python -m datacenter_modeler.cli mvp-all --scan path/to/model.ply --reference-type door-height --measured 1.72 --actual 2.10
```

## Web MVP workflow
```bash
python tools/mvp_server.py
# open http://127.0.0.1:8000
```

## Provider 架構
- `local_stub`：若有 `.ply/.obj/.glb`，複製到 `reconstruction/`
- `luma_placeholder`：只建立 placeholder 設定，並明確報錯
- `nerfstudio_placeholder`：只建立 placeholder 設定，並明確報錯

## 未來整合位置
- Luma AI：`datacenter_modeler/providers/luma_placeholder.py`
- Nerfstudio：`datacenter_modeler/providers/nerfstudio_placeholder.py`
- Local Gaussian Splatting：新增 provider 並實作 `ReconstructionProvider`

## 既有相容指令
```bash
python -m datacenter_modeler.cli run-reconstruction
python -m datacenter_modeler.cli scan-to-cad --scan path/to/reconstruction.ply --reference-type door-height --measured 1.72 --actual 2.10
python -m datacenter_modeler.cli video-to-cad --reference-type door-height --measured 1.72 --actual 2.10
python -m datacenter_modeler.cli export-all --layout datacenter_modeler/output/datacenter_layout_scaled.json
```
