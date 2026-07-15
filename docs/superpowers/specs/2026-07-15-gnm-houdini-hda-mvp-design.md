# GNM Houdini HDA — MVP 設計

日期：2026-07-15
狀態：設計定稿，待實作

## 目標

把 GNM Head（Google 開源的參數化 3D 人頭模型）包裝成一個 Houdini HDA，
讓使用者在 Houdini 內用參數生成人頭 mesh。

本文件只涵蓋 **MVP**：一個 SOP 層級的 HDA，透過 seed 與 strength 兩個參數
生成隨機人頭 mesh 輸出到 Houdini geometry。目的是驗證
「Houdini → GNM → mesh」整條管線可運作。細部參數控制留待後續版本。

用途定位：先自用；長期目標是整理成可在 GitHub 發布的獨立工具，
相依套件以 README 說明方式解決，不做整體打包。

## 可行性驗證（已完成）

在 Houdini 21.0.729 的 hython 實測通過：

| 項目 | 結果 |
| --- | --- |
| Houdini 內建 Python | 3.11.7 |
| Houdini 內建 numpy | 1.26.4（GNM 要求 Python >=3.10，符合） |
| 模型 import + load（一次性） | 約 1 秒 |
| 每次生成 mesh | 約 0.049 秒 |
| 輸出 mesh | 17,821 頂點 / 35,324 三角面 |

結論：
- Houdini 內建 numpy 可直接使用，numpy 這個唯一的重量級二進位相依無需另裝。
- `gnm_numpy` 的 import 鏈（`gnm_xnp` → `gnm_base` → `gnm_data_loader` → `gnm_specs`）
  完全不觸及 TensorFlow。TF 只被 `semantic_sampler.py` 與 `visualization/` 使用。
- 生成單次 49ms，足以支援「調參數即時出 mesh」的互動體驗。

## 相依套件

核心生成路徑（NumPy 後端）僅需以下純 Python 套件，均無需編譯：

- `etils`
- `absl-py`
- `immutabledict`
- `typing_extensions`（etils 的 transitive 相依）

numpy 由 Houdini 內建提供。這些相依透過 README 指示安裝到一個獨立目錄
（例如 `hython -m pip install --target=<deps_dir> ...`），再由 Houdini package
的 PYTHONPATH 指向該目錄，不污染 Houdini 環境。

## 架構

方案：In-process Python SOP（在 Houdini 行程內直接 import GNM）。

```
GNM.json (Houdini package 檔)
  └─ 設定 PYTHONPATH → GNM repo root + deps 目錄

HDA (SOP 層級, 內含 Python SOP)
  ├─ 參數: Seed (int), Strength (float, 預設 1.0)
  └─ Python SOP cook 邏輯:
       1. 模組層級快取載入 GNM model（首次 ~1s，之後 ~49ms）
       2. rng = np.random.default_rng(seed)
       3. identity = rng.normal(size=identity_dim) * strength
       4. vertices = generate(identity, expression=0, rotations=0, translation=0)
       5. 寫入 Houdini geometry: points + GNM triangles
```

GNM 本身被當成外部唯讀相依，透過 PYTHONPATH import，不納入本 repo。

### 元件切分

- **`GNM.json`** — Houdini package 檔，掛載 PYTHONPATH，讓 Houdini 啟動即可
  `import gnm.shape`。職責單一：環境掛載。
- **HDA 內的 Python SOP** — 唯一的邏輯所在。職責單一：參數 → mesh。
- **模型快取** — 用模組層級變數快取一次性的模型載入，讓後續 cook 只花約 49ms。
- **核心生成函式** — 簽章為
  `generate(identity, expression, rotations, translation) -> vertices`。
  MVP 只把 seed + strength 轉成 identity，其餘傳零。此設計讓後續加入
  表情 / pose 參數時是「接上更多參數」而非重寫。

## 參數（HDA 介面）

- `Seed`（int）— 換數字換一張臉。
- `Strength`（float，預設 1.0）— 臉偏離平均臉的程度；0 = 平均臉，越大五官越誇張。

## 資料流

```
Seed, Strength (HDA 參數)
  → np.random.default_rng(seed).normal(size=253) * strength   (identity 向量)
  → generate(identity, 0, 0, 0)                                (GNM NumPy 後端)
  → vertices (17821, 3)  +  triangles (35324, 3)               (GNM 提供)
  → Houdini geometry (createPoints + setPrim)
```

## 成功標準

- 在 Houdini viewport 看到一顆人頭 mesh（17,821 點 / 35,324 面，含眼球、牙齒、舌頭）。
- 改變 Seed → 出現不同的臉。
- Strength = 0 → 平均臉（template）。
- 每次 cook < 0.1 秒。

## 錯誤處理

- GNM 或 deps 無法 import：Python SOP 拋出清楚的錯誤訊息，指向 README 的安裝步驟。
- 模型檔（gnm_head.npz）找不到：提示檢查 GNM repo 路徑與 PYTHONPATH 設定。

## 測試

- hython 層級：以 headless 腳本呼叫核心生成函式，驗證輸出 shape 與
  Strength=0 等於 template（已於可行性驗證中確立基本路徑）。
- HDA 層級：在 Houdini 手動驗證成功標準（viewport 檢視、換 seed、Strength=0）。

## 明確排除（YAGNI）

- identity / expression 的細部 PCA 主成分滑桿。
- expression（表情）與 pose（頭頸 / 眼球旋轉）控制。
- semantic sampler（happy / 性別族群抽樣，依賴 TensorFlow）。
- UV / texture / material。
- 相依套件整體打包（改以 README 說明安裝）。

以上皆留待 MVP 可行後的後續版本。後續首要方向為「將所有參數變成可具體控制」。
