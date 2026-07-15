# GNM Houdini HDA

在 Houdini 內用 GNM Head 參數化人頭模型生成 mesh 的 HDA。

MVP：以 Seed 與 Strength 兩個參數生成隨機人頭 mesh。

## 需求

- Houdini 21.0.729（內建 Python 3.11.7 / numpy 1.26.4）
- 一份 GNM clone：https://github.com/google/GNM

## 安裝

1. Clone 本倉庫，並確認你有一份 GNM clone（例如 `D:/dev/GNM`）。

2. 用 Houdini 的 hython 把純 Python 相依裝到倉庫內 `deps/`：

   ```
   "D:/Programs/Side Effects Software/Houdini 21.0.729/bin/hython.exe" -m pip install --target=./deps etils absl-py immutabledict typing_extensions
   ```

   （numpy 由 Houdini 內建提供，無需安裝。核心生成路徑不需 TensorFlow。）

3. 設定兩個環境變數（指向你的實際路徑）：

   - `GNM_HOUDINI` = 本倉庫根目錄（例如 `D:/dev/gnm-houdini`）
   - `GNM_REPO` = 你的 GNM clone（例如 `D:/dev/GNM`）

4. 讓 Houdini 載入本倉庫的 package：把 `houdini/packages/GNM.json` 讓 Houdini 找到。
   最簡單的方式是設定 `HOUDINI_PACKAGE_DIR` 指向 `$GNM_HOUDINI/houdini/packages`，
   或將該 JSON 複製到你的 `$HOME/houdini21.0/packages/`。

## 使用

啟動 Houdini 後，在 SOP context 建立 `GNM Head` 節點：

- `Seed`：換數字換一張臉。
- `Strength`：臉偏離平均臉的程度；0 = 平均臉。

## 開發

重建 HDA：

```
"D:/Programs/Side Effects Software/Houdini 21.0.729/bin/hython.exe" scripts/build_hda.py houdini/otls/gnm.gnm_head.1.0.hda
```

跑測試：

```
"D:/Programs/Side Effects Software/Houdini 21.0.729/bin/hython.exe" -m unittest discover -s tests -v
```
