# GNM Houdini HDA MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建立一個 Houdini SOP 層級的 HDA，用 Seed 與 Strength 兩個參數在 Houdini 內生成隨機 GNM 人頭 mesh。

**Architecture:** In-process Python SOP。HDA 內的 Python SOP 呼叫倉庫提供的 `gnm_hda` 模組，該模組透過 PYTHONPATH import 外部的 GNM NumPy 後端，用 Houdini 內建 numpy 計算 mesh，寫入 `hou.Geometry`。相依透過 Houdini package (GNM.json) 掛載，不整體打包。

**Tech Stack:** Houdini 21.0.729 (內建 Python 3.11.7 / numpy 1.26.4)、GNM Head NumPy 後端、Houdini package JSON、HOM (hou)。

## Global Constraints

- 目標 Houdini：21.0.729，內建 Python 3.11.7、numpy 1.26.4。
- Python 需求 >=3.10（GNM 要求）。
- 核心生成路徑**不得** import TensorFlow（只有 `semantic_sampler.py` 與 `visualization/` 用 TF，MVP 不碰）。
- 額外相依只允許純 Python 套件：`etils`、`absl-py`、`immutabledict`、`typing_extensions`，安裝到倉庫內 `deps/` 目錄（gitignored），不整體打包。
- numpy 由 Houdini 內建提供，不另裝。
- GNM 是外部唯讀相依，透過 PYTHONPATH import；使用者以環境變數 `GNM_REPO` 指向其 GNM clone、`GNM_HOUDINI` 指向本倉庫根目錄。
- HDA 型別名稱：`gnm::gnm_head::1.0`。
- HDA 參數：`seed`（Int，預設 0）、`strength`（Float，預設 1.0）。
- 本倉庫獨立於 GNM clone；若推 GitHub 必須建 **private** repo；永不自動 push。
- 開發驗證一律用完整路徑呼叫 hython：
  `"D:/Programs/Side Effects Software/Houdini 21.0.729/bin/hython.exe"`

---

## File Structure

```
gnm-houdini/
├── README.md                       # 安裝與使用說明
├── .gitignore                      # 忽略 deps/、備份檔
├── houdini/
│   ├── packages/
│   │   └── GNM.json                # Houdini package：設定 PYTHONPATH + HOUDINI_PATH
│   ├── python/
│   │   └── gnm_hda.py              # 核心邏輯：模型快取、生成、寫入幾何
│   └── otls/
│       └── gnm.gnm_head.1.0.hda    # HDA（build 產物，由 scripts/build_hda.py 生成）
├── scripts/
│   └── build_hda.py                # hython 腳本：程式化建立 HDA
├── tests/
│   └── test_gnm_hda.py             # gnm_hda 的 unittest（在 hython 執行）
└── docs/superpowers/
    ├── specs/2026-07-15-gnm-houdini-hda-mvp-design.md   # 已存在
    └── plans/2026-07-15-gnm-houdini-hda-mvp.md          # 本計畫
```

各檔案職責：
- `houdini/python/gnm_hda.py` — 唯一的邏輯所在。模型載入快取 + seed→identity + 生成 + 寫入 `hou.Geometry`。可在 headless hython 測試。
- `scripts/build_hda.py` — HDA 的「原始碼」。程式化建立 subnet + Python SOP + 參數，存成 .hda。HDA 本身視為 build 產物。
- `houdini/packages/GNM.json` — 環境掛載，單一職責。
- `tests/test_gnm_hda.py` — 用內建 unittest，無需額外測試相依。

---

## Task 1: 倉庫骨架與 .gitignore

**Files:**
- Create: `.gitignore`
- Create: `houdini/python/` `houdini/packages/` `houdini/otls/` `scripts/` `tests/`（目錄佔位）

**Interfaces:**
- Consumes: 無
- Produces: 目錄結構與 `.gitignore`

- [ ] **Step 1: 建立 .gitignore**

Create `.gitignore`:

```gitignore
# Local Python deps installed via hython pip (see README)
/deps/

# Houdini HDA backup files
*.hda.bak
backup/

# Python cache
__pycache__/
*.pyc
```

- [ ] **Step 2: 建立目錄佔位**

```bash
mkdir -p houdini/python houdini/packages houdini/otls scripts tests
```

- [ ] **Step 3: Commit**

```bash
git add .gitignore
git commit -m "Add repo scaffolding and gitignore"
```

---

## Task 2: 核心模組 gnm_hda.py

**Files:**
- Create: `houdini/python/gnm_hda.py`
- Test: `tests/test_gnm_hda.py`

**Interfaces:**
- Consumes: `gnm.shape.gnm_numpy`（外部 GNM，透過 PYTHONPATH）
- Produces:
  - `get_model() -> gnm_numpy.GNM`（模組層級快取）
  - `identity_from_seed(model, seed: int, strength: float) -> np.ndarray`，shape `(model.identity_dim,)`
  - `generate(model, identity: np.ndarray) -> np.ndarray`，shape `(17821, 3)`
  - `build_geometry(geo: hou.Geometry, seed: int, strength: float) -> None`
    （寫入 17821 點 / 35324 三角面）

**測試前置（每次跑測試都用這組環境）：**

```bash
DEPS="D:/dev/gnm-houdini/deps"   # 見 README，先安裝 deps 到此
export PYTHONPATH="D:/dev/gnm-houdini/houdini/python;D:/dev/GNM;$DEPS"
HYTHON="D:/Programs/Side Effects Software/Houdini 21.0.729/bin/hython.exe"
```

安裝 deps（一次性，供測試用）：

```bash
"$HYTHON" -m pip install --target="D:/dev/gnm-houdini/deps" etils absl-py immutabledict typing_extensions
```

- [ ] **Step 1: 寫失敗測試**

Create `tests/test_gnm_hda.py`:

```python
import unittest

import numpy as np

import gnm_hda


class GnmHdaTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = gnm_hda.get_model()

    def test_identity_from_seed_is_deterministic(self):
        a = gnm_hda.identity_from_seed(self.model, 7, 1.0)
        b = gnm_hda.identity_from_seed(self.model, 7, 1.0)
        np.testing.assert_array_equal(a, b)

    def test_different_seed_gives_different_identity(self):
        a = gnm_hda.identity_from_seed(self.model, 7, 1.0)
        b = gnm_hda.identity_from_seed(self.model, 8, 1.0)
        self.assertGreater(np.abs(a - b).max(), 0.0)

    def test_identity_shape(self):
        a = gnm_hda.identity_from_seed(self.model, 0, 1.0)
        self.assertEqual(a.shape, (self.model.identity_dim,))

    def test_strength_zero_gives_zero_identity(self):
        a = gnm_hda.identity_from_seed(self.model, 42, 0.0)
        np.testing.assert_array_equal(a, np.zeros(self.model.identity_dim))

    def test_generate_returns_mesh_shape(self):
        identity = gnm_hda.identity_from_seed(self.model, 3, 1.0)
        verts = gnm_hda.generate(self.model, identity)
        self.assertEqual(np.asarray(verts).shape, (17821, 3))

    def test_generate_zero_identity_is_template(self):
        zero = np.zeros(self.model.identity_dim)
        verts = np.asarray(gnm_hda.generate(self.model, zero))
        template = np.asarray(self.model.template_vertex_positions)
        self.assertTrue(np.allclose(verts, template, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 執行測試確認失敗**

Run:
```bash
"$HYTHON" -m unittest discover -s D:/dev/gnm-houdini/tests -v
```
Expected: FAIL — `ModuleNotFoundError: No module named 'gnm_hda'`

- [ ] **Step 3: 寫最小實作**

Create `houdini/python/gnm_hda.py`:

```python
"""Core logic for the GNM Head HDA. Callable headlessly via hython."""

from __future__ import annotations

import numpy as np
from gnm.shape import gnm_numpy

_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = gnm_numpy.GNM.from_local(
            version=gnm_numpy.GNMMajorVersion.V3,
            variant=gnm_numpy.GNMVariant.HEAD,
        )
    return _MODEL


def identity_from_seed(model, seed, strength):
    rng = np.random.default_rng(seed)
    return rng.normal(size=model.identity_dim) * strength


def generate(model, identity):
    expression = np.zeros(model.expression_dim)
    rotations = np.zeros((model.num_joints, 3))
    translation = np.zeros(3)
    return model(identity, expression, rotations, translation)


def build_geometry(geo, seed, strength):
    model = get_model()
    identity = identity_from_seed(model, seed, strength)
    verts = np.asarray(generate(model, identity), dtype=float)
    tris = np.asarray(model.triangles, dtype=int)
    geo.createPoints(verts.tolist())
    geo.createPolygons(tris.tolist())
```

- [ ] **Step 4: 執行測試確認通過**

Run:
```bash
"$HYTHON" -m unittest discover -s D:/dev/gnm-houdini/tests -v
```
Expected: PASS（6 個測試；`test_generate_*` 會觸發首次模型載入約 1 秒）

- [ ] **Step 5: 加入 build_geometry 的幾何測試**

Append to `tests/test_gnm_hda.py`（在 `if __name__` 之前，於 class 內新增方法）：

```python
    def test_build_geometry_counts(self):
        import hou
        geo = hou.Geometry()
        gnm_hda.build_geometry(geo, 7, 1.0)
        self.assertEqual(len(geo.iterPoints()), 17821)
        self.assertEqual(len(geo.iterPrims()), 35324)

    def test_build_geometry_strength_zero_is_template(self):
        import hou
        geo = hou.Geometry()
        gnm_hda.build_geometry(geo, 123, 0.0)
        pos = np.array([p.position() for p in geo.iterPoints()])
        template = np.asarray(self.model.template_vertex_positions)
        self.assertTrue(np.allclose(pos, template, atol=1e-5))
```

- [ ] **Step 6: 執行全部測試確認通過**

Run:
```bash
"$HYTHON" -m unittest discover -s D:/dev/gnm-houdini/tests -v
```
Expected: PASS（8 個測試）

- [ ] **Step 7: Commit**

```bash
git add houdini/python/gnm_hda.py tests/test_gnm_hda.py
git commit -m "Add gnm_hda core module with tests"
```

---

## Task 3: Houdini package (GNM.json)

**Files:**
- Create: `houdini/packages/GNM.json`

**Interfaces:**
- Consumes: 環境變數 `GNM_HOUDINI`（本倉庫根）、`GNM_REPO`（GNM clone 路徑）
- Produces: 啟動 Houdini/hython 時將 `houdini/python`、`GNM_REPO`、`deps/` 加入 PYTHONPATH，並把本倉庫加入 HOUDINI_PATH 供 HDA 自動載入。

- [ ] **Step 1: 建立 GNM.json**

Create `houdini/packages/GNM.json`:

```json
{
    "env": [
        {"GNM_DEPS": "$GNM_HOUDINI/deps"}
    ],
    "path": [
        {"PYTHONPATH": ["$GNM_HOUDINI/houdini/python", "$GNM_REPO", "$GNM_DEPS"]}
    ],
    "hpath": "$GNM_HOUDINI/houdini"
}
```

說明：`path`/`PYTHONPATH` 已於可行性驗證中確認可正確掛載 import 路徑；`hpath` 將 `houdini/` 加入 HOUDINI_PATH，使 Houdini 自動掃描 `houdini/otls/` 內的 HDA。

- [ ] **Step 2: 驗證 package 掛載 import 成功**

先設定環境並指向此 package 目錄：

```bash
export GNM_HOUDINI="D:/dev/gnm-houdini"
export GNM_REPO="D:/dev/GNM"
export HOUDINI_PACKAGE_DIR="D:/dev/gnm-houdini/houdini/packages"
HYTHON="D:/Programs/Side Effects Software/Houdini 21.0.729/bin/hython.exe"
"$HYTHON" -c "import gnm_hda; from gnm.shape import gnm_numpy; print('package import OK')"
```
Expected: 印出 `package import OK`（不需手動設 PYTHONPATH，證明 package 生效）

- [ ] **Step 3: Commit**

```bash
git add houdini/packages/GNM.json
git commit -m "Add Houdini package for PYTHONPATH and HDA discovery"
```

---

## Task 4: HDA 建置腳本與 HDA 產物

**Files:**
- Create: `scripts/build_hda.py`
- Create（build 產物）: `houdini/otls/gnm.gnm_head.1.0.hda`

**Interfaces:**
- Consumes: `gnm_hda`（Python SOP 內呼叫）
- Produces: 型別 `gnm::gnm_head::1.0` 的 HDA，含 `seed`/`strength` 參數，cook 出 17821 點 / 35324 面。

- [ ] **Step 1: 建立 build_hda.py**

Create `scripts/build_hda.py`:

```python
"""Build the GNM Head HDA. Run with hython.

Usage:
  hython scripts/build_hda.py <output_hda_path>
"""

import sys

import hou

PY_SOP_CODE = """import gnm_hda
node = hou.pwd()
gnm_hda.build_geometry(node.geometry(), node.parent().evalParm("seed"), node.parent().evalParm("strength"))
"""


def build(otl_path):
    container = hou.node("/obj").createNode("geo", "gnm_build")
    subnet = container.createNode("subnet", "gnm_head")

    pysop = subnet.createNode("python", "gnm_generate")
    pysop.parm("python").set(PY_SOP_CODE)

    output = subnet.node("output0") or subnet.createNode("output", "output0")
    output.setInput(0, pysop)
    pysop.setDisplayFlag(True)
    pysop.setRenderFlag(True)

    asset = subnet.createDigitalAsset(
        name="gnm::gnm_head::1.0",
        hda_file_name=otl_path,
        description="GNM Head",
        min_num_inputs=0,
        max_num_inputs=0,
    )

    defn = asset.type().definition()
    ptg = defn.parmTemplateGroup()
    ptg.append(hou.IntParmTemplate("seed", "Seed", 1, default_value=(0,)))
    ptg.append(hou.FloatParmTemplate("strength", "Strength", 1, default_value=(1.0,)))
    defn.setParmTemplateGroup(ptg)
    defn.save(otl_path)
    print("built HDA:", otl_path)


if __name__ == "__main__":
    build(sys.argv[1])
```

- [ ] **Step 2: 執行腳本生成 HDA**

環境需已設定（Task 3 Step 2 的 GNM_HOUDINI / GNM_REPO / HOUDINI_PACKAGE_DIR）。

Run:
```bash
"$HYTHON" scripts/build_hda.py "D:/dev/gnm-houdini/houdini/otls/gnm.gnm_head.1.0.hda"
```
Expected: 印出 `built HDA: ...`，且檔案存在：
```bash
ls -la houdini/otls/gnm.gnm_head.1.0.hda
```

- [ ] **Step 3: 全新 session 驗證載入與 cook**

Run:
```bash
"$HYTHON" -c "
import hou, numpy as np
hou.hda.installFile('D:/dev/gnm-houdini/houdini/otls/gnm.gnm_head.1.0.hda')
node = hou.node('/obj').createNode('geo','t').createNode('gnm::gnm_head::1.0','head')
assert [p.name() for p in node.parms()] == ['seed','strength'], node.parms()
node.parm('seed').set(7)
g = node.geometry()
assert len(g.iterPoints()) == 17821, len(g.iterPoints())
assert len(g.iterPrims()) == 35324, len(g.iterPrims())
b1 = np.array([p.position() for p in g.iterPoints()])
node.parm('strength').set(0.0)
b0 = np.array([p.position() for p in node.geometry().iterPoints()])
node.parm('seed').set(99)
b0b = np.array([p.position() for p in node.geometry().iterPoints()])
assert np.abs(b0-b0b).max() == 0.0
assert np.abs(b1-b0).max() > 0.0
print('HDA load+cook OK')
"
```
Expected: 印出 `HDA load+cook OK`

- [ ] **Step 4: Commit**

```bash
git add scripts/build_hda.py houdini/otls/gnm.gnm_head.1.0.hda
git commit -m "Add HDA build script and built HDA"
```

---

## Task 5: README 與互動式 Houdini 端到端驗證

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: 前述所有產物
- Produces: 安裝與使用說明；人工確認 HDA 在互動式 Houdini 可用。

- [ ] **Step 1: 撰寫 README.md**

Create `README.md`:

```markdown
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
```

- [ ] **Step 2: 互動式 Houdini 人工驗證**

啟動互動式 Houdini（設定好 GNM_HOUDINI / GNM_REPO / HOUDINI_PACKAGE_DIR 後）：

```bash
"D:/Programs/Side Effects Software/Houdini 21.0.729/bin/houdini.exe"
```

確認：
1. 在 geo 內 Tab 搜尋 `GNM Head` 可建立節點。
2. Viewport 看到一顆人頭 mesh。
3. 改 `Seed` → 出現不同的臉。
4. `Strength` = 0 → 平均臉。

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "Add README with install and usage instructions"
```

---

## Self-Review

**Spec coverage：**
- 目標（seed/strength 生成人頭 mesh）→ Task 2 + Task 4。
- In-process Python SOP 架構 → Task 2（模組）+ Task 4（HDA 呼叫模組）。
- 相依限制（純 Python、不碰 TF、deps 目錄）→ Global Constraints + Task 2 前置 + README。
- 模型快取 → `get_model()`（Task 2）。
- 核心生成函式為擴充預留 → `generate(model, identity)` + `build_geometry`（Task 2）。
- 參數 seed/strength → Task 4。
- Houdini package / PYTHONPATH → Task 3。
- 成功標準（17821 點 / 35324 面、換 seed、strength0=template、cook 快）→ Task 4 Step 3 自動驗證 + Task 5 人工驗證。
- 排除項目（表情/pose/UV/semantic sampler/打包）→ 未加入任何對應 task。
- 獨立 repo / private / 不自動 push → Global Constraints。

**Placeholder scan：** 無 TBD/TODO；每個 code step 皆有完整程式碼與預期輸出。

**Type consistency：** `get_model` / `identity_from_seed(model, seed, strength)` / `generate(model, identity)` / `build_geometry(geo, seed, strength)` 在 Task 2 定義，Task 4 的 Python SOP 與 `scripts/build_hda.py` 使用一致；HDA 型別名 `gnm::gnm_head::1.0` 與參數名 `seed`/`strength` 全篇一致。
