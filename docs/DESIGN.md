# buildMyML 設計（v1 草案）

一句話：**給一張表（CSV / TSV），挑輸入欄位和輸出欄位，工具一步一步往上試模型，每一步都說清楚做了什麼、為什麼、結果代表什麼。**

一般的 AutoML 只給你「最好的模型和分數」。buildMyML 給的是過程：給想學機器學習的人看的透明 AutoML。
在 Mac 本機（CPU / MPS）跑，計算量大時同一個指令搬到 Colab GPU（L4 / A100）。

## 設計原則

1. **每一步都回報**：資料怎麼理解、欄位怎麼轉換、試了哪個模型、結果、診斷、下一步為什麼這樣選。
   終端機看得懂，同時寫成機器可讀的事件檔和人看的報告
2. **先基準線**：任何模型都先跟「不用學」的方法比（多數類、平均值、亂猜）
3. **數字只來自實際執行**：報告裡每個數字都能追到哪一次執行、哪個指令
4. **可重現**：切分、初始化、資料產生都有 seed；資料記 sha256 指紋
5. **不自作聰明到看不懂**：每個自動決定都可以用參數覆寫，而且回報裡會寫「要改的話用哪個參數」
6. **保護主機**：用 MPS 時設記憶體上限、監看系統剩餘記憶體，寧可停掉訓練，也不讓整台機器卡死

## 指令

```bash
buildmyml inspect titanic3.csv                       # 只看資料：每欄的型態判斷、缺值、種類數、範例值、洩漏警告
buildmyml run titanic3.csv --target survived         # 其他欄位自動當輸入
buildmyml run titanic3.csv --target survived \
    --features pclass,sex,age,fare \
    --feature "family = sibsp + parch + 1" \
    --feature "title = extract(name, '(Mr|Mrs|Miss|Master)\.')" \
    --type pclass:category --drop boat,body
buildmyml run data.tsv --target "a, b"               # 多個輸出：每個輸出一個頭
buildmyml run ... --sweep "lr=1e-3,3e-4 hidden=16,64"   # 參數組合，每組都回報
buildmyml run ... --budget 10m --device auto         # 時間預算；device = cpu | mps | cuda | auto（先量速度再選）
buildmyml guess <名稱>                               # 跑之前寫預測（存檔附時間），run --name <名稱> 跑完自動對照
buildmyml predict runs/<run> 新資料.csv               # 用練好的模型：每列加上預測與機率；新資料有答案就順便打分數
buildmyml predict runs/<run> --row 'sex=female, age=8' --explain   # 打一列；線性模型列出每個欄位推了多少
buildmyml serve runs/<run> [runs/<run2> ...]         # HTTP JSON API：POST /models/<名稱>/predict
buildmyml mcp runs/<run> [...]                       # MCP server（stdio），給 AI 助理呼叫
buildmyml skill install [--user]                     # Claude Code skill
buildmyml report runs/<run>                          # markdown 報告：只用這次執行的數字
buildmyml make captcha train --count 100000 --seed 1 # v2：自己產生驗證碼（labels.csv + images/），印出答案和像素的指紋
buildmyml run train/labels.csv --target text --val val/labels.csv --limit 10000   # v2：圖片欄位 → 線性 → MLP → CNN
buildmyml colab run --gpu L4,A100 --retry-for 2h --make "captcha train --count 100000 --seed 1" \
    -- train/labels.csv --target text --limit 10000  # v2：同一個 run 搬到 Colab GPU，結果傳回 runs/<名稱>/
buildmyml tiles objects.csv --images photos --out tiles --box x0,y0,x1,y1 --class-col kind \
    --size 128 --count-size 256 --crop 64            # v3：大圖切小塊 → detect.csv / count.csv / crops.csv
buildmyml run tiles/detect.csv --target has_object --drop source --models linear,cnn
buildmyml count runs/detect photos/ --truth objects.csv --box x0,y0,x1,y1 --out counted --hard-negatives
buildmyml bench                                      # 同一個模型在 CPU / MPS / CUDA 的速度
```

輸入檔：`.csv`、`.tsv`（依副檔名，或 `--sep`），第一列是欄名，UTF-8。

### 教學範例資料：工具不下載，只驗證

buildMyML **不內建下載**。公開資料由使用者自己從原始來源下載（文章裡給 `curl` 指令和來源、使用條件的連結），理由：

* 使用者自己看到來源和使用條件，自己決定要不要下載；工具不替任何資料集背書，也不經手、不轉散布
* 需要登入或同意條款的來源（例如 Kaggle），本來就不該由工具代為處理
* 來源網址改了，改文章就好，不用發新版套件

工具做的是**驗證**：內建一份「已知教學資料」清單（名稱、來源網址、使用條件連結、sha256）。
`inspect` / `run` 讀到的檔案如果符合清單上的 sha256，就回報「這是 titanic3，跟文章用的是同一份」並附上來源；
不符合就說明「不是同一份檔案，數字可能跟文章不同」。

```bash
curl -L -o titanic3.csv https://hbiostat.org/data/repo/titanic3.csv   # 來源、使用條件見文章
buildmyml inspect titanic3.csv      # → 已知資料 titanic3（sha256 相符）
```

自己產生的資料不受此限：`buildmyml make captcha`（v2）用使用者自己安裝的 `captcha` 套件產生圖片，固定 seed 與套件版本，印出 sha256 指紋。

每個範例附一份「教學劇本」：文章裡的每一個實驗對應一行 `buildmyml` 指令，數字可以重現。

## 欄位

### 型態判斷（每一欄都回報判斷依據）

| 型態 | 怎麼判斷 | 怎麼變成模型的輸入 |
|---|---|---|
| number | 非空值 95% 以上能轉成數字 | 缺值補 train 中位數 + 一欄「是否缺值」；用 train 的平均、標準差標準化 |
| category | 種類數少（預設 ≤ 30，或佔列數 5% 以下）| one-hot；train 沒出現過的值歸「其他」 |
| boolean | 只有兩種值（0/1、yes/no、true/false）| 0 / 1 |
| text | 種類數接近列數的字串 | v1 不直接用：回報「可以用 extract / len / contains 取出特徵」 |
| date | 能解析成日期 | 拆成年、月、星期幾 |
| id | 每列都不同的整數或字串，且欄名像 id | 預設排除，回報理由 |
| image（v2） | 95% 以上的值是圖檔名（.png .jpg …）或 data URI | 讀成像素（大小依第一張圖、灰階或 RGB）；背景偏亮時反轉成「筆畫 = 1、背景 = 0」；線性 / MLP / CNN |

判斷錯了用 `--type 欄位:型態` 覆寫。

### 欄位運算（`--feature` 和 `--target` 都能用）

`名稱 = 運算式`。運算式用 Python 的語法樹解析，只允許下列元素，不會執行任意程式碼：

* 四則運算、比較、`and` / `or` / `not`、`if … else …`
* 函式：`log`、`sqrt`、`abs`、`round`、`min`、`max`、`clip(x, lo, hi)`、`bin(x, [切點])`、
  `extract(文字, 正規表示式)`、`contains(文字, 字串)`、`len(文字)`、`lower`

例：`family = sibsp + parch + 1`、`child = age < 12`、`log_fare = log(fare + 1)`。

### 輸出欄位與任務型態

| 輸出欄位 | 任務 | 主要指標 | 基準線 |
|---|---|---|---|
| category / boolean | 分類 | 正確率；最少的一類佔 train 不到 20% 時改用平均認出率（balanced accuracy），另報正確率和每一類的認出率 | 全部猜多數類（平均認出率 = 1 / 類別數） |
| number | 回歸 | MAE、RMSE | 全部猜 train 平均 |
| 多個欄位 | 每個輸出一個頭，loss 加總 | 各自的指標 + 「全部都對」的比例 | 各自的基準線 |
| 一樣長的字串（text，v2） | 每個位置一個分類（驗證碼：4 個位置 × 36 選 1） | 整串正確率（每個位置都對）；另報單字元、各位置、最常錯的字 | 每個位置猜最常見的字 |

字串欄位全部一樣長（≤ 32）、字元種類 ≤ 100 時自動當成「每個位置一個分類」。種類很少的短字串會先被判斷成 category
（例如只有 6 種的兩字元代碼），要逐字預測就用 `--type 欄位:text`。

類別不平衡（v3）：只報正確率會被多數類撐起來（5% 的幼獸，全猜成年就 95%），所以主要指標換成每一類各自猜對的比例取平均，
每一步也列出每一類的認出率。`--balance` 在訓練時給每一類權重 總數 /（類別數 × 這一類的數量），少數類答錯的代價變大；
代價是多數類的正確率下降，兩種都跑、對照每一類的認出率再決定。

另一個檔案當驗證集：`--val 檔案`（欄位要一樣），不再隨機切分；`--limit N` 只用訓練檔的前 N 列（1 千 / 1 萬 / 10 萬張的比較）。

## 往上試的階梯（v1，表格資料）

| 步 | 模型 | 為什麼試 |
|---|---|---|
| 0 | 基準線 | 沒學任何東西的分數，之後每一步都要贏它 |
| 1 | 單一欄位規則（每個輸入欄位單獨預測，取最好的一個） | 找出最有力的單一線索，也順便抓資料洩漏 |
| 2 | 線性模型（邏輯迴歸 / 線性迴歸） | 每個欄位一個權重，回報權重，看得懂模型學到什麼 |
| 3 | 小 MLP（一層隱藏層） | 能學欄位之間的組合（例如「女性且非三等艙」） |
| 4 | 大一點的 MLP | 只在 3 比 2 明顯好、且沒有過擬合時才試 |

每一步都用同一份 train / val；資料少於 5,000 列時另外跑 5-fold 交叉驗證，回報平均和範圍。

## 圖片的階梯（v2）

輸入裡有圖片欄位時，基準線之後走這條（這一版只用一個圖片欄位，其他輸入欄位不用，會說出來）：

| 步 | 模型 | 為什麼試 |
|---|---|---|
| 2 | 線性模型：每個像素一個權重 | 把圖攤平成一長串數字，沒有「相鄰」的概念：看看只靠「哪個位置暗」能做到哪 |
| 3 | MLP 512×2 | 能學像素的組合，但字往旁邊移一格就是全新的輸入 |
| 4 | CNN：4 層 3×3 卷積（32 / 64 / 128 / 128，每層長寬減半）→ dropout 0.3 → 輸出 | 同一組小濾鏡掃過整張圖，字在哪裡都用同一組權重 |

* 小批次訓練：每步隨機抽 `--batch`（128）張，AdamW 學習率 0.001，`--steps` 步（預設約 10 個 epoch，限制在 2,000–8,000 步）；
  每 `--eval-every`（500）步量一次 train（前 2,000 張）和 val，就是學習曲線。秒數只算訓練、不含評估，前面先跑 10 步暖機
* device auto：有 CUDA 用 CUDA，否則 MPS，否則 CPU（並提醒 CNN 在 CPU 很慢）
* 不跑 5-fold（每個模型要練 5 次太久）；選定的模型是 val 最好的（差不到 0.5 個百分點選簡單的）
* 解碼後的像素存成快取（`~/.cache/buildmyml/images/`，或 `BUILDMYML_CACHE`），依路徑、檔案大小、修改時間判斷要不要重讀
* 跟手寫實驗（learnML 驗證碼）同樣的模型、同樣的抽樣順序和 seed：同一台機器上數字應該對得上

## 每一步的回報與診斷

每一步回報：做了什麼、為什麼、結果（train / val、時間、參數數量）、跟上一步比、診斷、下一步。

| 診斷 | 觸發條件（預設值可調） | 回報的建議 |
|---|---|---|
| 可能是資料洩漏 | 單一欄位的規則就接近滿分，或比其他欄位好太多 | 確認這欄是不是「事後才知道」的資訊，`--drop` 排除 |
| 過擬合 | train − val > 10 個百分點，且 val 最後 30% 的步數沒有進步 | 更多資料、更小的模型、正則化、早停 |
| 還沒收斂 | val 在最後 20% 的步數還在進步 | 加步數；回報預估時間 |
| 學不起來 | train 也接近基準線 | 檢查特徵、學習率、型態判斷 |
| 錯誤集中 | 混淆矩陣裡前幾對佔錯誤的大部分 | 列出來，看是不是資料本身分不出來 |
| 驗證集太小 | val 少於 500 列 | 1 列 = 多少百分點；改看交叉驗證 |
| 硬體划不划算 | `--device auto` 先各跑幾步 | 回報每秒幾筆、預估總時間、選擇理由 |

## 輸出檔

```
runs/<run>/
  events.jsonl     每一步一行：時間、步驟、設定、數字、診斷（報告和比較都從這裡來）
  report.md        給人看的報告
  predictions.md   跑之前的預測（若有），以及實測對照
  model/
    model.pt       選定模型的權重（5-fold 平均最好的；差不到 0.5 個百分點選比較簡單的）
    recipe.json    把一列原始資料變成模型輸入的全部資訊：欄位型態、運算式、train 的中位數 / 平均 / 標準差 / 類別、輸出
```

### 練好的模型怎麼用（1.1 起）

* 存的是用 train 那 80% 練的模型，報告裡的 val 就是它的成績。不另外用全部資料重練：重練的模型沒有沒看過的資料可以驗證
* 新資料照 recipe 走同一套轉換，用的是 train 的統計量，**不會**用新資料重新算平均或類別
  - 缺欄位：當成缺值，用訓練時的補值方式，並列出缺了哪些
  - train 沒出現過的類別：併到「其他」（有的話）或基準類別，並回報
* 新資料有答案欄就打分數；如果就是訓練用的那個檔案（sha256 相同），提醒分數偏高
* `--explain`：單一輸出的線性模型，列出每個輸入數字 × 權重，加上起點就是 logit
* 對外：`serve`（HTTP，預設只聽 127.0.0.1，沒有驗證）、`mcp`（stdio，工具 list_models / describe_model / predict），
  都只用 Python 標準函式庫
* 圖片模型（v2）沿用同一個 recipe 格式，多一個 `arch`（linear / mlp / cnn、輸入形狀）和圖片欄位的大小、顏色、要不要反轉：
  - 圖片欄位的值是圖檔路徑（CLI 以 CSV 所在資料夾為準；`--row` 和 API 以目前資料夾為準）或 `data:image/png;base64,…`
  - 大小不同的圖會縮放成訓練時的大小；圖片不能缺
  - 字串輸出回傳整串、整串都對的機率（各位置機率相乘）和各位置的機率（`text_chars`）
  - HTTP API 收到的路徑是在**伺服器那台機器**上讀檔：預設只聽本機

## 大圖計數（v3）

空拍照片一張幾千萬像素，動物只有幾十像素：整張縮小就看不見了，所以先切小塊練，再用小塊模型掃整張。

- `tiles`：標註一列一個物件（圖檔、框的 4 個欄位或點的 2 個欄位、類別）；座標空白的列 = 沒有物件的圖。物件算在
  「中心點」所在的那一塊，一個物件只算一次。三種輸出：
  - `detect.csv`：有沒有物件（每個物件切 `--per-object` 塊、位置隨機但物件在中間那一半；每張圖再切 `--negatives` 塊
    完全沒碰到任何框的）
  - `count.csv`：不重疊的格子、每格幾個（有物件的格子全收、空的抽 `--empty-cells` 格）
  - `crops.csv`：以物件為中心的一塊、標類別（框的寬高另外列）
  - `source` 欄 = 來自哪張大圖（不帶副檔名）；`run` 時 `--drop source`，要按大圖分 train / val 就用自己的分法
- `count`：
  - 有沒有物件的模型：窗格每次移半塊，機率 > `--threshold` 的窗格相連（8 個方向）算一個物件。靠很近的會黏成一個、
    一隻被兩群蓋到會多算；這是最直白的數法，不是最準的
  - 每格幾個的模型（回歸）：跟 `tiles` 一樣的不重疊格子，預測加總；最右、最下不滿一格的邊不掃，回報掃到的比例
  - `--truth`：每張的真實數量和誤差、找到幾成（物件中心有沒有被「有」窗格蓋到）、沒蓋到任何物件的「有」群（誤判，
    或是沒被標到的物件：標註不保證完整，要人看）；`--hard-negatives` 把這些窗格存成小塊 + `hard_negatives.csv`，
    接在 train 後面再練一次
- 為什麼回報要這樣分：在正負各半的小塊上 98% 很漂亮，但整張照片裡沒有物件的小塊是有物件的幾百倍，
  小小的誤判率乘上幾千個窗格就把總數淹掉。小塊的分數和整張的數量要分開看

## 強化學習（v4）

監督式學習每一題都有答案；強化學習只有回饋（贏、輸、分數），要自己把最後的結果歸功給前面的步。從最小、能對答案的例子開始：
輪流下的兩人遊戲，狀態少到動態規劃能算出標準答案（井字棋：5,478 個盤面、16,167 個「盤面 + 一步」）。

- 價值從輪到下的那一方來看（贏 +1、和 0、輸 −1），動態規劃和 Q-learning 用同一條式子：這一步的價值 = 下完就結束 ?
  獎勵 : −（對手在下一個盤面最好的價值）。動態規劃用規則算出下一個盤面、所有盤面一遍遍同步更新到不再變；
  Q-learning 只用實際下出來的那一個，往目標移 `--alpha` 的比例
- `rl solve`：每一遍變了哪些盤面（盤上幾子、變成多少）、完美玩家（最佳步裡隨機挑）對隨機 / 完美玩家
- `rl learn`：ε-greedy（`--eps` 亂下的機率），`--opponent self`（兩邊同一張表）或 `random`（只有 agent 學）。
  每 `--every` 盤讓表格不亂下、對完美玩家先後手各 `--eval` 盤；回報表格填了幾成、跟動態規劃的最佳步一不一樣
  （完美對局會遇到的盤面 / 全部盤面）、對完美和隨機玩家的勝和負
- 表格最大值一樣時取編號最小的步：沒試過的步是 0，跟真的和局分不出來，這正是「探索不夠」的樣子，回報裡會說
- 亂數順序固定（訓練 seed、完美玩家 seed + 1、隨機玩家 seed + 2），跟系列（四）的手寫實驗同一份亂數，數字一樣
- 診斷：還會輸、探索不夠（表格不到九成）、只跟隨機玩家練、不穩（最後 30% 的量測跳超過 20 個百分點 → 降學習率）、學到標準答案
- 之後：表格放不下的遊戲（四子棋、貪食蛇）把表格換成神經網路（DQN）

## 版本規劃

| 版本 | 內容 | 驗證方式 |
|---|---|---|
| v1 | CSV / TSV、型態判斷、欄位運算、多輸出、階梯、診斷、`--sweep`、報告、CPU / MPS | 鐵達尼號：跟手寫實驗同樣的切分，數字對得上 |
| v2 | 圖片欄位（線性 → MLP → CNN）、一樣長的字串輸出（每個位置一個分類）、`--val` / `--limit`、`make captcha`、`colab run --gpu L4 / A100`；圖片模型的 predict / serve / mcp（圖檔路徑或 data URI） | 自己產生的驗證碼：重現手寫實驗的數字，加上 L4 / A100 對照 |
| v4 | `rl solve / learn / play`：井字棋的動態規劃 vs Q-learning、探索、自己下 vs 跟隨機玩家下 | 重現手寫實驗（同一份亂數、同樣的數字） |
| v3 | 類別不平衡（平均認出率、`--balance`）、`tiles`（框或點 → 小塊資料集）、`count`（整張計數、對標註、難的負例）、`--models` | NOAA Arctic Seals 2019 空拍海豹計數（CDLA-Permissive） |

## 跟「跟 AI 學機器學習」系列的對應

系列文章的每一篇，都附一節「自己跑一次」：安裝 buildMyML，照順序貼指令，就能在自己的電腦上看到同樣的每一步回報。
所以每一版完成的條件，包含「對應那篇文章的指令都能跑、數字對得上」：

| 文章 | 需要的版本 | 讀者要跑的 |
|---|---|---|
| （一）鐵達尼號 | v1 | `curl` 下載 → `inspect`（驗證 sha256） → `run`（含稱謂、家人數等欄位運算）→ `report` |
| （二）驗證碼辨識 | v2 | `make captcha` → `run --limit`（1 千 / 1 萬 / 10 萬張）→ `predict` 一張圖 → `colab run --gpu L4` |
| （四）井字棋強化學習 | v4 | `rl solve` → `rl learn --eps 0,0.1,0.3,0.5,1` → `rl learn --opponent random` → `rl play` |
| （三）空拍影像動物計數 | v3 | 照文章從原始來源下載（確認使用條件）→ 切塊 → `run` → `colab run` |

## 不做的事

* 不追求排行榜分數：模型階梯刻意停在看得懂的大小
* 不在沒說明的情況下自動做任何轉換
* 不收集、不上傳使用者資料；Colab 執行時資料只送到使用者自己的 Colab VM
