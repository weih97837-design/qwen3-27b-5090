# 請求軌跡（Request trace）

給「依軌跡重播的快取淘汰模擬器」用的資料：記下每個請求的**大小、命中、時間與前綴雜湊**，之後可在 CPU 上離線比較不同淘汰策略。**預設開啟**：不設定 `REQUEST_TRACE` 就寫到下面的預設資料夾；`REQUEST_TRACE=0` 關閉（關閉時不寫檔，也沒有額外開銷）。檔案只含數字與雜湊，**不含提示詞或輸出文字**。

## 開啟與關閉

```
REQUEST_TRACE=0                       # 關閉（也可用 off、false、no、none，不分大小寫；空字串也是關閉）
REQUEST_TRACE=D:\q27-trace            # 改位置：目錄（檔名 trace-…jsonl），或檔名前綴 D:\q27-trace\load1
python frontend/server.py --request-trace D:\q27-trace   # 同義；--request-trace 0 關閉，蓋過環境變數
REQUEST_TRACE_HASH_AGENTS=1           # agent 欄位改為穩定的短雜湊
REQUEST_TRACE_MAX_MIB=512             # 全部軌跡檔的總大小上限（預設 512 MiB）
REQUEST_TRACE_ANCHORS=0               # 關閉內容錨點（new_anchors，見下；開啟軌跡時預設開）
REQUEST_TRACE_ANCHOR_EVERY=128        # 約每幾個 token 一個錨點（預設 128）
REQUEST_TRACE_ANCHOR_K=32             # 每個錨點雜湊的 token 數（預設 32）
ZERO_HIT_STATS=0                 # 關閉即時的零命中視圖（/admin/zero_hits 回 404、/metrics 不含；預設開；不影響軌跡檔）
```

`REQUEST_TRACE` 未設定時的預設位置（`frontend/request_trace.py` 的 `default_trace_target`）：

| 環境 | 位置 | 檔名 |
|---|---|---|
| Windows（托盤程式） | `%LOCALAPPDATA%\qwen3-27b-5090\trace\` | `q27-YYYYMMDD-HHMMSS.jsonl` |
| Docker（`compose.yaml`） | 具名磁碟區 `kvcache` 內的 `/cache/kv/trace/`（compose 預設 `REQUEST_TRACE=/cache/kv/trace/q27`） | 同上 |
| 其他（Linux、macOS） | 設了非空的 `SPILL_DIR` 時 `<SPILL_DIR>/trace/`；否則 `$XDG_STATE_HOME/qwen3-27b-5090/trace/`（預設 `~/.local/state/qwen3-27b-5090/trace/`） | 同上 |

伺服器啟動時把解析後的位置寫回環境變數 `REQUEST_TRACE`（關閉時寫 `0`），引擎行程繼承同一個值，狀態頁與 `/admin/trace` 讀的也是同一個位置。資料夾在記錄器開第一個檔時才建立。

檔名為 `<前綴>-YYYYMMDD-HHMMSS.jsonl`（同一秒內再開新檔會加 `_1`、`_2`）。單檔達 64 MiB 就換新檔；總大小超過上限（預設 512 MiB，`REQUEST_TRACE_MAX_MIB`）時刪除最舊的檔。每行寫完立即 flush。寫入發生任何錯誤時，記錄器只記一行 log 並自行停用，不影響服務。

## 檔案格式（JSON Lines，一行一個事件）

每個檔的第一行是 `hdr`：

| 欄位 | 說明 |
|---|---|
| `t` | `"hdr"` |
| `version` | 格式版本，目前 1 |
| `engine` | 引擎版本字串（同 `GET /version`） |
| `build` | Windows 程式包的版本（`app\VERSION`，例如 `v0.6.2.7-cache-tier`）；在原始碼 checkout 裡沒有這個檔案，值為 `null`。用來分辨不同版本的追蹤檔 |
| `block_tokens` | 256 |
| `anchor_every`, `anchor_k` | 內容錨點的參數（預設 128、32；`REQUEST_TRACE_ANCHORS=0` 時 `anchor_every` 為 0，`req` 沒有 `new_anchors`） |
| `ts` | 檔案開始時間（epoch 秒） |
| `settings` | 與快取有關的設定：所有 `SPILL_*` 與 `CACHE_*`（保留策略 `CACHE_POLICY` 及其常數）、`STATE_HOST_CACHE`、`CHECKPOINT_INTERVAL`、`PREFILL_CHUNK`、`MAX_SEQS`、`KV_POOL_TOKENS`（有設定才有）、`kv_pool_pages`、`kv_pool_tokens`（引擎實際的 KV 池）等 |

`req`：請求開始（`prefix_begin` 之後，所以命中與分岔已知）。

| 欄位 | 說明 |
|---|---|
| `t` | `"req"` |
| `ts` | epoch 秒（浮點數） |
| `rid` | 請求編號 |
| `agent` | 客戶端送來的 agent id（`X-Agent-Id` / `user`，含 `/` 後的工作階段部分）；沒送則為 `auto:<8 位十六進位>`。`REQUEST_TRACE_HASH_AGENTS=1` 時，以 `/` 分段各自取 5 位元組雜湊，保留 `/` 結構 |
| `client` | 與狀態頁「機器」欄相同的名稱（`X-Client-Id` / `CLIENT_NAMES` / 位址；本機為 `local`） |
| `prompt_tokens` | 提示詞 token 數（含媒體 token） |
| `media_tokens` | 其中圖片／影片的 token 數 |
| `max_tokens` | 允許的最大輸出 |
| `cached` | 快取供應的 token 數（`prefix_begin` 的回傳） |
| `reusable` | 與最近歷史的最長共同前綴（可重用上限） |
| `reusable_from` | 這段可重用前綴來自誰的歷史：`"same"`（共用該最長前綴的歷史 entry 之中有一個屬於同一個 agent，即 agent id 的 `/` 之前那段、快取的 owner）、`"other"`（只有其他 agent 的）、`"none"`（沒有可重用前綴）；無法判斷時為 `null`。歷史（最近 64 段）另外記每段的 agent 名稱，記憶體只多 64 個字串。只是量測：快取依內容查找，與 agent 無關 |
| `diverged_at` | 與最佳歷史分岔的位置，沒有則 `null` |
| `restored_from` | 這次命中從分層快取載回時為 `"ram"` 或 `"ssd"`，否則 `null`（無法判斷時為 `null`） |
| `restore_pos` | 符合的分層快取條目涵蓋的 token 數（沒有符合則為 `null`；`restore_declined` 以它判斷，>= 4096 才算）。`not_worth_loading` 的估算秒數另存為 `est_load_s`、`est_recompute_s`（其他為 `null`）。舊軌跡沒有這些欄位 |
| `restore` | 這個請求最後一次的還原決策（`worker.py` 的 `RESTORE_OUTCOMES`；見 `docs/tiered-cache.md`「還原決策計數」）：例如 `"started"`、`"joined"`、`"restored"`、`"failed"`、`"timed_out"`、`"not_worth_loading"`、`"no_kv_room"`、`"spill_room_refused"`、`"skipped_busy"`、`"chunk_missing"`、`"damaged"`、`"begin_refused"`、`"lookup_failed"`、`"no_match"`、`"not_checked"`；沒有分層快取或沒有判斷過時為 `null`。舊軌跡沒有這個欄位 |
| `restore_tier` | 該決策所針對 entry 的位置：`"ram"`、`"ssd"`；沒有 entry（`no_match`、`not_checked`）或沒有決策時為 `null` |
| `queued_s` | 排隊秒數 |
| `new_tokens` | `prompt_tokens - reusable`：前綴快取必須自己算的那一段（沒有錨點時省略） |
| `new_anchors` | 那一段（index >= `reusable`）內的內容錨點雜湊清單（12 位十六進位），見「內容錨點」 |
| `blocks` | 提示詞每 256 token 一塊（只含完整區塊）的鏈式雜湊，見下 |

`done`：請求結束。`ts`、`rid`、`reason`（`stop` / `length` / `cancelled` / `error`…）、`output_tokens`、`ttft_s`、`prefill_s`、`computed_tokens`（實際預填的 token）、`preempted`（被搶佔次數）、`total_tokens`（提示詞＋輸出）、`end_blocks`：（提示詞＋輸出）中位於「提示詞最後一個完整區塊之後」的區塊雜湊，也就是結尾檢查點涵蓋的部分。未開始的請求 `end_blocks` 為空。
解碼欄位（解碼輪次的計數；`tools/trace_summary.py` 的「預填期間解碼速度」一節使用）：`decode_s`（解碼輪次的牆鐘秒數，即 `decode_s` 於 info 中的值）、`decode_tokens`（解碼輪次產生的 token；第一個 token 來自預填，不計入）、`decode_tokens_in_prefill`（其中在有預填進行時產生的）、`decode_s_in_prefill`（那些輪次的秒數）、`decode_wait_in_prefill_s`（預填進行期間，此請求兩輪之間等待的秒數）。沒有這些欄位的舊追蹤檔沒有此項資料。

`snap`：有請求在處理時，約每 10 秒一筆（沿用狀態頁的快照節奏，沒有額外計時器）。`ts`、`running`、`waiting`、`kv_free_pages`、`kv_checkpoint_only_pages`、`kv_pool_pages`、`checkpoints`（使用中的檢查點槽），以及累計值 `q27:prefix_cache_evictions_total`、`q27:tier_spilled`、`q27:tier_restored`、`q27:tier_dropped`、`q27:tier_written`（沒有分層快取時省略後四者）。

### 區塊雜湊

`h_k` 取 `blake2b(d_{k-1} + 第 k 塊的 int32 token id（小端位元組）)` 摘要的前 8 位元組（16 個十六進位字元）；`d_k` 為完整摘要，`d_{-1}` 為固定常數 `q27-request-trace-v1`。用的 id 就是交給 `prefix_begin` 的引擎 id（含媒體佔位 id），所以前綴相同的提示詞，前面的雜湊一定相同：較長提示詞的前 k 個雜湊等於較短者。125K token 的提示詞（488 塊）約 3 ms。

### 內容錨點（位置無關的量測）

前綴快取只能重用**從第一個 token 起完全相同**的內容。要回答「快取必須重算的內容，有多少其實早就在別的請求出現過，只是位置不同或前面的標頭不同」，`req` 的 `new_anchors` 記錄 `reusable` 之後那段的內容定義錨點（前綴那段已知可重用；依歸納，更早出現過的內容都曾在某個較早請求的「新」段記錄過，所以略過）：

- 錨點規則（只依 token id，與位置、前綴無關）：位置 i 的 token 是錨點，當 `((id * 2654435761) & 0xFFFFFFFF) >> 7) % EVERY == 0`（EVERY 預設 128，即平均每 128 token 一個），且 i 之後（含 i）在提示詞內至少有 K 個 token（K 預設 32）。
- 雜湊：以該處起 K 個 token 的 int32 位元組做 blake2b，取前 6 位元組（12 位十六進位）。相同內容放在不同偏移、不同標頭之後，只要錨點之後的 K 個 token 相同，雜湊就相同。
- 成本：125K token 的新段約 15 ms（量測值；只有尾段的請求更少），不逐 token 雜湊，只對約 1/128 的位置雜湊 32 個 token。
- 大小：平均每個請求約 42 個錨點（約 0.6 KB）；完全冷的 125K 提示詞約 970–1,000 個，每個在 JSON 中約 15 位元組，約 14.5 KB。沿用總大小上限（`REQUEST_TRACE_MAX_MIB`）與換檔，沒有另外的單請求上限。

## 隱私

只記數量、時間與雜湊，**不記提示詞文字、輸出文字、token id 或任何內容**。雜湊是單向的鏈式雜湊，但相同前綴會得到相同雜湊，所以檔案能看出「哪些請求共用前綴」。agent id 與機器名稱預設照實寫入；若要分享軌跡，設 `REQUEST_TRACE_HASH_AGENTS=1`（機器名稱仍在，分享前自行檢查）。短名稱的雜湊可被字典猜出，不是匿名化。

錨點只是 32 個 token 視窗的雜湊，不含文字也不含 token id。和任何文字雜湊一樣，已經握有候選文字的人可以做字典比對（把候選內容用同樣規則算一遍，確認某個視窗是否出現過）；除此之外無法反推內容。

## 大小

每個請求約每 256 token 一塊，每塊在 JSON 中約 19 位元組。50–125K token 的提示詞是 195–488 塊，約 3.7–9.3 KB；加上 `done` 與其他欄位，平均每個請求約 8 KB。每分鐘 14 個請求約 112 KB／分鐘，即每小時約 6.6 MB；預設 512 MiB 上限約可保留 3 天（約 75 小時）。`snap` 每 10 秒約 250 位元組，可忽略。

## 摘要

```
python tools/trace_summary.py trace-*.jsonl [--json]
```

只用 CPU，印出請求數、各 agent 的請求數、提示詞大小分佈、平均 `cached`／`reusable`、大於 16K 的提示詞完全沒有命中的比例、有 `diverged_at` 的比例與位置分佈、各 agent 相鄰請求的間隔（中位數、p90），以及「可重用但沒命中」的 token 總數；有 `reusable_from` 的軌跡另外印出各來源（same／other／none）的請求數與可重用 token 數，以及「可重用 token 中來自其他 agent 的比例」。有 `restore` 的軌跡另外印一行 `restore decisions (tier outcome: requests)`：每種「`restore_tier` `restore`」組合的請求數（沒有 tier 時為 `none`）。

### 內容錨點的摘要

`trace_summary.py` 依檔案／時間順序維護「錨點雜湊 → 見過的 agent 集合」。對每個請求，算它的 `new_anchors` 有多少比例已出現在**較早**請求的新段中（任何 agent／同一 agent／其他 agent），並彙總：新 token 總數、估計「可依內容共用」的新 token 數（每個請求的比例 × `new_tokens`，加總；沒有錨點的短尾段不計入分母）、每請求比例的分佈（p10／中位數／p90 與 0%、0–25%、25–75%、75–100%、100% 的直方圖），以及依「`cached` 為 0 或大於 0」與 `reusable_from` 分組的同樣數字。沒有 `new_anchors` 的舊軌跡只印一行說明並略過。

這個數字**代表**：位置無關的重用「最多」能找到多少，是上限。它**不代表**能被前綴快取拿到：換了前綴之後，KV 與遞迴狀態都取決於之前的全部內容，所以逐字相同的內容在不同前綴後面無法精確重用（文獻中有近似方法，本引擎沒有）。誤差來源：每約 128 token 才取樣一個、視窗只有 32 token（視窗內任何一個 token 不同就不算）、純估計。實務上的解法是提示詞排版：共用內容放前面並維持固定順序，會變的內容放最後。

## 模擬器

```
python tools/cache_sim.py trace-*.jsonl --policy legacy,legacy-nofair,smart,lru,sglang_statecost,marconi_utility,ideal
python tools/cache_sim_gen.py synth.jsonl --workload mixed|continuation|diverging [--churn 0.08]   # 合成軌跡
```

把軌跡重播過 VRAM 檢查點（槽與頁）、RAM 層、SSD 層的模型，比較各保留策略（預設 `CACHE_POLICY=smart`，在真實軌跡上驗證預設就是用這個工具；`legacy` 是舊規則）；說明與近似見 `docs/tiered-cache.md`「CACHE_POLICY=smart」與 `tools/cache_sim.py` 開頭。

## 透過連接埠讀取

軌跡檔由**引擎行程**寫入，伺服器行程（`frontend/server.py`）只讀同一個目錄，所以不必登入引擎那台電腦的磁碟：區網上的另一台機器或工具可以直接用 HTTP 取。軌跡開啟（預設）時才有內容；`REQUEST_TRACE=0` 時 `/admin/trace` 回 `{"enabled": false}`。`REQUEST_TRACE_HTTP=0` 關閉這三個端點。

| 端點 | 說明 |
|---|---|
| `GET /admin/trace` | JSON：`enabled`、`directory_name`（只有資料夾名稱，不含完整路徑）、`files`（每個檔的 `name`、`size`、`mtime`、`first_ts`、`last_ts`、`complete`、`complete_bytes`）、`total_bytes`、`max_bytes`（`REQUEST_TRACE_MAX_MIB`）。沒開軌跡時回 200 與 `{"enabled": false}` |
| `GET /admin/trace/<檔名>` | 該檔，`application/x-ndjson`，串流輸出。檔名必須與清單中的某個名稱完全相同（含 `..`、斜線、編碼過的路徑、符號連結一律是 400／404）。支援 `Range: bytes=a-b`（206）與 `?from=<位元組位移>`；標頭 `X-Trace-Offset` 是已送出的最後一個完整行之後的位移，下次輪詢用 `?from=` 接續 |
| `GET /admin/trace/all[?since=<epoch 秒>]` | 全部的檔，由舊到新串接，串流輸出；`since` 會略過 `last_ts` 小於它的檔（用 `?since=` 取最近一段） |

- **只送完整的行。** 最新的檔正被引擎附加；每個回應都在最後一個換行處截斷，寫到一半的行不會出現，`X-Trace-Offset`（也是 `complete_bytes`）就是那個位置。`Range` 的總長也以此為準，所以不會讀到半行。`Range` 的 `X-Trace-Offset` 是 `end + 1`（位元組位移，不保證在行界）。
- **`from`：** 位移等於目前的完整長度時回 200 與空內容（沒有新資料）；超過時回 416，`X-Trace-Offset` 與 `Content-Range: bytes */<長度>` 給出實際長度（檔案被換掉或截短了，從 0 重來）。`from` 與 `Range` 不能同時用（400）。
- **`complete`：** 該檔已封存（不是最新的一個，之後不會再被附加）。最新的檔一律 `false`。`first_ts`／`last_ts` 取自第一行與最後一個完整行的 `ts`，只讀檔頭與檔尾，並以 `(size, mtime)` 快取。
- **壓縮：** 沒有 `Range` 時，請求帶 `Accept-Encoding: gzip` 就以 gzip 串流回應（`Transfer-Encoding: chunked`）。全部都是分塊讀寫（256 KiB），伺服器的記憶體用量與檔案大小無關。`/admin/trace/all` 一律分塊傳輸，沒有 `Content-Length`。
- **輪詢：** 檔案換檔或刪除（超過總上限時最舊的被刪）時，`/admin/trace/<檔名>` 變成 404，改看清單。

```
curl -s http://HOST:8080/admin/trace
curl -s --compressed http://HOST:8080/admin/trace/all -o trace-all.jsonl
curl -s -D- "http://HOST:8080/admin/trace/trace-20260101-000000.jsonl?from=1048576" -o new.jsonl     # 看 X-Trace-Offset
curl -s -r 0-1048575 http://HOST:8080/admin/trace/trace-20260101-000000.jsonl -o head.jsonl

python tools/cache_sim.py http://HOST:8080/admin/trace/all --policy legacy,smart
python tools/trace_summary.py "http://HOST:8080/admin/trace/all?since=1767225600"
python tools/trace_fetch.py http://HOST:8080 --out trace-copy [--since TS] [--follow 60]   # 增量下載到本機
python tools/cache_sim.py trace-copy/*.jsonl --policy legacy,smart
```

`tools/trace_summary.py` 與 `tools/cache_sim.py` 的輸入可以混用檔案路徑與 `http://`／`https://` 網址（逐行串流讀取，gzip，不會把整個檔載入記憶體；`cache_sim` 本來就把請求事件放在記憶體中重播）。網址回 404 時會說明原因（軌跡沒開，或 `REQUEST_TRACE_HTTP=0`）。`trace_fetch.py` 把每個檔以原名存到 `--out`，狀態檔 `.trace_fetch.json` 記錄各檔已取得的位移，重跑或 `--follow SECONDS`（每隔幾秒輪詢，Ctrl-C 結束）只取新的位元組，只寫入完整的行；伺服器已輪替刪除的檔，本機副本保留；伺服器上的同名檔變短（被換掉）則從頭重抓。狀態頁（`/ui`）在軌跡開啟時多一個「追蹤檔」區塊：檔案數、總大小／上限、最新檔名，以及上述兩個連結。

### 存取與隱私

因為預設開啟，這一節在預設設定下就適用：軌跡檔寫在本機磁碟上，而且**沒有驗證**，和狀態頁（`/ui`）一樣：任何連得到這個連接埠的人都能下載軌跡，而伺服器可以聽在 `0.0.0.0`。檔案內容是 agent id、機器名稱、長度、時間與雜湊，沒有提示詞或輸出文字（見上面「隱私」），但相同前綴會得到相同雜湊，能看出誰在什麼時候用了多大的提示詞。要限制：

- `REQUEST_TRACE_HTTP=0`：關閉端點（記錄照常寫檔，仍可直接讀磁碟）。
- `REQUEST_TRACE=0`：整個關閉，不寫檔（磁碟上既有的舊檔不會被刪除）。
- `REQUEST_TRACE_HASH_AGENTS=1`：agent id 改為短雜湊（機器名稱仍在）。
- 防火牆／綁定位址：只開放信任的網段到這個連接埠（或讓伺服器只聽 `127.0.0.1`）。

## 零命中請求（zero-hit）

**定義：** `prompt_tokens >= 4096` 且 `cached == 0`（前綴快取一個 token 也沒命中）。`trace_summary.py` 既有的 `long_zero_hit_share`（> 16384 且 cached = 0 的比例）保留；新的指標以 4096 為門檻，另列 >= 16384 的子集。每個零命中請求**恰好歸入一類**，依下列順序判斷，第一個成立者為準：

| 原因 | 條件 | 怎麼看 |
|---|---|---|
| `restore_lost` | 引擎已把涵蓋 >= 4096 token 的存檔載回（`restore` = `restored`，tier `ram`／`ssd`），請求開始時 `cached` 卻少於 `restore_pos` − 64（差超過一個頁）：載回的 checkpoint 在請求等待准入時被擠掉，只好重算 | **載回後遺失**：最可以採取行動的一類，見下節「怎麼讀 `restore_lost`」。最先判斷 |
| `restore_declined` | 引擎在 RAM 或 SSD 找到涵蓋 >= 4096 token 前綴的存檔（`restore_pos` >= 4096；未知則不算），但還原結果不是成功（`not_worth_loading`、`no_kv_room`、`spill_room_refused`、`skipped_busy`、`chunk_missing`、`damaged`、`begin_refused`、`lookup_failed`、`failed`、`timed_out`） | **找到存檔卻沒用上**：引擎有證據，不是猜測。最先判斷，窗口起點內的也適用。先看狀態頁「還原決策」的估算頻寬與預填速度 |
| `first_seen` | agent 在窗口內沒有更早的請求，且第一個 256-token 區塊的雜湊從未出現 | 全新的 agent 與提示詞：冷快取是正常的 |
| `agent_returned_after_gap` | agent 的上一個請求距今超過 600 s | 隔了一段時間才回來（每日、隔夜）；快取多半已被淘汰。報告會列出相隔秒數 |
| `diverged_early` | 600 s 內有上一個請求，但 agent 所有更早請求與它的共同前綴都 < 4096 token | 提示詞開頭就變了（system prompt、工具定義）：不是快取的錯，而是 agent 的前綴不穩定 |
| `evicted_or_missed` | 與窗口內某個更早的請求共享 >= 4096 token 的前綴，卻 cached = 0 | **快取失效**：這一類才是要追的 bug（見下） |
| `other` | 以上都不是（例如只有 agent 不同、共同前綴在 4096 以下） | 通常是另一個 agent 的前綴只共享了開頭的區塊 |
| `window_start` | 窗口開始後 300 s 內、本來會被歸為 `first_seen` 的請求（`totals` 與 `/metrics` 中獨立列出） | 窗口前的歷史未知（離線：軌跡從中途開始；即時：伺服器啟動後）。不計入 `first_seen` |

- **`restore_lost` 的邊界。** 條件與 `restore_declined` 相同的 `restore_tier`、`restore_pos >= 4096`；`restore` 必須是 `restored`（載回完成）。`cached` 與 `restore_pos` 之差在 64 token（一個頁）以內不算遺失：`cached = restore_pos − 64` 不算，`restore_pos − 65` 算。零命中的請求 `cached` 恆為 0，所以即時與離線的零命中視圖中，凡是 `restore_pos >= 4096` 的 `restored` 都是 `restore_lost`。
- **`restore_declined` 的邊界。** 看 `restore_tier`（`ram`／`ssd`）、`restore` 與 `restore_pos`（符合的存檔涵蓋的 token 數）：`restore_pos` < 4096（例如 704 token 的 SSD 條目，引擎判定不值得，這是對的）或未知時，不算 `restore_declined`，照常往下分類；恰為 4096 算。`none no_match`（沒有存檔）、`none not_checked`、`matched`、`started`、`joined`（還原仍在進行，請求開始時尚未定案）、`restored`、`sync_restored`（已用上，cached 會 > 0）都不算。所以 `restore_declined` 永遠不會是 `none` 的結果，也不會是成功的還原。
- **門檻與邊界。** 4096 token 是 16 個區塊。兩個提示詞共享 4096 token 的前綴，等於它們第 16 個區塊的鏈式雜湊相同（每個鏈式雜湊涵蓋它之前的全部 token），所以只比對第 1 與第 16 個區塊。區塊內的共同前綴不足一個區塊的部分不計：共享 4095 token 不算共享 4096。恰為 4096 token 算長；恰為 600 s 不算回頭（> 600 s 才算）。
- **比對範圍。** 離線（`tools/trace_summary.py`）比對最近 65536 個請求的雜湊；即時視圖（伺服器）比對最近 4096 個（`tools/zero_hit.py` 的 `OFFLINE_CAP`、`CAP`）。共用深度（下節）只比對最近 512 個長請求的完整鏈（即時，`FULL_CAP`）或 2048 個（離線，`OFFLINE_FULL_CAP`）。每個 agent 的上一個請求時間另有 4096 個 agent 的 LRU。更早的請求不再比對，所以它的共享會被歸為 `other` 或 `first_seen`，而不是 `evicted_or_missed`。
- **引擎重啟。** 伺服器保留的歷史在引擎重啟（或 `/admin/engine` 卸載、重載）後仍在，但 RAM 裡的快取已空；SSD 分層若保留（預設開啟，見 `docs/tiered-cache.md`），部分前綴還能找回。重啟後與重啟前共享前綴卻 cached = 0 的請求多半會落在 `evicted_or_missed`：先看它的還原結果（`none no_match`、`none not_checked`），再對照引擎的啟動時間（`engine ready` 的紀錄）。這一段不一定是快取的 bug。
- **agent 的單位是完整的 agent id（`agent/session`）。** 每日或隔夜回來但換了 session id 的 agent，會被當成全新的（`first_seen`）或被當成共享前綴的其他請求（`evicted_or_missed`），不會進入 `agent_returned_after_gap`。要看每日的 agent，請用固定的 agent id。
- **在途的請求。** 「更早的共享請求」可能仍在進行中（還沒寫入快取），此時 cached = 0 不一定是失效。`evicted_or_missed` 的範例可以用它的 `done` 時間對照。
- **開始與結束。** 即時與離線都以請求**開始**（begin，與軌跡的 `req` 事件同一時刻）為準：在佇列中就取消、從未開始的請求兩者都不計；開始後出錯的請求兩者都計。

### 怎麼讀 `restore_lost`

引擎已經把存檔載回 GPU（`restore restored`），請求開始時卻沒有用上（`cached` 為 0 或少於存檔）：載回的 checkpoint 在請求**等待准入**的時候被 KV 池的頁壓力逐出了。這次載回白做，請求改為重算（例如 84,721 token 的存檔被載回後，84,767 token 的請求仍整段重算，TTFT 數十秒）。

- 這不是還原路徑出錯，而是排程問題：請求等太久、KV 池太滿。`worker.py` 現在只在准入會放行請求時才開始背景載回（見 `docs/tiered-cache.md`「載回的時機」），所以這類請求應該大幅減少。
- 看狀態頁「還原決策」的「載回後遺失」列與「載回後遺失 N 次，共 X token 白載回」，或 `/metrics` 的 `q27:restore_lost_tokens_total`（白載回的 token 數）與 `q27:restore_decisions_total{outcome="restored_lost"}`（次數）。
- 離線：`trace_summary.py` 的「零命中分析」列出 `restore_lost` 的數量。

### 怎麼讀 `restore_declined`

`restore_declined` 是可以採取行動的一類：引擎已經找到符合的存檔（RAM 或 SSD），卻沒有載入它，所以這次請求從零開始預填。**先看它的還原結果**（`restore_tier restore`）：

- `ssd not_worth_loading`（`restore_pos` 與 `est_load_s`／`est_recompute_s` 見即時的 `recent` 項目）：引擎估計載入比重算慢。**先看狀態頁「還原決策」的估算頻寬與預填速度**：若估算的 SSD 頻寬偏低，或預填速度偏高，就會判定不值得。頻寬是實測值（有上下限），沒有實測時用預設值。
- `ram no_kv_room`、`ssd spill_room_refused`：KV 池或分層快取沒有空間。這表示容量不足，看 `docs/tiered-cache.md` 的容量設定。
- `skipped_busy`：引擎忙，這次不還原；通常是短暫的，大量出現時表示還原排隊太久。
- `chunk_missing`、`damaged`：存檔的區塊遺失或毀損，值得查 SSD 分層的檔案。
- `failed`、`timed_out`、`begin_refused`、`lookup_failed`：還原本身出錯，請看引擎紀錄。

離線：`trace_summary.py` 的「零命中分析」會列出 `restore_declined` 的數量與還原結果（tier outcome: 數量），並列出範例（agent、prompt tokens、與前次請求相隔秒數、還原結果）。即時的 `recent` 項目另有 `restore_pos`（符合的存檔涵蓋的 token 數）與 `est_load_s`、`est_recompute_s`（只有 `not_worth_loading` 有估算值，其他為 null）；估算的頻寬請看「還原決策」。

### 怎麼讀 `evicted_or_missed`

離線：`trace_summary.py` 的「零命中分析」列出每類的數量、占比（占零命中請求的比例）、prompt token 合計、prompt 長度中位數與前 5 個 agent。`evicted_or_missed` 另列：

- **還原結果**（`restore_tier restore`，即請求的 `req.restore_tier` 與 `req.restore`，見上面的軌跡欄位）。`none no_match`：分層快取（RAM、SSD）裡沒有那段前綴的條目，典型的淘汰；`none not_checked`：這個請求從未被檢查還原。`ram`／`ssd` 加結果：找到條目，結果說明之後怎麼了。（找到存檔卻沒載入的結果，`not_worth_loading`、`no_kv_room` 等，已歸入 `restore_declined`，見上面。）`skipped_busy` 以外的 `none` 結果同理。`restored`：還原成功，卻仍然 cached = 0（或少於存檔一個頁以上）：歸入 `restore_lost`（上面）。`sync_restored`：prefix_begin 自己同步載回且已用上。`failed`、`timed_out`、`damaged`、`chunk_missing`、`begin_refused`、`lookup_failed`：還原本身出錯。
- **前一請求超過 600 s 的筆數**：超過 600 s 多半是淘汰（容量或時間）。600 s 內就失效，比較像寫入或查找的問題，優先看。
- **範例**（最多 10 筆）：agent、prompt tokens、相隔秒數、還原結果。只有數字與 id，沒有提示詞文字。

即時：`GET /admin/zero_hits` 與狀態頁（`/ui`）的「零命中請求」區塊都以同一套分類計算。

### 即時視圖：端點、指標、狀態頁

引擎行程在請求開始（begin，與軌跡的 `req` 事件同一時刻）時，於 `start` 訊息的 `zh` 欄位送出：agent、開始時間、prompt 長度、cached、前兩個區塊的 hash（第 1 與第 16）、還原決策；prompt >= 4096 token 時另加完整的鏈式雜湊 `chain`（每區塊 8 位元組，最多 1024 區塊，約 8 KB），供下節的共用前綴使用。伺服器行程的 reader 依序收到這些訊息，在 `frontend/stats.py`（`zero_hit_start`）維護記憶體中的滾動狀態，所以比對順序與軌跡相同，且**與 `REQUEST_TRACE` 無關，預設開啟**；它只保存雜湊與數字，沒有提示詞。引擎在請求開始時對整個 prompt 算一次鏈式雜湊（約 0.8 ms／10 萬 token、2 ms／25 萬 token，見 `frontend/request_trace.py` 的 `chain_bytes`），在引擎行程完成，伺服器不接收 token id。即時視圖保留最近 512 個長請求的鏈，約 1.6 MB（每個約 3 KB）。

| 端點 | 說明 |
|---|---|
| `GET /admin/zero_hits[?since=<epoch 秒>]` | JSON：`window_s`（統計自伺服器啟動起的秒數）、`since_ts`、`threshold_tokens`（4096）、`totals`（每個原因的 `count` 與 `tokens`，累計）、`shared`（每個原因的 `median_shared_tokens` 與 `savable_tokens`，見下節）、`recent`（最近 200 筆零命中請求：`ts`、`agent`、`prompt_tokens`、`reason`、`gap_s`、`earlier_age_s`、`restore`、`restore_tier`、`shared_tokens`、`shared_with`、`shared_age_s`、`shared_tokens_pct`）、`agents_top`（零命中最多的 10 個 agent）。`?since=` 只保留 `ts` 大於它的 `recent`。沒有驗證，和 `/ui` 一樣。`REQUEST_TRACE_HTTP=0` 或 `ZERO_HIT_STATS=0` 時 404 |
| `/metrics` | `q27:zero_hit_requests_total{reason="…"}` 與 `q27:zero_hit_tokens_total{reason="…"}`，每個原因都列出（沒有就是 0），累計自伺服器啟動 |

狀態頁（`/ui`）的「零命中請求」區塊：每個原因的累計筆數與一行說明、最近 10 筆（時間、agent、prompt tokens、原因、還原結果、相隔秒數、共用前綴）；每 10 秒更新一次。`ZERO_HIT_STATS=0` 時隱藏。

### 共用前綴（shared_tokens）：分岔在哪個 token

每個零命中請求都記下它與「最像的前一個請求」共享的開頭長度，也就是內容開始不同的位置（分岔點）。比對的對象是：同一 agent 最近 8 個長請求，以及第一個區塊相同的最近 32 個請求。取共同前綴最長者；同樣長時取同一 agent，再取較近的。

| 欄位 | 說明 |
|---|---|
| `shared_tokens` | 最長共同前綴的 token 數，以 256 為單位向下取整（分岔點的位置）。0：候選中沒有任何一個與它的第一個區塊相同。`null`：沒有完整鏈（舊軌跡，或 prompt < 4096 的請求） |
| `shared_tokens_pct` | `shared_tokens / prompt_tokens`（這個請求的 prompt 中，有多大比例與前一個相同） |
| `shared_with` | `same_agent`（最像的是同一 agent 的請求）、`other_agent`（另一個 agent 的請求）、`none`（無共用） |
| `shared_age_s` | 那個前一個請求距今幾秒（以它開始的時間計） |

離線「零命中分析」的每類另有一行：`中位數` 是該類 `shared_tokens` 的中位數；`可省` 只在 `restore_declined` 與 `evicted_or_missed` 列出，是這些請求 `shared_tokens` 的合計，即在分岔處設一個 checkpoint 大概能省下的 token 數。範例也有「共用前綴 token」一欄。

怎麼讀：

- **共用小（例如幾百到幾千 token，或 0）**：提示詞在很早的地方就變了，分岔點就是那個 token 位置。去看 system prompt 或工具定義在該位置的內容：時間戳、隨機 id、工具的順序、動態插入的段落都是常見原因。若大量請求的分岔點都在同一位置，那裡就是可以固定的地方（對應 `diverged_early`）。
- **共用大，但 cached = 0（例如 117K 的請求共用 60K）**：快取沒有在那個深度留下可用的檢查點。在分岔點附近設一個 checkpoint，大約可省 `shared_tokens / prefill_tps` 秒（`prefill_tps` 見狀態頁的預填速度）。例：假設預填速度為每秒 7,500 token，60K 約 8 秒。`savable_tokens` 把這些加總，所以它是「若每個請求都有檢查點，可省的預填」的上限，不是保證。
- **共用為 0，或 `same_agent`／`other_agent` 的結果看起來不合理**：候選只限於最近的長請求（即時 512 個、離線 2048 個），更早的相同前綴看不到，所以 0 不一定是真的沒有共用。換 session id 的同一個 agent 也會被當成其他 agent。
- **上限**：共用深度最多 1024 區塊（262,144 token）。更長的 prompt 只比對前 262,144 token。

```
curl -s http://HOST:8080/admin/zero_hits | python -m json.tool
curl -s "http://HOST:8080/admin/zero_hits?since=1767225600"
curl -s http://HOST:8080/metrics | grep zero_hit
python tools/trace_summary.py trace-*.jsonl        # 「零命中分析」一節
```
