# 分層 KV 快取（VRAM → RAM → SSD）

長上下文的代理（agent）對話會佔用大量 KV 快取。GPU 上的 KV 池（`KV_POOL_TOKENS`，預設 `0` = VRAM 預算剩下的最大值，RTX 5090 預估約 60 萬 token 以上（實際大小以啟動 log 或監控頁為準））裝不下所有對話時，
引擎會把被逐出的 checkpoint 存到主機 RAM（以及，若開啟 SSD 層，SSD），而不是直接丟棄。之後同一段對話再來時，從較深的 checkpoint 還原，
不必重算整段前綴。

> **SSD 層預設開啟**（`SPILL_SSD_GIB=300`）。明確設成 `SPILL_SSD_GIB=0` 才會關閉：RAM 層滿時，被擠出的 checkpoint 直接丟棄，不寫入磁碟；`SPILL_DIR` 不會被寫入、讀取、掃描或刪除
> （伺服器把引擎的 `SPILL_DIR` 設成空字串，`TierPolicy` 沒有目錄）。
> 關閉的代價：引擎重新啟動後 RAM／VRAM 快取是冷的，因為沒有東西留在磁碟上。`settings.ini`、`.env` 等明確設過的值照舊有效（設過 `SPILL_SSD_GIB=0` 的人 SSD 層仍是關的）。
> 其他預設：`SPILL_FAIR_AGENTS=0`（不做「用量最大的 agent 先被逐出」這一步；設為 `1` 開啟）、`SPILL_SSD_WARM_ONLY=0`（不限制寫入 SSD 的 entry；`SPILL_PROBATION_GIB` 只在 `SPILL_SSD_WARM_ONLY=1` 時有作用）、`SPILL_UNUSED_TTL_S=0`（不因為沒被命中而丟棄）。
> **保留策略預設為 `CACHE_POLICY=smart`**（價值導向逐出，見下方「CACHE_POLICY=smart」）；`CACHE_POLICY=legacy` 回到舊規則（逐位元組與先前的預設相同）。smart 沒有依 agent、冷 agent、
> 只寫暖 agent、試用額度的步驟，所以在預設的 smart 下 `SPILL_FAIR_AGENTS`、`SPILL_COLD_FIRST`、`SPILL_COLD_AFTER_S`、`SPILL_SSD_WARM_ONLY`、`SPILL_PROBATION_GIB` 都被忽略（它們只在 `legacy` 下作用；
> `SPILL_UNUSED_TTL_S` 與 `SPILL_SSD_MIN_TOKENS` 照舊）。smart 之所以是預設，是因為它在**合成軌跡的模擬器**上表現最好（下方的表，`CACHE_HIT_WEIGHT=0`）；它**尚未**在真實軌跡或 GPU 測試套件上驗證。
> 請用 `tools/cache_sim.py` 在自己的軌跡上比較兩種策略；有疑慮就設 `CACHE_POLICY=legacy`。
> 說明見 [configuration.md](configuration.md#the-ssd-tier-on-by-default-how-to-turn-it-off)。

## 概要

流程如下：

1. **VRAM**：活躍的 KV 池。池滿時，最久未用的 checkpoint 被逐出。
2. **RAM**：引擎把被逐出的 checkpoint 存進主機 RAM（`SPILL_RAM_GIB`，預設 64 GiB），而不是丟棄。
3. **SSD**（預設開啟，`SPILL_SSD_GIB=300`；`SPILL_SSD_GIB=0` 關閉）：`frontend/tiercache.py` 在閒置時，把存在 RAM 超過 `SPILL_RAM_RETENTION_S`（預設 3600 秒）的項目寫到
   `SPILL_DIR`（預設 `/cache/kv`，即 Docker 具名磁碟區 `kvcache`）。`SPILL_SSD_GIB=0`（SSD 層關閉）時沒有這一步，也沒有停止時的寫出與啟動時的匯入；磁碟上既有的檔案不會被動到（也不會被刪除）。忙碌時則在超過兩倍保留時間後寫出。
   檔案分成「manifest ＋ 共用的 chunk 檔」（見下方「SSD 層去重」），共用同一段前綴的 entry 只存一份 chunk。
   同一個程式也會執行 SSD 容量上限（`SPILL_SSD_GIB`，以**實體**位元組計，每個 chunk 檔只算一次；從寫入最久的 entry 開始刪，
   優先刪除真的能釋放空間的 entry）。此上限一律執行，即使磁碟已被其他檔案佔滿。
   可用空間保留（`SPILL_SSD_MIN_FREE_GIB`）只在能靠刪除本層自己的檔案達成時才會追求。
   超過 `SPILL_TTL_DAYS` 天的檔案會被刪除，TTL 自寫入 SSD 起算（重用後會重新計時）。每 `SPILL_TICK_S` 秒執行一次。
4. **刪除**：超過 TTL 或超過容量上限的檔案被刪除。

請求到達時，`prefix_begin` 會找出對話前綴最深的命中點，並從 RAM 或 SSD 把該 checkpoint 還原回 VRAM。引擎端的 RAM
上限是最後一道防線，即使 `frontend/tiercache.py` 沒有執行，RAM 也不會無限制成長。

## 閒置時預先備份（VRAM 保留）

引擎完全閒置達 `VRAM_BACKUP_IDLE_S`（預設 60 秒）後，會把 VRAM 中尚未備份的 checkpoint **複製一份到 RAM，原本的
checkpoint 保留在 VRAM**（`engine.spill_backup_one`）。每次只複製一個（大型 checkpoint 約需 0.3–1 秒）；每複製完一個，
都會先檢查是否有新請求，有就先處理請求。只備份「下一批最可能被逐出」的 checkpoint（依 `evict_checkpoint` 的順序：已被同一對話更深的 checkpoint 涵蓋者免備份，其餘依最久未使用，取前 `VRAM_BACKUP_VICTIMS` 個，預設 8），且備份合計不超過 RAM 上限的一半，其餘空間留給真正被逐出的 checkpoint；RAM 超過上限時，備份最先被丟棄（它的 checkpoint 還在 VRAM，不會損失）。沒有可備份的項目後停止，直到下一次活動（請求進出、推理回合）才重新開始。停止時的寫出不受此限（備份全部）。

效果：

- 代理回來時，仍在 VRAM 的 checkpoint 立即命中，與沒有備份時相同。
- 負載上來需要逐出時，被逐出的 checkpoint 已有 RAM 副本，不必在請求等待中複製，逐出沒有複製停頓。
- 備份的 RAM 項目與其他項目相同：計入 `SPILL_RAM_GIB`，保留 `SPILL_RAM_RETENTION_S` 後寫入 SSD，並受 TTL 約束。
- 只在分層啟用（`SPILL_RAM_GIB` 大於 0）時運作。引擎若沒有 `spill_backup_one` 則不執行。`VRAM_BACKUP_IDLE_S=0` 關閉。

### 停止時的寫出（SPILL_FLUSH_ON_STOP_S）

引擎程序停止時（閒置卸載 `ENGINE_IDLE_UNLOAD_S`、重新啟動、或伺服器關閉），若 SSD 層開啟（`SPILL_SSD_GIB` > 0，且有 `SPILL_DIR`），會在
`SPILL_FLUSH_ON_STOP_S` 秒內完成：先備份剩餘的 VRAM checkpoint（最多用一半時間），再把 RAM 中的項目寫入 SSD。
沒有這一步，閒置卸載會連 VRAM 與 RAM 的快取一起丟失。SSD 層關閉（預設）時不寫出，所以閒置卸載、重新啟動後 RAM／VRAM 快取一律是冷的。

預算上限為 8 秒。`frontend/server.py` 在卸載或重新啟動時等待引擎程序結束 15 秒、關閉時等待 10 秒，之後會強制終止。
超過的設定值會被截為 8 秒（記錄於日誌）。若要更長的寫出時間，須先調高 `server.py` 的等待時間。

寫出一個項目前會先估計所需時間：`new_disk_bytes`（沒有時用 `ram_bytes`）除以寫入速度（以最近一次 ≥ 64 MiB 的寫出量測；尚未量測時保守地假設 1 GB/s）。
估計時間超過剩餘預算的項目不會開始寫（寫到一半被 `server.py` 強制終止的檔案會作廢，停止也會超時），較小的項目仍會嘗試；略過的項目計入回報的 `left`。

## 參數表

以下全部是 `compose.yaml` 中 `serve` 服務的環境變數，可在 `.env` 或 shell 中覆寫，於容器啟動時生效。

`SPILL_RAM_GIB`、`SPILL_RAM_RETENTION_S`、`SPILL_SSD_GIB`、`SPILL_SSD_MIN_FREE_GIB`、`SPILL_SSD_MIN_TOKENS`、`SPILL_TTL_DAYS`、`VRAM_BACKUP_IDLE_S`、
`SPILL_PINNED_GIB`、`SPILL_ASYNC_IO`、`SPILL_ASYNC_PROMOTE`、`SPILL_FAIR_AGENTS`、`SPILL_UNUSED_TTL_S`、`SPILL_COLD_AFTER_S`、`SPILL_COLD_FIRST`、`SPILL_SSD_WARM_ONLY`、`SPILL_PROBATION_GIB` 與 `SPILL_DIR` 也是啟動設定：可以在 /ui 的「啟動設定」
（**分層快取** 區段）和 Windows 托盤程式的設定視窗（**Tiered cache** 群組）直接修改，不必手動編輯 `settings.ini` 的 `[env]`。
引擎程序與 `TierPolicy` 在引擎載入時才讀取這些值，所以要重新啟動引擎才會生效（/ui 按 **重新啟動**，托盤按 **Apply**）。
環境變數與 `settings.ini` 的值仍是伺服器啟動時的初始值；在 /ui 改的值只持續到伺服器重新啟動，要永久保留請寫入變數
（頁面會列出要加入的行）。RAM 與 SSD 的大小沒有人為上限，由機器決定；`SPILL_TICK_S`、`SPILL_FLUSH_ON_STOP_S` 與
`SPILL_PINNED_SLAB_MIB` 仍只能用變數設定。

| 變數 | 預設 | 說明 |
| --- | --- | --- |
| `KV_POOL_TOKENS` | `0`（最大） | GPU 上的 KV 池大小（tokens）。`0`（預設）表示使用 VRAM 預算剩下的全部空間（RTX 5090、`MAX_SEQS=8`、DSpine 預估約 60 萬 token 以上（實際大小以啟動 log 或監控頁為準））；填數字（例如 `524288` = 512K）則固定大小，並覆蓋預設 |
| `MAX_SEQS` | `8` | 同時執行的請求數上限（引擎最大值）。7 個停放區各約 190 MiB，未使用時借給 KV 快取；`STATE_HOST_CACHE` 的 8 GiB 檢查點槽不變；`target_seqs` 預設等於它（每個請求變慢、總吞吐量上升，要較少請在 /ui 設定） |
| `SPILL_RAM_GIB` | `64` | 主機 RAM 中保存被逐出 checkpoint 的容量（GiB）。`0` 表示關閉分層 |
| `SPILL_DIR` | `/cache/kv` | checkpoint 寫入的目錄（容器內），對應具名磁碟區 `kvcache`；只在 `SPILL_SSD_GIB` > 0 時使用（`SPILL_SSD_GIB=0` 時引擎拿到空的 `SPILL_DIR`）。底下有 `entries/`（manifest）與 `chunks/`（共用的 chunk 檔） |
| `SPILL_RAM_RETENTION_S` | `3600` | checkpoint 在 RAM 中保留的秒數，之後才寫入 SSD（只在 SSD 層開啟時有作用） |
| `SPILL_SSD_GIB` | `300` | SSD 層容量上限（GiB），最舊的檔案先刪除；`SPILL_SSD_MIN_FREE_GIB`（10）仍保證磁碟留有可用空間，所以 300 是上限不是預留。**`0`：SSD 層關閉**，不寫入、不讀取、不刪除 `SPILL_DIR` 的任何檔案；RAM 層滿時直接丟棄，引擎重新啟動後沒有東西留下來 |
| `SPILL_SSD_MIN_FREE_GIB` | `10` | 磁碟可用空間目標。只在能靠刪除本層自己的檔案達成時才追求，不會刪除其他檔案（只在 SSD 層開啟時有作用） |
| `SPILL_SSD_MIN_TOKENS` | `32768` | 短於此 token 數的 checkpoint 不會寫入 SSD：超過 RAM 保留時間後直接從 RAM 丟棄。每個 checkpoint 都帶約 190 MiB 的遞迴狀態，與長度無關；短前綴重算只需約 0.2–0.4 秒，與讀回時間相近，寫入只會浪費 SSD 空間與寫入壽命。`0`：不設下限（舊行為）。已在磁碟上的檔案不受影響；`/metrics` 的 `ssd_skipped_short` 計算被丟棄的筆數。只在 SSD 層開啟時有作用 |
| `SPILL_TTL_DAYS` | `7` | 自寫入 SSD 起算（重用後會重新計時），超過此天數的檔案會被刪除（只在 SSD 層開啟時有作用） |
| `SPILL_FAIR_AGENTS` | `0` | `0`（預設）：整層直接用「被取代 → 從未重用 → 最久未用」的順序，沒有 agent 這一步。`1`：RAM 層或 SSD 層要騰出空間時，從**目前在該層用量最大的 agent** 挑逐出對象（共用 chunk 的位元組平分給引用它的各 agent），再依同一個順序；適合多個租戶共用同一個引擎、要避免某個 agent 擠掉其他 agent 的情況。在一位使用者的工作負載上，`0` 的 RAM 重用率約 30%，`1` 約 6%（`1` 先淘汰用量最大的 agent，而那正是最常被再用的），這是單一工作負載的早期數字，請在你的負載上比較。VRAM 仍是單純 LRU。見「保留策略」 |
| `SPILL_COLD_FIRST` | `1` | `1`：要騰出空間時，**冷 agent** 的 entry 比一切都先逐出（見「保留策略」步驟 0）。`0`：沒有這一步 |
| `SPILL_COLD_AFTER_S` | `600` | 某 agent 在該層沒有任何 entry 被命中過、且它在該層最新的 entry 已超過這麼多秒，就是冷的；剛建立的對話還不算冷 |
| `SPILL_UNUSED_TTL_S` | `0` | 設為正數時：entry 從建立（進 RAM）或寫入 SSD 起，這麼多秒都沒有被命中，就由 tick 從 RAM 與 SSD 丟棄，不管空間夠不夠（一次性 agent 不該佔著快取）。有命中過的 entry 照原規則；共用的短前綴（≤ 16,384 token）、閒置備份、還原中的 entry 不受影響。`0`（預設）：關閉，不會因為沒被命中而丟棄。計入計數器 `expired`（`q27:tier_expired`） |
| `SPILL_SSD_WARM_ONLY` | `0` | `1`：（只在 SSD 層開啟時有作用）RAM → SSD 時，從未命中、且其 agent 也沒有任何命中的 entry（「未證明」）不寫入：沒有明確 id 的 `auto:` agent 直接丟棄，有明確 id 的只能在試用額度內寫入。`0`（預設）：全部照常寫入。計入 `not_written`（`q27:tier_not_written`） |
| `SPILL_PROBATION_GIB` | `4` | （只在 SSD 層開啟且 `SPILL_SSD_WARM_ONLY=1` 時有作用）所有「未證明」entry 在 SSD 上合計最多佔用的容量（邏輯 GiB）；滿了先丟最舊的未證明 entry。warm agent 的 entry 不計入 |
| `CACHE_POLICY` | `smart` | 保留策略：`smart`（預設，價值導向；`CACHE_HIT_WEIGHT=0`；`CACHE_PREFILL_T0_US`、`CACHE_PREFILL_K_US`、`CACHE_SUPERSEDED_FACTOR`、`CACHE_JUNCTION_FACTOR`、`CACHE_HIT_WEIGHT`、`CACHE_MIN_RESIDENT_S` 為其常數；在合成軌跡的模擬器上最好，尚未在真實軌跡與 GPU 測試上驗證；smart 下 `SPILL_FAIR_AGENTS`、`SPILL_COLD_FIRST`、`SPILL_SSD_WARM_ONLY`、`SPILL_PROBATION_GIB` 不作用）或 `legacy`（舊規則，本表的 `SPILL_*` 規則）。見「CACHE_POLICY=smart」 |
| `SPILL_DEDUP` | `1` | `0` 關閉 RAM 層的 chunk 去重（每個 entry 各存完整 KV）。見「RAM 層去重」 |
| `SPILL_TICK_S` | `30` | 分層維護程序的執行間隔（秒） |
| `VRAM_BACKUP_VICTIMS` | `8` | 閒置備份只複製「下一批會被逐出」的前 N 個 checkpoint（`0`：全部）。只能用環境變數設定 |
| `VRAM_BACKUP_IDLE_S` | `60` | 引擎閒置多久後開始把 VRAM checkpoint 複製到 RAM（保留在 VRAM）。`0` 關閉，見上文 |
| `SPILL_FLUSH_ON_STOP_S` | `8` | 停止時備份與寫出的時間預算（秒），上限 8。`0` 關閉，見上文 |

`KV_DTYPE` 維持 `nvfp4`，每個請求的上限 `MAX_TOKENS` 維持 `262144`。

## 容量估算

- 每個 token 的 NVFP4 KV 約 18 KiB。
- 一個 256K tokens 的代理：KV 約 4.5 GiB + 狀態約 0.19 GiB，合計約 4.7 GiB。
- 32 GiB RAM 約可保存 6 個代理。
- 100 GiB SSD 約可保存 21 個代理（預設上限 300 GiB 約 63 個）。
- 預估約 60 萬 token 以上的 KV 池（預設，實際以啟動 log 或監控頁為準）約佔 10 GiB VRAM（512K 約 9 GiB；每 1 GiB 約 58K tokens）。

## RAM 層去重（預設開啟，`SPILL_DEDUP=0` 關閉）

4–8 個共用同一段長 system prompt／工具定義的代理，或同一段對話的多個 checkpoint，它們的 KV 開頭完全相同。RAM 層因此把 entry 的 KV
切成 **4096 token（64 頁）的 chunk**：整塊 chunk 依內容定址（key 串接：前一塊的 key 加上這一塊的 token id，起點含模型／KV 型別指紋，
128 位元；命中時再比對儲存的 token id，碰撞只會變成 miss，不會用到錯的 KV），相同內容只存一份，各 entry 以**參照計數**指到它；
不足一個 chunk 的尾端（含最後一個未滿的頁）與遞迴狀態仍是各 entry 自己的。chunk 一律依 token 數對齊（`pos / 4096`），所以含未滿頁的區塊不會被共用。

- **RAM 層與 SSD 層各自去重**。RAM 內以 chunk 共用；寫到 SSD 時同一批 chunk 寫成共用的 chunk 檔（見下一節）。從 SSD 還原的 entry
  在 RAM 中是「私有」的（整段線性串流，不去重）：它的 KV 隨即複製進 KV 池。還原（promote）時逐塊複製回 KV 池頁，最後放掉參照。
- **容量**。`SPILL_RAM_GIB` 管的是**實體**位元組（尾端＋狀態＋每個常駐 chunk 只算一次）；SSD 預算與檔案大小仍是各 entry 的**邏輯**大小
  （`spill_list` 的 `ram_bytes`、frontend 的 `ram_logical_bytes`）。超過上限時，先釋放沒人用的 chunk，再逐出「釋放最多記憶體」的 entry
  （釋放量相近時取最久未用者）；與別人共用 chunk 的 entry 釋放得少，所以被保留。
- **統計**。`spill_stats` 在原有欄位後追加 `logical_bytes`、`physical_bytes`、`chunks`、`chunk_hits`、`chunk_misses`、`dedup_saved_bytes`
  （舊引擎沒有這些鍵）。`/stats` 的 tiers 區塊有 `ram_logical_bytes`、`ram_physical_bytes`、`ram_dedup_ratio`（邏輯 ÷ 實體）、
  `ram_dedup_saved_bytes`、`ram_chunks`、`chunk_hits`、`chunk_misses`，/ui 的 RAM 層顯示邏輯大小與去重倍率；`ram_bytes` 即實體用量。
  Prometheus：`q27:tier_ram_logical_bytes` 等。
- 測試：`engine/tests/test_chunk_store.cc`（主機端，ASan／UBSan）與 `scripts/tiered_cache_test.py` 的情境 `h`（共用 6 個 chunk 前綴的
  4 段對話：實體 < 0.6 × 邏輯、`chunk_hits > 0`、還原後 token 與無快取參考完全相同）、`i`（同上，加 pinned 與 async I/O）。
  設計與不變量見 `engine/src/spill.cc` 開頭的 (H)–(L) 與 `engine/src/chunk_store.h`。

## SSD 層去重（chunk 檔 ＋ manifest）

RAM 層去重的同一批 4096 token chunk，寫到 SSD 時也只存一份。`SPILL_DIR` 的結構：

```
$SPILL_DIR/
  chunks/<32 位十六進位 key>-<16 位十六進位雜湊>.kvc    一個 chunk 的 KV，多個 entry 共用
  entries/<id>.q27m                                  一個 entry 的 manifest
```

- **chunk 檔**（`Q27CHK1`）：標頭（指紋、chunk key、父 chunk 的檔名、頁數、每頁位元組數、slice 數、token 數）、chunk 的 token id、KV 位元組
  （[slice][chunk 內頁]，與 RAM chunk 的排列相同）、結尾的 Hash64 校驗。檔名由內容推得，不用記憶體中的 uid（重啟後不穩定）：
  key 是 RAM 層的鏈式 key（含模型／KV 型別指紋與到這個 chunk 為止的所有 token），後半是「父檔名 ＋ 本 chunk token id」的獨立雜湊。
  相同前綴因此在不同 entry、不同行程、重啟前後都是同一個檔案。
- **manifest**（`Q27MAN1`）：標頭、全部 token id、chunk 檔名清單、遞迴狀態、尾端 KV（不足一個 chunk 的部分）、Hash64 校驗。
  `SPILL_DEDUP=0` 或不足 4096 token 的 entry 沒有 chunk，整段 KV 都在尾端（等於舊的整檔，只是換了格式）。
- **寫出順序（崩潰安全）**：先寫缺少的 chunk 檔（`.tmp` → fsync → rename），再 fsync `chunks/`，**最後**才寫 manifest（同樣 `.tmp` → fsync → rename →
  fsync `entries/`）。已存在的 chunk 檔會驗證（大小、標頭、token id、父檔名）才略過；對不上就不共用，該次寫出失敗（entry 被丟棄）。
  Windows 以 `_commit` 取代 fsync，沒有目錄 fsync（只能靠檔案本身的 flush）。
- **參照計數**：引擎維護磁碟上的 chunk 索引，一個 chunk 檔的計數＝列出它的 manifest 數。只有引擎刪檔：刪除／TTL／容量逐出／還原完成時，先刪 manifest，
  再讓其 chunk 檔計數減一，歸零才刪檔。還原中（busy）的 entry 仍持有參照，所以正在被讀的檔不會被刪。
- **啟動**：frontend 對 `entries/*.q27m` 逐一 `spill_import`（索引由 manifest 建立；chunk 檔不存在或大小不對的 manifest 被丟棄），
  全部匯入後呼叫 `spill_sweep` 刪除 `.tmp` 與沒有任何 manifest 參照的 chunk 檔（崩潰留下的）。引擎不會自己清掃（它不知道匯入何時結束）。
  frontend 不會列舉或刪除 `chunks/`，只管 `entries/`。
- **舊檔案**：舊版的 `SPILL_DIR/*.q27kv`（整檔格式）不再被讀取，第一次以新引擎啟動時會全部刪除，並記錄一行 log（它只是快取）。
  舊引擎（沒有 `q27_spill_disk_usage`）仍用舊的平面檔案配置，檔案不會被當成舊檔刪除。
- **降級到舊版引擎**：舊引擎不認得 `entries/` 與 `chunks/`：這兩個目錄裡的檔案不會被計入 SSD 容量、不會被 TTL 或容量逐出清理，也不會被刪除，
  會一直佔用磁碟。降級後請手動刪除 `SPILL_DIR/entries/` 與 `SPILL_DIR/chunks/`（它們只是快取）。
- **匯入失敗與已索引**：`spill_import` 回傳 0 才表示引擎明確拒絕（別的模型／KV 型別、損毀、缺 chunk 檔），frontend 才刪該 manifest；呼叫本身拋出例外時
  檔案保留。已經索引過的路徑回傳既有的 id（不是 0），所以重複呼叫 `start()` 不會刪掉正在使用的 manifest。
- **還原**：讀 manifest 與它列出的所有 chunk 檔到一個私有緩衝區（`DiskRead`，每次還原一條執行緒，只碰自己的緩衝區）；每個檔案驗證標頭、
  token id、大小與 Hash64。缺少或損毀的 chunk 檔會讓這次還原乾淨地失敗：entry（及其 manifest）被丟棄，該 chunk 檔從索引移除並刪除，
  之後的寫出會重新寫它。**I/O 錯誤不是損毀**：開檔失敗（檔案存在但被鎖，例如 Windows 防毒／索引程式）、`fread` 出錯（EIO）只讓這一次還原失敗，
  **不刪** chunk 檔、manifest 與 entry（chunk 0 幾乎被所有 manifest 共用，誤刪會讓整個 SSD 層失效）；同一個 entry 連續 3 次 I/O 失敗才丟棄它。
  只有「檔案不存在」、標頭／token id／Hash64 不符、截斷（讀到 EOF）才算損毀。刪檔失敗（Windows：另一個 `DiskRead` 開著該檔、沒有 `FILE_SHARE_DELETE`）
  時，檔案移到「待刪清單」：仍計入 `spill_disk_usage` 的實體位元組（第 5 個欄位 `pending_files` 為其數量），在下一次刪檔或 `spill_sweep` 時重試；frontend 在
  tick 發現 `pending_files > 0` 時會呼叫 `spill_sweep`。寫 chunk 檔最後的 rename 失敗時，若目標檔已存在且驗證相符（chunk 內容由名稱決定）則視為成功。
  尚未在 RAM 中的 chunk 不會先登記進 RAM 層（避免讀到一半的資料被別的 spill 找到）；也沒有重用 RAM 中已常駐的 chunk 來省略讀取。
- **容量與統計**。`SPILL_SSD_GIB`、`SPILL_SSD_MIN_FREE_GIB` 與 `make_room` 以實體位元組計（`q27_spill_disk_usage`：每個 chunk 檔一次 ＋ manifest）。
  要放入一個 entry 時，需要的空間是它「現在會寫出的位元組」（`spill_list_ex` 的 `new_disk_bytes`：manifest ＋ 還不在 SSD 的 chunk）；
  逐出 entry 釋放的是 `unique_disk_bytes`（它的 manifest ＋ 只有它參照的 chunk 檔）。每次逐出後重新讀清單，因為兄弟 entry 的 unique 與新 entry 的
  `new_disk_bytes` 都會變。大部分內容與別人共用的 entry 排在後面（釋放得少）；挑選逐出對象的邏輯集中在 `TierPolicy._pick_victim`。
  TTL 仍從 manifest 的寫入時間起算。`status()` 多了 `ssd_logical_bytes`、`ssd_physical_bytes`、`ssd_dedup_ratio`，`/stats` 的 tiers 區塊、/ui 的 SSD 層
  （邏輯大小與去重倍率）與 Prometheus（`q27:tier_ssd_logical_bytes`、`q27:tier_ssd_physical_bytes`）同步更新；`ssd_bytes` 現在是實體用量。
- 測試：`engine/tests/test_spill_files.cc`（格式往返、損毀／截斷偵測、崩潰殘留、參照計數，ASan／UBSan／TSan）、`engine/tests/test_spill_read.cc`
  （多檔案 `DiskRead`、共用 chunk 檔的並行讀取，TSan）、`frontend/tests/test_tiercache.py`（共用 chunk 的 make_room、unique 位元組、TTL、舊檔處理、舊引擎回退、狀態欄位）、
  `scripts/tiered_cache_test.py` 的情境 `j`（見下表）。不變量 (M)–(Q) 在 `engine/src/spill.cc` 開頭，檔案格式在 `engine/src/spill_files.h`。

## 加速選項（v0.3.2 起預設開啟）

目前每次 spill（逐出）與 promote（前綴命中時搬回）都是在運算 stream 上以一般（pageable）主機記憶體複製，複製完才繼續，
因此會暫停所有 GPU 工作與引擎執行緒，速度也只有 PCIe 的一半左右。三個選項可改善，**預設都關閉**，行為與先前審查過的版本完全相同；
請先在自己的 GPU 上通過 `scripts/tiered_cache_test.py`（輸出 token 必須與參考完全相同）再開啟。

| 變數 | 預設 | 說明 |
| --- | --- | --- |
| `SPILL_PINNED_GIB` | `8` | spill entry 可使用的 pinned（page-locked）主機記憶體上限（GiB）。0 表示關閉（v0.3.2 起預設 8） |
| `SPILL_ASYNC_IO` | `1` | `1`：KV 頁在專用的 I/O stream 上搬移，不再暫停運算 stream 與引擎執行緒 |
| `SPILL_READ_THREADS` | `4` | 讀取一個 SSD entry 的 chunk 檔所用的執行緒數（1–16；`1` 即逐一讀取，與舊版相同）。見「SSD 讀取速度與估計」 |
| `SPILL_ASYNC_PROMOTE` | `1` | `1`：命中已 spill 的 checkpoint 時，請求進入「載回快取」狀態，由引擎在背景載入，其他請求照常執行（delay hit） |
| `SPILL_PINNED_SLAB_MIB` | `1024` | 每次 pin 的區塊大小（MiB）：閒置時每輪只 pin 一個區塊，所以也是單次停頓的上限；一般不需調整 |

- **SPILL_PINNED_GIB**：pin 記憶體很慢（WSL2 上約每 GiB 0.45 秒，期間其他 CUDA 呼叫都要等），所以絕不在請求處理中進行：
  伺服器閒置時，前端每輪呼叫一次 `spill_grow_pinned`，每次 pin 一個區塊（slab），直到達到上限（與 state 快取的 `cache_grow` 相同）。
  **entry 可以分成多段（segment）**：每段位於單一區塊內、長度是 KV 頁大小的整數倍（所以沒有頁會跨段），一個 entry 可跨多個區塊，
  因此 128K–256K tokens 的大型 checkpoint（2–4.5 GiB）也能用 pinned 記憶體，不再受單一區塊大小限制。
  分配時先找能容納整個 entry 的連續空間（first-fit），找不到才依序取最大的空閒區段拼起來；
  **整個 entry 要嘛全部 pinned、要嘛全部一般記憶體**（pool 湊不齊就釋放已取的部分，改用一整塊一般記憶體，不會混用）。
  檔案格式不變（各段依序寫出就是同一條線性位元組流）。
  `/stats` 的 tiers 區塊有 `pinned_bytes`（已 pin 的總量）與 `pinned_used`（使用中）。
- **SPILL_ASYNC_IO**：複製改在獨立 stream 上進行，以事件（event）與運算 stream 在 GPU 端排序；CPU 只在需要讀寫
  entry 的主機記憶體時才等待（寫入 SSD、丟棄、備份完成）。需要 `SPILL_RAM_GIB` 大於 0。
  閒置備份仍會在該次呼叫結束前等它完成。**只有 entry 是 pinned 時，非同步才真的讓 CPU 不必等待**：
  對一般（pageable）記憶體的 `cudaMemcpyAsync` 在 CPU 端仍是同步的（驅動程式會先經由暫存區複製），
  所以單獨開 `SPILL_ASYNC_IO` 只改變 GPU 端的排序、CPU 仍會被卡住。**建議兩個選項一起開**（`SPILL_PINNED_GIB` 與 `SPILL_ASYNC_IO=1`）。

- **SPILL_ASYNC_PROMOTE（delay hit 排程，參考 Strata, OSDI'26：排程時不要為快取載入而停擺）**：原本的 promote 在 `prefix_begin`
  裡同步完成：RAM 的項目要等 H2D 複製，SSD 的項目還要在引擎執行緒上 `fread` 最多約 4.5 GiB，整個引擎停頓數秒。開啟後：
  1. 排程器在放行等待中的請求之前呼叫 `spill_match`（唯讀）找出比 KV 池自己的命中更深的 spill entry。
  2. 值得載入的話呼叫 `spill_restore_begin`：RAM 的項目立刻配好頁並把 H2D 排在 I/O stream 上（回傳 1）；
     只在 SSD 的項目由引擎執行緒配好緩衝區（可 pinned），再由一條背景執行緒**只做** `fread`（回傳 2；該執行緒不碰任何引擎狀態與 CUDA）。
  3. 請求進入 `restoring` 狀態（UI：「載回快取」，Slot 標題顯示「載回中 N」），**仍保留排隊順序，但被跳過**，後面的請求照常放行
     （這就是 delay hit：等的是快取，不是 GPU）。每個排程迴圈與解碼步驟之間都會 `spill_restore_poll`（不阻塞）：
     檔案讀完就接著配頁並排入 H2D；H2D 的 event 完成後，載入中的 checkpoint 才變成可見（`loading=false`），
     entry 才被釋放，請求再度可被放行，它的 `prefix_begin` 就命中這個 checkpoint。
  4. **載入中的 checkpoint 不可見也不可逐出**：不參與 `prefix_begin` 的查找、`spill_lookup`、重複檢查、閒置備份與
     `cache_stats` 的「可逐出頁數」（這些頁在載入完成前不能算作新請求的空間）；`reserve_area` 搬移 parking 區的頁之前，
     運算 stream 會先等它的 event。載入中的 entry 為 busy：不會被寫出、丟棄、TTL 刪除或再次 promote。
  4b. **載入完成後的 checkpoint 是 `held`（保留給等它的請求）**：`evict_checkpoint` 先逐出其他 checkpoint，其次才是最舊的 held，
     若只剩載入中的，則同步等待最舊那個載入完成（`cudaEventSynchronize`，少見的短暫停頓）再逐出，而不是回報 `KvFull`。
     `cache_stats` 與 `spill_room` 不把 held 的頁算作空間。解除 held 的時機：該請求的 `prefix_begin` 命中它、worker 呼叫
     `spill_release`（逾時、取消、結束、`begin` 之後），或只剩 held／載入中時的最舊者後備。**不設時間上限自動解除**：所有放棄等待的路徑
     都會呼叫 release，最舊 held 後備則限制了遺漏的損害。`spill_restore_poll` 回傳 `(id, ok)`，失敗只算在該 id 上。
     worker 在啟動載入前檢查 KV 池放得下（與 `kv_room` 同一套保留頁邏輯），放不下就不啟動；`KvFull` 時先 poll 一次載入並重試，才搶佔其他請求。
  5. 逾時（30 秒）、讀檔失敗、或載入完成時 KV 池已沒有空間，請求都不再等：照原本的路徑繼續（`prefix_begin` 的同步 promote 仍在，作為後備）。

  **載入還是重算（load-vs-recompute）。** 只有在 `估計載入時間 < 0.8 × 估計重算時間` 時才載入；否則放行請求讓 prefill 重算，
  並關閉這一次 `prefix_begin` 的同步 promote（否則引擎仍會照樣停頓去載入）。
  估計載入時間 ＝ entry 大小（KV＋state）÷ 載入速度 ＋ 0.05 秒；載入速度先用預設值（RAM pinned 40 GB/s、pageable 12 GB/s、SSD 3 GB/s），
  之後改用引擎自己計時的實測值：SSD 讀檔用 `ssd_read_*`，RAM 的 H2D 複製用 `h2d_*`（見下節「SSD 讀取速度與估計」；不再用牆鐘時間，
  因為排程器只在引擎步之間輪詢，牆鐘會偏低）。實測值以預設值的 0.25–4 倍為界，避免一次偏慢的量測讓之後都不載入。
  估計重算時間 ＝ 命中的 token 數 ÷ 實測的 prefill 速度（排程器每個 prefill chunk 量測；尚無量測時用 8000 tok/s，介於
  architecture.md 量到的 19K 11,295 tok/s 與 194K 5,875 tok/s 之間）。門檻都是 `frontend/worker.py` 開頭的常數
  （`RESTORE_MARGIN`、`RESTORE_TIMEOUT_S`、`RESTORE_BW_*`、`PREFILL_TPS_DEFAULT`）。
  `/stats` 的 tiers 區塊有 `restoring`（載入中）、`restored_async`、`restore_failed` 與實測的 `restore_gbps`。
  **沒有 `SPILL_ASYNC_IO=1` 時，複製本身仍是同步的**（SSD 的讀檔仍在背景，但 H2D 會停住運算 stream），建議三個選項一起開。

**Windows 共享 GPU 記憶體預算。** pinned 記憶體會計入 Windows 的「共享 GPU 記憶體」，上限約為主機 RAM 的一半。
引擎本身已經 pin 約 7 GiB（state 快取等），所以「約 7 GiB ＋ `SPILL_PINNED_GIB`」必須低於主機 RAM 的一半左右
（例如 64 GB 的機器約 32 GiB，`SPILL_PINNED_GIB` 不宜超過 20 左右）。pin 失敗不會讓引擎停止，只會記錄一行並改用一般記憶體。
**預算。** pinned pool 是 RAM 層預算的一部分，不是另外加上去的：放在 pinned 區段的 entry 照常計入 `SPILL_RAM_GIB` 上限（`spill_ram_`），
所以 `SPILL_PINNED_GIB` 會在啟動時夾在 `SPILL_RAM_GIB` 減去一個 checkpoint 的空間（至少 0.25 GiB）以下，並記錄一行。
整個 pinned pool 計入 `SPILL_RAM_GIB`（即使尚未使用，也是保留的主機記憶體，`spill_host_use`）；pinned 上限因此必須低於 RAM 上限；
因此實際主機用量約為「一般記憶體的 entry ＋ 整個 pinned pool」，pool 滿了才會有 entry 退回一般記憶體，通常不會超出 `SPILL_RAM_GIB` 很多。
兩者都受 WSL VM 的 `memory=` 限制。`spill_stats` 的 `pin_hits` / `pin_misses` 可看到有多少 entry 用到 pinned 記憶體
（`pin_misses`：pool 尚未長大、已滿或太碎，放不下整個 entry）。

比較開啟前後（每個引數是一組以空白分隔的 NAME=VALUE，每組各跑一次）：

```
docker compose --profile dev run --rm -v qwen3-27b-5090_kvcache:/cache/kv dev \
    python scripts/tiered_cache_bench.py --spill-dir /cache/kv/bench \
    --compare "SPILL_PINNED_GIB=0 SPILL_ASYNC_IO=0" "SPILL_PINNED_GIB=8 SPILL_ASYNC_IO=1" \
    "SPILL_PINNED_GIB=8 SPILL_PINNED_SLAB_MIB=256 SPILL_ASYNC_IO=1"
```

## 代理識別（X-Agent-Id）

為了之後能依代理（agent）公平地逐出分層快取，伺服器會標記每個請求屬於哪個代理：

- 標頭 `X-Agent-Id: <id>`（優先），或 OpenAI 請求本文的 `"user": "<id>"`；兩者都有時以標頭為準。
- id 最長 128 字元，允許 `A-Za-z0-9._/-`；其他字元換成 `_` 並截斷；空字串視為未提供。
- 公平性的代理 = 第一個 `/` 之前的部分（`manager/task-123` 與 `manager/probe` 都是 `manager`）；完整 id 也會保留。
- 未提供時，由 worker 以提示詞開頭（系統提示詞加第一則使用者訊息）的雜湊產生 `auto:<8 位十六進位>`。限制：開頭相同的代理會共用同一個身分。

引擎端標記：worker 在每次 `prefix_begin` 前呼叫 `set_owner(agent.owner_id(agent))`（`owner_id` 是 agent 名稱的 blake2b 取 63 位元，穩定且不為 0；0 代表未知），
該序列存下的 checkpoint（含被停放、還原後再存的）、由它溢出的 RAM entry、SSD manifest 與還原回來的 checkpoint 都帶著這個 owner。因為是名稱的雜湊，重啟後不需要
對照表，SSD 上舊 entry 的 owner 仍然是同一個 agent。（`Scheduler.agent_of_ids` / `note_checkpoints` 是較早的指紋方案，保留但保留策略不使用：`spill_list` 沒有
token id，指紋字典有上限、重啟即空。）統計頁的「Agents」表有 RAM／SSD 位元組與筆數；不屬於任何已知 agent 的 owner（未知，或前一次執行的 agent）合併顯示為 `unknown`。

## 影片輸入

伺服器接受影片（OpenAI 風格的 `video_url`，與 vLLM 相同）。影片在引擎內由 GPU 的 NVDEC 解碼，抽出的畫面縮放後交給視覺塔；每兩張畫面是語言模型眼中的一張「圖」，前面帶著它的時間（文字 `<12.5 seconds>`）。設定的完整說明見 `docs/configuration.md` 的「Long videos」，給用戶端開發者的版本見 `docs/agent-client-guide.md`。

### 格式與限制

- 容器：MP4／MOV（含 fragmented）、Matroska／WebM；編碼：H.264、HEVC、AV1、VP9（8 或 10 位元，4:2:0；H.264 與 HEVC 也支援 4:2:2，HEVC 4:4:4）。手機影片的旋轉資訊會套用。
- 一支影片最大 **256 MB**（解碼 base64 後的位元組數）；圖片 32 MB。超過回 HTTP 400（`video larger than 256 MiB`）。
- 來源是 `data:video/mp4;base64,...` 資料 URL 或 `http(s)` URL（伺服器自己下載，逾時 120 秒）。其他 URL 回 HTTP 400。
- 一個請求中所有圖片與影片的 token 合計超過 `IMAGE_TOKENS`（預設 131,072）回 HTTP 400（`the images and videos take N tokens, more than IMAGE_TOKENS`）。影片加文字還必須放得進上下文（`MAX_TOKENS`）。
- 引擎以 `VISION=off` 啟動時，帶圖片或影片的請求回 HTTP 400。
- 原生 Windows：影片用 NVIDIA 驅動程式的 `nvcuvid.dll` 解碼，需要安裝驅動程式（見 `docs/deploy-windows.md` 第 8 節）。

### 怎麼送

`POST /v1/chat/completions`，`content` 陣列放 `video_url` 部分與文字：

```json
{
  "model": "qwen3.8-27b",
  "messages": [
    {"role": "user", "content": [
      {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAIGZ0eXBpc29t..."}},
      {"type": "text", "text": "請依時間順序說明影片裡發生了什麼。"}
    ]}
  ],
  "mm_processor_kwargs": {"fps": 1, "max_frames": 600},
  "max_tokens": 512
}
```

`mm_processor_kwargs`（可省略；也適用於 `/v1/responses`）：

| 鍵 | 值 | 意義 |
| --- | --- | --- |
| `fps` | 大於 0、至多 60 的數字（預設 2） | 每秒取幾張畫面 |
| `num_frames` | 整數，1 到 `VIDEO_MAX_FRAMES` | 直接指定張數（與 `fps` 互斥） |
| `min_frames`、`max_frames` | 整數，1 到 `VIDEO_MAX_FRAMES` | `fps` 算出的張數的下限與上限 |
| `size.longest_edge` | 正整數 | 這支影片所有畫面合計的像素上限，每 token 2,048 像素（`VIDEO_MAX_TOKENS` 乘 2,048 即預設值） |

畫面張數會進位到偶數；不認得的鍵會被忽略；壞值回 HTTP 400。每個請求的 `size.longest_edge` 只改變畫面大小，總 token 數仍受 `IMAGE_TOKENS` 限制。`/v1/messages`（Anthropic 格式）沒有這個欄位，只用預設值。

### 長度怎麼換成 token

預設 `VIDEO_MAX_TOKENS`＝T＝131,072、`VIDEO_MAX_FRAMES`＝F＝2,048（檢查點自己的是 12,288 與 768）。n 是取出的畫面張數（時長 × fps，限制在 4 到 F 之間，進位成偶數）；每兩張畫面（一對）最多 768 token。

| 區間 | 條件 | 每對的 token | 影片總 token | 預設（fps 2） | 檢查點自己的值（fps 2） |
| --- | --- | --- | --- | --- | --- |
| A：每對上限 | n ≤ 2T / 768 | 影片本身大小，至多 768（16:9 的 1080p、4K 為 720：1152×640） | 對數 × 每對，隨長度增加，小於 T | n ≤ 341，約 170 秒以內 | n ≤ 32，約 16 秒以內 |
| B：總 token 上限 | 2T / 768 < n < F | 約 2T / n：影片越長畫面越小 | 約 T | 170 秒到約 17 分鐘 | 16 秒到約 6.4 分鐘 |
| C：張數上限 | 時長 × fps ≥ F | 約 2T / F | 約 T | 約 17 分鐘以上：時間間隔變粗 | 約 6.4 分鐘以上 |

幾個例子（1080p 或 4K 的 16:9）：

| 影片 | 預設（T 131,072、F 2,048） | 檢查點自己的值（T 12,288、F 768） |
| --- | --- | --- |
| 10 秒，2 fps | 10 對 × 720 ＝ 7,200（A） | 同左 |
| 60 秒，2 fps | 60 × 720 ＝ 43,200（A） | 60 × 190（608×320）＝ 11,400（B） |
| 10 分鐘，1 fps | 300 × 405（864×480）＝ 121,500（B） | 300 × 32（256×128）＝ 9,600（B） |
| 10 分鐘，2 fps | 600 × 209（608×352）＝ 125,400（B），每 1.0 秒一對 | 384 × 28（224×128）＝ 10,752（C），每 1.6 秒一對 |
| 1 小時，2 fps | 1,024 × 120（480×256）＝ 122,880（C），每 3.5 秒一對 | 384 × 28 ＝ 10,752（C），每 9.4 秒一對 |

另外每一對還有 8 到 11 個文字 token（時間與開始／結束標記）。短於約 2.8 分鐘的影片兩種設定完全一樣。

### 記憶體

- **IMAGE_TOKENS 的嵌入表**：每 token 10 KiB 的 pinned 主機記憶體，引擎啟動時配置：131,072 時 1.25 GiB。
- **編碼時的縮圖畫面**：每 token 6 KiB 的一般主機記憶體，只在編碼那支影片時佔用：131,072 時約 0.75 GiB。
- **NVDEC 的暫存**：解碼時向 KV 池借用（`kv_lend`），數十到數百 MiB（解析度與編碼而定），解完歸還；借不到時才佔用預算之外的 VRAM。
- **KV**：和文字一樣，每 token 18 KiB（NVFP4 KV）。43,200 token 的影片約 0.77 GiB；T＝131,072 的影片約 2.3 GiB。存成快取 entry 還要加每筆約 190 MiB 的遞迴狀態。
- **原生 Windows**：pinned 記憶體計入 GPU 共用記憶體（約為 RAM 的一半）。`STATE_HOST_CACHE`（8 GiB）、`SPILL_PINNED_GIB`、視覺塔（`VISION=host`，0.86 GiB）與嵌入表（1.25 GiB）加起來要留在其中。RAM 在 32 GiB 以下時把 `VIDEO_MAX_TOKENS` 改成 32768（嵌入表 0.31 GiB）；`tools/recommend_config.py` 會這樣建議，並把影片緩衝從 RAM 層可用量中扣除。

### 快取行為

- 影片的每一對畫面在提示詞裡的 id 由「影片位元組的 sha256、取樣計畫（格點、大小、第幾對、來源畫面）」決定（`reference/qwen27b/image_tokens.py`），所以**同一支影片、同一個取樣計畫，得到同樣的 id**；不同的影片、不同的 fps／`max_frames`，id 不同，不會誤命中。這些 id 走和圖片相同的前綴快取與 chunk 鍵鏈（`kVocab` 以上的 id），所以影片的 KV 與一般文字一樣溢出到 RAM、SSD 並還原。
- **同一支影片再問一次便宜**：落在已快取前綴內的對，不會再解碼、不會再過視覺塔、也不會再 prefill。多回合對話（把上一回合的回覆原樣帶回，見 `docs/agent-client-guide.md`）整支影片都在快取內，只算新的文字。同一支影片換一個問題：最後一則使用者訊息裡最後一段圖片或影片的結尾（含收尾的 `<|vision_end|>`）有自己的檢查點（`Scheduler.checkpoints`，與其他檢查點一樣向下對齊 64 token），所以第二個問題從影片結尾續起，不再解碼、編碼或 prefill 影片的任何一對（對齊造成的最多 63 個 token，可能讓最後一對在續起點之後，只重算那一對）；只有問題文字重新 prefill。條件：影片與問題在同一則最後的使用者訊息、影片在問題之前；影片在較早的訊息裡時，由多回合對話的回合結尾檢查點涵蓋。這個檢查點與其他位置保持 64 token 以上的間隔（太近則不加；與生成提示起點同一個 64 區塊附近時取代它），多個媒體部分只取最後一個的結尾。每個檢查點約佔一筆 190 MiB 的狀態槽，所以一個影片提示詞只多一個。
- 例子：一支 4K 60 秒的影片（預設 2 fps，60 對 × 720 ＝ 43,200 token）。第一次要完整解碼、編碼 60 對並 prefill 約 43.8K token；存下的 entry 約 0.95 GiB，超過 `SPILL_SSD_MIN_TOKENS`（32,768），閒置 `SPILL_RAM_RETENTION_S` 後會寫到 SSD。之後同一個對話（或同一支影片）再來，從 VRAM、RAM 或 SSD 還原該 entry，不需重算那 43K token。
- 取樣計畫不同的同一支影片（例如把 `fps` 從 2 改成 1）是另一份 id，不共用。要讓不同請求共用快取，請固定影片位元組與 `mm_processor_kwargs`。
- 保留策略與公平性不為影片特別處理：entry 屬於送出請求的代理（`X-Agent-Id`），與文字相同。
- `spill_fingerprint`（快取檔案的身分）不含 `VIDEO_MAX_*`、`IMAGE_MAX_PIXELS`、fps：它們都已經反映在 id 裡（格點、大小、取樣計畫）。視覺塔的數值不在 id 裡，所以 `VISION=fp8`（權重 E4M3，嵌入誤差約為 `bf16` 的 3 倍）會讓指紋不同；`host` 與 `bf16` 逐位元相同，指紋不變（既有的快取檔照常使用）。
- 單一請求放不進整個 KV 池（提示詞加輸出預留超過池）時，直接回 HTTP 400，訊息列出需要與池的 token 數與影片佔了多少；其他請求佔住池而暫時放不下時會排隊，統計頁的請求列顯示「waits for: KV room」。

### 建議

- 預設下，約 17 分鐘（fps 2；fps 1 為約 34 分鐘）以內的影片時間間隔不變，只是超過約 170 秒（fps 2）後畫面逐漸變小（B）；再長時間間隔變粗（C）。**超過 10 分鐘的影片請先剪成段落，或調低 `fps`**（例如 `"mm_processor_kwargs": {"fps": 0.5}`），否則 prefill 與記憶體都以十萬 token 計。
- 一支 T 這麼大的影片，prefill 時間與同樣長度的長文字提示詞相同（未針對影片實測）；影片只在第一次付出這個成本。
- 模型在比檢查點預設（768 張、12,288 token）多得多的畫面與 token 上的答題品質，是模型的事，不是引擎的：請用自己的影片比較。
- 要少用記憶體：調低 `VIDEO_MAX_TOKENS`（也同時降低 `IMAGE_TOKENS`）。

## 保留策略（價值導向逐出）

（本節是 `CACHE_POLICY=legacy`，即舊規則，現在要設 `CACHE_POLICY=legacy` 才會使用；預設是下一節的 `CACHE_POLICY=smart`，其中 `SPILL_FAIR_AGENTS`、`SPILL_COLD_FIRST`、`SPILL_SSD_WARM_ONLY`、`SPILL_PROBATION_GIB` 等本節的步驟都不作用。）

實測（v0.3.1，無去重）：RAM 層 64 GiB 全滿、175 筆；SSD 200 GiB 全滿、624 筆（平均約 320 MB，一半是約 150–190 MiB 的遞迴狀態）；962 筆溢出到 RAM、只有
45 筆被還原（< 5%）。快取留住的大多是不會再用的 entry。因此 RAM 與 SSD 兩層用**同一條**逐出規則（實作：`engine/src/retention.h`、`chunk_store.h` 的
`pick_victim` 給引擎的 RAM 層；`frontend/tiercache.py` 的 `_pick_victim` 給 SSD 層，兩者互相對照測試）。victim 是下列順序的最小值：

0. **冷 agent 先**（`SPILL_COLD_FIRST=1`，預設）：agent 在某一層是**冷**的，當且僅當它在該層**沒有任何 entry 的 hits > 0**，且它在該層**最新**的 entry 已超過
   `SPILL_COLD_AFTER_S`（預設 600 秒；剛建立的對話還不算冷；未知 agent 0 不是 agent，永遠不冷）。只要候選裡有冷 agent 的 entry，victim 就只從它們選；
   多個冷 agent 時由下一步挑**用量最多的**（同量 id 小的先；沒有時間排序，因為引擎與 Python 的時鐘不同）。再依步驟 2–4 選 entry。
   「在該層」是看整層（包含還原中的 entry）而不只是候選。
1. **用量最大的 agent**（只在 `SPILL_FAIR_AGENTS=1` 時執行，預設為 `0`：略過這一步，整層直接依步驟 2–4：一位使用者的工作負載上實測 RAM 重用率 `0` 約 30%、`1` 約 6%，早期數字；若有步驟 0 則只在冷 agent 之間）：該層裡 agent 的位元組 = 它自己 entry 的 tail／狀態／manifest，加上共用 chunk 的位元組除以「引用該 chunk 的
   不同 agent 數」。完全彈性，沒有保證的最小份額；未知 agent 自成一桶（`unknown`）。同量時 id 小的先。
2. 在該 agent 內，**被取代（superseded）**的 entry 先走。
3. **從未重用（hits = 0）**先於重用過的。`hits` = 該 entry（或它由來的 VRAM checkpoint）被還原或被 `prefix_begin` 選為命中的次數；隨 entry 在 VRAM／RAM／SSD 間移動，
   並存在 SSD manifest 裡。
4. 最後才是舊規則：釋放記憶體最多者，且在最佳值 2 倍範圍內取最久未用（SSD：unique 位元組太少的排後面，其餘最舊寫入先）。

引擎的 RAM 層仍分兩類：閒置備份（VRAM 還有原件）永遠先於唯一副本，上面的順序在各類內套用。

**一次性 agent 的三條規則**（A、C 預設關閉，B 預設開啟；沒有再回來的 agent id，含沒有 `X-Agent-Id`、每次得到新 `auto:xxxxxxxx` 的請求；它們不該佔著 RAM／SSD）：

- **A. 從未命中的存活期限**（`SPILL_UNUSED_TTL_S`，預設 `0`：關閉；設成正數才啟用）：entry 從進 RAM（frontend 第一次在 tick 看到它的時間）或寫入 SSD（檔案時間）起，這麼久都沒有命中（hits = 0），
  就由 tick 從 RAM 與 SSD 丟棄，不管空間夠不夠；計入計數器 `expired`。hits > 0 的 entry 照既有規則（`SPILL_TTL_DAYS` 等）。**不會丟**：共用的短前綴（≤ 16384 token，與「被取代」同一個豁免）、
  閒置備份（VRAM 還有原件）、還原中的 entry、以及引擎沒有回報 `hits` 的 entry（舊引擎）。若設的值小於 `SPILL_RAM_RETENTION_S`（預設 3600），從未命中的 entry 在 RAM 就會過期，通常到不了 SSD 寫入。
- **B. 冷 agent 先逐出**：上面的步驟 0。RAM 層由引擎判斷（`Spilled::born` = entry 進 RAM 的時間；`retention.h` 的 `cold_agents`），SSD 層由 frontend 判斷（寫入時間）；
  各層只由一邊決定，所以兩邊時鐘不同也不會互相矛盾。
- **C. 沒證明價值的 agent 不佔 SSD**（`SPILL_SSD_WARM_ONLY=1`；預設 `0`：關閉，所有 entry 照常寫入 SSD）：「未證明」= entry 沒有命中，且其 agent 在引擎回報的**任何** entry 都沒有命中（agent 0 與 ≤ 16384 token 的共用前綴除外）。
  未證明的 entry 要從 RAM 寫入 SSD 時：沒有明確 id 的 `auto:` agent 直接丟棄（`not_written`）；有明確 id 的 agent 可以寫，但所有未證明 entry 合計最多佔 `SPILL_PROBATION_GIB`（預設 4 GiB，邏輯大小）的 SSD，
  滿了就先丟最舊的未證明 entry（也計入 `not_written`）。agent 一旦有命中就是 warm，它的 entry 走一般規則、不計入額度。`flush()`（停止時寫出）套用同一個閘門；每次 tick 也會清掉因其他路徑
  （引擎在 RAM 吃緊時自己寫出）而進了 SSD 的未證明 entry。`SPILL_SSD_WARM_ONLY=0`（預設）：全部照常寫入（額度不使用）。

**取捨**（只在開啟規則 A、C 時）：全新 agent id 的第一段對話，在該 agent 有第一次命中之前，不會（`auto:`）或只在 4 GiB 試用額度內（有 id）留在 SSD；而且未證明的 entry 仍受規則 A 約束，所以一個新 agent 若隔了比
`SPILL_UNUSED_TTL_S` 更久才回來，會重算一次（那一次的命中之後它就是 warm 了）。`auto:` agent 是否為 `auto:` 由 worker 告知 TierPolicy（owner id 是雜湊，無法反推），重啟後這份記憶消失：重啟後它們被當成有 id 的 agent（走試用額度，不會立刻被丟）。
**已知限制**：hits 不會衰減，所以只要有過一次命中，agent 就永遠 warm／不冷；agent 的有命中 entry 若已被還原到 VRAM（離開該層）或被逐出，其餘留在該層的 never-hit entry 會讓 agent 在該層看起來是冷的（以「該層」為準，這是設計）。

**被取代**：entry 的 token 是另一個 entry（RAM、SSD 或 VRAM 池中的 checkpoint）的嚴格前綴、較深者可以代替它（草稿環形緩衝有效性涵蓋）、長度 > 16384
（`kKeepShort`；更短的是新對話共用的系統提示詞）、**不是分岔點**（所有延伸它的 entry 都在最深者那條鏈上）、也**不是共用前綴**（它與延伸它的 entry 屬於 ≥ 2 個 agent）。
被取代的 entry **不寫入 SSD**：RAM 保留時間到時直接丟棄（`ssd_skipped_superseded`），停止時的 flush 也略過；在 RAM 與 SSD 都最先被逐出。
這與既有的 `spill_subsumed`（深的 checkpoint 溢出時刪掉淺的）與 `ckpt_covered`（VRAM）同一套 `covers()` 邏輯，差別是這裡補上分岔點與跨 agent 的保護。
（既有的 `spill_subsumed` 仍不看分岔點，未更動：它會在較深的 checkpoint 溢出時刪掉淺的，包括分岔點；這個行為只有 GPU 實測才能放心調整。）

**hits 的傳遞**：`prefix_begin` 選中的 checkpoint 命中數 +1，序列（`seq_hits_`，停放時存在 `SeqState`）把它帶給之後存下的更深 checkpoint（worker 每回合結尾都會存一個），
所以持續被使用的對話最深處不會被當成「從未重用」；命中長度 ≤ 16384 token（`kKeepShort`，各對話共用的系統提示詞）時**不**傳遞，否則每個以熱門系統提示詞開頭的新對話都會繼承它的次數。
注意：超過 16384 token 的繼承使延續中的對話在「重用／從未重用」統計（`*_reused_*`／`*_never_*`）中也算「重用過」，即使該 entry 本身從未被還原；`hits` 用於排序，統計上的「還原」請看引擎的 `restored` 計數器（不另存每個 entry 的還原次數，因為會改動 SSD manifest 格式）。
被取代／淘汰的淺 checkpoint 的 hits 隨之消失（只有最深者代表這段對話）。`superseded_flags` 用每 256 token 一塊的串接雜湊（每個 entry 只算一次並快取）比對前綴，
約 740 筆（30–100K token）在 -O2 下約 1.5 ms；一次性的雜湊約 0.2 ms／entry。

**superseded_durable（停止時的保護）**：`spill_meta` 每個 entry 多一欄 `superseded_durable`：與 `superseded` 相同，但「取代它的更深 entry」必須已在 SSD（有 manifest）；VRAM 池中的 checkpoint 與只在 RAM 的 entry 不算。`superseded` 只決定逐出**順序**；是否「直接丟棄而不寫入」（frontend 的 RAM→SSD 保留期、停止時的 `flush()`、引擎的 `spill_enforce_ram`）一律看 `superseded_durable`，所以停止時就算更深的那筆沒來得及寫，淺的也不會被略過而讓整段對話消失。`flush()` 另外在同一組內先寫較深的 entry。快取鍵為 `ret_gen_`（每次 entry／checkpoint 增減、owner／hits／manifest 寫入時遞增）。另外：RAM 不足（OOM）造成的讀檔失敗不計入 `io_fails`；成功讀取會把 `io_fails` 歸零（「連續 3 次」）。

**資料流**：`Checkpoint`／`Spilled` 增加 `owner`、`hits`、`last_hit`。SSD manifest 升為版本 2：標頭後多 16 位元組（owner、hits），舊的版本 1 manifest 仍可讀取與還原
（owner 0、hits 0）；新版寫出的 manifest 舊引擎讀不了（降級時會被當成「不是這個模型的檔案」而刪除）。引擎提供 `spill_meta`（每個 entry 的 owner／hits／superseded）、
`spill_agents`（每個 agent 在兩層的位元組與筆數）與 `set_owner`；沒有這些呼叫的舊引擎會讓 frontend 用預設值（owner 0、無 hits、無被取代），順序退回「最舊寫入先」。
**RAM → SSD**：超過保留時間的 entry 先寫「重用過」的，再依年齡；被取代者丟棄。

**狀態／UI**：`/stats` 的 tiers 區塊每層有重用過／從未重用／被取代的筆數與位元組（`ram_reused_*`、`ram_never_*`、`ram_superseded_*`、`disk_*`），重用率
`ram_reuse_rate` = 從 RAM 還原／溢出數、`ssd_reuse_rate` = 從 SSD 還原／寫出數（引擎計數器 `restored_ram`、`restored_disk`）；`agents` 區塊的 `ram_bytes`、`ssd_bytes`
（及 `ram_entries`、`ssd_entries`）有值，/ui 的 Agents 表與分層快取面板顯示。

## CACHE_POLICY=smart（價值導向保留，預設）

`CACHE_POLICY=smart` 是預設（`CACHE_HIT_WEIGHT=0`，其他常數見下表）。`CACHE_POLICY=legacy` 時，上一節的規則完全不變（引擎與 frontend 的 legacy 程式路徑一行都沒有改動行為）。伺服器的每條啟動路徑（`launch.py` 的設定 → 引擎環境變數、`worker.py`／`tiercache.from_env`、`compose.yaml`、`settings.ini` 經 `start_package.py`／托盤）都明確傳 `CACHE_POLICY`，引擎自己的 C++ 預設仍是 legacy，所以不會讀到不一致的值；`settings.ini` 或環境裡明確設的 `CACHE_POLICY=legacy` 永遠優先。smart 使用一條以「還原能省下多少 prefill 秒數」為準的
GreedyDual 順序（綜合 SGLang 的 StateCost、Marconi 的效用與 vLLM／TRT-LLM 的「尾端先」），套用在 **RAM 層**（引擎 `spill_enforce_ram`）、**SSD 層**（`frontend/tiercache.py`）與
**VRAM 檢查點的淘汰**（`Model::evict_checkpoint`）。在引擎啟動時讀取（與 `SPILL_FAIR_AGENTS` 一樣，`capi.cc`），frontend 的 `TierPolicy.from_env` 也讀同一個變數。
其他值（例如 `lru`）：引擎啟動失敗、frontend 拋 `ValueError`（設定錯誤要看得到）；設定頁與 `launch.py` 只接受 `legacy`／`smart`。

**演算法**（`engine/src/retention.h` 的 `smart_pick`、`GdTier`、`chain_info`；`frontend/cache_policy.py` 是同一份的 Python 版，`frontend/tests/test_cache_policy.py` 用 g++ 編出
`engine/tests/smart_policy_cli.cc`，在隨機輸入上比對兩邊挑出的 victim 與鏈結資訊）：

- **鏈**：沿用既有的 256 token 串接雜湊（`block_hashes`）。e 的 **parent** = 所有看得到的 entry（VRAM 池 + RAM + SSD；VRAM 的淘汰只看池內）中，token 是 e 的嚴格前綴、且最深的那個；沒有則深度 0。
  **葉**（leaf）= 在**同一層**裡沒有更深的同鏈 entry。**junction** = 分岔點（延伸它的 entry 不都在最深者那條鏈上）或延伸它的 entry 屬於別的 agent（≥ 2 個 agent 共用）。
- **gain(e)** = 還原 e 而不是 parent 省下的 prefill 秒數：T(a, b) = t0·(b − a) + (k/2000)·(b² − a²) 微秒，a = parent 深度、b = e 的深度。
- **value(e)** = gain / GiB(e) × (1 + `CACHE_HIT_WEIGHT`·hits) × (`CACHE_JUNCTION_FACTOR` 若為 junction) × (`CACHE_SUPERSEDED_FACTOR` 若被取代)。
  GiB(e) = 該層淘汰 e 實際釋放的位元組：RAM 為 `spill_freed`（tail + 狀態 + 只有它引用的 chunk）；SSD 為 `unique_disk_bytes`（manifest + 只有它引用的 chunk 檔；舊引擎用檔案大小）；
  VRAM 為只有它引用的頁（`pool_.refs(p) == 1`，正在執行的序列也持有的頁不算），要的是狀態槽時為一個槽的大小。下限 1 MiB（釋放 0 位元組者不會除以 0，也幾乎不會被選）。
- **priority(e)** = stamp(e) + value(e)；stamp(e) = 該層水位 L 在 **e 最後一次使用時**的值（只有實際被命中／存下的那個 entry 更新，祖先不更新；以引擎的 `use_clock_`／`last_use` 為時鐘）。
  每次淘汰後 L = max(L, victim 的 priority)（GreedyDual 老化；取 max 是因為 gain 可能因新 parent 出現而變小）。
- **victim** = 非新進、且為葉的 entry 中 priority 最小者；沒有葉時才在非新進的非葉中選（計為 non_leaf）；全部都是新進時取最舊的（計為 young）。同值時較舊者先。
  **每次挑選都重算**（淘汰淺的 entry 會讓延伸它的 entry 的 parent 變淺、gain 變大）：引擎與 frontend 都在每個 victim 之前重建候選。
- **新進保護**：在該層不到 `CACHE_MIN_RESIDENT_S`（預設 300 秒）的 entry 不當 victim（RAM：`Spilled::born`；SSD：寫入時間），避免剛降級的大 entry 立刻又成為下一個 victim。
  VRAM 不用（頁在幾秒內就輪替）；VRAM 改為保護 sibling-share 檢查點（為等待中的請求規劃的那個）。
- **被取代（superseded）不再丟棄**：延續中的對話的舊 tip 保留 `CACHE_SUPERSEDED_FACTOR`（0.25）的價值，像其他 entry 一樣**溢出到下一層**。
  具體：`spill_subsumed` 與 `spill_checkpoint` 在 smart 下只把「完全相同」的副本當成可省略（legacy 會把被更深者涵蓋、> 16K 的 checkpoint 直接丟掉不溢出，並在溢出深的時刪掉淺的）；
  RAM→SSD（引擎與 tick）不再因 `superseded_durable` 而丟棄；`flush()` 也照寫。
- **沒有**依 agent 的步驟、冷 agent 步驟、「用量最多者先」（`SPILL_FAIR_AGENTS`、`SPILL_COLD_FIRST`、`SPILL_COLD_AFTER_S` 在 smart 下不作用）。
- **SSD 准入**取代 `SPILL_SSD_WARM_ONLY`／`SPILL_PROBATION_GIB`（smart 下不作用）：entry 只有在它在 SSD 的 priority（stamp 取 SSD 水位在它最後使用時的值、位元組取它寫入時新增的
  `new_disk_bytes`）**高於 SSD 目前的水位 L** 時才寫入（低於 L 就會是下一個 victim）；SSD 還沒淘汰過（L = 0）時一律寫入。tick 在寫入前檢查；引擎在 RAM 滿時自己寫出的 victim
  現在也在**寫入前**由引擎用同一條規則檢查（見下方「SSD 寫入前的准入（引擎端）」），不合格就直接丟棄、不寫入（計數器 `ssd_gate_rejected`）。
  tick 第一次看到 SSD 上的新 entry 時仍會再檢查一次（安全網：較舊的引擎、或兩次 tick 之間水位變了），不合格就刪除，計數器 `ssd_not_admitted`。`SPILL_SSD_MIN_TOKENS` 與規則 A（`SPILL_UNUSED_TTL_S`）照舊。
- 閒置備份（VRAM 還有原件）仍然先於唯一副本被丟（與 `choose_victim` 相同的類別規則，含「4 倍」例外）；丟備份不移動 RAM 水位（沒有損失）。

**常數**（都可用環境變數調整；`compose.yaml`、`scripts/windows/settings.example.ini`、`docs/configuration.md` 有列出）：

| 變數 | 預設 | 意義 |
|---|---|---|
| `CACHE_PREFILL_T0_US` | 54 | 深度 0 時每 token 的 prefill 微秒數 |
| `CACHE_PREFILL_K_US` | 0.31 | 每 1,000 token 深度、每 token 增加的微秒數（注意單位：**每 1,000 token 深度**；「每 token 深度 0.31 µs」會差 1000 倍） |
| `CACHE_SUPERSEDED_FACTOR` | 0.25 | 被取代者的價值倍數 |
| `CACHE_JUNCTION_FACTOR` | 2 | 分岔點／跨 agent 共用前綴的價值倍數 |
| `CACHE_HIT_WEIGHT` | 0 | value × (1 + 此值 × hits)；預設 0（忽略 hits），1 即最初指定的公式 |
| `CACHE_MIN_RESIDENT_S` | 300 | RAM／SSD 的新進保護秒數 |

t0、k 取自實機 log（RTX 5090、DFlash2、NVFP4 KV）：30K prompt（平均深度 15K）約 17,000 tok/s = 58.7 µs/token，125K prompt（平均深度 62.5K）約 13,600 tok/s = 73.4 µs/token
⇒ k = 14.7 µs / 47.5K = 0.31 µs 每 1K、t0 = 54 µs。排程器已在量 prefill 速度（`worker.py` 的 `measure_prefill`）；**自動擬合尚未接上**（`retention.h` `SmartParams` 有 TODO，只需填這兩個欄位）。

**hits 的注意事項**：引擎的 hits 是「這條對話鏈」被重用的次數（`prefix_begin` 的命中 +1，之後存下的每個更深 checkpoint 都繼承，> 16K 時），不會衰減。所以長對話的 tip 帶著它的回合數，
(1 + hits) 讓它在結束很久之後仍幾乎不會被淘汰，並推高水位 L（進而讓 SSD 准入拒收更多）。模擬器上 `CACHE_HIT_WEIGHT=0` 明顯較好（見下表），所以預設是 0；想比較原始公式時設 `CACHE_HIT_WEIGHT=1`，並先在自己的軌跡上驗證。

**計數器**（狀態頁的分層快取面板、`/stats` tiers 區塊的 `cache_policy`、`cache_smart`、`ssd_not_admitted`，以及 `/metrics`）：
`q27:cache_policy{policy="legacy|smart"} 1`；smart 時每層（`ram`、`vram` 由引擎 `spill_stats` 的第 28–40 個值提供，`ssd` 由 tiercache）
`q27:cache_evictions_total{tier,reason="leaf|non_leaf|young"}`、`q27:cache_young_skipped_total{tier}`（有新進 entry 被略過的挑選次數）、`q27:cache_victim_priority_mean{tier}`、
`q27:cache_watermark{tier}`，以及 `q27:cache_ssd_not_admitted_total`。

**與 legacy 的差別與原因**（實測問題：27 小時 91% 命中，但只供應理想值的 95%；miss 集中在 50–126K 的長 prompt：純延續卻 cached=0，以及與先前共用 9–40K 前綴後分岔的請求）：

1. legacy 的 RAM／SSD victim 先從「用量最大的 agent」選，正好是長上下文的重 agent（實機把 `SPILL_FAIR_AGENTS=0` 後 RAM 重用率從 6% 升到約 30%）。smart 不看 agent。
2. legacy 先淘汰「被取代」的淺 checkpoint，在 VRAM 還**不溢出直接丟**；這與 vLLM／SGLang／TRT-LLM 的尾端先相反，請求在鏈中間分岔時就沒得用。smart 保留它（價值打折）並溢出。
3. legacy 依 agent 位元組挑 RAM victim，可能把剛溢出的 entry 立刻趕走；smart 有新進保護。
4. legacy 的 warm agent 旗標是黏著的；smart 用准入規則取代。
5. legacy 的 VRAM 檢查點頁是純 LRU；smart 依同一個 priority，且只在「只有它持有」的頁上計價（正在執行序列的頁不會被動到：淘汰檢查點只是減引用）。

**為什麼 smart 是預設，以及它還沒驗證的部分**：業主決定把模擬器上最好的組合（`CACHE_POLICY=smart`、`CACHE_HIT_WEIGHT=0`，其他常數不變）設成預設，依據只有下方**合成軌跡**的表（`smart w=0` 那一列）。
它**沒有**在真實軌跡上驗證，也**還沒**跑過 GPU 測試套件的 smart 版（情境 k 的 smart 檢查在預設的 `test.cmd` 才第一次成為預設路徑）。模擬器的 legacy 也沒有對準實機。
回到舊行為：`CACHE_POLICY=legacy`（`settings.ini`、環境變數、`compose.yaml`、設定頁的「保留策略」）。用 `tools/cache_sim.py` 在自己的 `REQUEST_TRACE` 軌跡上比較兩種策略再決定是否保留預設。

**模擬（翻轉預設前的驗證方式）**：`tools/cache_sim.py`（說明與近似寫在檔案開頭；`docs/request-trace.md`「模擬器」）重播 `REQUEST_TRACE` 軌跡，比較
`legacy`（含 `legacy-nofair`）、`smart`、`lru`、`sglang_statecost`、`marconi_utility`（依公式重寫，未複製 Marconi 的 CC BY-NC 程式碼）與 `ideal`：

```
python tools/cache_sim.py D:\q27-trace\trace-*.jsonl --policy legacy,legacy-nofair,smart,lru,sglang_statecost,marconi_utility,ideal
set CACHE_HIT_WEIGHT=0 & python tools/cache_sim.py D:\q27-trace\trace-*.jsonl --policy smart      (Windows；Linux：CACHE_HIT_WEIGHT=0 python ...)
python tools/cache_sim_gen.py synth.jsonl --workload diverging --churn 0.08                        (合成軌跡)
```

報告的欄位：missed =（reusable − cached）/ reusable、recomputed（重算的 token）、> 16K prompt 完全沒命中的比例、RAM／SSD 還原數、溢出數、SSD 寫入數、每請求 VRAM 淘汰數、
重用率、浪費的 prefill 秒數（同一個 t0／k 模型）。`--smart-admit`、`--smart-variant`（nohits、nobytes、nojunction、nosup、noleaf）只在模擬器裡，用來拆解各項的貢獻。
注意 reusable 只看最近 64 段歷史，所以 cached 可以超過 reusable（命中更舊的內容）；**recomputed 才是總量**，missed 是相對於 reusable 的指標，兩者要一起看。

**合成軌跡上的結果**（`tools/cache_sim_gen.py`；預設容量 RAM 64 GiB、SSD 200 GiB、VRAM 8,207 頁、43 槽；legacy = 模擬器的舊規則，`--fair-agents 1`、`--cold-first 1`；注意伺服器的 legacy 預設其實是 `SPILL_FAIR_AGENTS=0`，對應表中的 legacy-nofair）：

*mixed（9,000 請求、60 agent、75% 重 agent、13% 分岔、22 小時）*

| 策略 | missed | recomputed（M token） | >16K 零命中 | RAM 還原 | SSD 還原 | 溢出／請求 | VRAM 淘汰／請求 | SSD 拒收 | 浪費的 prefill 秒 |
|---|---|---|---|---|---|---|---|---|---|
| legacy | 5.83% | 39.8 | 0.1% | 4828 | 1932 | 1.36 | 3.77 | 0 | 978 |
| legacy-nofair | 8.83% | 52.1 | 0.1% | 3544 | 2908 | 1.51 | 4.06 | 0 | 1,480 |
| smart | 3.23% | 42.5 | 0.1% | 5103 | 2197 | 3.88 | 3.88 | 19601 | 541 |
| smart w=0 | 1.06% | 24.6 | 0.1% | 4606 | 3489 | 3.55 | 3.55 | 10841 | 177 |
| lru | 1.58% | 27.1 | 0.3% | 4963 | 2627 | 3.51 | 3.51 | 0 | 258 |
| sglang_statecost | 0.89% | 29.4 | 0.1% | 2954 | 5292 | 3.68 | 3.68 | 0 | 149 |
| marconi_utility | 1.03% | 27.7 | 0.1% | 3353 | 4449 | 3.55 | 3.55 | 0 | 171 |
| ideal | 0.30% | 20.3 | 0.1% | 0 | 0 | 0.00 | 0.00 | 0 | 50 |

*mixed + agent churn（--churn 0.08：一次性／休眠 agent）*

| 策略 | missed | recomputed（M token） | >16K 零命中 | RAM 還原 | SSD 還原 | 溢出／請求 | VRAM 淘汰／請求 | SSD 拒收 | 浪費的 prefill 秒 |
|---|---|---|---|---|---|---|---|---|---|
| legacy | 9.16% | 54.2 | 0.2% | 3321 | 1851 | 1.11 | 3.74 | 0 | 1,637 |
| legacy-nofair | 6.69% | 40.8 | 0.2% | 3417 | 1872 | 1.14 | 3.70 | 0 | 1,151 |
| smart | 1.68% | 30.4 | 0.2% | 5182 | 2020 | 3.56 | 3.56 | 13515 | 287 |
| smart w=0 | 0.60% | 21.7 | 0.1% | 4666 | 2994 | 3.41 | 3.41 | 9741 | 104 |
| lru | 1.01% | 23.4 | 0.3% | 5282 | 2126 | 3.41 | 3.41 | 0 | 169 |
| sglang_statecost | 0.42% | 24.4 | 0.1% | 2774 | 4822 | 3.46 | 3.46 | 0 | 73 |
| marconi_utility | 0.67% | 26.7 | 0.1% | 2569 | 4756 | 3.49 | 3.49 | 0 | 117 |
| ideal | 0.25% | 19.8 | 0.1% | 0 | 0 | 0.00 | 0.00 | 0 | 42 |

*純延續（3,000 請求、30 agent，預設容量）*

| 策略 | missed | recomputed（M token） | >16K 零命中 | RAM 還原 | SSD 還原 | 溢出／請求 | VRAM 淘汰／請求 | SSD 拒收 | 浪費的 prefill 秒 |
|---|---|---|---|---|---|---|---|---|---|
| legacy | 0.21% | 7.9 | 0.8% | 606 | 436 | 1.17 | 2.86 | 0 | 11 |
| legacy-nofair | 0.95% | 9.0 | 2.0% | 401 | 593 | 1.24 | 2.92 | 0 | 52 |
| smart | 0.81% | 10.1 | 2.6% | 1656 | 423 | 3.39 | 3.39 | 4808 | 45 |
| smart w=0 | 0.03% | 7.7 | 0.7% | 1669 | 476 | 3.21 | 3.21 | 3529 | 2 |
| lru | 0.00% | 7.6 | 0.7% | 1196 | 119 | 2.91 | 2.91 | 0 | 0 |
| sglang_statecost | 0.07% | 8.2 | 1.1% | 1319 | 971 | 3.32 | 3.32 | 0 | 4 |
| marconi_utility | 0.00% | 7.9 | 0.9% | 1104 | 685 | 3.09 | 3.09 | 0 | 0 |
| ideal | 0.00% | 7.6 | 0.6% | 0 | 0 | 0.00 | 0.00 | 0 | 0 |

*純延續、高壓力（RAM 8 GiB、SSD 20 GiB、VRAM 3,000 頁）*

| 策略 | missed | recomputed（M token） | >16K 零命中 | RAM 還原 | SSD 還原 | 溢出／請求 | VRAM 淘汰／請求 | SSD 拒收 | 浪費的 prefill 秒 |
|---|---|---|---|---|---|---|---|---|---|
| legacy | 52.40% | 61.0 | 31.5% | 706 | 837 | 2.29 | 4.64 | 0 | 3,269 |
| legacy-nofair | 11.90% | 22.7 | 20.0% | 468 | 1148 | 2.54 | 4.16 | 0 | 656 |
| smart | 12.87% | 25.5 | 21.9% | 666 | 1022 | 4.04 | 4.04 | 5300 | 752 |
| smart w=0 | 11.23% | 24.0 | 19.4% | 697 | 1080 | 3.98 | 3.98 | 5124 | 661 |
| lru | 16.63% | 29.1 | 26.3% | 651 | 922 | 3.98 | 3.98 | 0 | 980 |
| sglang_statecost | 16.93% | 28.9 | 21.8% | 330 | 1377 | 4.84 | 4.84 | 0 | 1,003 |
| marconi_utility | 13.47% | 26.0 | 22.0% | 493 | 1172 | 4.10 | 4.10 | 0 | 793 |
| ideal | 0.00% | 7.6 | 0.6% | 0 | 0 | 0.00 | 0.00 | 0 | 0 |

解讀：

- 有分岔與重 agent 的負載：smart 的 missed 與浪費的 prefill 秒數都低於 legacy（5.83% → 3.23%；有 churn 時 9.16% → 1.68%）。但沒有 churn 時，smart（`CACHE_HIT_WEIGHT=1`）的 **recomputed** 反而比 legacy 多（42.5M 對 39.8M）：它多命中 reusable 之內的部分，卻失去比最近 64 段歷史更舊的命中。
- `CACHE_HIT_WEIGHT=0` 在四組資料都最好或接近最好（mixed：24.6M，ideal 20.3M 以外最低）。拆解（`--smart-variant`，mixed，recomputed）：原式 42.5M、nohits 24.6M、noleaf 32.6M、nohits+noleaf 23.6M、nobytes 37.2M、nojunction 42.0M、nosup 49.0M。hits 項是最大的損失，葉優先是第二大；被取代因子與 junction 有幫助。SSD 准入拒收（19,601 筆）大多是 hits 推高水位的副作用（w=0 時 10,841 筆，且整體不比「一律寫入」差）。
- 純延續、沒有任何淘汰時，各策略完全相同（`tools/tests/test_cache_sim.py`）。預設容量（有 VRAM 壓力）下 legacy 0.21% 優於 smart w=1 的 0.81%，w=0 為 0.03%。高壓力時模擬器的 legacy（fair 開）很差（52%），`legacy-nofair` 與 smart 相近。
- 模擬器的 legacy 只有在加了 churn（一次性／休眠 agent）後，fair 開／關的方向才與實機一致（實機：關掉後 RAM 重用率 6% → 30%）；RAM 重用率（30–40%）仍高於實機的 6%。

**模擬器沒有計入的**：smart 溢出的次數約是 legacy 的 2.5–3 倍（legacy 把被取代者直接丟掉），每次溢出都要 D2H 複製並佔用一個約 190 MiB 的狀態；模擬器不計複製時間與頻寬，
也不模擬閒置備份、RAM 保留時間的 tick、TTL、重啟、還原的頻寬與 worth-loading 判斷。合成軌跡的 legacy 也沒有對準實機（RAM 重用率 30–40%，實機 6%），所以表中 smart 與 legacy 的差距
只能當方向參考，**要在實機的軌跡上重跑**再決定是否翻轉預設。

**實機測試**：`tiered_cache_test.py`（`test.cmd`）與 `tiered_cache_bench.py`（`bench.cmd`）有 `--cache-policy smart|legacy`，預設是伺服器的預設（smart），並且明確把 `CACHE_POLICY`
傳給每個引擎行程（driver 也會清掉環境裡繼承來的 `CACHE_*`）。預設的 `test.cmd` 因此涵蓋 **smart**；情境 k（保留）檢查的是當下策略的行為，沒有指定 `--cache-policy` 時**跑兩次，smart 與 legacy 各一次**，
所以兩套檢查都有覆蓋（smart 版 driver 會設 `CACHE_MIN_RESIDENT_S=0`，否則情境裡的 entry 都只有幾秒、全部算新進）；`test.cmd --cache-policy legacy` 則用舊規則跑全部情境。
Windows：`test.cmd --scenarios k` 或 `test.cmd --cache-policy legacy`。環境裡的 `CACHE_POLICY` 等同於這個選項。

## SSD 寫入前的准入（引擎端）

**問題**：RAM 層滿時，引擎的 `spill_enforce_ram` 會把 victim 直接 `spill_write` 到 SSD，沒有檢查 `SPILL_SSD_MIN_TOKENS`、也沒有 smart 的 SSD 准入。
frontend 要等到下一次 tick 才判斷，不合格再刪掉。實機（`CACHE_POLICY=smart`、SSD 層開）：寫入 SSD 3,333 筆，只有 1 筆被還原；`ssd_not_admitted` 2,674 筆，
也就是約 80% 的寫入是「先寫、後判、再刪」，白白消耗 SSD 壽命與 I/O。

**現在**：frontend 的 `TierPolicy` 在 `start()`、每次 `tick()` 結束（`make_room` 之後）與 `flush()` 之後，用新的 C API 把它的 SSD 准入狀態推給引擎：

```c
int q27_spill_set_ssd_gate(void* m, int on, int64_t min_tokens, double watermark, double floor,
                           const uint64_t* clocks, const double* values, int n);
```

（Python：`Engine.spill_set_ssd_gate(on, min_tokens, watermark, floor, clocks, values)`；`on=0` 關閉。）引擎在 `spill_enforce_ram` 寫出唯一副本的 victim **之前**
用 `engine/src/ssd_gate.h` 的 `SsdGate::verdict` 判斷：

1. token 數 < `min_tokens`（`SPILL_SSD_MIN_TOKENS`，0 = 不限）→ 拒收（`short`）。legacy 與 smart 都適用。
2. 引擎是 `CACHE_POLICY=smart` 且水位 L > 0：priority = stamp_at(last_use) + smart_value(entry) ≤ L → 拒收（`watermark`）。
   輸入與 tiercache 的 tick 路徑相同：深度 = token 數；parent 深度、junction 取自所有可見節點的鏈（同 `spill_meta` 的 `parent_pos`／`junction`）；hits；
   superseded（`spill_meta` 的一般旗標）；位元組 = 現在寫入要新增的 `new_disk_bytes`（`spill_new_disk`）；stamp 用 frontend 推送的 SSD 水位紀錄（`GdTier` 的 floor／clocks／values，
   與 `GdTier::stamp_at` 相同語意）。L ≤ 0（SSD 還沒淘汰過）不做水位檢查。
3. 其他 → 照舊寫入。

被拒收的 victim 走既有的丟棄路徑（`spill_erase`，也計入 `dropped`），**不會寫入 SSD**。`frontend/cache_policy.py` 的 `ssd_verdict` 是同一條規則的 Python 版，
`frontend/tests/test_cache_policy.py` 用 `engine/tests/smart_policy_cli.cc` 的 `admit` 指令比對兩邊；`frontend/tests/test_ssd_gate.py` 驗證推送的值與 `TierPolicy`
自己的判斷（`_short`、`_smart_admit`）一致。

- **預設等於舊行為**：引擎沒被推送過（較舊的 frontend）時 gate 為關閉，RAM 滿時照舊全部寫出；較舊的引擎沒有這個 API 時 frontend 不推送，照舊事後判斷。
- **SSD 層關閉**（`SPILL_SSD_GIB=0` 或沒有 `SPILL_DIR`）時不推送（引擎本來就直接丟棄）。
- **`SPILL_SSD_WARM_ONLY`／`SPILL_PROBATION_GIB`（legacy）仍只在 frontend**：它們需要跨層的 agent hits 與 frontend 才知道的 `auto:` owner，沒有推給引擎；
  開啟時仍是事後刪除（`not_written`）。
- frontend 的事後檢查（`_admit_fresh`、probation）保留為安全網，計數方式不變。兩次 tick 之間 SSD 水位若上升，引擎用的是上一次推送的值，可能多寫入幾筆，下一次 tick 再刪。
- **行為改變**（legacy 與 smart 都是）：RAM 滿時短於 `SPILL_SSD_MIN_TOKENS` 的唯一副本 victim 以前會被引擎寫入 SSD（之後一直留著：tick 的 `_short` 只檢查 RAM entry，
  smart 的事後檢查只看水位），現在直接丟棄，不會以任何路徑進入 SSD（包括 16K–32K 的共用前綴）。

**計數器**（`spill_stats` 第 41–45 個值；`/stats` tiers 區塊；狀態頁分層快取面板的「SSD 寫入前拒收」）：
`ssd_gate_on`（1 = 已推送且開啟）、`ssd_gate_rejected`（全部拒收）、`ssd_gate_rejected_short`、`ssd_gate_rejected_watermark`、`ssd_gate_checked`（gate 判斷過的 victim 數 = 准入 + 拒收；准入後 `spill_write` 失敗者仍會被丟棄，`written` 另外也含 tick 的寫出，所以 `written` 不等於 准入數）。
`/metrics`：`q27:tier_ssd_gate_rejected`、`q27:tier_ssd_gate_rejected_short`、`q27:tier_ssd_gate_rejected_watermark`、`q27:tier_ssd_gate_checked`。
`TierPolicy.status()` 的 `ssd_gate` 是最後一次推送的值（`min_tokens`、`watermark`、`steps`、`smart`；沒有推送時為 `null`）。

## 還原決策計數

以前只看得到「載回了幾筆」，分不出 SSD entry 沒被載回是「沒找到」、「找到但判斷不值得」還是「引擎拒絕」。現在 `worker.py` 在還原路徑的每個分支計數（只計數，不改變任何決策；
計數本身出錯也不影響排程）。`tier` 是找到的 entry 所在層（`ram`／`ssd`），沒有 entry 時為 `none`。

| outcome | 何時 |
|---|---|
| `matched` | `maybe_restore` 的 `spill_match` 找到 entry（每次排隊只看一次；被搶佔重新排隊後再看一次） |
| `started` | `spill_restore_begin` 開始背景載回 |
| `joined` | 另一個請求已在等同一個 entry 的載回，共用它 |
| `not_worth_loading` | 估計載入時間 ≥ 0.8 × 重算時間（設 `no_sync`）；另外累計位元組、估計載入秒數、估計重算秒數，並保留最近一次的值（含使用的頻寬與 prefill 速度） |
| `no_kv_room` | `kv_room` 判斷 KV 池放不下載回的頁 |
| `spill_room_refused` | 引擎 `spill_restore_begin` 拒絕：`spill_room` 不足（引擎計數器 `restore_refused_room`） |
| `skipped_busy` | entry 正在載回但已逾時沒人等（frontend），或引擎回報 busy／live／未知 entry（`restore_refused_busy`） |
| `chunk_missing` | manifest 列出的 chunk 檔不在，引擎丟棄 entry（`restore_dropped_missing`） |
| `damaged` | entry 損毀，引擎丟棄（`restore_failed` 增加但不是 chunk 遺失） |
| `begin_refused` | 引擎拒絕，原因不在上述（記憶體不足、沒有檔案、較舊的引擎沒有這些計數器） |
| `lookup_failed` | 查詢過程發生例外（在 `spill_match` 之前為 `tier="none"`） |
| `restored`／`failed`／`timed_out` | 已開始的載回結束：成功、失敗、超過 30 s（逾時後才完成的不再計一次） |
| `sync_restored` | 第一次 `prefix_begin` 自己同步載回了分層 entry（沒有等背景載回） |
| `restored_lost` | 載回完成（`restored`）的請求，第一次 `prefix_begin` 只用到的 token 比載回的存檔少一個頁以上：存檔在請求開始前被擠掉（與 `restored` 各計一次；不是逐次排隊的決策，所以不計入 `matched` 的和）。其 token 數另計 `q27:restore_lost_tokens_total`（`pos` − `cached`），狀態頁「還原決策」的表格與「載回後遺失 N 次，共 X token」一行顯示 |
| `no_match`（none） | `spill_match` 沒有找到 entry |
| `not_checked`（none） | 請求開始時這次排隊沒有做過還原檢查（`SPILL_ASYNC_PROMOTE` 關閉） |

關係：每層 `matched` = `started` + `joined` + … + `lookup_failed`（上表第 2–11 列的和）；`started` = `restored` + `failed` + `timed_out` + 仍在載入中。
引擎端的拒絕原因來自 `spill_stats` 新增的 `restore_refused_busy`、`restore_refused_room`、`restore_dropped_missing`（第 46–48 個值）：frontend 在 `spill_restore_begin` 前後各讀一次，
看哪一個增加。

**載回的時機（`SPILL_ASYNC_PROMOTE=1`）。** 背景載回開始時，載入的 checkpoint 就由引擎保留給這個請求（不可逐出），直到它的 `prefix_begin`。
所以排程器只在准入會放行這個請求**即使載回的頁已經算進去**時才開始載回（`Scheduler.admit_reason(s, cached=pos)`，與 `admit()` 同一套判斷，但沒有副作用）。
若准入仍會擋下（KV 池放不下它的剩餘 prompt，或一個新請求會讓每個請求低於 `MIN_SEQ_TPS`），請求照常排隊、不開始載回，也不消耗這次的檢查；
之後每隔 `RESTORE_DEFER_RECHECK` 秒（每個請求）才再檢查一次，直到准入放行。這時候仍有 `no_kv_room`：那是載回本身所需的頁（`kv_room` 加上 `extra`）。
`q27:restore_deferred_total{reason}`（`kv`／`speed`）計數這種延後：同一個請求在同一個原因下只計一次（原因改變時再計）。
延後不改變排隊順序，也不加事件或其他指標。已知的縫隙：一個正在載回的 entry，之後才來的請求若被准入擋下，不會先加入它（准入放行時，若載入還在進行才加入；已完成則另起一次載回，與原本的行為相同，見 `worker.py` 的 `maybe_restore`）；
載入途中准入放行的其他請求仍可能把頁用掉，此時 `restored_lost` 會記下來（它衡量剩下的遺失）。

**輸出**：`/metrics` 的 `q27:restore_decisions_total{tier,outcome}`、`q27:restore_lost_tokens_total`、`q27:restore_deferred_total{reason}`、`q27:restore_not_worth_bytes_total{tier}`、`q27:restore_not_worth_load_seconds_total{tier}`、
`q27:restore_not_worth_recompute_seconds_total{tier}`、`q27:prefill_tps_used`、`q27:prefill_tps_raw`（gauge）、`q27:tier_restore_refused_*`；統計快照的 `restore_decisions`（`counts`、`not_worth`；也放在 tiers 區塊內），
狀態頁分層快取面板可展開的「還原決策」小表；請求軌跡 `req` 的 `restore` 與 `restore_tier`（`docs/request-trace.md`），`tools/trace_summary.py` 會印一行彙總。

## SSD 讀取速度與估計

載入一個 SSD 上的 checkpoint 時，引擎的讀檔（manifest 與 chunk 檔，逐檔驗證）與 H2D 複製分開計時，兩個數字都在 `/stats` 的 tiers 區塊與狀態頁分層快取面板的「SSD 讀取速度」、「GPU 複製速度」：

- **`ssd_read_gbps`**（「SSD 讀取速度」）＝ 讀檔位元組數 ÷ 讀檔的純時間（GB/s，10⁹ bytes）。時間只含讀檔（`DiskRead` 的 `ns`，成功的讀取才計），不含排程器等待、也不含 GPU 複製；位元組數是 entry 的 KV＋state（與還原的 `bytes` 相同，檔頭不計）。引擎的 `spill_stats` 第 49、50 個值（`ssd_read_ns`、`ssd_read_bytes`）是累計值。
- **`h2d_gbps`**（「GPU 複製速度」）＝ 非同步載回（`SPILL_ASYNC_PROMOTE=1`）的 host → device 複製時間（CUDA event，開始事件記在 I/O stream 上，複製完成時讀取 elapsed）÷ 位元組數。第 51、52 個值（`h2d_ns`、`h2d_bytes`）。同步的載回不計。
- 0 表示尚未量到。兩者都是引擎的計時，不是牆鐘，所以不受排程器輪詢的延遲影響。
- 排程器以這些累計值的差（每次至少 512 MiB（小讀取不會拉低估計） 才學習，之後指數平滑 0.3）更新載入速度的估計（`frontend/worker.py` 的 `learn_speeds`）。引擎重新啟動時計數器歸零，排程器會重新設定基準。

**SPILL_READ_THREADS**（預設 4，範圍 1–16）：一個還原的 chunk 檔由這麼多執行緒平行讀取（每個執行緒自己的檔案、自己的雜湊；`bad` 仍是驗證失敗的最小 chunk 索引）。`1` 與舊版行為相同。在 Linux 上讀檔前還會呼叫 `posix_fadvise(SEQUENTIAL)`。單一執行緒的讀取佇列深度只有 1，所以預設不是 1（實際最佳值請用 `tools/ssd_bench.py` 在本機量）。

**量測磁碟本身**：`tools/ssd_bench.py`（只用標準函式庫，Python 3.9+）：

```
python tools/ssd_bench.py --dir D:\kvcache [--gib 4] [--threads 1,2,4,8] [--block-mib 32]
```

它在 `--dir` 寫入 `--gib` 的隨機資料（`q27_ssd_bench_*.bin`，寫完 fsync），然後印出順序讀取（單一執行緒）與各執行緒數的牆鐘 GB/s，最後一定刪除這些檔案（錯誤或 Ctrl-C 也一樣）。注意：

- 快取會讓數字偏高。Linux 上每次讀取前以 `posix_fadvise(DONTNEED)` 丟棄快取（盡力而為）；Windows 上工具無法丟棄快取，寫入後的第一次讀取可能來自快取，要公平的數字請讓 `--gib` 大於可用 RAM。
- 數字只含檔案讀取，不含 GPU 複製，所以是還原載入速度的上限。
- 引擎的 `ssd_read_gbps` 是 `SPILL_READ_THREADS` 與實際負載下的數字；要比較磁碟與設定，用 `ssd_bench.py` 試 `--threads` 找到最快的執行緒數，再設 `SPILL_READ_THREADS`。

## 預填速度與限制範圍

還原決策用的重算時間 = token 數 ÷ 預填速度。預填速度是由每個預填 chunk 的牆鐘時間實測（`measure_prefill`，平滑係數 0.2），但 `prompt_chunks` 只在每個 chunk 開始前同步 GPU，最後一個 chunk 之後（以及 `chunk`、`save_checkpoint` 裡）沒有找到同步，所以一次引擎呼叫可能在 GPU 做完前就返回，牆鐘時間偏短、實測偏高（實機看過 150,000 tok/s，這個 27B 模型在單張 RTX 5090 上實際約 5 到 20K tok/s）。因此決策用的速度限制在預設值的 0.25 到 2 倍之間（`PREFILL_TPS_CLAMP`，即 2,000 到 16,000 tok/s），未實測時用預設 8,000 tok/s。`prefill_tps` 仍是原始實測值；還原決策的記錄（`not_worth_loading` 的 `last`）同時保存 `prefill_tps`（實際使用）與 `prefill_tps_raw`（原始）。狀態頁「還原決策」顯示「預填速度 X tok/s」，原始值與使用值相差超過 20% 時加註「（實測 Y，已限制範圍）」。`/metrics` 的 `q27:prefill_tps_used`、`q27:prefill_tps_raw` 是同一組數字（raw 為 0 表示尚未實測）。限制只是防止明顯失真，根本修正應在引擎端於預填結束時同步。

## WSL2 注意事項

- **RAM 層計入 WSL VM 的記憶體。** 預設的 WSL2 記憶體上限不足以容納 32 GiB 的 RAM 層。請在 `%UserProfile%\.wslconfig`
  設定 `memory=`，例如在 96 GB 的機器上，扣掉系統保留 16 GB 後設為 `memory=80GB`（建議配置工具會依主機 RAM 算出這個值），之後執行 `wsl --shutdown` 重新啟動。
- **刪除檔案不會縮小 vhdx。** WSL2 的虛擬硬碟在檔案刪除後不會自動縮小，因此 SSD 上限不會把主機磁碟空間還給系統。（`SPILL_SSD_GIB=0`、SSD 層關閉時不寫入，就不會佔用。）
- **使用具名磁碟區。** `kvcache` 位於 WSL2 的 ext4 磁碟上。不要改用 `/mnt/c` 的 bind mount，drvfs 讀寫很慢。
- **權限修正前建立的磁碟區要刪除一次。** 較舊的建置建立的 `kvcache` 磁碟區可能屬於 root，容器無法寫入 SSD 層（`q27:tier_failed` 會增加）。請執行一次 `docker compose down`，再 `docker volume rm qwen3-27b-5090_kvcache`（會刪除 SSD 層的全部快取），然後重新啟動。

## 限制

- 每段對話只保留最深的一個 checkpoint。
- RAM 層與 SSD 層去重都只共用 4096 token 對齊的整塊 chunk；尾端、遞迴狀態不共用。從 SSD 還原的 entry 在 RAM 中不去重。
- 從 RAM 或 SSD 還原 4.5 GiB 的 KV 約需 0.5–3 秒，仍遠快於重算 256K tokens。
- 快取檔案與模型和 KV 型別綁定。若兩者改變，檔案會被丟棄。
- 尚未在實機上測試。
- 設了 `SPILL_SSD_GIB=0`（SSD 層關閉）時：引擎重新啟動（停止、改設定、閒置卸載、更新）後 RAM／VRAM 快取是冷的；要讓快取撐過重新啟動，保留預設的 SSD 層。

## 建議配置工具

`tools/recommend_config.py` 會依本機的 GPU、RAM 與磁碟，算出上述參數的建議值（只用標準函式庫，Python 3.10+）：

```
python3 tools/recommend_config.py                    # 報告與 .env 區塊
python3 tools/recommend_config.py --spill-dir <路徑>  # 測量 SSD 層所在的磁碟
python3 tools/recommend_config.py --write .env       # 只更新受管理的鍵（先建立 .env.bak）
python3 tools/recommend_config.py --json             # 機器可讀的輸出
```

- 在 WSL 主機執行。容器內可用 `docker compose --profile dev run --rm dev-cpu python tools/recommend_config.py`（serve 映像不含 `tools/`）。
- 具名磁碟區 `kvcache` 位於 WSL 虛擬磁碟。要測量它，請把 `--spill-dir` 指向該磁碟區的主機路徑。`.env` 中的 `SPILL_DIR` 一律寫入容器內路徑。
- 偵測不到的值使用 `compose.yaml` 預設值，並在報告中註明。
- 計算 VRAM 前請先停止正在執行的 serve，否則其用量會被當成「其他程式」。
- 報告也含 `VIDEO_MAX_TOKENS`：RAM 32 GiB 以上為預設的 131072，16 GiB 以上 32768，更少為檢查點自己的 12288；影片緩衝（每 token 16 KiB）會從 RAM 層的可用量扣除。
- 若報告提示 WSL VM 記憶體不足，依提示在 `%UserProfile%\.wslconfig` 設定 `memory=`，再於 Windows 執行 `wsl --shutdown`。

## 真機測試

在 RTX 5090 上以開發容器執行（與 `scripts/prefix_cache_test.py` 相同的方式，需要權重與 `bench/golden/`）。原生 Windows（程式包，無 Docker）改執行 `test.cmd` / `bench.cmd`，見 `docs/deploy-windows.md`。

```
# 精確性：各情境的輸出 token 必須與關閉快取的參考完全相同
docker compose --profile dev run --rm dev python scripts/tiered_cache_test.py
docker compose --profile dev run --rm dev python scripts/tiered_cache_test.py --scenarios a,c

# 把 SSD 層放在 kvcache 具名磁碟區（dev 服務預設沒有掛載，需要用 -v 加上）
docker compose --profile dev run --rm -v qwen3-27b-5090_kvcache:/cache/kv dev \
    python scripts/tiered_cache_test.py --keep-dir /cache/kv/test

# 耗時：32K / 128K / 256K 的 checkpoint
docker compose --profile dev run --rm -v qwen3-27b-5090_kvcache:/cache/kv dev \
    python scripts/tiered_cache_bench.py --spill-dir /cache/kv/bench

# 前後比較（每個引數是一組 NAME=VALUE）
docker compose --profile dev run --rm -v qwen3-27b-5090_kvcache:/cache/kv dev \
    python scripts/tiered_cache_bench.py --spill-dir /cache/kv/bench \
    --compare "SPILL_PINNED_GIB=0" "SPILL_PINNED_GIB=8"

# 保留策略：預設 smart；--cache-policy legacy 用舊規則（情境 k 沒指定時兩種都跑）
docker compose --profile dev run --rm dev python scripts/tiered_cache_test.py --scenarios k --cache-policy legacy
```

`tiered_cache_test.py` 有十二個情境（a–l），各自在獨立的行程中執行（環境變數在引擎建立時讀取）。SSD 情境（b、c、f、g、h、i、j、k、l）需要 SSD 層開啟：測試用 `--ssd-gib`（預設 10）明確設定 `SPILL_SSD_GIB` 與 `SPILL_DIR`；若設成 `0`，這些情境會直接失敗（不會在 SSD 關閉的情況下默默通過）。`tiered_cache_bench.py` 同樣有 `--ssd-gib`（預設 10）。下表是各情境：

| 情境 | 強制走的路徑 | 檢查的計數器 |
| --- | --- | --- |
| a 從 RAM 還原 | 小的 `KV_POOL_TOKENS`：第二段對話的 prefill 逐出第一段的 checkpoint | `spilled` 增加；後續回合 `restored` 增加 |
| b 從 SSD 還原 | 同 a，再把 RAM 中的項目 `spill_export` 到 `SPILL_DIR` | 後續回合從檔案還原（`restored` 增加，且還原前該項目 `on_disk`） |
| c 重啟後匯入 | 第一個行程寫出檔案後結束；第二個行程 `spill_import` 後續談 | 匯入的檔案數；後續回合 `restored` 增加 |
| d 閒置備份重用 | `spill_backup_one` 直到 False；之後的逐出不再複製 | `backed_up` 增加；逐出時 `spilled` 不變；後續回合 `restored` 增加 |
| e 推測解碼 | 同 a，使用草稿模型（環形 checkpoint）；沒有草稿模型時跳過 | 同 a |
| f pinned＋async I/O | 同 a、b，`SPILL_PINNED_GIB=2`、`SPILL_ASYNC_IO=1`（entry 分成多個 pinned 區段） | `pin_hits` 增加 |
| g 背景載入 | 同 a、b，再加 `SPILL_ASYNC_PROMOTE=1`，直接呼叫引擎 API：`spill_match` → `spill_restore_begin`（RAM 回 1、檔案回 2）→ 載入中的 checkpoint 對 `prefix_begin` 不可見 → `spill_restore_poll` 直到回報該 id | `restored_async` 增加、`restore_failed` 不變；續談從上一回合結束處開始 |

| h RAM 去重 | 4 段共用 6 個 chunk（24576 token）前綴的對話，全部溢出到 RAM | 實體 < 0.6 × 邏輯、`chunk_hits > 0`；還原後 token 與參考相同 |
| i RAM 去重＋pinned＋async | 同 h，加 `SPILL_PINNED_GIB`、`SPILL_ASYNC_IO`、`SPILL_ASYNC_PROMOTE`，全部經 `spill_match` / `spill_restore_*` 還原 | 同 h |
| j SSD 去重 | 4 段共用前綴的對話全部 `spill_export` 到 `SPILL_DIR`（兩個行程）：第一個行程寫出，第二個行程（新的 Engine、同一個目錄）`spill_import`、`spill_sweep`，丟棄一筆後從檔案還原其他筆（兩筆走 `prefix_begin` 的同步 promote，一筆走 `spill_restore_begin`） | `spill_disk_usage` 實體 < 0.6 × 邏輯、`.kvc` 檔數少於 chunk 參照數；重啟後仍然成立；丟棄釋放的位元組恰為 `unique_disk_bytes` 且共用的 `.kvc` 仍在；還原的 token 與參考相同；最後一筆還原後沒有殘留檔案 |
| k 保留策略 | 兩個 agent（`set_owner`）：一個有很多大的 entry（含被取代與從未重用者），一個只有幾個；RAM 層壓力（小的 `SPILL_RAM_GIB`）下 | 小 agent 的 entry 全數留在 RAM、大 agent 被逐出的是被取代／從未重用的；`spill_meta` 的 owner／hits／superseded 與 `spill_agents` 位元組一致；還原後 token 與參考相同。環境有 `CACHE_POLICY=smart` 時改查 smart 的規則（見「CACHE_POLICY=smart」最後一段） |
| l 影片輸入 | 文字前綴＋`bench/vision/colors.mp4`（循環取樣到約 9,000 token）＋問題，共約 12K token：A 問題一，prefill 存下 `Scheduler.checkpoints` 規劃的影片結尾檢查點與問題前最後一個 4096 倍數處的檢查點；B 同一支影片、問題二，從影片結尾檢查點續起（`cached` 不小於影片結尾向下對齊 64 的位置，影片不再解碼與編碼，最多重算最後一對）；C 的 prefill 把兩者逐出到 RAM；A 的續談從 RAM 還原（整支影片在快取前綴內）；RAM 的 entry 寫到 `SPILL_DIR`，B 的續談從檔案還原。需要視覺塔與 NVDEC，否則跳過；與其他情境一樣使用預設的 DSpine 草稿模型 | B 的 `cached` 不小於影片結尾（向下對齊 64）、`cache_stats.hits` 增加；`spilled`、`restored` 增加（RAM 與檔案各一次）；所有輸出 token 與關閉快取的參考完全相同（參考每次都重新解碼並編碼影片）。檢查用的檢查點計畫不留下 ≤ 64 token 的 chunk（`plan_final_chunk_ok`：生成提示詞起點的檢查點在此會讓最後一個 chunk 剛好 64 token，故被略過）；另有只供參考的 `ctl` 對照（見下）。分三個行程階段：參考（A 跑兩次）、tiered `ctl`（無計畫的 A、完整計畫的 A 與 B）、tiered `full`（實際檢查） |

每個情境還會檢查續談是否從上一回合結束的位置開始（`cached` 等於 `pos`）。

**池的大小由腳本自動決定**：腳本依引擎的分頁算法計算池，包含 KV 區塊的捨入（每區塊的頁數為 2 MiB 除以每頁位元組數，
NVFP4 為 57 頁、FP8 為 32 頁、BF16 為 16 頁；`Q27_KV_BLOCK` 可覆寫）。從 `--prompt-len`（預設 3000）起逐步加大，直到兩段對話
超過可用頁數（餘 4 頁），使第二段的 prefill 必定逐出第一段的 checkpoint；開頭會印出 `prompt-len A -> P`，以及池的數字
（`max_pages`、`pool_pages`、`kv_block`、`usable pages`、每段對話的頁數）。一般不需要手動調 `--pool-tokens`。

若某個需要逐出的情境失敗，錯誤訊息會附上引擎 `cache_stats()` 的 `evicted`、`pool_pages`、`free_pages`；`evicted` 為 0 時會寫
`no eviction happened: pool too large`，表示池太大、沒有逐出。指定 `--pool-tokens` 時不會調整 `--prompt-len`，只印出數字；
若兩段對話沒有超過可用頁數，會警告「不預期逐出」。

**PASS 的意義**：該情境的每一段輸出 token（貪婪解碼，每回合 `--tokens` 個）與關閉快取的參考完全相同，而且所有檢查都通過，
表示確實走了該情境的路徑。任何一個 FAIL 則 exit code 為 1。

**情境 l 的 `ctl` 對照（自我診斷）**：影片輸入的輸出若與參考不同，原因可能是影片路徑不具決定性、檢查點計畫改變了數值，或引擎本身。
所以 l 會印出下列幾行（只供參考，不算 FAIL），單獨重跑用 `test.cmd --scenarios l`：

- `ctl determinism`：參考引擎把 A 跑兩次。`DIFFERENT` 表示視覺或影片路徑本身不具決定性；此時 l 的輸出檢查放寬為「相同前綴至少 8 個 token」，並印出第一個不同的 token 位置；A+、B+ 的提示詞含有 A、B 的輸出，無法比較時會註明。
- `ctl no-plan vs ref`：開啟前綴快取、但 A 沒有任何計畫檢查點。
- `ctl full plan (d) vs ref`：A 與 B 使用完整計畫（含生成提示詞起點的檢查點，最後一個 chunk 為 64 token）。
- `ctl plan without a chunk <= 64 (c) vs ref`：實際檢查所用的計畫。
- `ctl diagnosis`：由上列推得的原因；`first differing token` 同時列出雙方的 token id。near-tie（前兩名 logprob 差）目前不量測：引擎沒有便宜的 prefill 首 token logprob 介面。

通過條件是 (c) 的 A、B、A+、B+ 與參考完全相同（每條快取路徑：前綴命中、RAM、檔案）；(b)、(d) 只報告。
若 `ctl determinism` 為 `DIFFERENT`，則只要求相同前綴 ≥ 8 token，且仍會註明差異是否被對照解釋。

**已知的數值註記（chunk ≤ 64 token）**：引擎對 ≤ 64 token 的 prefill chunk 使用 decode 路徑（skinny）的 GEMM（`engine/src/model.h`
`kSkinnyMaxM = 64`，`model.cc` 的 `gemm_q`），其數值與多列 GEMM 不同（僅最後幾位）。`Scheduler.plan_checkpoints` 刻意保留
生成提示詞起點（`starts[-1]`，向下對齊 64）的檢查點，因此一般提示詞的最後一個 chunk 常 ≤ 64 token。結果：快取過的請求，其 token
在 greedy（temperature 0）下，可能與沒有計畫檢查點的未快取執行在近乎平手處（near-tie）出現不同的選擇；這是數值差異，不是快取還原錯誤。
測試的參考引擎沒有計畫，所以情境 l 用不留 ≤ 64 token chunk 的計畫來要求逐 token 相同。

`tiered_cache_bench.py` 的計時不含引擎建立與 checkpoint 的 prefill。「逐出並複製」的時間是 prefill 時間減去同一段
prefill（沒有東西可逐出）的時間，是估計值。bench 的提示由 golden 文件重複拼接而成，只用於計時，不檢查輸出。

**新的加速旗標只能在 `tiered_cache_test.py` 全部 PASS 之後才預設開啟。** 例如 `SPILL_PINNED_GIB`、`SPILL_ASYNC_IO`
這類選用旗標，先用 `tiered_cache_bench.py --compare` 量測，再以 `tiered_cache_test.py` 驗證精確性；測試未通過前不要寫進
`compose.yaml` 或 `tools/recommend_config.py` 的預設值。
