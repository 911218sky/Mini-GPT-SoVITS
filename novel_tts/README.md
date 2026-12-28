# 小說 TTS 工作流（Mini-GPT-SoVITS）

把整本小說 TXT 轉成 MP3：切段（續跑單位）→ 段內逐句 Mini API 推論 → 拼接 → 清靜音轉 MP3 → 合併分片 → 可選 gofile 上傳。已完成段自動跳過，中斷重跑不重做。

## 逐句請求（2026-12-29 改版）

長片整段送入會提前 EOS、整句漏念（1,525 字試聽 CER 約 0.230）；逐句請求後 CER 約 0.071、無整句漏。因此每段（預設 15,000 字）只作續跑/分片單位，段內一律逐句請求再拼接：

- 切句保留句末標點；短句與下一句合併至 ≥8 個唸讀單位；超長句（>100 字）先在逗號處切。
- seed = `--seed`（預設 1234）+ 全域句序，續跑結果一致。
- 句間插入 0.25 秒停頓（`--sentence-gap`）。
- 逐句輕量完整性檢查：音檔時長 / 唸讀單位數超出 0.14–0.38 秒/單位（58 句校準：正常 0.175–0.349、尾截斷約 0.12）視為壞句（截斷或重複），自動換 seed 重生至多 `--sentence-retries` 次（預設 3），取最佳候選。不跑 ASR，避免拖慢整本轉換；重生次數記錄在 `summary.json`。

## 用法

```bash
cd ~/agents/Mini-GPT-SoVITS
.venv/bin/python novel_tts/novel_tts.py \
  --file-path ~/agents/GPT-SoVITS-DATA/03_novels/167.txt \
  --name 書名_167 \
  --upload
```

常用參數：

| 參數 | 說明 |
|---|---|
| `--file-path` | 輸入 TXT（必填） |
| `--name` | 輸出名稱，成品為 `1_<name>_<voice-label>.mp3`（必填） |
| `--voice-label` | 成品檔名聲音標籤，預設真人男（換模型時改） |
| `--start-chapter` / `--end-chapter` | 只轉指定章節範圍（依「第X章」標題切） |
| `--max-chars` | 每段字數上限，預設 15000（API 上限 30000） |
| `--output-dir` | 輸出目錄，預設 `novel_tts/output/<name>_真人男/` |
| `--seed` | 逐句 seed 起點，預設 1234（實際 seed = 起點 + 全域句序） |
| `--model` | Mini 模型目錄，預設真人男-mini |
| `--ref-audio` / `--ref-text` | 參考音檔與其文字（換聲音模型時一併換） |
| `--max-rows` | Mini server 參數，預設 32（128 在共用 GPU 曾 CUDA illegal address） |
| `--sentence-gap` | 句間停頓秒數，預設 0.25 |
| `--sentence-retries` | 壞句換 seed 重生上限，預設 3 |
| `--sentence-concurrency` | 逐句請求並行數，預設 1（循序優先品質） |
| `--sentence-candidates` | 每句候選數，預設 1（>1 時挑時長最正常者） |
| `--tempo` | 語速，預設 1.0 |
| `--quality` | MP3 品質 q:a，預設 4（沿用原版） |
| `--max-size-mb` | 合併分片大小上限，預設 1024 |
| `--upload` | 合併後上傳 gofile（單一資料夾連結、MD5 驗證） |
| `--keep-server` | 結束後不關伺服器 |
| `--limit-chars` | 只取前 N 字（驗證用） |

輸出目錄內容：`segments/0001.mp3…`（每段成品，續跑依據）、`1_<name>_真人男.mp3…`（合併分片）、`summary.json`（字數/耗時/產出統計）。

伺服器由腳本自動啟動（port 18000、--max-rows 32）、等 /health、結束自動關閉；若已有伺服器在跑則直接共用、不關閉。注意：共用既有伺服器時請確認它載入的是目標模型。

## 沿用原版規則（local_tts）

- 後處理：靜音步驟 `0.5:-30,2.0:-20`、volume 1.0、tempo 1.0、libmp3lame `q:a=4`（finish_audio.py 預設）。
- 合併：concat copy、分片上限 1GB、命名 `1_<名稱>_真人男.mp3`。
- 文字：圈號數字轉阿拉伯數字、阿拉伯數字轉中文唸法（batch_tts.filter_text）。
- gofile：curl 上傳、MD5 比對（gofile_upload_cn_fallback.py 的做法），另加 folderId 串接讓多分片進同一資料夾、只給一個連結。

## 與原版 x2 工作流的差異

- 推論引擎：Mini-GPT-SoVITS 取代原版 API；每段 15,000 字（原版 5,000 字）作續跑單位，段內逐句請求（見上；整段送入的約 3,750 字/秒會漏句，不再使用）。
- 英文：保留唸出、全大寫縮寫逐字母（03 上舊版 filter_text 會刪英文，未沿用）。
- 單卡伺服器取代雙卡雙 API；不需要 start_api / batch_dual 那套。
- WAV 中間檔每段轉完即刪，不留大檔。

## 已知限制

- 語言只支援中文＋英文（Mini 前端無日/韓/粵語）。
- 單段上限 30,000 字；每段產出 WAV 約 100MB/萬字，磁碟要留段檔空間。
- 伺服器顯存約 8.7–10.2GB，可與他人共跑但速度會降。
- 訓練不在此工作流：原版訓練 → `mini-gpt-sovits convert` → 本工作流推論。

## 逐句版實測（2026-12-29，voice-v6-mini，1,525 字小說文本，GPU 共用中）

| 方式 | 推論速度 | ASR CER | 漏念 |
|---|---|---|---|
| 整段送入（舊版） | 約 2,616–3,750 字/秒 | 0.230 | 整句漏多處 |
| 逐句循序（預設） | 314–888 字/秒（視共用負載） | 0.083 | 無整句漏，最大缺口 4 字 |
| 逐句並行 8 路 | 1,262 字/秒 | 0.092 | 無整句漏 |
| 逐句並行 8 路＋每句 2 候選 | 665 字/秒 | 0.090 | 無整句漏 |

CER 殘差多為 ASR 同音字；人工逐句 ASR 挑候選的修復版為 0.071。預設循序是品質優先：以 888 字/秒計，100 萬字約 19 分鐘推論。趕時間可加 `--sentence-concurrency 8`，代價是 CER 略升。
