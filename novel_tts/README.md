# 小說 TTS 工作流（Mini-GPT-SoVITS 真人男）

把整本小說 TXT 轉成真人男 MP3：切段 → Mini API 推論 → 清靜音轉 MP3 → 合併分片 → 可選 gofile 上傳。已完成段自動跳過，中斷重跑不重做。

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
| `--name` | 輸出名稱，成品為 `1_<name>_真人男.mp3`（必填） |
| `--start-chapter` / `--end-chapter` | 只轉指定章節範圍（依「第X章」標題切） |
| `--max-chars` | 每段字數上限，預設 15000（API 上限 30000） |
| `--output-dir` | 輸出目錄，預設 `novel_tts/output/<name>_真人男/` |
| `--seed` | 採樣種子，預設 42 |
| `--tempo` | 語速，預設 1.0 |
| `--quality` | MP3 品質 q:a，預設 4（沿用原版） |
| `--max-size-mb` | 合併分片大小上限，預設 1024 |
| `--upload` | 合併後上傳 gofile（單一資料夾連結、MD5 驗證） |
| `--keep-server` | 結束後不關伺服器 |
| `--limit-chars` | 只取前 N 字（驗證用） |

輸出目錄內容：`segments/0001.mp3…`（每段成品，續跑依據）、`1_<name>_真人男.mp3…`（合併分片）、`summary.json`（字數/耗時/產出統計）。

伺服器由腳本自動啟動（port 18000、--max-rows 128）、等 /health、結束自動關閉；若已有伺服器在跑則直接共用、不關閉。

## 沿用原版規則（local_tts）

- 後處理：靜音步驟 `0.5:-30,2.0:-20`、volume 1.0、tempo 1.0、libmp3lame `q:a=4`（finish_audio.py 預設）。
- 合併：concat copy、分片上限 1GB、命名 `1_<名稱>_真人男.mp3`。
- 文字：圈號數字轉阿拉伯數字、阿拉伯數字轉中文唸法（batch_tts.filter_text）。
- gofile：curl 上傳、MD5 比對（gofile_upload_cn_fallback.py 的做法），另加 folderId 串接讓多分片進同一資料夾、只給一個連結。

## 與原版 x2 工作流的差異

- 推論引擎：Mini-GPT-SoVITS（5090 實測共跑約 3,750 字/秒）取代原版 API；每段 15,000 字（原版 5,000 字），句子邊界切段由本腳本做，段內切句交給 Mini。
- 英文：保留唸出、全大寫縮寫逐字母（03 上舊版 filter_text 會刪英文，未沿用）。
- 單卡伺服器取代雙卡雙 API；不需要 start_api / batch_dual 那套。
- WAV 中間檔每段轉完即刪，不留大檔。

## 已知限制

- 語言只支援中文＋英文（Mini 前端無日/韓/粵語）。
- 單段上限 30,000 字；每段產出 WAV 約 100MB/萬字，磁碟要留段檔空間。
- 伺服器顯存約 8.7–10.2GB，可與他人共跑但速度會降。
- 訓練不在此工作流：原版訓練 → `mini-gpt-sovits convert` → 本工作流推論。

## 配置

腳本開頭的 `BASE`、`REF_AUDIO`、`REF_TEXT`、`FFMPEG`/`FFPROBE` 是本機範例路徑，換機器時改成自己的模型目錄、參考音與 ffmpeg 路徑；模型權重與參考音不隨 repo 提供，需自行以原版訓練後 `mini-gpt-sovits convert` 產生。
