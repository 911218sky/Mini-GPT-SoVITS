#!/usr/bin/env python3
"""小說 TTS 工作流（Mini-GPT-SoVITS）。

讀 TXT -> 文字過濾 -> 依句子邊界切段（預設每段 <=15,000 字，續跑單位）
-> 段內逐句呼叫 Mini API（短句合併至 >=8 個唸讀單位、句間 0.25 秒停頓）
-> 拼接 WAV -> 清靜音轉 MP3 -> 合併分片（預設 <=1GB）
-> 可選 gofile 上傳（單一資料夾、MD5 驗證）。已完成段自動跳過（斷點續跑）。

逐句請求的原因（2026-12-29 實證）：長片整段送入會提前 EOS、整句漏念
（1,525 字小說試聽 CER 約 0.230）；逐句請求後 CER 約 0.071、無整句漏。
逐句完整性用輕量檢查：音檔時長 / 唸讀單位數超出合理區間視為壞句，
自動換 seed 重生（不跑 ASR，避免拖慢整本轉換）。

後處理參數沿用原版 local_tts/finish_audio.py：
靜音步驟 0.5:-30,2.0:-20、volume 1.0、tempo 1.0、libmp3lame q:a=4、
合併命名 1_<名稱>_真人男.mp3。文字規則沿用 batch_tts.filter_text 的
圈號數字與阿拉伯數字轉中文；差異：英文保留唸出（Mini 前端支援），
全大寫縮寫逐字母唸（03 上舊版 filter_text 會刪英文，不沿用）。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

BASE = Path.home() / "agents" / "Mini-GPT-SoVITS"
REF_AUDIO = Path.home() / "agents/GPT-SoVITS/local_tts/assets/Data/真人男/还是你来吧，我突然间觉得好像也没有那么迫切的想要脱单了。.wav"
REF_TEXT = "还是你来吧，我突然间觉得好像也没有那么迫切的想要脱单了。"
FFMPEG = BASE / "ffmpeg-shared/bin/ffmpeg"
FFPROBE = BASE / "ffmpeg-shared/bin/ffprobe"
SILENCE_STEPS = [(0.5, -30), (2.0, -20)]  # finish_audio.DEFAULT_SILENCE_STEPS
SENTENCE_GAP_S = 0.25       # 逐句拼接句間停頓
MIN_SENT_UNITS = 8          # 短句合併門檻（唸讀單位）
MAX_SENT_CHARS = 100        # 超長句在逗號處再切，避免長片提前 EOS
# 壞句檢查：秒/唸讀單位合理區間。2026-12-29 以 58 句最佳候選校準：
# 正常句 0.175–0.349，尾截斷句約 0.12；門檻取 0.14–0.38 留餘裕。
MIN_SEC_PER_UNIT = 0.14
MAX_SEC_PER_UNIT = 0.38
RETRY_SEED_OFFSETS = [100_000, 200_000, 300_000, 400_000, 500_000]
TARGET_SEC_PER_UNIT = 0.21  # 多候選時挑時長/單位最接近此值者（校準中位附近）


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 文字處理
def _num_to_chinese(match: re.Match[str]) -> str:
    numeric_text = match.group()
    digits = "零一二三四五六七八九"
    if len(numeric_text) > 9:
        return "".join(digits[int(d)] for d in numeric_text)
    number = int(numeric_text)
    if number == 0:
        return "零"
    units = ["", "十", "百", "千", "萬", "十萬", "百萬", "千萬", "億"]
    result, position = "", 0
    while number > 0:
        value = number % 10
        if value:
            result = digits[value] + units[position] + result
        elif result and not result.startswith("零"):
            result = "零" + result
        number //= 10
        position += 1
    return result.replace("一十", "十")


def filter_text(text: str) -> str:
    circle = "①②③④⑤⑥⑦⑧⑨⑩"
    text = re.sub(r"[①②③④⑤⑥⑦⑧⑨⑩]", lambda m: str(circle.index(m.group()) + 1), text)
    text = re.sub(r"(\d)\.(\d)", r"\1点\2", text)  # 小數點唸「点」
    text = re.sub(r"\d+", _num_to_chinese, text)
    # 全大寫縮寫逐字母唸：GPS -> G P S
    text = re.sub(r"\b[A-Z]{2,}\b", lambda m: " ".join(m.group()), text)
    # 保留中文、英文、常用標點；其餘符號移除，空白壓成單一空格
    text = re.sub(r"[^一-鿿A-Za-z，。！？、；：,.!?;:'\"“”‘’《》〈〉()（）\-—…·\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


CHAPTER_RE = re.compile(r"^\s*第\s*([0-9零一二三四五六七八九十百千萬]+)\s*章.*$", re.M)


def select_chapters(text: str, start: int | None, end: int | None) -> str:
    if start is None and end is None:
        return text
    marks = list(CHAPTER_RE.finditer(text))
    if not marks:
        log("警告：找不到章節標題，改用全文")
        return text
    lo = start or 1
    hi = end or len(marks)
    begin = marks[lo - 1].start() if 1 <= lo <= len(marks) else 0
    finish = marks[hi].start() if 1 <= hi < len(marks) else len(text)
    log(f"章節範圍：第 {lo} 章到第 {hi} 章（共 {len(marks)} 章）")
    return text[begin:finish]


def chunk_text(text: str, max_chars: int) -> list[str]:
    sentences = re.findall(r"[^。！？!?；;\n]+[。！？!?；;]?", text)
    chunks, current = [], ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        while len(sent) > max_chars:  # 超長句在逗號處切
            cut = sent.rfind("，", 0, max_chars)
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sent[:cut])
            sent = sent[cut:]
        if len(current) + len(sent) > max_chars and current:
            chunks.append(current)
            current = ""
        current += sent
    if current:
        chunks.append(current)
    return chunks


def spoken_units(text: str) -> float:
    """唸讀單位數：中文字 1 單位；英文單字約 3 字母 1 單位（縮寫逐字母時每字母 1 單位）。"""
    cjk = len(re.findall(r"[一-鿿]", text))
    latin = sum(max(1.0, len(w) / 3) for w in re.findall(r"[A-Za-z]+", text))
    digits = len(re.findall(r"\d", text))
    return cjk + latin + digits


def _split_long_sentence(sent: str, max_chars: int) -> list[str]:
    pieces = []
    while len(sent) > max_chars:
        cut = max(sent.rfind(mark, 0, max_chars) for mark in "，、；：,;:")
        cut = cut + 1 if cut > max_chars // 2 else max_chars
        pieces.append(sent[:cut])
        sent = sent[cut:]
    if sent:
        pieces.append(sent)
    return pieces


def split_sentences(text: str) -> list[str]:
    """逐句切分：保留句末標點；超長句先在逗號處切；短句與下一句合併至 >=8 單位。"""
    parts = re.findall(r"[^。！？!?；;…\n]+[。！？!?；;…]*", text)
    pieces: list[str] = []
    for part in parts:
        part = part.strip()
        if part:
            pieces.extend(_split_long_sentence(part, MAX_SENT_CHARS))
    sents, buf = [], ""
    for piece in pieces:
        buf += piece
        if spoken_units(buf) >= MIN_SENT_UNITS:
            sents.append(buf)
            buf = ""
    if buf:
        if sents:
            sents[-1] += buf
        else:
            sents.append(buf)
    return sents


# ---------------------------------------------------------------- 音訊工具
def probe_duration(path: Path) -> float | None:
    try:
        out = subprocess.run(
            [str(FFPROBE), "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        return float(out.stdout.strip()) if out.returncode == 0 else None
    except Exception:
        return None


def atempo_filter(tempo: float) -> str:
    factors = []
    remaining = tempo
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={f:.10g}" for f in factors)


def wav_to_mp3(wav: Path, mp3: Path, tempo: float, quality: int) -> None:
    parts = []
    for duration, threshold in SILENCE_STEPS:
        parts.append(
            f"silenceremove=stop_periods=-1:stop_duration={duration}"
            f":stop_threshold={threshold}dB"
        )
        parts.append("volume=1.0")
    if abs(tempo - 1.0) > 1e-6:
        parts.append(atempo_filter(tempo))
    mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp = mp3.with_suffix(".tmp.mp3")
    subprocess.run(
        [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav),
         "-af", ",".join(parts), "-c:a", "libmp3lame", "-q:a", str(quality), str(tmp)],
        check=True, capture_output=True, text=True,
    )
    tmp.replace(mp3)


def merge_segments(segments: list[Path], out_dir: Path, name: str,
                   max_size_mb: int, voice_label: str = "真人男") -> list[Path]:
    max_bytes = max_size_mb * 1024 * 1024
    groups: list[list[Path]] = []
    current, size = [], 0
    for seg in segments:
        s = seg.stat().st_size
        if current and size + s > max_bytes:
            groups.append(current)
            current, size = [], 0
        current.append(seg)
        size += s
    if current:
        groups.append(current)
    results = []
    for index, group in enumerate(groups, start=1):
        output = out_dir / f"{index}_{name}_{voice_label}.mp3"
        list_path = out_dir / f".concat-{index}.txt"
        list_path.write_text(
            "".join(f"file '{p.resolve()}'\n" for p in group), encoding="utf-8")
        try:
            subprocess.run(
                [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "concat", "-safe", "0", "-i", str(list_path),
                 "-c", "copy", str(output)],
                check=True, capture_output=True, text=True,
            )
        finally:
            list_path.unlink(missing_ok=True)
        results.append(output)
    return results


# ---------------------------------------------------------------- 伺服器
def health_ok(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def start_server(port: int, model: Path, max_rows: int = 32) -> subprocess.Popen:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(BASE / "ffmpeg-shared/lib")
    log_file = open(BASE / "novel_tts" / "server.log", "ab")
    proc = subprocess.Popen(
        [str(BASE / ".venv/bin/mini-gpt-sovits"), "--model", str(model),
         "--port", str(port), "--max-rows", str(max_rows)],
        cwd=BASE, env=env, stdout=log_file, stderr=log_file,
    )
    deadline = time.time() + 300
    while time.time() < deadline:
        if health_ok(port):
            return proc
        if proc.poll() is not None:
            raise RuntimeError(f"伺服器啟動失敗，exit={proc.returncode}，看 novel_tts/server.log")
        time.sleep(3)
    proc.kill()
    raise RuntimeError("伺服器 300 秒內未 ready")


def synth(port: int, text: str, seed: int, ref_audio: Path, ref_text: str,
          retries: int = 3) -> bytes:
    body = json.dumps({
        "input": text, "ref_audio": str(ref_audio), "ref_text": ref_text,
        "response_format": "wav", "seed": seed,
    }, ensure_ascii=False).encode()
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/audio/speech", data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            log(f"API 失敗（{attempt + 1}/{retries}）：{e}")
            time.sleep(5)
    raise RuntimeError(f"TTS 請求失敗：{last}")


def wav_duration(wav_bytes: bytes) -> float | None:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            return w.getnframes() / w.getframerate()
    except Exception:
        return None


def _badness(duration: float | None, units: float) -> float:
    """0 = 正常；>0 = 時長/單位偏離合理區間的程度（越大越壞）。"""
    if duration is None or duration <= 0 or units <= 0:
        return 999.0
    ratio = duration / units
    if ratio < MIN_SEC_PER_UNIT:
        return MIN_SEC_PER_UNIT / ratio
    if ratio > MAX_SEC_PER_UNIT:
        return ratio / MAX_SEC_PER_UNIT
    return 0.0


def synth_sentence(port: int, sent: str, seed: int, ref_audio: Path, ref_text: str,
                   max_retries: int, candidates: int = 1) -> tuple[bytes, int]:
    """逐句生成 + 輕量完整性檢查。candidates>1 時每句生成多個 seed 候選，
    挑時長/唸讀單位最接近正常值者（抓尾截斷/重複）；最佳候選仍異常時再換 seed 重生。
    回傳 (wav, 額外生成次數)。"""
    import math
    units = spoken_units(sent)
    generated: list[tuple[float, bytes]] = []  # (score, data)，score 越小越好

    def generate(attempt: int) -> None:
        s = seed if attempt == 0 else seed + RETRY_SEED_OFFSETS[(attempt - 1) % len(RETRY_SEED_OFFSETS)]
        data = synth(port, sent, s, ref_audio, ref_text)
        duration = wav_duration(data)
        if duration is None or duration <= 0 or units <= 0:
            score = 999.0
        else:
            score = abs(math.log((duration / units) / TARGET_SEC_PER_UNIT))
        generated.append((score, data))

    for attempt in range(max(1, candidates)):
        generate(attempt)
    attempt = max(1, candidates)
    while True:
        best_score, best = min(generated, key=lambda x: x[0])
        best_bad = _badness(wav_duration(best), units)
        if best_bad == 0.0 or attempt > candidates + max_retries - 1:
            if best_bad > 0:
                log(f"  壞句檢查：{len(sent)} 字時長異常（badness {best_bad:.2f}），"
                    f"已達重生上限，取最佳候選")
            return best, attempt - 1
        log(f"  壞句檢查：{len(sent)} 字時長異常（badness {best_bad:.2f}），換 seed 重生")
        generate(attempt)
        attempt += 1


def concat_wavs(wav_list: list[bytes], gap_s: float) -> bytes:
    """拼接同格式 WAV，句間插入 gap_s 秒靜音。"""
    out = io.BytesIO()
    writer = None
    try:
        for i, data in enumerate(wav_list):
            with wave.open(io.BytesIO(data), "rb") as r:
                params = r.getparams()
                frames = r.readframes(r.getnframes())
            if writer is None:
                writer = wave.open(out, "wb")
                writer.setparams(params)
            elif (params.nchannels, params.sampwidth, params.framerate) != \
                    (writer.getnchannels(), writer.getsampwidth(), writer.getframerate()):
                raise RuntimeError("逐句 WAV 格式不一致，無法拼接")
            if i > 0 and gap_s > 0:
                silence_frames = int(gap_s * params.framerate)
                writer.writeframes(b"\x00" * silence_frames * params.nchannels * params.sampwidth)
            writer.writeframes(frames)
    finally:
        if writer is not None:
            writer.close()
    return out.getvalue()


def synth_chunk(port: int, chunk: str, seed_base: int, sent_offset: int,
                ref_audio: Path, ref_text: str, gap_s: float,
                max_retries: int, concurrency: int = 8, candidates: int = 1) -> tuple[bytes, int, int]:
    """一段（續跑單位）內逐句請求再拼接。seed = seed_base + 全域句序（續跑結果一致）。
    逐句請求可並行送出（server 端 batching），順序由句序固定、不受完成先後影響。
    回傳 (wav, 句數, 壞句重生總次數)。"""
    sents = split_sentences(chunk)
    def job(j_sent):
        j, sent = j_sent
        return synth_sentence(port, sent, seed_base + sent_offset + j,
                              ref_audio, ref_text, max_retries, candidates)
    if concurrency > 1 and len(sents) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(job, enumerate(sents)))
    else:
        results = [job(js) for js in enumerate(sents)]
    wavs = [data for data, _ in results]
    retries = sum(r for _, r in results)
    return concat_wavs(wavs, gap_s), len(sents), retries


# ---------------------------------------------------------------- gofile
def gofile_upload(files: list[Path]) -> dict:
    with urllib.request.urlopen("https://api.gofile.io/servers", timeout=30) as r:
        server = json.load(r)["data"]["servers"][0]["name"]
    folder_id, link, results = None, None, []
    for path in files:
        local_md5 = hashlib.md5(path.read_bytes()).hexdigest()
        cmd = ["curl", "-s", "-S", "-F", f"file=@{path};filename={path.name}"]
        if folder_id:
            cmd += ["-F", f"folderId={folder_id}"]
        cmd.append(f"https://{server}.gofile.io/uploadFile")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        data = json.loads(proc.stdout)
        d = data.get("data") or {}
        folder_id = d.get("parentFolder") or folder_id
        link = d.get("downloadPage") or link
        results.append({
            "file": path.name, "size": path.stat().st_size,
            "local_md5": local_md5, "remote_md5": d.get("md5"),
            "md5_match": d.get("md5") == local_md5, "link": d.get("downloadPage"),
        })
        log(f"gofile 上傳 {path.name}：MD5 {'一致' if results[-1]['md5_match'] else '不一致！'}")
    return {"link": link, "server": server, "files": results}


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="小說 TTS（Mini-GPT-SoVITS 真人男）")
    ap.add_argument("--file-path", type=Path, required=True)
    ap.add_argument("--name", required=True, help="輸出名稱（成品 1_<name>_<voice-label>.mp3）")
    ap.add_argument("--voice-label", default="真人男", help="成品檔名聲音標籤（換模型時改）")
    ap.add_argument("--start-chapter", type=int, default=None)
    ap.add_argument("--end-chapter", type=int, default=None)
    ap.add_argument("--limit-chars", type=int, default=None, help="只取前 N 字（驗證用）")
    ap.add_argument("--max-chars", type=int, default=15000, help="每段字數上限（預設 15000）")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=1234, help="逐句 seed 起點（實際 seed = 此值 + 全域句序）")
    ap.add_argument("--tempo", type=float, default=1.0)
    ap.add_argument("--quality", type=int, default=4)
    ap.add_argument("--max-size-mb", type=int, default=1024)
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--model", type=Path, default=BASE / "models/真人男-mini")
    ap.add_argument("--ref-audio", type=Path, default=REF_AUDIO, help="參考音檔（換聲音模型時一併換）")
    ap.add_argument("--ref-text", default=REF_TEXT, help="參考音檔對應文字")
    ap.add_argument("--max-rows", type=int, default=32,
                    help="Mini server --max-rows（預設 32；128 在共用 GPU 曾 CUDA illegal address）")
    ap.add_argument("--sentence-gap", type=float, default=SENTENCE_GAP_S, help="句間停頓秒數")
    ap.add_argument("--sentence-retries", type=int, default=3,
                    help="壞句（時長異常）換 seed 重生上限次數")
    ap.add_argument("--sentence-concurrency", type=int, default=1,
                    help="逐句請求並行數（預設 1 循序優先品質；並行較快但實測 CER 較差）")
    ap.add_argument("--sentence-candidates", type=int, default=1,
                    help="每句生成候選數，挑時長最正常者（預設 1）")
    ap.add_argument("--keep-server", action="store_true")
    ap.add_argument("--upload", action="store_true", help="合併後上傳 gofile")
    args = ap.parse_args()
    if not 1000 <= args.max_chars <= 30000:
        ap.error("--max-chars 必須在 1000–30000")

    t_start = time.time()
    raw = args.file_path.read_text(encoding="utf-8", errors="ignore")
    text = select_chapters(raw, args.start_chapter, args.end_chapter)
    text = filter_text(text)
    if args.limit_chars:
        text = text[: args.limit_chars]
    chunks = chunk_text(text, args.max_chars)
    total_chars = sum(len(c) for c in chunks)
    out_dir = args.output_dir or (BASE / "novel_tts/output" / f"{args.name}_{args.voice_label}")
    seg_dir = out_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    log(f"總字數 {total_chars:,}，切 {len(chunks)} 段（每段 <= {args.max_chars:,} 字），輸出 {out_dir}")

    proc = None
    synth_time = convert_time = 0.0
    skipped = 0
    total_sents = total_retries = 0
    sent_offsets, _acc = [], 0
    for c in chunks:
        sent_offsets.append(_acc)
        _acc += len(split_sentences(c))
    try:
        need = [i for i in range(len(chunks))
                if probe_duration(seg_dir / f"{i + 1:04d}.mp3") is None]
        if need:
            if health_ok(args.port):
                log(f"使用既有伺服器（port {args.port}）")
            else:
                t0 = time.time()
                proc = start_server(args.port, args.model, args.max_rows)
                log(f"伺服器啟動完成（{time.time() - t0:.1f}s）")
        for i, chunk in enumerate(chunks, start=1):
            seg = seg_dir / f"{i:04d}.mp3"
            if probe_duration(seg) is not None:
                skipped += 1
                log(f"段 {i}/{len(chunks)} 已完成，跳過（{len(chunk):,} 字）")
                continue
            t0 = time.time()
            wav_bytes, n_sents, n_retries = synth_chunk(
                args.port, chunk, args.seed, sent_offsets[i - 1],
                args.ref_audio, args.ref_text, args.sentence_gap, args.sentence_retries,
                args.sentence_concurrency, args.sentence_candidates)
            total_sents += n_sents
            total_retries += n_retries
            synth_time += time.time() - t0
            wav = seg_dir / f"{i:04d}.wav"
            wav.write_bytes(wav_bytes)
            t1 = time.time()
            wav_to_mp3(wav, seg, args.tempo, args.quality)
            convert_time += time.time() - t1
            wav.unlink()
            log(f"段 {i}/{len(chunks)} 完成：{len(chunk):,} 字/{n_sents} 句"
                f"（額外生成 {n_retries} 次），推論 {time.time() - t0:.1f}s，"
                f"MP3 {seg.stat().st_size / 1e6:.1f} MB")
    finally:
        if proc is not None and not args.keep_server:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            log("伺服器已關閉")

    segments = [seg_dir / f"{i + 1:04d}.mp3" for i in range(len(chunks))]
    t0 = time.time()
    merged = merge_segments(segments, out_dir, args.name, args.max_size_mb, args.voice_label)
    merge_time = time.time() - t0
    total_dur = sum(probe_duration(p) or 0 for p in merged)
    total_size = sum(p.stat().st_size for p in merged)
    summary = {
        "name": args.name, "chars": total_chars, "segments": len(chunks),
        "skipped": skipped, "sentences": total_sents,
        "sentence_extra_generations": total_retries, "synth_s": round(synth_time, 2),
        "convert_s": round(convert_time, 2), "merge_s": round(merge_time, 2),
        "total_s": round(time.time() - t_start, 2),
        "audio_s": round(total_dur, 2), "size_bytes": total_size,
        "chars_per_s_synth": round(total_chars / synth_time, 1) if synth_time else None,
        "outputs": [str(p) for p in merged],
    }
    if args.upload:
        summary["gofile"] = gofile_upload(merged)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"完成：{total_chars:,} 字 / {len(chunks)} 段（跳過 {skipped}），"
        f"推論 {synth_time:.1f}s、轉檔 {convert_time:.1f}s、合併 {merge_time:.1f}s、"
        f"總計 {summary['total_s']:.1f}s；成品 {len(merged)} 檔、"
        f"{total_dur / 60:.1f} 分鐘、{total_size / 1e6:.1f} MB")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
