#!/usr/bin/env python3
"""小說 TTS 工作流（Mini-GPT-SoVITS 真人男）。

讀 TXT -> 文字過濾 -> 依句子邊界切段（預設每段 <=15,000 字）
-> 逐段呼叫 Mini API -> WAV 立即清靜音轉 MP3 -> 合併分片（預設 <=1GB）
-> 可選 gofile 上傳（單一資料夾、MD5 驗證）。已完成段自動跳過（斷點續跑）。

後處理參數沿用原版 local_tts/finish_audio.py：
靜音步驟 0.5:-30,2.0:-20、volume 1.0、tempo 1.0、libmp3lame q:a=4、
合併命名 1_<名稱>_真人男.mp3。文字規則沿用 batch_tts.filter_text 的
圈號數字與阿拉伯數字轉中文；差異：英文保留唸出（Mini 前端支援），
全大寫縮寫逐字母唸（03 上舊版 filter_text 會刪英文，不沿用）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path.home() / "agents" / "Mini-GPT-SoVITS"
REF_AUDIO = Path.home() / "agents/GPT-SoVITS/local_tts/assets/Data/真人男/还是你来吧，我突然间觉得好像也没有那么迫切的想要脱单了。.wav"
REF_TEXT = "还是你来吧，我突然间觉得好像也没有那么迫切的想要脱单了。"
FFMPEG = BASE / "ffmpeg-shared/bin/ffmpeg"
FFPROBE = BASE / "ffmpeg-shared/bin/ffprobe"
SILENCE_STEPS = [(0.5, -30), (2.0, -20)]  # finish_audio.DEFAULT_SILENCE_STEPS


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
                   max_size_mb: int) -> list[Path]:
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
        output = out_dir / f"{index}_{name}_真人男.mp3"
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


def start_server(port: int, model: Path) -> subprocess.Popen:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(BASE / "ffmpeg-shared/lib")
    log_file = open(BASE / "novel_tts" / "server.log", "ab")
    proc = subprocess.Popen(
        [str(BASE / ".venv/bin/mini-gpt-sovits"), "--model", str(model),
         "--port", str(port), "--max-rows", "128"],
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


def synth(port: int, text: str, seed: int, retries: int = 3) -> bytes:
    body = json.dumps({
        "input": text, "ref_audio": str(REF_AUDIO), "ref_text": REF_TEXT,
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
    ap.add_argument("--name", required=True, help="輸出名稱（成品 1_<name>_真人男.mp3）")
    ap.add_argument("--start-chapter", type=int, default=None)
    ap.add_argument("--end-chapter", type=int, default=None)
    ap.add_argument("--limit-chars", type=int, default=None, help="只取前 N 字（驗證用）")
    ap.add_argument("--max-chars", type=int, default=15000, help="每段字數上限（預設 15000）")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tempo", type=float, default=1.0)
    ap.add_argument("--quality", type=int, default=4)
    ap.add_argument("--max-size-mb", type=int, default=1024)
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--model", type=Path, default=BASE / "models/真人男-mini")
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
    out_dir = args.output_dir or (BASE / "novel_tts/output" / f"{args.name}_真人男")
    seg_dir = out_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    log(f"總字數 {total_chars:,}，切 {len(chunks)} 段（每段 <= {args.max_chars:,} 字），輸出 {out_dir}")

    proc = None
    synth_time = convert_time = 0.0
    skipped = 0
    try:
        need = [i for i in range(len(chunks))
                if probe_duration(seg_dir / f"{i + 1:04d}.mp3") is None]
        if need:
            if health_ok(args.port):
                log(f"使用既有伺服器（port {args.port}）")
            else:
                t0 = time.time()
                proc = start_server(args.port, args.model)
                log(f"伺服器啟動完成（{time.time() - t0:.1f}s）")
        for i, chunk in enumerate(chunks, start=1):
            seg = seg_dir / f"{i:04d}.mp3"
            if probe_duration(seg) is not None:
                skipped += 1
                log(f"段 {i}/{len(chunks)} 已完成，跳過（{len(chunk):,} 字）")
                continue
            t0 = time.time()
            wav_bytes = synth(args.port, chunk, args.seed)
            synth_time += time.time() - t0
            wav = seg_dir / f"{i:04d}.wav"
            wav.write_bytes(wav_bytes)
            t1 = time.time()
            wav_to_mp3(wav, seg, args.tempo, args.quality)
            convert_time += time.time() - t1
            wav.unlink()
            log(f"段 {i}/{len(chunks)} 完成：{len(chunk):,} 字，推論 {time.time() - t0:.1f}s，"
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
    merged = merge_segments(segments, out_dir, args.name, args.max_size_mb)
    merge_time = time.time() - t0
    total_dur = sum(probe_duration(p) or 0 for p in merged)
    total_size = sum(p.stat().st_size for p in merged)
    summary = {
        "name": args.name, "chars": total_chars, "segments": len(chunks),
        "skipped": skipped, "synth_s": round(synth_time, 2),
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
