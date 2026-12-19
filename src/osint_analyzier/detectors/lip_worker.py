"""Isolated MediaPipe + Auto-AVSR worker. Receives local paths, writes JSON only."""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

FPS = 25
SIDE = 768
WINDOW = 250
# MediaPipe left/right eye corners, nose tip, lips and extreme face edges.
POINTS = (33, 133, 362, 263, 1, 61, 291, 13, 14, 234, 454)


def decode(log_probs, tokens):
    ids = log_probs.argmax(axis=-1)
    keep = np.r_[True, ids[1:] != ids[:-1]] & (ids > 0) & (ids < len(tokens)-1)
    if not keep.any():
        return "", None
    text = "".join(tokens[i] for i in ids[keep]).replace("▁", " ").replace("<unk>", " [?] ")
    return " ".join(text.split()), round(float(np.exp(log_probs.max(axis=-1)[keep].mean())), 3)


def assisted(log_probs, tokens, pieces, words, first):
    """Bias plausible CTC alternatives near strong Whisper words, never replace the independent decode."""
    scores = log_probs.copy()
    changed = False
    for word in words:
        lo = max(0, round(word["start"]*FPS) - first - 3)
        hi = min(len(scores), round(word["end"]*FPS) - first + 3)
        if hi <= lo:
            continue
        text = "▁" + word["word"].strip().upper().strip(".,!?")
        while text:
            piece = next((text[:n] for n in range(min(24, len(text)), 0, -1) if text[:n] in pieces), None)
            if not piece:
                break
            if len(piece) > 1:
                index = pieces[piece]
                scores[lo:hi, index] = log_probs[lo:hi, index] + 1.25
                changed = True
            text = text[len(piece):]
    return decode(scores, tokens)[0] if changed else None


def geometry(face):
    p = np.array([(face[i].x, face[i].y) for i in POINTS]) * SIDE
    eyes = np.array([p[:2].mean(0), p[2:4].mean(0)])
    mouth = p[5:9].mean(0)
    width = np.linalg.norm(p[5]-p[6])
    distance = np.linalg.norm(eyes[0]-eyes[1])
    opening = np.linalg.norm(p[7]-p[8]) / max(1., width)
    nose = abs(np.dot(p[4]-eyes.mean(0), eyes[1]-eyes[0])) / max(1., distance**2)
    return mouth, distance, eyes, width, opening, nose


def associate(previous, current):
    """One-to-one nearest mouth assignment. Never try to identify a returning face."""
    pairs = []
    for key, (pos, size) in previous.items():
        for i, (point, scale, *_) in enumerate(current):
            cost = np.linalg.norm(point-pos) / max(size, 1) + abs(scale-size) / max(size, 1)
            if cost < .65:
                pairs.append((cost, key, i))
    assigned = {}
    for _, key, i in sorted(pairs):
        if i not in assigned and key not in assigned.values():
            assigned[i] = key
    return assigned


def patch(gray, geom, original_scale):
    import cv2
    mouth, dist, eyes, width, opening, yaw = geom
    if width*original_scale < 24 or width < 22 or dist < 30:
        return None, "too small"
    if yaw > .36 or abs(eyes[1,1]-eyes[0,1]) > dist*.55:
        return None, "oblique angle"
    # The Auto-AVSR training template has eyes approximately 54 pixels apart.
    a, b = (eyes[1]-eyes[0]) * (54 / dist**2)
    linear = np.array([[a,b],[-b,a]])
    matrix = np.column_stack((linear, 44 - linear @ mouth))
    crop = cv2.warpAffine(gray, matrix, (88, 88), flags=cv2.INTER_LINEAR)
    if crop.std() < 6 or cv2.Laplacian(crop, cv2.CV_32F).var() < 3:
        return None, "low detail"
    return crop, None


def frames(source, start, duration):
    args = ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", source]
    if duration is not None:
        args += ["-t", str(duration)]
    args += ["-an", "-vf", f"fps={FPS},scale={SIDE}:{SIDE}:force_original_aspect_ratio=decrease,"
             f"pad={SIDE}:{SIDE}:(ow-iw)/2:(oh-ih)/2,setsar=1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL) as proc:
        try:
            while data := proc.stdout.read(SIDE*SIDE*3):
                yield np.frombuffer(data, np.uint8).reshape(SIDE, SIDE, 3)
            if proc.wait():
                raise ValueError("FFmpeg could not decode video")
        finally:
            if proc.poll() is None:
                proc.kill()


def run(cfg):
    import cv2
    import mediapipe as mp
    import onnxruntime as ort

    folder = Path(cfg["models"])
    tokens = json.loads((folder/"tokens.json").read_text())
    pieces = {token:i for i,token in enumerate(tokens)}
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(folder/"lipread_ctc.int8.onnx"), opts, providers=["CPUExecutionProvider"])
    vision = mp.tasks.vision
    settings = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(folder/"face_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_faces=4)
    tracks, segments, rejected = {}, [], Counter()
    count = serial = 0
    scale = min(1., cfg["resolution"]/SIDE)

    def finish(key):
        samples = tracks[key]["samples"]
        tracks[key]["samples"] = []
        if not samples:
            return
        first, last = samples[0][0], samples[-1][0]
        length = last-first+1
        if length < 20 or len(samples) < .8*length:
            rejected["short or intermittent track"] += len(samples)
            return
        times, patches, gaps, centers = zip(*samples)
        openness = np.interp(np.arange(first, last+1), times, gaps)
        movement = np.percentile(openness, 95)-np.percentile(openness, 5)
        if movement < .055:
            rejected["little mouth movement"] += len(samples)
            return
        video = np.empty((length,88,88), np.float32)
        for i, (t, crop) in enumerate(zip(times, patches)):
            video[t-first] = crop
            if i and t-times[i-1] > 1:
                for j in range(times[i-1]+1,t):
                    ratio = (j-times[i-1])/(t-times[i-1])
                    video[j-first] = (1-ratio)*patches[i-1] + ratio*crop
        tensor = (video/255 - .421)/.165
        logits = session.run(["log_probs"], {"video": tensor[None,None]})[0]
        text, score = decode(logits, tokens)
        guided = assisted(logits, tokens, pieces, cfg["words"], first) if cfg.get("words") else None
        segments.append({"track": key, "assisted": guided, "start": first/FPS, "end": (last+1)/FPS,
                         "text": text, "token_score": score, "usable_fraction": round(len(samples)/length, 3),
                         "motion": round(float(movement), 3), "_opening": openness.tolist(),
                         "path": [[t/FPS, *xy] for t,xy in zip(times[::4], centers[::4])]})

    with vision.FaceLandmarker.create_from_options(settings) as detector:
        for index, frame in enumerate(frames(cfg["video"], cfg["start"], cfg["duration"])):
            count += 1
            result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame), index*40)
            geoms = [geometry(face) for face in result.face_landmarks]
            for key in list(tracks):
                if index-tracks[key]["last"] > 4:
                    finish(key)
                    del tracks[key]
            assignment = associate({k: t["pos"] for k,t in tracks.items()}, geoms)
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            for i, geom in enumerate(geoms):
                key = assignment.get(i)
                if key is None:
                    serial += 1
                    key = f"Face {serial}"
                    tracks[key] = {"samples": []}
                track = tracks[key]
                track.update(last=index, pos=geom[:2])
                samples = track["samples"]
                if samples and (index-samples[-1][0] > 4 or index-samples[0][0] >= WINDOW):
                    finish(key)
                    samples = track["samples"]
                crop, reason = patch(gray, geom, scale)
                if reason:
                    rejected[reason] += 1
                    continue
                # Normalized position in the square letterbox, for in-browser review only.
                center = [round(float(v/SIDE), 4) for v in (*geom[0], geom[1])]
                samples.append((index, crop, float(geom[4]), center))
        for key in tracks:
            finish(key)
    if not count:
        raise ValueError("No video frames in the selected interval")
    return {"frames": count, "tracks": serial, "rejected_frames": dict(rejected),
            "segments": sorted(segments, key=lambda r: r["start"])}


if __name__ == "__main__":
    print(json.dumps(run(json.load(sys.stdin)), allow_nan=False))
