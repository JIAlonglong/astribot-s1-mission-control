from __future__ import annotations

"""Build the December 13 PureWAM-S1 package from local recordings only."""

import json
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    ImageFont = None


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "rollout_videos"
OUTPUT = ROOT / "paper_showcase_20261213"
PREFIX = "live_20261213_"
CHECKPOINT = "policy_step_00012000.pt"
TASKS = {
    "task1a": ("task1_prompt_switch", "Task 1", "Prompt switching / 提示切换",
               "175924_0ecb 180117_11aa 180603_d2b0 180859_841e 181208_353a 181336_82a1"),
    "task_multi_obj": ("task2_multi_object", "Task 2", "Multi-object + K=8 / 多物体与世界模型",
                       "211459_2473 211808_a0ae 211956_8537 212119_685b 212451_2acf"),
    "icl_layout_swap": ("icl_b_layout_swap", "ICL-B", "Layout swap / 布局互换",
                        "193209_8729 193428_1d8d 193718_8c5a"),
    "stage0": ("stage0_safety_check", "Stage 0", "Safety check / 安全检查", "175518_90e0"),
}
OBJECTS = {
    "ep000016": "Cola Can", "ep000056": "Corn", "ep000360": "Plush Carrot",
    "ep000276": "Croissant", "ep000447": "Plush Carrot", "ep000304": "Pumpkin",
    "ep000322": "Donut",
}
REFS = {
    "205116_e023": "Swapped layout, lightweight tall can tipped on finger contact / 互换布局，手指轻碰使轻质高罐倾倒",
    "210916_ad58": "Swapped layout, cross-side hesitation / 互换布局，跨侧抓取犹豫",
    "213904_0e5d": "Rare object miss (n=1 training demo) / 稀有物体未抓取（单条训练示范）",
}
INTERNAL = "Optional internal engineering diagnostics only. Excluded from main paper metrics."
REF_FILES = ("rollout_side_by_side.mp4", "rollout_3view.mp4", "trial_meta.json")
MAIN_FILES = REF_FILES + ("rollout_3panel.mp4", "rollout_head.mp4", "model_rollout.mp4")
SETUP = {
    "hud_overlay.jpg": "HUD overlay / 状态叠加图",
    "traj_overlay_verify.jpg": "Trajectory verification / 轨迹核验",
    "head.jpg": "Head camera / 头部相机",
}

BOARDS = [
    ("fig1_task1_prompt_switch",
     "Task 1: Zero-Recording Cross-Scene Prompt Switching (Frozen Policy, Seen Dark Mat -> Unseen Bright Mat)",
     [("175924_0ecb", "ep000016 (Cola Can) -> Live 175924_0ecb"),
      ("181208_353a", "ep000056 (Corn) -> Live 181208_353a")],
     "With the policy frozen, switching the demonstration from ep000016 to ep000056 changes "
     "the target from the cola can to the corn on the unseen bright mat.",
     "策略保持冻结。在未见过的亮色桌垫上，示范从 ep000016 切换到 ep000056 后，抓取目标从可乐罐变为玉米。"),
    ("fig2_task2_multi_object_wm",
     "Task 2: Zero-Recording Multi-Object Generalization with Joint World-Model Rollouts (K=8, CFG=3.5)",
     [("211459_2473", "Plush Carrot (Swapped Layout) · ep000360 · 211459_2473"),
      ("211808_a0ae", "Croissant · ep000276 · 211808_a0ae"),
      ("212119_685b", "Plush Carrot · ep000447 · 212119_685b"),
      ("212451_2acf", "Pumpkin (n=1 Train Demo) · ep000304 · 212451_2acf")],
     "Each row pairs a demonstration with real-robot execution and a joint world-model prediction "
     "(rightmost column, K=8, CFG=3.5). The pumpkin appears in one training demonstration.",
     "每行依次展示示范、真机执行与联合世界模型预测（最右列，K=8，CFG=3.5）。训练集中仅有一条南瓜示范。"),
    ("fig3_iclb_layout_swap",
     "ICL-B: Layout-Swap Semantic Generalization Under Identical Prompt (pnp_0827_ep000056, Corn)",
     [("181208_353a", "Canonical Layout (Right-Hand Grasp) · 181208_353a"),
      ("193209_8729", "Swapped Layout (Object Relocation) · 193209_8729")],
     "The robot retrieves the corn in both layouts under the same ep000056 demonstration. "
     "CFG is 2.0 in the canonical layout and 3.0 in the swapped layout.",
     "两种布局均使用相同的 ep000056 示范，机器人在物体换位后仍抓取玉米。标准布局与互换布局的 CFG 分别为 2.0 和 3.0。"),
]

W, H = 576, 324
MARGIN, GAP = 36, 16
SLATE = (29, 45, 64)
BORDER = (216, 222, 230)


def probe(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or min(fps, frames, width, height) <= 0:
            raise ValueError("Invalid video metadata for " + str(path))
        return dict(duration_s=round(frames / fps, 6), fps=fps, frames=frames,
                    width=width, height=height, size_mb=round(path.stat().st_size / 1e6, 6))
    finally:
        cap.release()


@lru_cache(maxsize=48)
def sample_frame(video_path: Path, frac: float) -> np.ndarray:
    """Return an RGB panel, preserving the complete square model composite."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if n < 1 or not 0 <= frac <= 1:
            raise ValueError("Invalid sample for " + str(video_path))
        index = int(round((n - 1) * frac))
        ok = False
        try:
            if cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                ok, frame = cap.read()
        except cv2.error:
            ok = False
        if not ok:
            cap.release()
            cap = cv2.VideoCapture(str(video_path))
            if not all(cap.grab() for _ in range(index)):
                raise IOError("Cannot seek " + str(video_path))
            ok, frame = cap.read()
        if not ok:
            raise IOError("Cannot decode " + str(video_path))
    finally:
        cap.release()

    if video_path.name == "rollout_head.mp4" and (w, h) == (1280, 764):
        frame = frame[44:, :]
    width = H if video_path.name == "model_rollout.mp4" else W
    panel = cv2.resize(frame, (width, H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)


@lru_cache(maxsize=None)
def font(size: int, bold: bool):
    if ImageFont:
        try:
            return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        except OSError:
            pass
    return None


def label(canvas, text, x, y, width, size, bold=False, center=False):
    """Draw a single line within its allotted width, centered vertically."""
    face = font(size, bold)
    if face:
        while face.getlength(text) > width:
            size -= 1
            face = font(size, bold)
        if center:
            x += int((width - face.getlength(text)) / 2)
        patch = canvas[y-size:y+size, x:x+width]
        img = Image.fromarray(patch)
        ImageDraw.Draw(img).text((0, size), text, font=face, fill=SLATE, anchor="lm")
        patch[:] = np.asarray(img)
    else:
        text = text.replace("·", "|")
        style = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 2 if bold else 1
        base = cv2.getTextSize(text, style, 1, thickness)[0][0]
        scale = min(size / 30, width / base)
        tw, th = cv2.getTextSize(text, style, scale, thickness)[0]
        if center:
            x += (width - tw) // 2
        cv2.putText(canvas, text, (x, y + th // 2), style, scale, SLATE, thickness, cv2.LINE_AA)


def panels(source: Path, prompt_id: str, board=0, diagnostic=False):
    prompt = source / ("prompt_used_" + prompt_id + ".mp4")
    head = source / "rollout_head.mp4"
    model = source / "model_rollout.mp4"
    first = "Identical Prompt ep000056" if board == 3 else "Prompt"
    result = [(first, sample_frame(prompt, .50))]
    if diagnostic:
        steps = [("Start", .08), ("Approach", .38), ("Interaction", .68), ("End", .92)]
    elif board == 2:
        steps = [("Start", .08), ("Grasp", .65), ("Place", .92)]
    else:
        steps = [("Start" if board else "t=0 (Start)", .08), ("Approach", .38),
                 ("Grasp", .68), ("Place in Basket" if board else "Place", .92)]
    result.extend((name, sample_frame(head, frac)) for name, frac in steps)
    if not diagnostic and (board == 2 or (not board and model.exists())):
        name = "Model Video Rollout (K=8)" if board else "Model Rollout (K=8)"
        result.append((name, sample_frame(model, .55)))
    return result


def render(path: Path, title: str, rows: list):
    widths = [frame.shape[1] for _, frame in rows[0][1]]
    width = sum(widths) + GAP * (len(widths) - 1) + 2 * MARGIN
    row_height = H + 86
    height = 146 + len(rows) * row_height
    canvas = np.full((height, width, 3), 255, np.uint8)
    label(canvas, title, MARGIN, 52, width - 2 * MARGIN, 42, True)
    canvas[98:100, MARGIN:-MARGIN] = BORDER
    x = MARGIN
    for (name, _), w in zip(rows[0][1], widths):
        label(canvas, name, x, 133, w, 30, center=True)
        x += w + GAP
    for i, (caption, cells) in enumerate(rows):
        y = 146 + i * row_height
        if caption:
            label(canvas, caption, MARGIN, y + 30, width - 2 * MARGIN, 31, True)
        y += 62 if caption else 18
        x = MARGIN
        for _, frame in cells:
            w = frame.shape[1]
            canvas[y-2:y+H+2, x-2:x+w+2] = BORDER
            canvas[y:y+H, x:x+w] = frame
            x += w + GAP
    if not rows[0][0]:
        canvas = canvas[:-44]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
        raise IOError(str(path))


def select_trials() -> dict:
    selected = {}
    wanted = {uid: stage for stage, spec in TASKS.items() for uid in spec[3].split()}
    with (ROOT / "mission_control/trials.jsonl").open(encoding="utf-8") as log:
        for line in log:
            if not line.strip():
                continue
            row = json.loads(line)
            tid = row["trial_id"]
            if not tid.startswith(PREFIX):
                continue
            uid = tid[len(PREFIX):]
            if uid not in wanted and uid not in REFS:
                continue
            if uid in selected:
                raise ValueError("Duplicate record " + tid)
            if uid in wanted and (row["stage"] != wanted[uid] or row["outcome"] != "success"):
                raise ValueError("Unexpected stage or outcome for " + tid)
            if uid in REFS and row["outcome"] == "success":
                raise ValueError("Unexpected diagnostic record " + tid)
            selected[uid] = row
    missing = (set(wanted) | set(REFS)) - selected.keys()
    if missing:
        raise ValueError("Missing records " + str(sorted(missing)))
    return selected


def export_trial(out: Path, uid: str, row: dict) -> dict:
    tid = row["trial_id"]
    source = SOURCE / tid
    prompt = row["prompt_id"]
    obj = OBJECTS[prompt.split("_")[-1]]
    diagnostic = uid in REFS
    if diagnostic:
        folder = Path("optional_failure_refs")
        strip = folder / (tid + "_strip.png")
        names = REF_FILES + tuple(sorted(p.name for p in source.glob("prompt_used_*.mp4")))
        title = f"Optional internal engineering diagnostic · {obj} · {uid} · Excluded from paper metrics"
    else:
        stage = row["stage"]
        slug, task, _, _ = TASKS[stage]
        folder = Path("videos") / slug
        strip = Path("figures/strips") / f"{stage}_{tid}.png"
        names = MAIN_FILES + tuple(sorted(p.name for p in source.glob("prompt_used_*.mp4")))
        title = f"{task} · {obj} · {uid} · CFG {row['cfg']}"
    dest = out / folder / tid
    dest.mkdir(parents=True)
    entry = dict(trial_id=tid, object=obj, prompt_id=prompt, layout=row["layout_tag"],
                 cfg=row["cfg"], video_denoise_steps=row["video_denoise_steps"],
                 directory=str(folder / tid), strip=str(strip), videos={})
    if diagnostic:
        entry["note"] = REFS[uid]
    elif uid == "212451_2acf":
        entry["training_demos"] = 1
    for name in names:
        if not (source / name).is_file():
            continue
        copied = Path(shutil.copy2(source / name, dest / name))
        relative = str(copied.relative_to(out))
        if copied.suffix == ".mp4":
            entry["videos"][relative] = probe(copied)
        else:
            entry["trial_meta"] = relative
    render(out / strip, title, [("", panels(source, prompt, diagnostic=diagnostic))])
    return entry


def readme(data: dict) -> str:
    lines = [
        "# PureWAM-S1 · Zero-recording generalization / 零现场采集泛化",
        "",
        "Frozen checkpoint `policy_step_00012000.pt` · 0 fine-tuning steps · 0 on-site "
        "teleoperation or demonstration captures. Hardware safety locks remained enabled. "
        "Training demonstrations show the familiar dark mat. Live execution uses an unseen bright mat.",
        "",
        "冻结策略权重 `policy_step_00012000.pt`，微调步数为零，现场遥操作与示范采集均为零，"
        "硬件安全锁保持启用。训练示范使用熟悉的深色桌垫，真机执行使用未见过的亮色桌垫。",
        "",
        "The real-robot qualitative showcase covers Task 1, Task 2 and ICL-B, plus the Stage 0 "
        "safety check. ICL-A (CFG / counterfactual causal ablation) is evaluated in simulation "
        "and intentionally omitted from the real-robot quantitative summary.",
        "",
        "真机定性展示涵盖任务一、任务二、ICL-B 和阶段零安全检查。ICL-A（CFG / 反事实因果消融）"
        "在仿真中评估，因此有意从真机定量汇总中省略。",
        "",
        "## Paper figures / 论文主图",
        "",
        "| Figure / 主图 | Caption | 中文图注 |",
        "|---|---|---|",
    ]
    for i, board in enumerate(data["figures"]["boards"], 1):
        lines.append(f"| [Fig. {i}]({board['path']}) | {board['caption_en']} | {board['caption_zh']} |")
    lines.extend([
        "", "## Recordings / 录像",
        "", "Run IDs link to the source copies. Panel labels mark fixed sampling positions, "
        "so contact and release can occur between frames. "
        "See [manifest.json](manifest.json) for per-video metadata.",
        "", "点击编号可查看录像副本。分镜按固定时间位置抽帧，接触与松爪可能发生在相邻画面之间。"
        "逐段视频参数见清单。",
    ])
    for stage, entries in data["tasks"].items():
        _, task, description, _ = TASKS[stage]
        lines.extend(["", f"### {task} · {description}", "",
                      "| Run / 编号 | Object / 物体 | Prompt / 提示 | Layout / 布局 | CFG | Media / 素材 |",
                      "|---|---|---|---|---|---|"])
        for item in entries:
            uid = item["trial_id"][len(PREFIX):]
            obj = item["object"]
            if "training_demos" in item:
                obj += " (n=1 train demo)"
            links = [f"[Strip]({item['strip']})"]
            for path in item["videos"]:
                key = Path(path).stem
                name = "Prompt" if key.startswith("prompt_used") else key.replace("rollout_", "")
                links.append(f"[{name}]({path})")
            lines.append(f"| [{uid}]({item['directory']}/) | {obj} | {item['prompt_id']} | "
                         f"{item['layout']} | {item['cfg']} | {' · '.join(links)} |")
    lines.extend(["", "## Prompt Videos / 各任务对应 Prompt 示范视频", "",
                  "| Prompt UID | Object / 物体 | Used In / 对应任务 | Video / 文件 |",
                  "|---|---|---|---|"])
    for pinfo in data["prompts"]:
        lines.append(f"| `{pinfo['prompt_id']}` | {pinfo['object']} | {pinfo['used_in']} | [{Path(pinfo['path']).name}]({pinfo['path']}) |")
    lines.extend(["", "## Setup / 场景与设备", "", "| Image / 图像 | View / 内容 |", "|---|---|"])
    for path in data["figures"]["setup"]:
        name = Path(path).name
        lines.append(f"| [{name}]({path}) | {SETUP[name]} |")
    lines.extend(["", "<details>", "<summary>Optional internal engineering diagnostics / 可选内部工程诊断</summary>",
                  "", INTERNAL + " 仅供内部工程诊断，不纳入论文主文指标。", ""])
    for item in data["optional_failure_refs"]["clips"]:
        lines.append(f"- [{item['trial_id']}]({item['directory']}/) · {item['object']} · "
                     f"{item['note']} · [Strip / 分镜]({item['strip']})")
    lines.extend(["", "</details>", ""])
    return "\n".join(lines)


def build(out: Path):
    records = select_trials()
    data = {
        "model_checkpoint": CHECKPOINT,
        "evaluation_scope": {
            "setting": "PureWAM-S1 real-robot qualitative showcase, seen dark mat to unseen bright mat",
            "fine_tuning_steps": 0, "on_site_demo_capture": False, "on_site_teleoperation": False,
            "hardware_safety_locks": "enabled",
            "icl_a": "CFG / counterfactual causal ablation evaluated in simulation only",
        },
        "tasks": {}, "prompts": [], "figures": {"boards": [], "setup": []},
        "optional_failure_refs": {"scope": INTERNAL, "clips": []},
    }
    prompt_sources = {}
    prompt_tasks = {}
    for stage, spec in TASKS.items():
        data["tasks"][stage] = [export_trial(out, uid, records[uid]) for uid in spec[3].split()]
        for uid in spec[3].split():
            pid = records[uid]["prompt_id"]
            prompt_sources.setdefault(pid, SOURCE / records[uid]["trial_id"] / f"prompt_used_{pid}.mp4")
            prompt_tasks.setdefault(pid, []).append(spec[1])
    for uid in REFS:
        data["optional_failure_refs"]["clips"].append(export_trial(out, uid, records[uid]))
        pid = records[uid]["prompt_id"]
        prompt_sources.setdefault(pid, SOURCE / records[uid]["trial_id"] / f"prompt_used_{pid}.mp4")
        prompt_tasks.setdefault(pid, []).append("Optional Ref")
    (out / "prompts").mkdir()
    for pid in sorted(prompt_sources):
        src_p = prompt_sources[pid]
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing prompt video: {src_p}")
        obj = OBJECTS[pid.split("_")[-1]]
        slug_obj = obj.lower().replace(" ", "_")
        rel_p = Path("prompts") / f"{pid}_{slug_obj}.mp4"
        shutil.copy2(src_p, out / rel_p)
        meta = probe(out / rel_p)
        used = ", ".join(dict.fromkeys(prompt_tasks[pid]))
        data["prompts"].append(dict(prompt_id=pid, object=obj, used_in=used, path=str(rel_p), **meta))
    for number, (name, title, row_specs, en, zh) in enumerate(BOARDS, 1):
        path = Path("figures") / (name + ".png")
        rows = [(caption, panels(SOURCE / records[uid]["trial_id"], records[uid]["prompt_id"], number))
                for uid, caption in row_specs]
        render(out / path, title, rows)
        data["figures"]["boards"].append(dict(path=str(path), title=title, caption_en=en,
                                               caption_zh=zh, trials=[PREFIX + uid for uid, _ in row_specs]))
    (out / "figures/setup").mkdir()
    for name in SETUP:
        src = ROOT / "stage0_out" / name
        if src.is_file():
            path = Path("figures/setup") / name
            shutil.copy2(src, out / path)
            data["figures"]["setup"].append(str(path))
    (out / "README.md").write_text(readme(data), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")


def main():
    # Stage beside the destination. A decode or copy error leaves the prior package intact.
    if OUTPUT.is_symlink() or (OUTPUT.exists() and not OUTPUT.is_dir()):
        raise ValueError("Expected a regular output directory")
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".showcase-") as temp:
        staged = Path(temp) / "new"
        build(staged)
        previous = Path(temp) / "previous"
        # Replace only generated entries, leaving unrelated top-level files alone.
        previous.mkdir()
        OUTPUT.mkdir(exist_ok=True)
        installed = []
        try:
            for item in sorted(staged.iterdir()):
                target = OUTPUT / item.name
                if target.exists() or target.is_symlink():
                    target.rename(previous / item.name)
                item.rename(target)
                installed.append(target)
        except BaseException:
            for target in installed:
                target.rename(staged / target.name)
            for old in previous.iterdir():
                old.rename(OUTPUT / old.name)
            raise
    print(OUTPUT)


if __name__ == "__main__":
    main()
