# Owner: Ashutosh — Steps 3 and 3b: pose-conditioned video generation (AnimateDiff + ControlNet) with provenance,
# and the same-pose / four-prompt demo.
"""Step 3 - Generate synthetic clips that keep the real motion but change the scene.

For each chosen TRAINING clip:
  pose of every frame -> OpenPose skeleton images -> AnimateDiff + ControlNet(openpose)
  + a random prompt (actor, background, lighting) -> 16 new frames, same action label.

Every clip gets a provenance record (source clip, prompt, seed, model versions, settings).

Step 3b (--same-pose-demo): for one training clip per class, every prompt reuses the same skeleton frames and the
same seed, so the prompt is the only thing that changes. These clips are a demonstration, not part of the 300-clip set.
Output: results/outputs/synthetic/same_pose_demo/

Run:
  python generate_videos.py                         # AnimateDiff, budget from config.yaml (the 300-clip set)
  python generate_videos.py --same-pose-demo        # step 3b: same skeleton, four prompts
  python generate_videos.py --budget 30 --conditioning-scale 0.5 --tag cs0.5   # ablation
  python generate_videos.py --backbone svd --budget 30                          # SVD-XT comparison
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from common import (ROOT, PATHS, center_crop_time, ensure_dirs, frames_to_gray_small, load_config,
                    load_manifest, write_mp4)
from pose_utils import draw_openpose, fill_gaps, to_openpose18


def model_revision(repo):
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(repo).sha
    except Exception:
        return "unknown"


def pick_sources(cfg, budget):
    """Balanced list of training clips with a reliable pose, repeated with new prompts if needed."""
    df = load_manifest()
    pose = pd.read_csv(PATHS["manifest"] / "pose_index.csv")
    good = pose[pose.detection_rate >= cfg["pose"]["min_detection_rate"]].merge(
        df[["clip_id", "label", "path"]], on="clip_id")
    rng = np.random.default_rng(cfg["generation"]["seed"])
    classes = sorted(good.action.unique())
    per_class = budget // len(classes)
    jobs = []
    for action in classes:
        pool = good[good.action == action].sample(frac=1, random_state=int(rng.integers(1 << 30)))
        reps = int(np.ceil(per_class / len(pool)))
        jobs += list(pd.concat([pool] * reps).head(per_class).itertuples())
    return jobs


def make_prompt(cfg, action, rng):
    g = cfg["generation"]
    parts = dict(actor=str(rng.choice(g["actors"])), background=str(rng.choice(g["backgrounds"])),
                 lighting=str(rng.choice(g["lighting"])), verb=g["verbs"].get(action, action))
    return g["prompt_template"].format(**parts), parts


def skeleton_frames(clip_id, cfg):
    g = cfg["generation"]
    lms = fill_gaps(np.load(PATHS["pose"] / f"{clip_id}.npz")["landmarks"])
    lms = center_crop_time(lms, cfg["clips"]["num_frames"])
    return [draw_openpose(to_openpose18(l), g["width"], g["height"]) for l in lms]


def load_animatediff(cfg):
    from diffusers import (AnimateDiffControlNetPipeline, ControlNetModel, DPMSolverMultistepScheduler,
                           LCMScheduler, MotionAdapter)
    g = cfg["generation"]
    adapter = MotionAdapter.from_pretrained(g["motion_adapter"], torch_dtype=torch.float16, variant="fp16")
    controlnet = ControlNetModel.from_pretrained(g["controlnet"], torch_dtype=torch.float16, variant="fp16")
    pipe = AnimateDiffControlNetPipeline.from_pretrained(
        g["base_model"], motion_adapter=adapter, controlnet=controlnet, torch_dtype=torch.float16)
    if g["sampler"] == "lcm":   # AnimateLCM: consistency-distilled motion module, ~6 steps
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config, beta_schedule="linear")
        pipe.load_lora_weights(g["lcm_lora"], weight_name=g["lcm_lora_file"], adapter_name="lcm-lora")
        pipe.set_adapters(["lcm-lora"], [0.8])
    else:                       # plain AnimateDiff with DPM++ 2M Karras
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, beta_schedule="linear", algorithm_type="dpmsolver++", use_karras_sigmas=True)
    pipe.vae.enable_slicing()          # decode frames one at a time to fit in 8 GB
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_animatediff(pipe, cfg, skeletons, prompt, seed, cond_scale):
    g = cfg["generation"]
    out = pipe(prompt=prompt, negative_prompt=g["negative_prompt"], num_frames=len(skeletons),
               width=g["width"], height=g["height"],
               conditioning_frames=[Image.fromarray(s) for s in skeletons],
               num_inference_steps=g["steps"], guidance_scale=g["guidance_scale"],
               controlnet_conditioning_scale=cond_scale, decode_chunk_size=4,
               generator=torch.Generator("cuda").manual_seed(seed))
    return [np.asarray(f.convert("RGB")) for f in out.frames[0]]


class SVDGenerator:
    """SVD-XT has no pose input: the first frame is drawn by SD1.5 + ControlNet from frame-0's pose,
    then SVD animates that image. Motion therefore is NOT tied to the source pose sequence."""

    def __init__(self, cfg):
        from diffusers import (ControlNetModel, StableDiffusionControlNetPipeline,
                               StableVideoDiffusionPipeline)
        g = cfg["generation"]
        controlnet = ControlNetModel.from_pretrained(g["controlnet"], torch_dtype=torch.float16, variant="fp16")
        self.img = StableDiffusionControlNetPipeline.from_pretrained(
            g["base_model"], controlnet=controlnet, torch_dtype=torch.float16,
            safety_checker=None, requires_safety_checker=False)
        self.img.enable_model_cpu_offload()
        self.vid = StableVideoDiffusionPipeline.from_pretrained(g["svd_model"], torch_dtype=torch.float16,
                                                                variant="fp16")
        self.vid.enable_model_cpu_offload()
        for p in (self.img, self.vid):
            p.set_progress_bar_config(disable=True)
        self.cfg = cfg

    def __call__(self, skeletons, prompt, seed, cond_scale):
        g = self.cfg["generation"]
        gen = torch.Generator("cpu").manual_seed(seed)
        first = self.img(prompt=prompt, negative_prompt=g["negative_prompt"], image=Image.fromarray(skeletons[0]),
                         width=g["width"], height=g["height"], num_inference_steps=g["steps"],
                         guidance_scale=g["guidance_scale"], controlnet_conditioning_scale=cond_scale,
                         generator=gen).images[0]
        frames = self.vid(first, width=g["width"], height=g["height"], num_frames=len(skeletons),
                          decode_chunk_size=2, motion_bucket_id=160, fps=7, generator=gen).frames[0]
        return [np.asarray(f.convert("RGB")) for f in frames]


# ---------------------------------------------------------------- step 3b: same pose, four prompts

def pick_demo_sources(cfg):
    """One training clip per class with a pose in every frame, chosen at random with a fixed seed."""
    pose = pd.read_csv(PATHS["manifest"] / "pose_index.csv")
    full = pose[pose.detection_rate >= 1.0]
    rng = np.random.default_rng(cfg["same_pose_demo"]["seed"])
    return {action: rows.clip_id.iloc[int(rng.integers(len(rows)))]
            for action, rows in full.groupby("action")}


def same_pose_demo(cfg):
    demo, g = cfg["same_pose_demo"], cfg["generation"]
    out_dir = PATHS["synthetic"] / "same_pose_demo"
    for sub in ("videos", "clips", "pose_videos"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    sources = pick_demo_sources(cfg)
    jobs = [(action, clip_id, k, parts) for action, clip_id in sources.items()
            for k, parts in enumerate(demo["prompts"], start=1)]
    todo = [job for job in jobs if not (out_dir / "videos" / f"{job[0]}_prompt{job[2]}.mp4").exists()]
    print(f"Sources: {sources}")
    print(f"{len(jobs)} demo clips planned, {len(jobs) - len(todo)} already done.")
    if not todo:
        return

    pipe = load_animatediff(cfg)
    for action, clip_id, k, parts in todo:
        name = f"{action}_prompt{k}"
        skeletons = skeleton_frames(clip_id, cfg)
        parts = dict(parts, verb=g["verbs"][action])
        prompt = g["prompt_template"].format(**parts)
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        frames = generate_animatediff(pipe, cfg, skeletons, prompt, demo["seed"], g["conditioning_scale"])
        seconds = time.time() - start

        np.save(out_dir / "clips" / f"{name}.npy",
                frames_to_gray_small(frames, cfg["clips"]["height"], cfg["clips"]["width"]))
        write_mp4(out_dir / "pose_videos" / f"{action}.mp4", np.stack(skeletons))
        write_mp4(out_dir / "videos" / f"{name}.mp4", np.stack(frames))
        record = dict(name=name, source_clip_id=clip_id, action=action, prompt=prompt, prompt_parts=parts,
                      seed=demo["seed"], steps=g["steps"], guidance_scale=g["guidance_scale"],
                      conditioning_scale=g["conditioning_scale"], seconds=round(seconds, 2),
                      peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                      created=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(out_dir / "provenance.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"  {name}: {seconds:.1f} s  {prompt}")
    print("Done:", out_dir)


# ---------------------------------------------------------------- command line

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None, choices=["animatediff", "svd"])
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--conditioning-scale", type=float, default=None)
    ap.add_argument("--tag", default="", help="suffix for an ablation set, e.g. cs0.5")
    ap.add_argument("--same-pose-demo", action="store_true",
                    help="step 3b: one clip per class, same skeleton and seed, four prompts")
    args = ap.parse_args()

    cfg = load_config()
    ensure_dirs()
    if args.same_pose_demo:
        same_pose_demo(cfg)
        return
    g = cfg["generation"]
    backbone = args.backbone or g["backbone"]
    budget = args.budget or g["budget"]
    cond_scale = g["conditioning_scale"] if args.conditioning_scale is None else args.conditioning_scale
    name = backbone + (f"_{args.tag}" if args.tag else "")
    out_dir = PATHS["synthetic"] / name
    for sub in ("clips", "videos", "pose_videos"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    prov_path = out_dir / "provenance.jsonl"
    done = set()
    if prov_path.exists():
        done = {json.loads(l)["syn_id"] for l in prov_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    jobs = pick_sources(cfg, budget)
    print(f"[{name}] {len(jobs)} clips planned, {len(done)} already done.")
    if backbone == "svd":
        try:
            generator = SVDGenerator(cfg)
        except Exception as e:  # gated weights need `huggingface-cli login` + accepting the SVD licence
            print("Could not load SVD-XT:", e)
            print("Accept the licence at https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt "
                  "and run `huggingface-cli login`, then retry.")
            return
    else:
        pipe = load_animatediff(cfg)
        generator = lambda sk, p, s, c: generate_animatediff(pipe, cfg, sk, p, s, c)
    revisions = {k: model_revision(g[k]) for k in ("base_model", "motion_adapter", "controlnet")}
    if backbone == "svd":
        revisions["svd_model"] = model_revision(g["svd_model"])

    rng = np.random.default_rng(g["seed"])
    for i, job in enumerate(tqdm(jobs, desc=name)):
        syn_id = f"{name}_{i:04d}_{job.clip_id}"
        prompt, parts = make_prompt(cfg, job.action, rng)
        seed = int(rng.integers(0, 2**31 - 1))
        if syn_id in done:
            continue
        skeletons = skeleton_frames(job.clip_id, cfg)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        frames = generator(skeletons, prompt, seed, cond_scale)
        seconds = time.time() - t0

        np.save(out_dir / "clips" / f"{syn_id}.npy",
                frames_to_gray_small(frames, cfg["clips"]["height"], cfg["clips"]["width"]))
        write_mp4(out_dir / "videos" / f"{syn_id}.mp4", np.stack(frames))
        write_mp4(out_dir / "pose_videos" / f"{syn_id}.mp4", np.stack(skeletons))
        record = dict(syn_id=syn_id, backbone=backbone, source_clip_id=job.clip_id, action=job.action,
                      label=int(job.label), prompt=prompt, prompt_parts=parts,
                      negative_prompt=g["negative_prompt"], seed=seed, steps=g["steps"],
                      guidance_scale=g["guidance_scale"], conditioning_scale=cond_scale,
                      width=g["width"], height=g["height"], num_frames=len(frames),
                      models={k: g[k] for k in revisions}, revisions=revisions,
                      seconds=round(seconds, 2),
                      peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                      path=str((out_dir / "clips" / f"{syn_id}.npy").relative_to(ROOT)),
                      created=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(prov_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    print("Done. Provenance log:", prov_path)


if __name__ == "__main__":
    main()
