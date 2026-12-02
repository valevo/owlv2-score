#!/usr/bin/env python
"""Image-level object tagging with OWLv2: "is there a <tag> anywhere in this image?".

No counts and no boxes are kept. OWLv2 scores every patch of the image (each patch is a
candidate box) against every text query. The image-level score of a phrase is the
probability of its best box, and a tag's score is the max over its phrases (phrases are
alternatives: "a sword" OR "a knife"):
    score(image, tag) = sigmoid(max over the tag's phrases and all boxes of the logit)
This is the binary-presence signal to threshold (per tag) for precision / recall.

Contrast ("not this") phrases, applied box by box while the model runs: OWLv2 scores every
phrase independently, so a badge can score 0.4 as "a medal" even though it scores 0.7 as
"an emblem". A tag's "_contrast" phrases name what is easily mistaken for it and lies
outside the tagset: they draw the tag's boundary to the outside, never between tags (a
medal vs an emblem, not a hat vs a headscarf). Tags don't compete with each other here.
For each phrase of a tag and each box, with p the phrase's probability on that box and q
the highest probability of any of the tag's contrast phrases on the same box (a rival
name for the same object),
    on a box:  p                    if p >= q   (the phrase beats its rivals: kept)
               p * p / (p + q)      if p <  q   (a rival names the box better)
    adjusted = max over boxes of that
p / (p + q) is the share of the evidence the tag's phrase gets against a stronger rival:
just below the rival p is about halved, a rival far ahead pushes it to ~0. A phrase that
scores at least as high as every rival on the box keeps its score. Only the rival on the
same box counts, so a medal next to an emblem elsewhere in the image is not penalised, and
a real medal still counts when another box, the emblem, scores higher as "a medal". The
tag's score is the max of adjusted over its main phrases. The contrast lists and this rule
are fixed by the run: changing them needs a new run (--csv-only refuses other lists).
--no-contrast gives the plain scores, to compare.

Tags: all tags of "20261030 Object tags.csv" (next to this script) are scored and stored.
The CSV has only the active set (tags with a setUUID, as in the SigLIP2 scorer) unless
--all-tags.

Phrases: --phrases, default owlv2_phrases.json: {termENG: [phrase, ...], "_candidates":
{termENG: [phrase, ...]}, "_contrast": {termENG: [phrase, ...]}}. A tag missing there
uses its lowercased label. A contrast phrase can't be a main phrase or candidate of any
tag (checked when the file is read). Nor should it name something another tag covers
("a stool" under Furniture, "a pupil" under Person): that can't be checked here, so it is
up to whoever edits the file; all 90 terms of the CSV count, active or not. Main phrases are
written for a detector, which matches a phrase against single boxes:
  - names of things that fill one box ("a priest in a cassock"), no actions or scenes;
  - synonyms and common looks of the object in this collection ("a sarong", "a kris");
  - for roles, an object that implies the role ("a stethoscope" for Physician).
The main lists were tuned on 30 hand-labelled random images (few positives per tag).
"_candidates" are scored, contrasted and stored too, so after the run phrases can be moved
between the main list and _candidates of the same tag, or deleted, followed by
--csv-only, without re-running the model. "_contrast" lists can't change after the run.
Phrases that weren't in the file during the run can't be added afterwards.
Each phrase is embedded as --templates (default "a photo of {}"; several templates are
averaged per phrase, which made no difference on the test images).

Model: google/owlv2-large-patch14-ensemble (default; 1008x1008 input, 72x72 = 5184 boxes).
The image is padded to a square and resized to 1008 px, so very small objects in large
photos can be missed. JPEGs are decoded at reduced size (still >= 1008 px on the long
side) to save CPU.

Output:
  <output-dir>/shard_00000.npz ...  names (n,), per phrase (main, candidates, contrast):
      scores (n, n_phrases) float16 = best-box probability; adj (n, n_phrases) float16 =
      after contrast (= scores for contrast phrases and tags without contrast); rival
      (n, n_phrases) int16 = the strongest contrast phrase on the best box (-1: none); plus
      phrases, their tag and role (prompt_role 1 = contrast), tags and settings.
      Resumable: shards are written atomically, images already in a shard are skipped;
      resuming with another model, phrase set (contrast included) or templates is refused.
  <output-dir>/errors.txt          unreadable images
  <output-dir>/phrases_at_run.json the phrase file the run started with (and
      phrases_at_resume_<time>.json when a resume used a different one)
  --output CSV (long format), one row per image x tag with score >= --min-score:
      filename, tag_URI, tag_label_nl, tag_label_en, score, best_phrase, raw_score,
      contrast_phrase
      score is after contrast; raw_score before it (the max of the tag's main phrases);
      contrast_phrase is the rival that lowered best_phrase, if any.
  Rebuild it any time from the shards with --csv-only.

Usage:
    python score_object_tags_owlv2.py /data/images1 /data/images2
    python score_object_tags_owlv2.py /data/images1 /data/images2 --batch-size 4  # GPU memory
    python score_object_tags_owlv2.py --csv-only --min-score 0.05
    python score_object_tags_owlv2.py --csv-only --no-contrast --output plain.csv
    python score_object_tags_owlv2.py --list-prompts
"""

import argparse
import csv
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile, ImageOps
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoTokenizer, Owlv2ForObjectDetection

HERE = os.path.dirname(os.path.abspath(__file__))

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

DEFAULT_MODEL = "google/owlv2-large-patch14-ensemble"
DEFAULT_TAGS_CSV = os.path.join(HERE, "20261030 Object tags.csv")
DEFAULT_SKIP_FILE = os.path.join(HERE, "skip_images.csv")
DEFAULT_PHRASES = os.path.join(HERE, "owlv2_phrases.json")
DEFAULT_TEMPLATES = ["a photo of {}"]
INPUT_SIZE = 1008                  # the default model's input size (processor: 1008x1008)
CONTRAST_RULE = "discount only where a rival scores higher: p*p/(p+q) if p < q"   # stored
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


# ---------------------------------------------------------------- inputs

def list_images(dirs):
    paths = []
    for d in dirs:
        with os.scandir(d) as it:
            for e in it:
                if e.is_file() and os.path.splitext(e.name)[1].lower() in IMAGE_EXTS:
                    paths.append(e.path)
    paths.sort()
    names = [os.path.basename(p) for p in paths]
    if len(set(names)) != len(names):
        sys.exit("Duplicate filenames across folders - filenames can't be used as a unique index.")
    return paths


def read_skip_list(path):
    """Filenames to skip: first column of a CSV, one per row; a 'filename' header is ignored."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        names = {row[0].strip() for row in csv.reader(f) if row and row[0].strip()}
    names.discard("filename")
    return names


def load_tags(path, all_tags):
    """Tag list; without all_tags only the active set (tags with a setUUID)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    if not all_tags:
        df = df[df.setUUID.notna()]
    return df.rename(columns={"termmasterIdentifier": "tag_URI", "termNLD": "tag_label_nl",
                              "termENG": "tag_label_en"})[
        ["tag_URI", "tag_label_nl", "tag_label_en"]].reset_index(drop=True)


# ---------------------------------------------------------------- prompts

def load_phrase_file(path, all_labels):
    """Returns (main phrases, candidate phrases, contrast phrases), each per tag."""
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    candidates = cfg.pop("_candidates", {})
    contrast = cfg.pop("_contrast", {})
    for key, d in (("", cfg), ("_candidates: ", candidates), ("_contrast: ", contrast)):
        unknown = set(d) - set(all_labels)
        if unknown:   # typo in a key: that tag would silently fall back to its label
            sys.exit(f"{path}: {key}keys that are no tag (termENG): {sorted(unknown)}")
    tag_phrase = {}   # main/candidate phrase -> the tags it belongs to
    for label in all_labels:
        for p in (cfg.get(label) or [label.lower()]) + candidates.get(label, []):
            tag_phrase.setdefault(p, set()).add(label)
    for label, cs in contrast.items():
        inside = {c: sorted(tag_phrase[c]) for c in cs if c in tag_phrase}
        if inside:   # contrast draws a tag's boundary to the outside, not between tags
            sys.exit(f"{path}: _contrast of {label} names what is in the tagset (phrase -> "
                     f"its tags): {inside}")
    return cfg, candidates, contrast


def build_prompts(tags, phrases, candidates, contrast):
    """Every phrase to score (main + candidates + contrast, no duplicates within a tag), its
    tag, and its role (0 = main or candidate, 1 = contrast)."""
    prompts, owner, role = [], [], []
    for i, label in enumerate(tags.tag_label_en):
        own = list(dict.fromkeys((phrases.get(label) or [label.lower()])
                                 + candidates.get(label, [])))
        for r, ps in ((0, own), (1, list(dict.fromkeys(contrast.get(label, []))))):
            for p in ps:
                prompts.append(p)
                owner.append(i)
                role.append(r)
    return prompts, np.array(owner), np.array(role, dtype=np.int8)


def contrast_plan(owner, role):
    """Index lists for contrast_adjust: per tag that has contrast phrases, those phrases
    (rivals); the tag's own phrases (subj) and, for each, the position of its tag in
    rivals (subj_slot)."""
    with_rivals = sorted({int(owner[j]) for j in range(len(owner)) if role[j]})
    slot = {t: k for k, t in enumerate(with_rivals)}
    rivals = [[j for j in range(len(owner)) if role[j] and owner[j] == t] for t in with_rivals]
    subj = [j for j in range(len(owner)) if not role[j] and int(owner[j]) in slot]
    return rivals, subj, [slot[int(owner[j])] for j in subj]


def contrast_adjust(probs, rivals, subj, subj_slot):
    """probs (B, boxes, P) box probabilities -> adj (B, P), rival (B, P) int64.
    For each phrase j in subj: adj = max over boxes of (p if p >= q else p * p / (p + q)),
    q = the highest probability of a rival of j's tag on the same box (CONTRAST_RULE);
    rival = the strongest rival on j's
    best box (before contrast), i.e. the one that discounted it. Other phrases: adj = plain
    max over boxes, rival = -1."""
    B, _, P = probs.shape
    adj = probs.max(1).values.clone()
    rival = torch.full((B, P), -1, dtype=torch.long, device=probs.device)
    if not subj:
        return adj, rival
    qs, rs = [], []
    for rv in rivals:
        q, k = probs[:, :, rv].max(-1)                                   # (B, boxes)
        qs.append(q)
        rs.append(torch.as_tensor(rv, device=probs.device)[k])
    slot = torch.as_tensor(subj_slot, device=probs.device)
    p = probs[:, :, subj]                                                # (B, boxes, J)
    q = torch.stack(qs, -1)[:, :, slot]
    a = torch.where(p >= q, p, p * p / (p + q).clamp_min(1e-9))
    adj[:, subj] = a.max(1).values                                      # (B, J)
    at = p.argmax(1)                         # the box whose score contrast discounted
    rival[:, subj] = torch.stack(rs, -1)[:, :, slot].gather(1, at.unsqueeze(1)).squeeze(1)
    return adj, rival


# ---------------------------------------------------------------- images

class ImageDataset(Dataset):
    def __init__(self, paths, processor):
        self.paths, self.processor = paths, processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = self.paths[i]
        name = os.path.basename(path)
        try:
            with Image.open(path) as img:
                if img.format == "JPEG":   # decode at 1/2, 1/4 or 1/8 size, long side >= 1008
                    w, h = img.size
                    f = INPUT_SIZE / max(w, h)
                    if f < 1:
                        img.draft("RGB", (int(np.ceil(w * f)), int(np.ceil(h * f))))
                img = ImageOps.exif_transpose(img).convert("RGB")
            px = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
            return name, px
        except Exception as e:  # corrupt / unreadable file
            return name, str(e)


def collate(batch):
    names, pxs, errors = [], [], []
    for name, x in batch:
        if isinstance(x, str):
            errors.append((name, x))
        else:
            names.append(name)
            pxs.append(x)
    return names, (torch.stack(pxs) if pxs else None), errors


# ---------------------------------------------------------------- model

@torch.inference_mode()
def text_queries(model, tokenizer, prompts, templates, device):
    """(n_prompts, dim): per phrase, the mean of its normalised template embeddings."""
    texts = [t.format(p) for p in prompts for t in templates]
    inputs = tokenizer(texts, padding="max_length", max_length=16, truncation=True,
                       return_tensors="pt").to(device)
    out = model.owlv2.get_text_features(**inputs)
    if not torch.is_tensor(out):  # transformers 5 returns a ModelOutput
        out = out.pooler_output
    out = torch.nn.functional.normalize(out.float(), dim=-1)
    return out.view(len(prompts), len(templates), -1).mean(1)


@torch.inference_mode()
def image_scores(model, pixel_values, queries, plan):
    """(B, 3, H, W) -> per prompt (B, n_prompts): probability of the best box, the same
    after contrast (see contrast_adjust; plan = contrast_plan(...)), and the rival."""
    fmap, _ = model.image_embedder(pixel_values=pixel_values)        # (B, h, w, D)
    feats = fmap.flatten(1, 2)                                       # (B, boxes, D)
    q = queries.unsqueeze(0).expand(feats.shape[0], -1, -1)
    logits, _ = model.class_predictor(feats.float(), q)              # (B, boxes, n_prompts)
    probs = torch.sigmoid(logits)
    adj, rival = contrast_adjust(probs, *plan)
    return probs.max(1).values, adj, rival


def shard_paths(output_dir):
    return sorted(glob.glob(os.path.join(output_dir, "shard_*.npz")))


def save_shard(output_dir, idx, names, scores, adj, rival, meta):
    path = os.path.join(output_dir, f"shard_{idx:05d}.npz")
    tmp = path + ".tmp.npz"
    np.savez(tmp, names=np.array(names), scores=np.concatenate(scores).astype(np.float16),
             adj=np.concatenate(adj).astype(np.float16),
             rival=np.concatenate(rival).astype(np.int16), **meta)
    os.replace(tmp, path)   # atomic: a crash never leaves a half-written shard


def record_phrase_file(path, output_dir):
    """Copy the phrase file into output_dir: phrases_at_run.json for the first run; on a
    resume with a file that differs (main lists and _candidates may change between runs,
    the scored phrases and _contrast can't), also phrases_at_resume_<time>.json."""
    first = os.path.join(output_dir, "phrases_at_run.json")
    with open(path, "rb") as f:
        new = f.read()
    for old in [first] + sorted(glob.glob(os.path.join(output_dir, "phrases_at_resume_*.json"))):
        if os.path.exists(old):
            with open(old, "rb") as f:
                last = f.read()
    if not os.path.exists(first):
        shutil.copyfile(path, first)
    elif new != last:
        shutil.copyfile(path, os.path.join(
            output_dir, time.strftime("phrases_at_resume_%Y%m%d-%H%M%S.json")))


def run_model(args, paths, prompts, meta, plan):
    os.makedirs(args.output_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(args.output_dir, "*.tmp.npz")):
        os.remove(stale)
    existing = shard_paths(args.output_dir)
    done = set()
    for s in existing:
        with np.load(s) as z:
            same = (z["model"].item() == args.model and z["prompts"].tolist() == prompts
                    and "templates" in z and z["templates"].tolist() == args.templates
                    and "adj" in z and z["prompt_role"].tolist() == meta["prompt_role"].tolist()
                    and "contrast_rule" in z and z["contrast_rule"].item() == CONTRAST_RULE)
            if not same:
                sys.exit(f"{args.output_dir}/ holds scores from another model, phrase set "
                         f"(contrast included), templates, contrast rule or script version "
                         f"({s}). Use another --output-dir.")
            done.update(z["names"].tolist())
    todo = [p for p in paths if os.path.basename(p) not in done]
    print(f"{len(paths)} images, {len(paths) - len(todo)} already scored, {len(todo)} to do.")
    if not todo:
        return
    record_phrase_file(args.phrases, args.output_dir)

    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoImageProcessor.from_pretrained(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = Owlv2ForObjectDetection.from_pretrained(args.model, dtype=dtype)
    except TypeError:      # transformers < 4.56 calls it torch_dtype
        model = Owlv2ForObjectDetection.from_pretrained(args.model, torch_dtype=dtype)
    model = model.to(device).eval()
    model.class_head.float()        # tiny; logits in fp32 so close scores aren't rounded
    queries = text_queries(model, tokenizer, prompts, args.templates, device)
    print(f"Model {args.model} on {device} ({dtype}), {len(prompts)} phrases x "
          f"{len(args.templates)} templates")

    loader = DataLoader(ImageDataset(todo, processor), batch_size=args.batch_size,
                        num_workers=args.workers, collate_fn=collate,
                        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
                        prefetch_factor=4 if args.workers > 0 else None)
    shard_idx = len(existing)
    buf_names, buf_scores, buf_adj, buf_rival, n_errors = [], [], [], [], 0
    with open(os.path.join(args.output_dir, "errors.txt"), "a") as ferr:
        for names, px, errors in tqdm(loader, unit="batch", smoothing=0.05):
            for name, msg in errors:
                ferr.write(f"{name}\t{msg}\n")
            ferr.flush()
            n_errors += len(errors)
            if px is None:
                continue
            px = px.to(device, dtype=dtype, non_blocking=True)
            scores, adj, rival = image_scores(model, px, queries, plan)
            buf_scores.append(scores.cpu().numpy())
            buf_adj.append(adj.cpu().numpy())
            buf_rival.append(rival.cpu().numpy())
            buf_names += names
            if len(buf_names) >= args.shard_size:
                save_shard(args.output_dir, shard_idx, buf_names, buf_scores, buf_adj,
                           buf_rival, meta)
                shard_idx += 1
                buf_names, buf_scores, buf_adj, buf_rival = [], [], [], []
        if buf_names:
            save_shard(args.output_dir, shard_idx, buf_names, buf_scores, buf_adj, buf_rival,
                       meta)
    print(f"{n_errors} unreadable images (see {args.output_dir}/errors.txt).")


# ---------------------------------------------------------------- CSV

def iter_tag_scores(output_dir, tags, phrases, contrast, use_contrast=True):
    """Per shard, a long DataFrame filename, tag_URI, tag_label_nl, tag_label_en, score,
    best_phrase, raw_score, contrast_phrase for the given tags, from the stored scores of
    the phrases now in the main lists of `phrases`. score: after contrast (unless
    use_contrast is False), the max over the main phrases; raw_score: the max before
    contrast; contrast_phrase: the rival that lowered best_phrase by >= 0.005, if any.
    `contrast` (the _contrast lists) must equal those of the run."""
    shards = shard_paths(output_dir)
    if not shards:
        sys.exit(f"No shard_*.npz files in {output_dir}/")
    with np.load(shards[0]) as z:
        if "adj" not in z or "contrast_rule" not in z:
            sys.exit(f"{output_dir}/ was written by an older version of this script "
                     f"(other contrast rule); re-run.")
        if z["contrast_rule"].item() != CONTRAST_RULE:
            sys.exit(f"{output_dir}/ used another contrast rule ({z['contrast_rule'].item()}); "
                     f"re-run.")
        stored, stored_owner = z["prompts"].tolist(), z["prompt_tag"]
        stored_role, stored_uris = z["prompt_role"], z["tag_URI"].tolist()
    cols, col_tag = [], []                     # stored main-phrase columns, and their tag
    for i, label in enumerate(tags.tag_label_en):
        u = stored_uris.index(tags.tag_URI.iloc[i])
        own = {p: j for j, p in enumerate(stored) if stored_owner[j] == u and not stored_role[j]}
        ran = [p for j, p in enumerate(stored) if stored_owner[j] == u and stored_role[j]]
        if sorted(ran) != sorted(set(contrast.get(label, []))):
            sys.exit(f"_contrast of {label} differs from the run ({ran}): contrast lists are "
                     f"fixed at run time. Restore them or re-run.")
        want = list(dict.fromkeys(phrases.get(label) or [label.lower()]))
        missing = [p for p in want if p not in own]
        if missing:
            sys.exit(f"Phrases for {label} were not scored as its phrases in this run "
                     f"(phrases can only be added with a new run): {missing}")
        cols += [own[p] for p in want]
        col_tag += [i] * len(want)
    cols, col_tag, stored = np.array(cols), np.array(col_tag), np.array(stored + [""])
    n_tags = len(tags)
    for s in shards:
        with np.load(s) as z:
            names = z["names"]
            p = z["scores"][:, cols].astype(np.float32)
            adj = z["adj"][:, cols].astype(np.float32) if use_contrast else p
            rival = z["rival"][:, cols].astype(np.int64)
        rival = np.where((p - adj >= 0.005) & (rival >= 0), rival, len(stored) - 1)
        score = np.full((len(names), n_tags), -1.0, dtype=np.float32)
        raw = np.full((len(names), n_tags), -1.0, dtype=np.float32)
        best = np.zeros((len(names), n_tags), dtype=np.int64)
        best_rival = np.full((len(names), n_tags), len(stored) - 1, dtype=np.int64)
        for j, t in enumerate(col_tag):
            raw[:, t] = np.maximum(raw[:, t], p[:, j])
            better = adj[:, j] > score[:, t]
            score[better, t] = adj[better, j]
            best[better, t] = cols[j]
            best_rival[better, t] = rival[better, j]
        yield pd.DataFrame({
            "filename": np.repeat(names, n_tags),
            "tag_URI": np.tile(tags.tag_URI.values, len(names)),
            "tag_label_nl": np.tile(tags.tag_label_nl.values, len(names)),
            "tag_label_en": np.tile(tags.tag_label_en.values, len(names)),
            "score": score.ravel(),
            "best_phrase": stored[best.ravel()],
            "raw_score": raw.ravel(),
            "contrast_phrase": stored[best_rival.ravel()],
        })


def write_csv(args, tags, phrases, contrast):
    use = not args.no_contrast
    n_rows = n_written = n_lowered = 0
    with open(args.output, "w", newline="") as f:
        f.write("filename,tag_URI,tag_label_nl,tag_label_en,score,best_phrase,raw_score,"
                "contrast_phrase\n")
        for long in tqdm(iter_tag_scores(args.output_dir, tags, phrases, contrast, use),
                         unit="shard", desc="CSV"):
            n_rows += len(long)
            n_lowered += int(((long.raw_score >= args.min_score)
                              & (long.score < args.min_score)).sum())
            if args.min_score > 0:
                long = long[long.score >= args.min_score]
            long.to_csv(f, header=False, index=False, float_format="%.4g")
            n_written += len(long)
    print(f"{n_rows // len(tags)} images x {len(tags)} tags; wrote {n_written} rows to "
          f"{args.output}" + (f" ({n_lowered} pairs fell below --min-score through contrast)"
                              if use else "") + ".")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="*", help="image directories (not searched recursively)")
    ap.add_argument("--output-dir", default="owlv2_scores", help="shards with raw scores")
    ap.add_argument("--output", default="owlv2_object_scores.csv")
    ap.add_argument("--tags-csv", default=DEFAULT_TAGS_CSV)
    ap.add_argument("--all-tags", action="store_true",
                    help="CSV: also tags without a setUUID (all tags are always scored)")
    ap.add_argument("--phrases", default=DEFAULT_PHRASES,
                    help="JSON with main and candidate phrases; default owlv2_phrases.json")
    ap.add_argument("--templates", nargs="+", default=DEFAULT_TEMPLATES,
                    help="query templates, {} = phrase; several are averaged per phrase")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--skip-file", default=DEFAULT_SKIP_FILE,
                    help="CSV of filenames (first column) not to score; default "
                         "skip_images.csv next to this script if it exists. '' skips nothing.")
    ap.add_argument("--min-score", type=float, default=0.1,
                    help="CSV: only image-tag pairs scoring at least this (0 = every pair; "
                         "the shards always keep everything)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--shard-size", type=int, default=4096, help="images per shard file")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-contrast", action="store_true",
                    help="CSV: ignore the _contrast phrases (plain max over main phrases)")
    ap.add_argument("--csv-only", action="store_true",
                    help="don't run the model, only (re)write the CSV from the shards")
    ap.add_argument("--list-prompts", action="store_true", help="print prompts and exit")
    args = ap.parse_args()

    all_tags = load_tags(args.tags_csv, True)
    csv_tags = all_tags if args.all_tags else load_tags(args.tags_csv, False)
    phrases, candidates, contrast = load_phrase_file(args.phrases, all_tags.tag_label_en)
    prompts, owner, role = build_prompts(all_tags, phrases, candidates, contrast)
    if args.list_prompts:
        for i, label in enumerate(all_tags.tag_label_en):
            main = list(dict.fromkeys(phrases.get(label) or [label.lower()]))
            rivals = contrast.get(label, [])
            extra = [p for p in np.array(prompts)[owner == i] if p not in main + rivals]
            print(f"  {label:<24} " + " | ".join(main)
                  + (f"   [candidates: {' | '.join(extra)}]" if extra else "")
                  + (f"   [not: {' | '.join(rivals)}]" if rivals else ""))
        print(f"{len(all_tags)} tags, {len(prompts)} phrases (main + candidates + contrast), "
              f"templates {args.templates}")
        return

    if not args.csv_only:
        if not args.dirs:
            ap.error("give one or more image directories (or --csv-only / --list-prompts)")
        paths = list_images(args.dirs)
        skip = set()
        if args.skip_file:
            if os.path.exists(args.skip_file):
                skip = read_skip_list(args.skip_file)
            elif args.skip_file != DEFAULT_SKIP_FILE:
                sys.exit(f"Skip file {args.skip_file} not found.")
        n_all = len(paths)
        paths = [p for p in paths if os.path.basename(p) not in skip]
        if n_all != len(paths):
            print(f"{n_all - len(paths)} images skipped (in {args.skip_file}).")
        meta = {"model": np.array(args.model), "prompts": np.array(prompts, dtype=str),
                "prompt_tag": owner, "prompt_role": role,
                "contrast_rule": np.array(CONTRAST_RULE),
                "tag_URI": np.array(all_tags.tag_URI.tolist(), dtype=str),
                "templates": np.array(args.templates, dtype=str)}
        run_model(args, paths, prompts, meta, contrast_plan(owner, role))
    write_csv(args, csv_tags, phrases, contrast)


if __name__ == "__main__":
    main()
