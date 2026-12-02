# owlv2-score
mini repo for scoring images in a folder with OWLv2

## Parameters of `score_object_tags_owlv2.py`

| Parameter | Default | Description |
|---|---|---|
| `DIR [DIR ...]` | – | Image folders (positional). Only the top level is read (no subfolders). Extensions: jpg, jpeg, png, webp, bmp, tif, tiff, in any case. Filenames must be unique across folders, otherwise the script stops. Not needed with `--csv-only` or `--list-prompts`. |
| `--output-dir DIR` | `owlv2_scores` | Folder for the score shards, `errors.txt` and the copy of the phrase file (`phrases_at_run.json`). Relative to the directory you run the script from. Resuming into a folder made with another model, phrase set (contrast included), templates or contrast rule is refused. |
| `--output FILE` | `owlv2_object_scores.csv` | The CSV: one row per image × tag (filename, tag_URI, tag_label_nl, tag_label_en, score, best_phrase, raw_score, contrast_phrase). Written after scoring, or rebuilt from the shards with `--csv-only`. |
| `--tags-csv FILE` | `20261030 Object tags.csv` next to the script | The tagset. All tags are scored and stored; the CSV gets only the active ones (with a setUUID) unless `--all-tags`. |
| `--all-tags` | off | CSV: also the tags without a setUUID. |
| `--phrases FILE` | `owlv2_phrases.json` next to the script | Phrases per tag (termENG): main lists, `_candidates` and `_contrast`. A tag without an entry uses its lowercased label. A contrast phrase that is also a main or candidate phrase of any tag is refused. |
| `--templates T [T ...]` | `"a photo of {}"` | Text templates, `{}` = phrase. Several templates are averaged per phrase. Part of the run's settings: can't change on resume. |
| `--model NAME` | `google/owlv2-large-patch14-ensemble` | Hugging Face model name or local folder. The default sees each image at 1008×1008 px (padded to a square), as 72×72 = 5184 candidate boxes. |
| `--skip-file FILE` | `skip_images.csv` next to the script | CSV of filenames not to score: first column, one per row, an optional `filename` header is ignored. If the default file is missing, nothing is skipped; if a file you pass is missing, the script stops. `--skip-file ''` skips nothing. |
| `--min-score F` | `0.1` | CSV: only image × tag pairs whose score (after contrast) is at least this. `0` writes every pair. The shards always keep all scores. |
| `--batch-size N` | `8` | Images per batch. Lower it (e.g. 4) if the GPU runs out of memory. |
| `--shard-size N` | `4096` | Images per shard file. An interruption loses at most one shard's worth of work. |
| `--workers N` | `min(8, CPU cores)` | Processes that load and prepare images (about 0.2 s per image per process). Raise it if the GPU waits on them. |
| `--device DEV` | `cuda` if available, else `cpu` | Device; float16 on GPU, float32 on CPU. The scoring of boxes against phrases is always float32. |
| `--no-contrast` | off | CSV: use the plain scores, ignoring the `_contrast` phrases. Works on any run, since the plain scores are always stored. |
| `--csv-only` | off | Don't run the model; (re)write the CSV from the shards in `--output-dir`. Main and candidate phrases may have been moved or deleted since the run; the `_contrast` lists must be the run's. |
| `--list-prompts` | off | Print each tag's main phrases, candidates and contrast phrases, and the phrase count, then stop. |

Examples:

```bash
python score_object_tags_owlv2.py /mnt/TTP/indonesia1 /mnt/TTP/indonesia2 \
    /mnt/TTP/photo_collection_rest --output-dir owlv2_scores
python score_object_tags_owlv2.py /mnt/TTP/indonesia1 --batch-size 4         # less GPU memory
python score_object_tags_owlv2.py /data/labelled --skip-file '' \
    --output-dir owlv2_scores_feedback                                     # skip nothing
python score_object_tags_owlv2.py --csv-only --min-score 0.05
python score_object_tags_owlv2.py --csv-only --no-contrast --output plain.csv
python score_object_tags_owlv2.py --list-prompts
```
