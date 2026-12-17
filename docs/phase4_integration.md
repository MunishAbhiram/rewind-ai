# Rewind AI — Phase 4: Integration and edge cases

*Status: complete. 45 automated tests pass (15 from Phase 2 plus 30 new). Six real public-domain photographs were restored through the live API and checked by eye. Five defects were found and fixed.*

All numbers below were measured on the development machine (Apple M5, 16 GB, MPS GPU).

## 1. What was tested

### 1.1 Automated edge cases: `backend/tests/test_edge_cases.py`

| Area | Cases | Result |
|---|---|---|
| File formats | 16-bit greyscale scan (PNG), 16-bit RGB TIFF, transparent PNG, CMYK JPEG, palette PNG, greyscale JPEG, WebP, BMP, PNG data named `.jpg`, phone photo with EXIF rotation | All accepted and decoded correctly |
| Bad files | Truncated JPEG, GIF, PDF, executable renamed `.jpg`, no extension, corrupt PNG, empty file, text file | Rejected with a clear message |
| File names | `../../etc/Größmutter 1920 (scan).png` | Path stripped, accents kept |
| Size limits | 54 MP image, 10 001 px side, 27 MB upload, 40 px image | Rejected with a clear message |
| Large photo | 6000×6000 (36 MP) | Restored in 17 s at 2048 px working size; output capped at 4096 px |
| Odd shapes | 64×64, 3000×64 panorama, 64×1500 strip | Restored, aspect ratio preserved |
| Manual mask | Mask of a different size from the photo; mask that is not an image | Scaled to fit / rejected |
| Load | 4 restorations queued at once | Run one at a time, all finish, queue empties |
| Restart | Server killed mid-job | Job marked failed with "retry"; retry works |
| CPU only | Full pipeline with colour on the CPU | Works with the light upscaler: 8.7 s for a 512 px photo |
| Regressions | Tile seams, colour balance of tone correction | See section 2 |

### 1.2 Real photographs: `feasibility/scripts/run_real_photos.py`

Six old photographs from Wikimedia Commons, all public domain or "no known restrictions". Sources are in [phase4_samples/SOURCES.md](phase4_samples/SOURCES.md); the photos themselves are git-ignored. Each photo went through the live HTTP API twice: default settings, then with colour (DDColor high quality).

| Photo | Type | Size | Damage flagged | Faces | Time | With colour |
|---|---|---|---|---|---|---|
| Amos Strunk, 1911 | Glass negative | 1024×738 | 1.23% | 1 | 7.7 s | 8.0 s |
| Pont Notre-Dame, 1888 | Landscape, torn edges | 758×555 | 3.58% | 0 | 4.9 s | 5.5 s |
| Ada Stoddard, 1914 | **Newspaper halftone** | 1110×1502 | 0.12% | **0** | 12.9 s | 15.6 s |
| Dandridge McRae, 1850s | Daguerreotype, faded | 1390×1924 | 0.91% | 1 | 16.3 s | 17.4 s |
| Wallin family, ~1890 | Cabinet card + sepia inset | 2413×3341 | 3.78% | 6 | 24.5 s | 25.4 s |
| Bjørnson group | **Heavily flaked** glass plate | 6597×4599 | 8.65% | 9 | 24.2 s | 24.8 s |

All 12 runs finished with no failed step. Raw output: [phase4_real_photos.json](phase4_real_photos.json). Before/after sheets (original, detected damage, restored, restored + colour) are in [phase4_samples/](phase4_samples/).

**Visual assessment** (my judgement, not a metric; Phase 5 adds measured scores):
- **Good:** Strunk (scratches removed, face clean), McRae (fading fixed), Bjørnson (all 9 faces clearly sharper), the bridge landscape (colour looks natural).
- **Partial:** Bjørnson's heavy flaking is only partly repaired, because the detector finds about half of it. The dark stain on McRae's cheek is not detected.
- **Poor:** Ada Stoddard (see section 3).

## 2. Defects found and fixed

| # | Problem | Found by | Fix |
|---|---|---|---|
| 1 | **Visible rectangles** in the restored image. Tiles met with hard seams, and Real-ESRGAN smoothed some tiles and sharpened others. | Real photo (Ada Stoddard) | `run_tiled` now overlaps tiles by 64 px and cross-fades them. Output matches a single untiled pass (mean difference 3.09 vs 3.42 before) with no seams: [tiling_before_after.jpg](phase4_samples/tiling_before_after.jpg), left is before, middle is no tiling, right is the fix. Cost: about 50% more enhancement time. |
| 2 | **Cold blue cast** on colour scans. Tone correction stretched each colour channel separately. | Real photo (Wallin family) | One shared stretch for all three channels. Fading is still fixed, and the photo's own colours are kept: average hue 51.0° before fading, 50.9° after correction, against 52.4° with the old method. |
| 3 | **16-bit greyscale scans came out pure white.** Pillow clipped 0–65535 values to 255. | Edge test | Scaled down to 8 bits properly. |
| 4 | **Transparent PNGs showed hidden pixels** under the transparent areas. | Edge test | Flattened onto white. |
| 5 | **Pixel limit not enforced** between 50 and 100 MP. Pillow refuses only above twice its own limit. | Edge test | Explicit 50 MP check. |
| 6 | **Damage detection crashed** on very wide or tall photos (3000×64). The U-Net shrank them below its minimum size. | Edge test | Detector input is at least 64 px on each side. This only affected that step; the rest of the pipeline already continued. |

Also: a truncated or corrupt file now says "The file is incomplete (truncated). Try exporting or downloading it again." instead of a technical error name.

## 3. Known limitations (not fixed: model limits, not code bugs)

1. **Printed halftone photos** (newspapers, magazines). Real-ESRGAN turns the printing dots into a crosshatch and smooths some regions into blotches. DDColor paints large orange patches, and the face detector misses the face. Advice for users: turn off *Enhance detail* and skip *Colorize* for printed photos. A halftone-removal step (descreening) would be a separate feature.
2. **Long white scratches, tears, stains and heavy flaking are under-detected** by the pretrained detector. Examples: 0.12% flagged on Ada, where two long scratches are plainly visible, and the stain on McRae. This matches Phase 1 (tear recall 0.005). The fix is the Phase 5 fine-tuning. For now, users can paint the damage with *Mark damage*.
3. **Missing parts of the photo** (the torn-off black corners of the bridge photo) are not filled. They are dark rather than white, so they don't look like scratches, and inpainting such large regions would mean inventing content.
4. **Speed.** A 2–6 MP scan takes 15–25 s on the M5 GPU, mostly enhancement. This is acceptable for a single-user tool.

## 4. How to rerun

```bash
cd backend
.venv/bin/python -m pytest tests -v                       # 45 tests, about 1 minute
.venv/bin/python app.py                                    # in another terminal
.venv/bin/python ../feasibility/scripts/run_real_photos.py # needs the photos listed in SOURCES.md
```
