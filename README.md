# EasyVEM

Aligns volume EM data and corrects motion within each scan. First target: volumetric FIB-SEM. SBEM and array tomography are planned.

Reads MRC volumes (Atlas 3D, IMOD), multi-page TIFF, folders with one TIFF per slice, and OME-Zarr. Uses the GPU if there is one, otherwise the CPU, with the same result.

## Window

Start `EasyVEM.exe`. It needs the path of a `pythonw.exe` whose environment has the packages in `requirements.txt`, on the first line of `config\python.txt`. The program runs on this computer only and quits a few minutes after its window is closed, but not during an alignment.

- **Overview**: size, accuracy and everything that needs a look. Slice numbers there open the viewer at that slice.
- **Repair double slices** (in the overview): see below. Adds a third volume, Repaired, to the viewer.
- **Reduce noise** (in the overview): see below. Adds another volume, Denoised, to the viewer.
- **Sharpen** (in the overview, after noise reduction): see below. Adds another volume, Sharpened, to the viewer.
- **Align**: choose volumes and options; they are aligned one after another.
- **Viewer**: linked XY, XZ and YZ views of the source and the aligned volume. The strip below shows the correction of every slice and the places worth a look.

| In the viewer | |
|---|---|
| Scroll, arrow keys | Next or previous slice; with Shift, ten at a time |
| Ctrl + scroll, + and - | Zoom |
| Drag, click | Move the view, mark a place in all views |
| S | Switch between the two volumes shown last, for example Denoised and the one before |
| N and B | Next and previous place worth a look |
| 0 | Show everything |

The viewer loads volumes into memory. One that takes more than about a third of the free memory gets XZ and YZ views at lower resolution; XY is always shown in full.

`launcher\build_launcher.bat` builds the .exe again after a change to `launcher\EasyVEM.cs`.

## Double slices

Where the image jumped, an exported slice can be two displaced images in one. `easyvem/repair.py` finds such slices, measures the two displacements and their shares, and solves for the single image. Only detail in which the two images cancel comes from the neighboring slices.

    python -m easyvem.repair <result folder>

It writes `<name>_repaired.*`, in which all other slices are copies of the aligned ones, and `repair.json` with the numbers of every repaired slice. A repair is kept only if it reduces the blur measured against a neighbor that gave it no detail. Aligning a volume again deletes its repaired files.

In three blocks of real tissue with known faults, all 19 repairs came nearer to the truth and none of 26 good slices was changed. 4 of 23 double slices, all mild, were missed. Slices that are evenly soft are not changed.

## Noise

`easyvem/noise.py` measures the noise of every slice: its size by gray value, its grain, and the part that neighboring slices share because the export or the alignment interpolated them. `easyvem/denoise.py` then trains a small network on this volume alone. It is shown a slice and three neighbors on either side with noise of the measured kind added, and asked for the same slice with independent noise. Noise cannot be predicted, so what it learns to give is the tissue.

    python -m easyvem.clean <result folder>

It starts from the repaired volume if there is one, and writes `<name>_denoised.*`, `denoise.pt` (the network) and `denoise.json`. About half an hour per volume on a GPU; many hours without one. Measure gray values in the volume that was not denoised.

`denoise.json` says what happened, measured on slices that were held back from training:

- the noise before and the error left, in gray values;
- the share of detail kept, by its size, as far down as it can be measured against the noise;
- what is left of lines 3 px wide that were drawn into real slices, as strong as the noise and three times as strong: in three slices, in one slice only, how much of a line shows in the slice next to it, and the same in areas without tissue.

What the result means: the network keeps what this volume contains and smooths what it does not. In both training volumes real detail spans several slices, so a faint line in three slices stays (about 90% at 3 px, all of it from 5 px), while one that is in a single slice only is treated half as noise. In large empty areas, such as bare resin, the network expects nothing; a faint feature there loses more. Detail weaker than the noise is partly lost in any case: nothing can tell it from noise with certainty.

The method takes detail finer than about 3 px to be noise only, which holds where pixels are much smaller than the resolution. A volume with real detail as fine as single pixels is noticed and refused. Aligning a volume again deletes its denoised files; after a new repair the window says that the denoised volume is older.

## Sharpness

In FIB-SEM the beam meets the block face at an angle, and the image is softer in one direction, usually Y. Tissue has no reason to be: thin membranes should be as wide across one direction as across any other. `easyvem/sharpen.py` measures their width at half height by direction, finds the blur along one direction whose removal makes them equal, and takes that blur out of the denoised volume.

```powershell
python -m easyvem.sharpen <result folder>
```

It needs the denoised volume and its network, and writes `<name>_sharpened.*` and `sharpen.json`. About ten minutes per volume on a GPU, most of it the network giving every slice again so that gray values are rounded once only.

- Against a known truth (real tissue as the truth, blurred by as much, with the measured noise put on and removed again) the error fell by a fifth. A network taught to give the sharpened slice directly did no better than this filter, so the filter was built.
- The amount matters more than anything else in the filter: a fifth too much or too little costs 2 to 3% of error, and the blur that is found is good to about a fifth. Tissue whose membranes run mostly one way is what limits it. The stack is measured in eight parts; the correction follows the stack only if the parts rise or fall together.
- Undoing blur also strengthens what the noise reduction left behind. `sharpen.json` gives that as `noise_before` and `noise_after`, next to the membrane widths before and after. Sharpening the volume before noise reduction would sharpen its noise; the program does not offer it.
- Blur that is the same in all directions is left alone: nothing in a volume says how large it is. A volume whose membranes are equally wide in all directions is left as it is, and the program says so.
- Slices that are softer than their neighbors were looked for in the denoised volumes: the noise reduction, which sees three slices on either side, has evened them out (1 slice of 1139 and 9 of 1105 were more than 0.3 px² softer, none more than 0.5). Nothing is done about them here.

Aligning a volume again deletes its sharpened files; after a new noise reduction the window says that the sharpened volume is older.

## Command line

From this folder, with the Python of an environment that has the packages in `requirements.txt`:

```powershell
python -m easyvem "D:\Data\volume.mrc" -o "D:\Results"
```

| Option | Effect |
|---|---|
| `--format mrc tiff zarr` | One or more output types (default mrc) |
| `--voxel X Y Z` | Voxel size in nm, if the recorded one is missing or wrong |
| `--trend keep\|remove` | Slow path through the stack: keep it as in the source (default), or straighten it |
| `--device auto\|cuda\|cpu` | Where to compute |
| `--workers N` | Parallel threads (default 4) |
| `--align-only` | Numbers only, no volume and no report |

## Output, in `<output>/<volume name>/`

| File | Contents |
|---|---|
| `report.html` | Accuracy, flagged slices, before and after views, curves. Read this first |
| `<name>_aligned.mrc` | The aligned volume, same size and orientation as the source |
| `<name>_repaired.mrc`, `repair.json` | After repairing double slices |
| `<name>_denoised.mrc`, `denoise.json`, `denoise.pt` | After noise reduction |
| `<name>_sharpened.mrc`, `sharpen.json` | After sharpening |
| `motion.csv` | Correction of every slice |
| `result.json` | All numbers, including the solved path and the slow part that was kept |

Pixel value 0 means not imaged. Source files are never changed. An earlier result is replaced only when the new one is complete.

## How it works

1. `checks.py` finds repeated, blank and soft slices, and noise shared between neighbors, which shows that the source was interpolated before.
2. `measure.py` compares every slice with those 1, 2 and 3 further on, band of scan lines by band. Empty resin has no say, and an edge counts only across its direction. The first rounds use smaller images, so that large jumps are caught and a slice blended from two others does not mislead the fit.
3. `solve.py` finds the motion of all slices together: an X shift, a Y shift, and a Y curve along the scan lines. Contradicting measurements lose weight.
4. `trend.py` decides what is motion. The left and the right part of the frames are solved separately; they are scanned together but hold different tissue. Only what both show is corrected. The slow part is reported and kept: slices can only be compared with each other, so slow drift and tissue that leans look the same.
5. `render.py` interpolates every pixel once, from the source.
6. `validate.py` judges the motion found in one half of the frames on the other half, which that fit never saw.

## Adding to it

- A source: write `readers/<name>.py` with `NAME`, `can_read(path)` and `read(path) -> Volume`, and add it to `READERS`.
- A kind of microscope: write another motion model beside `LineMotion` in `motion.py`.

## Tests

```powershell
python tests\test_align.py
python tests\test_ui.py
python tests\test_repair.py
python tests\test_clean.py
python tests\test_sharpen.py
```
