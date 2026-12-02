# Lab 10 – Low-Light Image Enhancement with a Pretrained SID Model

Digital Signal Processing (IT00BD97-3001), Savonia
Author: Hossam

## What this does
This lab runs a pretrained **"Learning to See in the Dark" (SID)** network in MATLAB, without training it or downloading the SID dataset.

1. The script downloads the pretrained low-light model (only the first time).
2. It reads an input image (`Example_03.png`) and resizes it to 512×512.
3. It makes the image darker (`darkFactor`) and adds Gaussian noise to simulate a low-light photo.
4. It builds a simple 4-channel "fake RAW" input and runs the network.
5. It shows **original → dark/noisy → enhanced** results.

## My changes

### 1. Changed `darkFactor` and noise level
`Example_03.png` is **already a dark photo**. With the original settings (`darkFactor = 0.03`, noise variance `0.002`), the image became almost completely black, and the network output was mostly noise.

I changed:
```matlab
darkFactor = 0.5;                                      % was 0.03
I_dark_noisy = imnoise(I_dark, "gaussian", 0, 0.0005); % was 0.002
```
After this change, the network output shows the scene again: the "United" sign and the door frame are visible.

### 2. Post-processing with imadjust + imsharpen
The network output is still quite dark and flat, so I added a post-processing step after the network:
```matlab
out_improved = imadjust(out, stretchlim(out, [0.01 0.99]), []);
out_improved = imsharpen(out_improved, "Radius", 1, "Amount", 0.4);
```
- **`imadjust` + `stretchlim`** stretches the contrast to the full 0–255 range.
- **`imsharpen`** (unsharp masking) makes edges clearer.

### What I observed
- The plain network output (3rd panel) recovers the shapes in the scene, but it is dim and has a blotchy texture.
- The post-processed output (4th panel) is much brighter and the sign and vertical door edges are easier to see. But it also makes the noise/blotchy texture stronger, so contrast stretching and sharpening are a trade-off between visibility and noise.
- The pretrained SID model works best on real RAW camera data. Here we only feed it a grayscale image copied into 4 channels ("fake RAW"), which is probably why the result is noisy.

## Results

| Input | Dark + noisy | Network output | My improved output |
|---|---|---|---|
| ![](results/1_input.png) | ![](results/2_dark_noisy.png) | ![](results/3_enhanced_network.png) | ![](results/4_enhanced_improved.png) |

![Comparison](results/comparison.png)

## How to run
1. Put `Example_03.png` (or your own image) in the same folder as the script.
2. Open `lab10_lowlight_sid.m` in MATLAB and click **Run**.
3. Result images are saved in the `results/` folder.

Requires: MATLAB with Image Processing Toolbox and Deep Learning Toolbox.
