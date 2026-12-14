# Numerical Image Processing — CM5, CM6, CM7

Teaching materials for CentraleSupélec / L2S. Revised from the original Numerical Image Processing slides by Charles Soussen and Elisabeth Lahalle. The numerical demonstrations use Python, NumPy, SciPy, Matplotlib, scikit-image and ipywidgets.

## Lectures

- [CM5 — Denoising & Segmentation](CM5/README.md)
- [CM6 — Image Restoration & Inverse Problems](CM6/README.md)
- [CM7 — Regularization & Optimization](CM7/README.md)
- [All slides (109 pages)](slides/CM5_CM6_CM7.pdf)

## Browser demos

Click **Colab** in the PDF, or a link in the lecture README, then select **Runtime → Run all**. The **Notebook** buttons open the corresponding source on GitHub. The 14 notebooks are self-contained and use standard or synthetic images; they do not depend on files on your computer. An internet connection and access to Colab are required.

## Local Python (optional)

```bash
python -m pip install -r requirements.txt
python CM5/scripts/cm5_02_derivatives.py
```

Figure/animation generators are in `shared/figure_source/`.

## Deployment — important

Copy or upload the entire `image-processing/` directory to the **root** of `ghayem/teaching`, on branch `main`. Do not add a wrapping directory or change the names. The PDF and README hyperlinks already point at `https://colab.research.google.com/github/ghayem/teaching/blob/main/image-processing/...`. They will work after commit/push if the notebooks are accessible to the Colab user. For access by students without repository authorization, use a public repository or provide appropriate access. Check that you are authorized to distribute the revised course slides before making them public. If your repository uses a different branch, update the URLs accordingly or publish this directory on `main`.
