"""gearphm.vision: step-wise, dataset-agnostic image pipeline for tooth-surface damage.

Each module is one step with a fixed contract (numpy uint8 image in, image or mask out,
parameters as keyword arguments) so a step can be swapped or re-tuned for another dataset.

    load      catalog -> table of images to process; image reading
    denoise   noise estimate, denoising methods, detail-retention check
    enhance   histogram equalisation, CLAHE, illumination flattening
    roi       tooth-face mask (effective surface) and its verification
    classical training-free pit candidate mask + area ratio (baseline and pre-annotation)
    metrics   IoU / Dice / precision / recall / area ratio / relative error
    viz       overlays and grids for the notebooks
"""
