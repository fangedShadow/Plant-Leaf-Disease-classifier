# Background images for random-background augmentation (Fix 1)

`RandomBackground` (in `src/lab2field/data/transforms.py`) cuts the leaf out of a lab image with
a colour-threshold mask and pastes it onto a random crop of an image from this folder.

**Rules**

1. **Never use images from any field dataset's val or test split.** PlantDoc, Plant Pathology
   and Cassava photos would leak test backgrounds into training and inflate the cross-domain numbers.
2. Prefer outdoor scenes without a clearly visible single leaf in the centre: soil, grass, foliage,
   sky, hands, mulch, benches.
3. Write down the source and license of whatever goes here in the table below.

**TODO(team): choose the source.** The proposal does not specify one. Possible options:

- Describable Textures Dataset (DTD) or another public texture/scene set
- Our own outdoor photos (phones, a campus walk)
- Background-only crops cut from field *train* splits (allowed by the rules above, but it
  mixes field data into a fix that is meant to use lab data only, so report it if used)

| Source | # images | License | Added by |
|--------|----------|---------|----------|
|        |          |         |          |

The folder contents are git-ignored. Only this README is committed.
