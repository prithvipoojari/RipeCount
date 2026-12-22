# RipeCount labeling guide · v1

Count each visible tomato once. Draw one mask per fruit and grade its visible skin. Apply the same rules to cherry and larger tomatoes. These are project conventions for future annotation. The published LaboroTomato labels stay unchanged.

| 0 · Unripe | 1 · Half-ripe | 2 · Ripe |
|---|---|---|
| ![Single green tomato](examples/IMG_0996.jpg) | ![Partly colored tomato with green shoulders](examples/IMG_20191215_111338.jpg) | ![Predominantly red tomato](examples/IMG_1094.jpg) |
| Green or whitish, less than 30% red. | Mixed green and developing red or orange, 30% to under 90% red. | At least 90% red. Small pale patches are fine. |

The source uses approximate percentages. Assign the ambiguous 30% boundary to half-ripe. Judge color by eye on visible skin, excluding glare, deep shadow and the green cap. Color alone cannot establish flavor, firmness or harvest readiness.

## Drawing a mask

1. **Hidden fruit.** Trace visible skin up to the leaf, stem or other fruit. Never fill in a hidden back half. Omit fully hidden fruit. If a sliver cannot be identified or graded, flag it for review before export.
2. **Clusters.** Follow the outline of each tomato, including the one behind its neighbor. Keep touching tomatoes separate. Link disconnected pieces only when clearly part of the same fruit. Flag multipart shapes for review because the current converter expects one polygon per instance.
3. **Image edge.** Include an identifiable fruit even if cropped. Close the mask along the border and grade the visible area. Flag doubtful cases.
4. **Pre-labels.** Split merged masks, remove duplicates and false positives, add missing fruit, then check every boundary and assign a grade. A SAM prompt supplies no ripeness label.

## Resolving disagreements

Two labelers work independently on a shared sample. Compare counts first. Pair masks one-to-one at mask IoU ≥ 0.50, then review unmatched instances, boundary disagreements and conflicting grades at full resolution. Agree on the outline before judging color. A third reviewer resolves remaining cases. Log image, instance, both grades, final decision, reason and guide version. Keep unresolved cases outside the training export.

Examples are resized training photos from [LaboroTomato, Laboro.AI Inc.](https://github.com/laboroai/LaboroTomato). The images and adaptations are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
