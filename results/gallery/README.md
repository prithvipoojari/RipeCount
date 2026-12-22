# Where the count failed

These are the largest absolute count errors on the 161-photo test set at 640 px and confidence 0.35. Ranks keep the original ordering across groups. U means unripe, H means half-ripe, and R means ripe. Each prediction can match at most one label at box IoU ≥ 0.50. Misses and extras can cancel in the total.

An AI visual review assigned one primary factor per photo. The notes describe visible evidence and require human confirmation. Open the [HTML version](index.html) locally for larger comparisons.

Images adapted from [LaboroTomato by Laboro.AI Inc.](https://github.com/laboroai/LaboroTomato), resized with label and prediction overlays. These adaptations are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Clustered fruit (4)

### Rank 1 · IMG_1137.jpg · off by 90

Most tiny fruit in the dense bunches along the right side of the trough have no model box.

| Labels · 126 | Model · 36 |
|---|---|
| ![Label boxes, rank 1](1-labels.jpg) | ![Model boxes, rank 1](1-model.jpg) |

93 missed · 3 extra · 1 misgraded among matches

### Rank 2 · IMG_20191215_112711.jpg · off by 18

The tight red bunch at upper right has fewer boxes than labels. Several green fruit behind the large red ones are also missed.

| Labels · 51 | Model · 33 |
|---|---|
| ![Label boxes, rank 2](2-labels.jpg) | ![Model boxes, rank 2](2-model.jpg) |

19 missed · 1 extra · 4 misgraded among matches

### Rank 8 · IMG_20191215_112807.jpg · off by 8

The close row of tiny green tomatoes at upper right has fewer boxes than labels.

| Labels · 36 | Model · 28 |
|---|---|
| ![Label boxes, rank 8](8-labels.jpg) | ![Model boxes, rank 8](8-model.jpg) |

8 missed · 0 extra · 0 misgraded among matches

### Rank 12 · IMG_1132.jpg · off by 6

Overlapping brown fruit at lower left have fewer individual boxes than labels. Stems also cross the bunch.

| Labels · 21 | Model · 15 |
|---|---|
| ![Label boxes, rank 12](12-labels.jpg) | ![Model boxes, rank 12](12-model.jpg) |

7 missed · 1 extra · 1 misgraded among matches

## Occluded fruit (3)

### Rank 3 · IMG_20191215_111910.jpg · off by 17

Small fruit behind the central stems show through narrow gaps. Several labels just above the large brown tomato have no match.

| Labels · 53 | Model · 36 |
|---|---|
| ![Label boxes, rank 3](3-labels.jpg) | ![Model boxes, rank 3](3-model.jpg) |

21 missed · 4 extra · 1 misgraded among matches

### Rank 6 · IMG_1131.jpg · off by 8

Several small green fruit behind the thick diagonal stem on the left lack boxes.

| Labels · 54 | Model · 46 |
|---|---|
| ![Label boxes, rank 6](6-labels.jpg) | ![Model boxes, rank 6](6-model.jpg) |

12 missed · 4 extra · 2 misgraded among matches

### Rank 10 · IMG_20191215_111934.jpg · off by 7

Small green fruit partly hidden by crossing stems at center right are missed. The large red fruit remain visible.

| Labels · 16 | Model · 9 |
|---|---|
| ![Label boxes, rank 10](10-labels.jpg) | ![Model boxes, rank 10](10-model.jpg) |

7 missed · 0 extra · 1 misgraded among matches

## Cut off at the frame (1)

### Rank 9 · IMG_20191215_112718.jpg · off by 7

The model misses fruit cut off at the right border and a tiny bunch below the main vine.

| Labels · 24 | Model · 17 |
|---|---|
| ![Label boxes, rank 9](9-labels.jpg) | ![Model boxes, rank 9](9-model.jpg) |

8 missed · 1 extra · 0 misgraded among matches

## Lighting (1)

### Rank 5 · IMG_20191215_112517.jpg · off by 9

The small fruit on the left sit in deep shade. Several lack boxes while the brightly lit red fruit are detected.

| Labels · 32 | Model · 23 |
|---|---|
| ![Label boxes, rank 5](5-labels.jpg) | ![Model boxes, rank 5](5-model.jpg) |

10 missed · 1 extra · 2 misgraded among matches

## Other visible factors (3)

### Rank 4 · IMG_1122.jpg · off by 11

All 20 labels match. Some extra boxes enclose visible green fruit on the unlabeled upper-right branch.

| Labels · 20 | Model · 31 |
|---|---|
| ![Label boxes, rank 4](4-labels.jpg) | ![Model boxes, rank 4](4-model.jpg) |

0 missed · 11 extra · 0 misgraded among matches

### Rank 7 · IMG_20191215_111916.jpg · off by 8

The model misses the small blurred red and green fruit above the white trough at center left.

| Labels · 32 | Model · 24 |
|---|---|
| ![Label boxes, rank 7](7-labels.jpg) | ![Model boxes, rank 7](7-model.jpg) |

9 missed · 1 extra · 2 misgraded among matches

### Rank 11 · IMG_20191215_112012.jpg · off by 6

The model boxes the red plastic bracket on the left as ripe fruit and misses the tiny distant fruit above it.

| Labels · 23 | Model · 17 |
|---|---|
| ![Label boxes, rank 11](11-labels.jpg) | ![Model boxes, rank 11](11-model.jpg) |

8 missed · 2 extra · 2 misgraded among matches
