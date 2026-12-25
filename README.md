# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/MartinPdeS/DeepPeak/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                               |    Stmts |     Miss |   Branch |   BrPart |      Cover |   Missing |
|--------------------------------------------------- | -------: | -------: | -------: | -------: | ---------: | --------: |
| DeepPeak/\_doublet.py                              |       62 |        0 |       12 |        1 |     98.65% |   73-\>70 |
| DeepPeak/\_plotting.py                             |       27 |        6 |       18 |        8 |     68.89% |16, 18, 20, 22, 24, 25-\>27, 28, 29-\>31 |
| DeepPeak/\_scientific\_network.py                  |       78 |        8 |       22 |        1 |     89.00% | 18-24, 34 |
| DeepPeak/analysis/comparison.py                    |      146 |       20 |       40 |       12 |     80.65% |36-38, 48-\>47, 50, 77, 84, 101, 104-108, 114, 123, 143, 150, 155, 163, 173, 259, 292-\>295, 295-\>301 |
| DeepPeak/analysis/dead\_time.py                    |       69 |       55 |       30 |        3 |     17.17% |45-46, 83-101, 122-123, 138, 140, 142, 201-255 |
| DeepPeak/analysis/dilution\_series.py              |      526 |      115 |      140 |       48 |     71.62% |68, 83, 88-90, 315-317, 324, 327, 336, 353-356, 359-360, 375, 387-\>389, 389-\>391, 392, 394, 396, 437-\>440, 527-529, 560-576, 580-\>582, 583, 585, 587, 625-626, 631-635, 655-662, 681, 683, 685, 699-700, 705-709, 740, 742, 744, 765-766, 833, 835, 837, 875, 884, 891-\>895, 900-956, 981-988, 990, 1037-1041, 1170, 1256-1283, 1301, 1364-\>1366, 1388, 1427-\>1429, 1430 |
| DeepPeak/analysis/distributions/amplitude.py       |       66 |       14 |       22 |        4 |     75.00% |24-33, 41, 55-\>58, 109, 125-131 |
| DeepPeak/analysis/distributions/event\_arrival.py  |      102 |       18 |       32 |       11 |     75.37% |60-\>64, 70-74, 98-101, 108-109, 112, 117, 121, 130, 135, 140-142, 168 |
| DeepPeak/analysis/distributions/width.py           |       71 |       20 |       24 |        6 |     66.32% |19-28, 36, 42-\>45, 46-51, 59, 82, 99-105 |
| DeepPeak/analysis/metrics/distributions.py         |      374 |       85 |      186 |       77 |     68.93% |18-20, 31-33, 105-135, 160-161, 166-\>212, 172, 187-\>197, 199-\>210, 215, 217-\>225, 225-\>227, 228, 230, 232, 250-251, 255-\>277, 282, 284-\>292, 292-\>294, 295, 297, 299, 320-321, 326-\>349, 352, 354-\>362, 362-\>364, 365, 367, 369, 424-425, 432, 446-\>476, 458, 481, 483-\>491, 491-\>493, 494, 496, 498, 522-\>551, 531, 554, 556-\>564, 567, 569, 571, 588-589, 604-\>623, 627, 629-\>637, 637-\>639, 640, 642, 644, 710, 724-\>755, 737, 760, 762-\>770, 773, 775, 777, 795-796, 801-\>831, 811, 834, 836-\>844, 844-\>846, 847, 849, 851, 868-869, 884-\>904, 908, 910-\>918, 918-\>920, 921, 923, 925 |
| DeepPeak/analysis/metrics/trace\_record.py         |      504 |       65 |      182 |       46 |     82.65% |26-33, 53, 59, 177, 183, 190, 252, 254, 267, 269, 416-417, 422, 424, 450-\>468, 460-\>468, 550, 552, 564-613, 616-619, 627, 629, 631, 796-797, 801, 810-811, 856, 866, 875, 883, 922-\>927, 927-\>930, 944, 946, 948, 1127-1128, 1133, 1135, 1148-\>1155, 1152-\>1155, 1156-1157, 1219, 1228, 1236, 1288-\>1293, 1293-\>1296, 1310, 1312, 1314 |
| DeepPeak/analysis/metrics/utils.py                 |        7 |        1 |        4 |        1 |     81.82% |        15 |
| DeepPeak/analysis/noise\_analysis.py               |      217 |       29 |       60 |       21 |     81.23% |28, 30, 34, 39, 44, 50, 56, 76-80, 94-95, 111, 168, 170, 178-179, 184, 204, 209, 255-\>266, 257-\>259, 287-\>301, 290-\>301, 336, 347-351, 363 |
| DeepPeak/analysis/pulse\_shape.py                  |      432 |      101 |      160 |       59 |     69.59% |33, 37, 42, 46, 54, 74-81, 88, 93, 103, 107, 121, 124, 128, 135-142, 168, 173, 175, 184-186, 196-197, 201, 204-207, 234-235, 247, 253, 289, 317-322, 342, 344, 345-\>347, 348, 367, 369-\>371, 373, 388, 392, 397, 400, 429, 437, 445, 451, 479, 503-\>512, 512-\>530, 514-\>530, 520-\>530, 543-\>550, 596, 599, 604, 610-\>613, 614, 700, 710, 714-717, 722, 727, 732-737, 740, 743-755, 763-767, 784, 790, 801, 808 |
| DeepPeak/analysis/series\_calculations.py          |       41 |        4 |       16 |        4 |     85.96% |34, 40, 60, 67 |
| DeepPeak/analysis/wavenet\_trace.py                |      316 |       76 |      118 |       34 |     69.59% |44, 54-61, 76, 79, 94, 103, 116-119, 123, 137, 149, 151, 163, 171-172, 194, 201, 205, 221-222, 242, 289-295, 329, 364, 394-402, 404, 454-456, 460-462, 501-\>514, 548-561, 599, 637-638, 685, 692, 699, 705-707, 718, 739, 746-747 |
| DeepPeak/benchmarking.py                           |      270 |       14 |       90 |       13 |     92.50% |153, 176-\>174, 191, 206-207, 213, 227-\>229, 287, 310, 365, 372, 377, 381, 391, 397, 424 |
| DeepPeak/core/acquisition.py                       |      127 |       13 |       48 |       15 |     84.00% |17, 38, 43, 52, 81, 84-\>88, 92, 93-\>95, 131, 132-\>134, 149, 156, 164-165, 169, 171 |
| DeepPeak/core/config.py                            |      176 |       34 |       74 |       28 |     73.60% |16, 18, 20, 77, 96-102, 133, 165, 167, 169-170, 172, 199, 201, 205, 234, 236, 284, 286, 288, 290, 292, 339, 341, 360, 362, 369, 405, 407, 427 |
| DeepPeak/core/types.py                             |      148 |       17 |       50 |       15 |     83.84% |19, 29, 33, 35, 72, 74, 88, 92, 97, 100, 106, 197, 202, 212, 297, 359, 370 |
| DeepPeak/detection/base.py                         |       86 |        8 |       20 |        8 |     84.91% |88-89, 102, 109, 120, 130, 142, 163, 173-\>176 |
| DeepPeak/detection/cholesky\_solver.py             |       30 |        1 |        6 |        1 |     94.44% |        57 |
| DeepPeak/detection/classical.py                    |       30 |        1 |       12 |        2 |     92.86% |41, 49-\>53 |
| DeepPeak/detection/closed\_form\_solver.py         |      181 |      137 |       30 |        3 |     22.27% |48-72, 118, 124, 127-134, 152, 187-209, 232-245, 268-283, 298-320, 333-349, 372-473 |
| DeepPeak/detection/compact.py                      |       57 |        1 |       12 |        1 |     97.10% |50, 58-\>exit |
| DeepPeak/detection/inverse.py                      |      150 |        4 |       50 |        3 |     96.50% |66, 73, 172-173 |
| DeepPeak/detection/non\_maximum\_suppression.py    |      315 |      162 |       66 |       11 |     44.09% |107-\>111, 111-\>115, 140, 144-\>148, 148-\>151, 206, 210, 214, 219, 223-224, 240, 264-288, 292-293, 301-303, 307-326, 330-332, 342-343, 360-385, 397-404, 502-503, 523-525, 642-643, 652-654, 674-676, 705, 707, 735-813, 824-834, 845-853, 862-864 |
| DeepPeak/detection/peak\_locator.py                |      154 |       26 |       74 |       16 |     78.07% |10, 46, 135, 139-142, 146, 153, 158-165, 168, 178-\>182, 229, 244, 246, 248, 251, 255-258, 280 |
| DeepPeak/detection/triggers.py                     |       63 |        9 |       20 |        9 |     78.31% |21, 24, 27, 30, 53, 72, 120, 122, 124 |
| DeepPeak/detection/width.py                        |       74 |        6 |       20 |        2 |     91.49% |82-85, 107-108 |
| DeepPeak/detection/zero\_crossing.py               |      206 |      170 |       54 |        0 |     13.85% |51, 54, 68-108, 146, 150, 154, 159, 162-163, 189-241, 286-291, 302-351, 376-458, 474-477, 488-492, 503-513 |
| DeepPeak/detectors.py                              |       80 |       13 |       12 |        4 |     79.35% |26, 49, 65, 71, 75-83 |
| DeepPeak/distributions.py                          |       14 |        1 |        2 |        1 |     87.50% |        31 |
| DeepPeak/events.py                                 |      299 |       51 |       88 |       23 |     79.33% |50, 52, 61, 80, 105, 110, 116, 123, 138, 144-145, 158-\>161, 162, 164, 170, 181, 196, 198-\>202, 206, 252, 256, 261, 288, 302, 311, 321, 331-333, 339, 386, 392, 427-438, 454, 460, 466, 470-471, 485, 488, 505-507 |
| DeepPeak/experiments.py                            |       52 |        5 |       18 |        6 |     84.29% |42, 46-\>44, 49, 52, 58, 69 |
| DeepPeak/fpga/rtl.py                               |      165 |        3 |       62 |        1 |     98.24% |   226-238 |
| DeepPeak/generation/dataset.py                     |      325 |      140 |      176 |       35 |     51.90% |98-\>104, 106, 108-\>111, 111-\>115, 130, 135, 141, 148, 184, 257, 268, 270, 273, 319, 321-326, 329-\>331, 350-352, 381, 397-401, 457, 489-543, 575-626, 661, 665, 671, 674, 678, 681, 718, 722-728, 759-773, 853, 867, 877-881, 888, 893, 905-912, 941-944, 949, 952-955 |
| DeepPeak/generation/kernels/base.py                |      175 |       37 |       74 |       16 |     73.09% |35-\>40, 38-39, 50, 67, 69, 134, 152-174, 177, 182-\>184, 184-\>186, 186-\>188, 232, 262-\>282, 264-\>282, 329, 361-369, 382, 384 |
| DeepPeak/generation/kernels/custom.py              |      180 |       44 |       42 |        5 |     68.92% |104-137, 150, 174, 304-305, 387-401, 414, 416, 418 |
| DeepPeak/generation/kernels/dirac.py               |       39 |       26 |        6 |        0 |     28.89% |68-105, 136-140 |
| DeepPeak/generation/kernels/lorentzian.py          |       18 |        6 |        0 |        0 |     66.67% |38, 69-81, 104 |
| DeepPeak/generation/kernels/square.py              |       21 |        9 |        0 |        0 |     57.14% |37, 69-81, 113-117 |
| DeepPeak/generation/kernels/two\_lobe\_gaussian.py |       76 |        2 |        8 |        4 |     92.86% |76, 87-\>89, 89-\>91, 91-\>93, 116 |
| DeepPeak/generation/noises/base.py                 |       34 |        6 |       14 |        5 |     77.08% |18, 35, 37, 42, 44-45 |
| DeepPeak/generation/noises/correlated\_gaussian.py |       28 |       18 |        6 |        0 |     29.41% |33-36, 62-76 |
| DeepPeak/generation/peak\_count.py                 |       67 |        7 |       14 |        6 |     83.95% |29, 39, 41, 54, 58, 63, 99 |
| DeepPeak/generation/signal\_generator.py           |      198 |       39 |      102 |       21 |     76.00% |74, 81, 143, 145, 147, 150, 166-170, 218-219, 222-224, 260, 282-\>265, 308, 317-322, 330-333, 337, 344, 359, 361-362, 384, 386, 398-400, 402 |
| DeepPeak/instrument\_benchmark.py                  |      127 |       30 |       30 |        4 |     75.80% |22-33, 37, 41, 45, 49, 53, 57-59, 63, 67-71, 79, 93, 95, 107-\>112, 110-111 |
| DeepPeak/instrument\_model.py                      |      227 |       18 |       60 |       15 |     88.50% |55, 57, 60, 63, 67, 78, 96, 162, 195, 209, 227, 245-246, 289, 303, 318-\>333, 327, 334, 339 |
| DeepPeak/io/trace\_io.py                           |       91 |        5 |       16 |        8 |     87.85% |132, 147, 149, 185, 222-\>224, 247, 270-\>278, 279-\>284 |
| DeepPeak/joint.py                                  |      282 |       17 |       92 |       16 |     90.64% |85-\>87, 120, 143, 152-\>155, 256-261, 286, 288, 291, 297, 302, 390-\>396, 392-\>396, 470, 474, 481, 485, 489 |
| DeepPeak/joint\_plots.py                           |      169 |       10 |       50 |       14 |     89.04% |33, 38, 77, 93-94, 105, 116-\>118, 143, 148-\>156, 153, 155, 163-\>165, 174-\>186, 180-\>exit, 193 |
| DeepPeak/kernels.py                                |       65 |        3 |       16 |        4 |     91.36% |56-\>45, 86, 104, 127 |
| DeepPeak/metrics/resolution.py                     |       26 |        1 |       10 |        1 |     94.44% |        40 |
| DeepPeak/models/base.py                            |      192 |      124 |       92 |       14 |     29.58% |29-30, 44-47, 51, 55-61, 109-\>111, 140-145, 188-191, 235-\>239, 238, 256, 258-\>260, 261, 267, 269, 274, 276, 291-292, 321-328, 330, 332, 586-687 |
| DeepPeak/models/dense.py                           |       31 |        2 |        6 |        2 |     89.19% |    60, 68 |
| DeepPeak/models/evaluation.py                      |       24 |        3 |        4 |        2 |     82.14% |66, 78, 106 |
| DeepPeak/models/losses.py                          |       95 |        3 |       12 |        4 |     93.46% |11-\>13, 187, 221, 277 |
| DeepPeak/models/plotting.py                        |       60 |        8 |       34 |       13 |     77.66% |64, 70, 72, 78-\>80, 85, 88-\>98, 89-\>98, 90-\>89, 109-\>112, 123, 130, 133, 136 |
| DeepPeak/models/training.py                        |       59 |        7 |       26 |        7 |     83.53% |68, 70, 72, 74, 76, 78, 103-\>120, 164 |
| DeepPeak/models/unet1d.py                          |      112 |       56 |       22 |        4 |     47.76% |29-39, 60, 90, 134-158, 167-238 |
| DeepPeak/models/wavenet.py                         |      147 |       26 |       40 |       11 |     78.07% |70, 81-88, 102-111, 119, 126-127, 190, 202, 225, 324-342, 350, 385-\>390, 390-\>395 |
| DeepPeak/multitask.py                              |      164 |       24 |       66 |       17 |     81.30% |32, 121, 129, 150, 154, 156, 161, 185, 188, 192, 194-\>196, 199, 203, 206, 208-\>214, 235, 241-242, 251-252, 256-265 |
| DeepPeak/noise.py                                  |       46 |        3 |        6 |        3 |     88.46% |28, 49, 81 |
| DeepPeak/pipeline.py                               |       62 |        3 |       14 |        3 |     92.11% |135, 186, 191 |
| DeepPeak/plotting/trace\_plots.py                  |      167 |      143 |       76 |        3 |     12.76% |30, 58-60, 65-67, 75-325 |
| DeepPeak/plotting/trace\_record.py                 |       20 |        9 |        8 |        1 |     42.86% |12-\>14, 20-22, 28-30, 36-38 |
| DeepPeak/processing.py                             |      170 |       12 |       74 |       13 |     89.75% |52, 64-\>68, 161, 185-\>188, 197-199, 203-\>207, 209, 275, 286, 303-\>306, 315-317, 321-\>325, 326 |
| DeepPeak/profiling.py                              |      109 |        6 |       32 |        5 |     92.20% |30, 96, 148, 202, 208, 224 |
| DeepPeak/refiners.py                               |       71 |        5 |       24 |       10 |     84.21% |28, 32, 38, 49, 51, 60-\>64, 64-\>69, 76-\>78, 78-\>80, 84-\>46 |
| DeepPeak/resolution.py                             |       86 |        7 |       24 |        6 |     88.18% |52, 60, 73, 75, 80, 86, 133 |
| DeepPeak/scientific.py                             |      208 |       13 |       46 |       11 |     90.55% |28, 44, 196, 275, 328, 340, 370, 372, 375, 380, 399-401, 412 |
| DeepPeak/simulation.py                             |      253 |       24 |      104 |       22 |     86.55% |97-99, 131, 133, 135, 137, 139, 141, 143, 216, 218-\>230, 220, 225, 229, 260, 262, 265-\>263, 267, 274, 298, 301, 319, 337, 348, 360 |
| DeepPeak/study.py                                  |      116 |       21 |       32 |        8 |     80.41% |23, 25, 27, 45-\>51, 49-\>51, 62-\>64, 107-115, 119-121, 125-127, 147, 151, 159-160 |
| DeepPeak/training\_v4.py                           |      153 |       47 |       52 |        7 |     69.76% |11-12, 18, 24, 58-82, 91, 95-96, 119-131, 145-146, 167-\>101 |
| DeepPeak/utils/datasets.py                         |       16 |       13 |        4 |        0 |     15.00% |     10-31 |
| DeepPeak/utils/history.py                          |       28 |       23 |       12 |        0 |     12.50% |8-14, 24-47 |
| DeepPeak/utils/io.py                               |       16 |       13 |        6 |        0 |     13.64% |     40-59 |
| DeepPeak/utils/iterables.py                        |       10 |        1 |        4 |        1 |     85.71% |        15 |
| DeepPeak/utils/signal\_processing.py               |       63 |       23 |       18 |        5 |     60.49% |15-37, 43, 94, 125-126, 129-130, 137 |
| DeepPeak/views.py                                  |      148 |       32 |       24 |        5 |     76.16% |33-34, 53, 57-59, 108, 112, 116, 129-\>128, 162, 169-180, 184, 188, 195-\>193, 198-\>200, 210-217, 221, 225, 229, 233, 247-\>249, 250 |
| DeepPeak/waveforms.py                              |      427 |       49 |      116 |       24 |     85.45% |82, 100, 127, 141, 147, 218, 225, 232, 239, 245, 275, 308, 335, 339, 359-379, 383, 387, 391, 395, 410-\>414, 491, 510, 520-522, 550, 553-554, 574, 579, 580-\>582, 676, 690, 700, 753 |
| **TOTAL**                                          | **11084** | **2411** | **3576** |  **853** | **73.66%** |           |

12 files skipped due to complete coverage.


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/MartinPdeS/DeepPeak/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/MartinPdeS/DeepPeak/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/MartinPdeS/DeepPeak/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/MartinPdeS/DeepPeak/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2FMartinPdeS%2FDeepPeak%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/MartinPdeS/DeepPeak/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.