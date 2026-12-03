# Segmentation results

45 labelled frames, 0 skipped for want of a mask or a detection.

## Overall

| method | IoU | precision | recall | found | ms |
| --- | --- | --- | --- | --- | --- |
| ratio | 0.321 | 0.527 | 0.473 | 100% | 2 |
| gauss | 0.366 | 0.481 | 0.613 | 100% | 2 |
| grab | 0.442 | 0.605 | 0.611 | 100% | 135 |
| local | 0.386 | 0.504 | 0.688 | 100% | 2 |
| refine | 0.419 | 0.571 | 0.669 | 100% | 47 |
| unet | 0.664 | 0.781 | 0.806 | 100% | 24 |

## Held out: AC10E0B3, E897C596

The trained methods never saw these clips. Quote this table, not the
one above: most frames above come from clips the model trained on.

| method | IoU | precision | recall |
| --- | --- | --- | --- |
| ratio | 0.297 | 0.550 | 0.392 |
| gauss | 0.322 | 0.521 | 0.468 |
| grab | 0.461 | 0.602 | 0.688 |
| local | 0.393 | 0.474 | 0.748 |
| refine | 0.433 | 0.545 | 0.735 |
| unet | 0.501 | 0.569 | 0.840 |

unet scores +0.223 higher on the clips it trained on than on the held-out ones.


## By clip

| clip | ratio | gauss | grab | local | refine | unet |
| --- | --- | --- | --- | --- | --- | --- |
| 0E1CA848 | 0.326 | 0.493 | 0.548 | 0.494 | 0.527 | 0.856 |
| 19334940 | 0.363 | 0.359 | 0.397 | 0.319 | 0.370 | 0.770 |
| 54375BB2 | 0.350 | 0.251 | 0.238 | 0.278 | 0.273 | 0.463 |
| 59135C31 | 0.614 | 0.541 | 0.691 | 0.530 | 0.592 | 0.923 |
| AC10E0B3 | 0.121 | 0.135 | 0.442 | 0.377 | 0.417 | 0.508 |
| DF437A67 | 0.161 | 0.506 | 0.539 | 0.476 | 0.513 | 0.935 |
| E897C596 | 0.472 | 0.508 | 0.481 | 0.409 | 0.450 | 0.494 |
| F33FCD80 | 0.084 | 0.205 | 0.249 | 0.254 | 0.257 | 0.500 |
