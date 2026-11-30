# Second-pass validation

No model weights were retrained. This change improves decoding, temporal
association, and rendering around the existing pretrained segmentation model.

## Labelled development examples

Three images/masks previously downloaded from the public
[nngeek195/nail-segmentation-v1 repository](https://huggingface.co/nngeek195/nail-segmentation-v1/tree/main/scripts/Model%20Train%20Stage/dataset)
were used to compare boundary-refinement candidates. They are not distributed
with this project. Their overlap with the pretrained model's training set is
unknown. Since these examples informed the implementation, these are development
observations, NOT independent test accuracy or proof of webcam performance.

| Image suffix | Previous IoU | Refined IoU |
| --- | ---: | ---: |
| 001613 | 0.9162 | 0.9431 |
| 001617 | 0.8354 | 0.8363 |
| 001632 | 0.4980 | 0.5030 |

Precision increased on these examples; recall decreased slightly. The difficult
third image remains difficult. These numbers do not justify claiming the model
has learned new nail types or that every pose works.

A 960-pixel export improved some examples but not all and took about 150–210 ms
per inference locally, compared with roughly 65–110 ms for the existing export.
It was not adopted as the default. GrabCut boundary refinement was also tested
and not adopted because it inconsistently removed valid nail area.

## Regression checks

`python -m unittest discover -s tests -v` covers the previous pipeline checks
plus weak-detection association, rejecting weak new objects, bounded persistence
with reliable motion, boundary-jitter damping, edge refinement, and independence
of nail shading from surrounding skin brightness.

Headless video validation must decode both raw and rendered outputs and verify
matching frame counts/timestamp rows. This verifies processing/recording, not
accuracy: the bundled demo already has polish rendered into it.

Real-camera failures still require raw footage and accurate manual outlines.


## Third pass

30 regression tests pass, including new tests for repeated subpixel movement,
duplicate detection suppression, focused-pass acquisition restrictions, overlapping
paint, zero coverage, real-reflection preservation, and focus gating by nail size.

On a 150-frame synthetic sequence made from the existing project hand image,
rotation, scale and exposure varied together. Five tracks persisted after warm-up;
there were no empty frames. This is a regression scenario, not real-camera accuracy.

A cached-inference microbenchmark (40 iterations on the saved project hand image)
measured median mask decoding at 11.76 ms before and 8.56 ms after batching and
removing per-nail coordinate grids. It excludes neural-network inference and does
not imply that the entire application is 27% faster.

Single-frame segmentation outputs on the three development images remained
unchanged to the reported IoU precision. Focused crops are restricted to small
nails and can refine existing tracks only; unrestricted focused acquisition was
rejected because it introduced an extra track in a synthetic motion test.

CoreML acceleration was investigated but could not be validated under this
session's execution restrictions; it is not enabled. CPU thread counts from 1
through 6 did not justify changing the existing two-thread configuration.
