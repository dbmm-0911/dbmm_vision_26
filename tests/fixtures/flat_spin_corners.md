This regression fixture contains 451 synchronized camera transforms and refined
RGB corner detections, sequences 1900–3000 of the 2026-12-17 flat, in-place +3 rad/s
Bevy run at 2 m. It includes startup and the first plate handovers that caused an
incorrect negative angular rate. Fields are copied from the original frame
records; there is no target ground truth or identity in the fixture.

Original: build/flat-rotation-2m-campaign/pos-3-1/ekf/ekf-1797490968945392531/frames

The original 135×55 mm model fails the test (e.g. −6.69 rad/s at sequence 2223).
The calibrated detector endpoint model is 132×57 mm. This is a training/regression
fixture; independent validation is performed with fresh simulator episodes.
