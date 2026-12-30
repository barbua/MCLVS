# DC-YOLOv8 (Lou et al., Electronics 2023, 12, 2323): design as read from the paper

Items marked *ours* are not specified in that paper and were chosen here. The code is in `mclvs/dc_yolov8.py`
and `mclvs/dc_yolov8s.yaml`.

## Fig. 1 (p. 4): YOLOv8 baseline
Backbone: Input -> CBS -> CBS -> C2f x3 -> CBS -> C2f x6 -> CBS -> C2f x6 -> CBS -> C2f x3 -> SPPF.
Neck (PAN-FPN): SPPF -> Upsample -> Concat(P4) -> C2f x3 -> Upsample -> Concat(P3) -> C2f x3 [P3 out]
-> CBS -> Concat -> C2f x3 [P4 out] -> CBS -> Concat -> C2f x3 [P5 out]. CBS = Conv + BN + SiLU.

## Fig. 2 (p. 6): MDC downsampling
Input -> CBS(c,1,1) -> three parallel branches {DWConv(c,3,2), CBS(c,3,2), MaxPool2d} -> Concat -> CBS(c,1,1).
Section 3.1 text: a 1x1 conv for dimensionality reduction, then 3x3 stride-2 conv, concatenated with
MaxPool and depth-wise separable conv. *ours*: MaxPool kernel 2 stride 2; the DWConv branch is a 3x3
depth-wise stride-2 conv followed by BN+SiLU (Ultralytics DWConv); reduction width c = c_out/2.

## Fig. 3d and Section 3.2 (p. 6): feature fusion
"In the first layer of feature extraction, the size of the picture was changed to 80x80, 40x40 and 20x20
by Maxpool. It was then concatenated with the outputs of different scales separately." (640-px input, so these
are the P3/P4/P5 grids.) Fig. 5 shows the Maxpool fed from the backbone right after the first MDC.
*ours*: the source is the output of the first backbone MDC (stride 4), max-pooled to strides 8/16/32 and
concatenated into the three bottom-up neck Concats.

## Fig. 4 (p. 7): DC module
(c) DC block: Input -> CBS(c,1,1) -> {DWConv(c,3,1), CBS(c,3,1)} -> Concat -> CBS(c,1,1).
(b) DC structure: Input -> DC -> DC -> Concat -> CBS(k,1,1) -> DC -> Concat -> CBS(k,1,1) -> DC -> Concat,
with dense skip connections (DenseNet / VoVNet style) from earlier DC outputs into the later Concats.
Text: "the most stable state could be achieved by replacing the C2f module in front of the head detector
with the DC module". *ours*: the exact skip pattern of (b) is approximated as dense concatenation of all
previous DC outputs at each Concat; widths k = c_out.

## Fig. 5 (p. 8): DC-YOLOv8 network
Backbone: Input -> CBS -> MDC -> C2f x3 -> MDC -> C2f x6 -> MDC -> C2f x6 -> MDC -> C2f x3 -> SPPF
(every stride-2 CBS after the stem replaced by MDC).
Neck: SPPF -> Upsample -> Concat(P4) -> C2f x3 -> Upsample -> Concat(P3) -> DC [P3 out] -> MDC ->
Concat(+ maxpooled shallow features) -> DC [P4 out] -> MDC -> Concat(+ maxpooled shallow features) -> DC [P5 out].
The three DC outputs feed the YOLOv8 detection head.

## Training in the paper (p. 8)
batch 8, 200 epochs (convergence after about 120), GTX 3070, torch 1.12.1; compared with YOLOv8s.
