# Model notice

`distress_pose_mlp.json` is a small classifier (open palm / thumb folded in / fist / other)
trained on hand landmarks from **HaGRIDv2** (HaGRID — HAnd Gesture Recognition Image
Dataset, A. Kapitanov, K. Kvanchiani, A. Nagaev, R. Kraynov, A. Makhliarchuk et al.),
https://github.com/hukenovs/hagrid.

HaGRID is provided under the "Public license with attribution and conditions reserved"
(a reworking of CC BY-SA 4.0; not a Creative Commons license):
https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf. The material is provided
"as is", without warranties.

Changes: only the annotation JSON (MediaPipe 21-point landmarks per hand, class labels,
subject ids) was used; no images. Landmarks were normalized (wrist origin, rotation,
palm-size scale), mirrored for augmentation, and used to fit the weights in this file.
If these weights are redistributed as Adapted Material, they are offered under
CC BY-SA 4.0 with this attribution. This note is not legal advice.

`distress_pose_metrics.json` holds the evaluation numbers (no landmarks).
