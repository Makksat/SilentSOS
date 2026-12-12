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

## yamnet.tflite (audio events)

`yamnet.tflite` is Google's YAMNet audio event classifier (521 AudioSet classes) as published
for the MediaPipe Audio Classifier, unmodified:
https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/latest/yamnet.tflite
(4,126,810 bytes, sha256 4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf,
identical to https://huggingface.co/litert-community/MediaPipe-AudioClassifier-YAMNet).
License: Apache License 2.0 (stated in the model metadata). Trained on AudioSet by Google.

`audio_metrics.json` holds evaluation numbers only (no audio). The evaluation datasets are
not redistributed and are not in this repository: ESC-50 (K. J. Piczak, CC BY-NC 3.0),
UrbanSound8K (J. Salamon, C. Jacoby, J. P. Bello, CC BY-NC 3.0; clips taken from the
Hugging Face copy danavery/urbansound8K), Nonspeech7k (M. M. Rashid, G. Li, C. Du; Zenodo
record 6967442 lists CC BY 4.0, while the paper describes non-commercial academic use, so
treat it as research-only), LibriSpeech test-clean (V. Panayotov et al., CC BY 4.0).
They were used for evaluation and threshold selection only, not to train any weights.
