# Third Party Notice

This experiment rebuild is designed to interoperate with the official TransUNet implementation:

- Project: TransUNet
- Repository: https://github.com/Beckschen/TransUNet
- License: Apache-2.0

This rebuild package vendors the minimal official TransUNet files needed to restore the experiment scaffold:

- `networks/`
- `trainer.py`
- `test.py`
- `utils.py`
- `datasets/dataset_synapse.py`
- `third_party_notes/TransUNet-README.md`
- `licenses/TransUNet-LICENSE`

`test.py` is adapted in this package to add dataset-config loading and dry-run support.

No public medical image data is bundled in this package. The data reconstruction notes point to confirmed public source entities that must be downloaded and used under their own access terms:

- Synapse Multi-Atlas Labeling Beyond the Cranial Vault: https://www.synapse.org/Synapse:syn3193805
  - `averaged-training-images`: https://www.synapse.org/Synapse:syn10285054
  - `averaged-training-labels`: https://www.synapse.org/Synapse:syn10285076
  - `averaged-testing-images`: https://www.synapse.org/Synapse:syn10284975
- Medical Segmentation Decathlon Task02 Heart: https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar

The ImageNet21k pretrained R50+ViT-B_16 checkpoint is not bundled in the source package. It can be downloaded from the Google-hosted ViT model bucket used by the official TransUNet instructions:

- https://storage.googleapis.com/vit_models/imagenet21k/R50%2BViT-B_16.npz

For software copyright registration, do not submit the upstream TransUNet source code as independently authored source material. Use it only as an experiment dependency/reference unless ownership and licensing are handled separately.
