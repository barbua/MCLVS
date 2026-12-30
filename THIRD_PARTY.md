# Third-party material

| Material | Where it is used here | License |
|---|---|---|
| Mapillary Traffic Sign Dataset (Ertler et al., ECCV 2020) | The files in `annotations/` and `splits/mtsd_*` are derived from its annotations. No image is included. | CC BY-NC-SA, as stated in the dataset's `LICENSE.txt`; the derived files are shared under the same terms |
| Tsinghua-Tencent 100K (Zhu et al., CVPR 2016) | Image keys in `splits/tt100k`. No image or box is included. | See the dataset's page |
| Ultralytics YOLOv8 | Training code used as a package. The YOLO checkpoints, and the backbone of MC-YOLOv8s, the dense and the hybrid models, start from its COCO weights. | AGPL-3.0 |
| DINOv3 (Meta) | Frozen backbone of MC-DINOv3. Its weights are not included, so the MC-DINOv3 checkpoints hold only the layers trained here. | DINOv3 License |
| torchvision | Faster R-CNN and its ImageNet weights | BSD-3-Clause |
