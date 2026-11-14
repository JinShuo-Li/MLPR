# Primary References

These sources motivate the design. Their reported results are not results of this project.

## Detection and training

1. Carion et al. **End-to-End Object Detection with Transformers.** ECCV 2020. [Paper](https://arxiv.org/abs/2005.12872), [official implementation](https://github.com/facebookresearch/detr). Set prediction and one-to-one Hungarian training.
2. Zhu et al. **Deformable DETR: Deformable Transformers for End-to-End Object Detection.** ICLR 2021. [Paper](https://arxiv.org/abs/2010.04159), [official implementation](https://github.com/fundamentalvision/Deformable-DETR). Sparse spatial attention and multi-scale features.
3. Li et al. **DN-DETR: Accelerate DETR Training by Introducing Query DeNoising.** CVPR 2022. [Paper](https://arxiv.org/abs/2203.01305), [official implementation](https://github.com/IDEA-Research/DN-DETR). Denoising to reduce matching instability.
4. Zhang et al. **DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection.** ICLR 2023. [Paper](https://arxiv.org/abs/2203.03605), [official implementation](https://github.com/IDEA-Research/DINO). Contrastive denoising and query/anchor initialization. This is the detection model, distinct from self-supervised ViT methods also named DINO.

## Datasets

5. Gong et al. **Unified Chinese License Plate Detection and Recognition with High Efficiency.** [Paper](https://arxiv.org/abs/2205.03582), [HTML Section 3](https://arxiv.org/html/2205.03582v1), [CRPD repository](https://github.com/yxgong0/CRPD).
6. Xu et al. **Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline.** ECCV 2018. [CCPD author repository](https://github.com/detectRecog/CCPD).
7. Zhang et al. **A Robust Attentional Framework for License Plate Recognition in the Wild.** [Paper](https://arxiv.org/abs/2006.03919), [CLPD author repository](https://github.com/wangpengnorman/CLPD_dataset).
8. Laroca et al. **A Robust Real-Time Automatic License Plate Recognition Based on the YOLO Detector.** IJCNN 2018. [UFPR dataset author page](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/), [updated author repository](https://github.com/raysonlaroca/ufpr-alpr-dataset).
9. Hsu, Chen, and Chung. **Application-Oriented License Plate Recognition.** [AOLP author repository](https://github.com/AvLab-CV/AOLP).

Documentation review date: 2026-11-14. Download links, actual file counts, annotation completeness, and permitted uses require verification against the acquired release.
