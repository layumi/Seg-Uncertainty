## Awesome Segmentation Domain Adaptation [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

If you notice any result or the public code that has not been included in this page, please connect [Zhedong Zheng](mailto:zdzheng12@gmail.com) without hesitation to add the method. You are welcomed! 
or create pull request.

Priorities are given to papers whose codes are published.

## Benchmark results

Results on the two standard synthetic-to-real benchmarks for this task. All numbers are mIoU on the Cityscapes validation set, each method at its best reported configuration, taken from the comparison tables of the original papers. Where a method is quoted by several papers the value may differ by about 1 mIoU depending on the evaluation protocol, see the notes below.

### GTA5 → Cityscapes (19 classes)

| Year | Method | Venue | Backbone | mIoU | Code |
| :-- | :-- | :-- | :-- | --: | :-- |
| 2018 | AdaptSegNet | CVPR2018 | DeepLabV2 (ResNet-101) | 42.4 | [code](https://github.com/wasidennis/AdaptSegNet) |
| 2019 | ADVENT | CVPR2019 | DeepLabV2 (ResNet-101) | 45.5 | [code](https://github.com/valeoai/ADVENT) |
| 2019 | CBST | ICCV2019 | DeepLabV2 (ResNet-101) | 45.9 | [code](https://github.com/yzou2/CBST) |
| 2019 | BDL | CVPR2019 | DeepLabV2 (ResNet-101) | 48.5 | [code](https://github.com/liyunsheng13/BDL) |
| 2020 | MRNet | IJCAI2020 | DeepLabV2 (ResNet-101) | 48.3 | [code](https://github.com/layumi/Seg-Uncertainty) |
| 2021 | MRNet + Rectifying | IJCV2021 | DeepLabV2 (ResNet-101) | 50.3 | [code](https://github.com/layumi/Seg-Uncertainty) |
| 2021 | DACS | CVPR2021 | DeepLabV2 (ResNet-101) | 52.1 | [code](https://github.com/vikolss/DACS) |
| 2021 | ProDA | CVPR2021 | DeepLabV2 (ResNet-101) | 57.5 | [code](https://github.com/microsoft/ProDA) |
| 2022 | AdaBoost | TIP2022 | DeepLabV2 (ResNet-101) | 50.9 | [code](https://github.com/layumi/AdaBoost_Seg) |
| 2022 | ProCA | ECCV2022 | DeepLabV2 (ResNet-101) | 56.3 | [code](https://github.com/jiangzhengkai/ProCA) |
| 2022 | DecoupleNet | ECCV2022 | DeepLabV2 (ResNet-101) | 59.1 | [code](https://github.com/dvlab-research/DecoupleNet) |
| 2022 | CPSL | CVPR2022 | DeepLabV2 (ResNet-101) | 60.8 | [code](https://github.com/lslrh/CPSL) |
| 2022 | DAFormer | CVPR2022 | MiT-B5 | 68.3 | [code](https://github.com/lhoyer/DAFormer) |
| 2022 | HRDA | ECCV2022 | MiT-B5 | 73.8 | [code](https://github.com/lhoyer/HRDA) |
| 2023 | PiPa (on HRDA) | ACM MM2023 | MiT-B5 | 75.6 | [code](https://github.com/chen742/PiPa) |
| 2023 | MIC (on HRDA) | CVPR2023 | MiT-B5 | 75.9 | [code](https://github.com/lhoyer/MIC) |
| 2024 | CoPT (on MIC) | ECCV2024 | MiT-B5 | 76.1 | [code](https://github.com/cfmata/CoPT) |
| 2024 | PiPa++ (on HRDA) ‡ | arXiv2024 | MiT-B5 | 76.6 | - |
| 2024 | DCF † (on MIC) | ACM MM2024 | MiT-B5 | 77.7 | [code](https://github.com/chen742/DCF) |
| 2025 | BLDA (on MIC) | ICML2025 | MiT-B5 | 77.1 | [code](https://github.com/Woof6/BLDA) |
| - | Supervised on Cityscapes train labels | - | MiT-B5 | 77.6 | - |

### SYNTHIA → Cityscapes (16 classes)

| Year | Method | Venue | Backbone | mIoU | Code |
| :-- | :-- | :-- | :-- | --: | :-- |
| 2020 | MRNet | IJCAI2020 | DeepLabV2 (ResNet-101) | 46.5 | [code](https://github.com/layumi/Seg-Uncertainty) |
| 2021 | MRNet + Rectifying | IJCV2021 | DeepLabV2 (ResNet-101) | 47.9 | [code](https://github.com/layumi/Seg-Uncertainty) |
| 2021 | DACS | CVPR2021 | DeepLabV2 (ResNet-101) | 48.3 | [code](https://github.com/vikolss/DACS) |
| 2021 | ProDA | CVPR2021 | DeepLabV2 (ResNet-101) | 55.5 | [code](https://github.com/microsoft/ProDA) |
| 2022 | AdaBoost | TIP2022 | DeepLabV2 (ResNet-101) | 50.4 | [code](https://github.com/layumi/AdaBoost_Seg) |
| 2022 | ProCA | ECCV2022 | DeepLabV2 (ResNet-101) | 53.0 | [code](https://github.com/jiangzhengkai/ProCA) |
| 2022 | DecoupleNet | ECCV2022 | DeepLabV2 (ResNet-101) | 57.0 | [code](https://github.com/dvlab-research/DecoupleNet) |
| 2022 | CPSL | CVPR2022 | DeepLabV2 (ResNet-101) | 57.9 | [code](https://github.com/lslrh/CPSL) |
| 2022 | DAFormer | CVPR2022 | MiT-B5 | 60.9 | [code](https://github.com/lhoyer/DAFormer) |
| 2022 | HRDA | ECCV2022 | MiT-B5 | 65.8 | [code](https://github.com/lhoyer/HRDA) |
| 2023 | MIC (on HRDA) | CVPR2023 | MiT-B5 | 67.3 | [code](https://github.com/lhoyer/MIC) |
| 2023 | PiPa (on HRDA) | ACM MM2023 | MiT-B5 | 68.2 | [code](https://github.com/chen742/PiPa) |
| 2024 | CoPT (on MIC) | ECCV2024 | MiT-B5 | 67.4 | [code](https://github.com/cfmata/CoPT) |
| 2024 | PiPa++ (on HRDA) ‡ | arXiv2024 | MiT-B5 | 68.7 | - |
| 2024 | DCF † (on MIC) | ACM MM2024 | MiT-B5 | 69.3 | [code](https://github.com/chen742/DCF) |
| 2025 | BLDA (on MIC) | ICML2025 | MiT-B5 | 69.1 | [code](https://github.com/Woof6/BLDA) |

**Notes**
- "†" marks methods that additionally train with depth data. Their scores are not directly comparable with the RGB-only methods.
- "‡" marks a preprint that has not completed peer review ([PiPa++](https://arxiv.org/abs/2407.17101), arXiv 2024, under TMM review). It is the extended version of [PiPa](https://arxiv.org/abs/2211.07609) (ACM MM2023) and has no public code; the [PiPa repository](https://github.com/chen742/PiPa) only covers the 2023 version. Its gain over PiPa (+1.0 on GTA5, +0.5 on SYNTHIA) is inside the report-to-report spread described below.
- The two tables are **not comparable with each other**. GTA5 → Cityscapes is evaluated over 19 classes while SYNTHIA → Cityscapes is evaluated over the 16 shared classes. For SYNTHIA the mIoU must be averaged over 16 classes; averaging over 19 under-reports the score by about 4 points.
- Both tables are a timeline rather than a strict ranking, because the protocol changes over time (backbone, crop size, single-scale or sliding-window inference). The backbone is the dominant factor: HRDA reaches 63.0 with DeepLabV2 and 73.8 with MiT-B5.
- Values come from the original papers or from the comparison tables of MIC (CVPR2023), DiDA (NeurIPS2025) and BLDA (ICML2025). The same method can differ by about 1 mIoU between reports (MIC is 75.9 in its own paper and 74.61 in CoPT), so a gap below about 1.5 mIoU should not be read as progress.
- GTA5 → Cityscapes is close to saturated: the best RGB-only result (77.1) is within 0.5 mIoU of supervised training on Cityscapes (77.6). Since 2024, most papers use GTA5 as the labelled source domain but target ACDC, Dark Zurich, BDD100K or Mapillary instead.

## Papers

**Arxiv**
- Cross-Region Domain Adaptation for Class-level Alignment [[14 Sep 2021]](https://arxiv.org/pdf/2109.06422.pdf)
- Contrastive Learning and Self-Training for Unsupervised Domain Adaptation in Semantic Segmentation [[5 May 2021]](https://arxiv.org/abs/2105.02001)
- ACDC: The Adverse Conditions Dataset with Correspondences for Semantic Driving Scene Understanding [[29 April 2021]](https://arxiv.org/abs/2104.13395)
- Domain Adaptive Semantic Segmentation with Self-Supervised Depth Estimation [[28 Apr 2021]](https://arxiv.org/abs/2104.13613)
- Class-Conditional Domain Adaptation on Semantic Segmentation [[27 Nov 2019]](https://arxiv.org/abs/1911.11981v1)
- Domain Bridge for Unpaired Image-to-Image Translation and Unsupervised Domain Adaptation [[23 Oct 2019]](https://arxiv.org/abs/1910.10563)
- Restyling Data: Application to Unsupervised Domain Adaptation [[24 Sep 2019]](https://arxiv.org/abs/1909.10900)
- Adversarial Learning and Self-Teaching Techniques for Domain Adaptation in Semantic Segmentation [[2 Sep 2019]](https://arxiv.org/abs/1909.00781v1)
- FCNs in the Wild: Pixel-level Adversarial and Constraint-based Adaptation [[8 Dec 2016]](https://arxiv.org/abs/1612.02649)

**Journal**
- Adaptive Boosting for Domain Adaptation: Towards Robust Predictions in Scene Segmentation [[TIP 2022]](https://arxiv.org/abs/2103.15685)[[code]](https://github.com/layumi/AdaBoost_Seg)
- Rectifying Pseudo Label Learning via Uncertainty Estimation for Domain Adaptive Semantic Segmentation 
[[IJCV 2021]](https://arxiv.org/abs/2003.03773)
- Affinity Space Adaptation for Semantic Segmentation Across Domains [[TIP2020]](https://arxiv.org/pdf/2009.12559.pdf)
- Semantic-aware short path adversarial training for cross-domain semantic segmentation [[Neurocomputing 2019]](https://www.sciencedirect.com/science/article/pii/S0925231219315656#fig0002) 
- Weakly Supervised Adversarial Domain Adaptation for Semantic Segmentation in Urban Scenes [[TIP 2019]](https://arxiv.org/abs/1904.09092v1)

**Conference**
- RecycleLoRA: Rank-Revealing QR-Based Dual-LoRA Subspace Adaptation for Domain Generalized Semantic Segmentation [[CVPR2026]](https://arxiv.org/abs/2603.28142) [[Code]](https://github.com/chanseul01/RecycleLoRA)
- Open-Vocabulary Domain Generalization in Urban-Scene Segmentation [[CVPR2026]](https://arxiv.org/abs/2602.18853) [[Code]](https://github.com/DZhaoXd/s2_corr)
- Towards Unsupervised Domain Bridging via Image Degradation in Semantic Segmentation [[NeurIPS2025]](https://arxiv.org/abs/2412.10339) [[Code]](https://github.com/Woof6/DiDA)
- Balanced Learning for Domain Adaptive Semantic Segmentation [[ICML2025]](https://arxiv.org/abs/2512.06886) [[Code]](https://github.com/Woof6/BLDA)
- Unlocking Constraints: Source-Free Occlusion-Aware Seamless Segmentation [[ICCV2025]](https://arxiv.org/abs/2506.21198) [[Code]](https://github.com/yihong-97/UNLOCK)
- Exploiting Domain Properties in Language-Driven Domain Generalization for Semantic Segmentation [[ICCV2025]](https://arxiv.org/abs/2512.03508) [[Code]](https://github.com/jone1222/DPMFormer)
- FreeDNA: Endowing Domain Adaptation of Diffusion-Based Dense Prediction with Training-Free Domain Noise Alignment [[ICCV2025]](https://arxiv.org/abs/2506.22509) [[Code]](https://github.com/xuhang07/FreeDNA)
- Stronger, Steadier & Superior: Geometric Consistency in Depth VFM Forges Domain Generalized Semantic Segmentation [[ICCV2025]](https://arxiv.org/abs/2504.12753) [[Code]](https://github.com/SY-Ch/DepthForge)
- SemiDAViL: Semi-supervised Domain Adaptation with Vision-Language Guidance for Semantic Segmentation [[CVPR2025]](https://arxiv.org/abs/2504.06389) [[Code]](https://github.com/hritam-98/SemiDAViL)
- Cross-Domain Semantic Segmentation on Inconsistent Taxonomy using VLMs [[ECCV2024]](https://arxiv.org/abs/2408.02261) [[Code]](https://github.com/jkee58/CSI)
- CoPT: Unsupervised Domain Adaptive Segmentation using Domain-Agnostic Text Embeddings [[ECCV2024]](https://arxiv.org/abs/2507.07125) [[Code]](https://github.com/cfmata/CoPT)
- HALO: Hyperbolic Active Learning for Semantic Segmentation under Domain Shift [[ICML2024]](https://arxiv.org/abs/2306.11180) [[Code]](https://github.com/paolomandica/HALO)
- Open-Set Domain Adaptation for Semantic Segmentation [[CVPR2024]](https://arxiv.org/abs/2405.19899) [[Code]](https://github.com/KHU-AGI/BUS)
- Style Blind Domain Generalized Semantic Segmentation via Covariance Alignment and Semantic Consistence Contrastive Learning [[CVPR2024]](https://arxiv.org/abs/2403.06122) [[Code]](https://github.com/root0yang/BlindNet)
- Stable Neighbor Denoising for Source-free Domain Adaptive Segmentation [[CVPR2024]](https://arxiv.org/abs/2406.06813) [[Code]](https://github.com/DZhaoXd/SND)
- Stronger, Fewer, & Superior: Harnessing Vision Foundation Models for Domain Generalized Semantic Segmentation [[CVPR2024]](https://arxiv.org/abs/2312.04265) [[Code]](https://github.com/w1oves/Rein)
- Collaborating Foundation Models for Domain Generalized Semantic Segmentation [[CVPR2024]](https://arxiv.org/abs/2312.09788) [[Code]](https://github.com/yasserben/CLOUDS)
- A Simple Recipe for Language-guided Domain Generalized Segmentation [[CVPR2024]](https://arxiv.org/abs/2311.17922) [[Code]](https://github.com/astra-vision/FAMix)
- ATTA: Anomaly-aware Test-Time Adaptation for Out-of-Distribution Detection in Segmentation [[NeurIPS2023]](https://arxiv.org/abs/2309.05994) [[Code]](https://github.com/gaozhitong/ATTA)
- EDAPS: Enhanced Domain-Adaptive Panoptic Segmentation [[ICCV2023]](https://arxiv.org/abs/2304.14291) [[Code]](https://github.com/susaha/edaps)
- CMDA: Cross-Modality Domain Adaptation for Nighttime Semantic Segmentation [[ICCV2023]](https://arxiv.org/abs/2307.15942) [[Code]](https://github.com/XiaRho/CMDA)
- Texture Learning Domain Randomization for Domain Generalized Segmentation [[ICCV2023]](https://arxiv.org/abs/2303.11546) [[Code]](https://github.com/ssssshwan/TLDR)
- DiGA: Distil to Generalize and then Adapt for Domain Adaptive Semantic Segmentation [[CVPR2023]](https://arxiv.org/abs/2304.02222) [[Code]](https://github.com/fy-vision/DiGA)
- HGFormer: Hierarchical Grouping Transformer for Domain Generalized Semantic Segmentation [[CVPR2023]](https://arxiv.org/abs/2305.13031) [[Code]](https://github.com/dingjiansw101/HGFormer)
- MIC: Masked Image Consistency for Context-Enhanced Domain Adaptation [[CVPR2023]](https://arxiv.org/abs/2212.01322) [[Code]](https://github.com/lhoyer/MIC)
- Transferring to Real-World Layouts: A Depth-aware Framework for Scene Adaptation (DCF) [[ACM MM2024]](https://arxiv.org/abs/2311.12682) [[Code]](https://github.com/chen742/DCF)
- PiPa: Pixel- and Patch-wise Self-supervised Learning for Domain Adaptative Semantic Segmentation [[ACM MM2023]](https://arxiv.org/abs/2211.07609) [[Code]](https://github.com/chen742/PiPa)
- DAformer: Improving Network Architectures and Training Strategies for Domain-Adaptive Semantic Segmentation [[CVPR2022]](https://arxiv.org/abs/2111.14887) [[Code]](https://github.com/lhoyer/DAFormer)
- Class-balanced pixel-level self-labeling for domain adaptive semantic segmentation [[CVPR2022]](https://arxiv.org/abs/2203.09744) [[Code]](https://github.com/lslrh/CPSL)
- Undoing the damage of label shift for cross-domain semantic segmentation [[CVPR2022]](https://arxiv.org/abs/2204.05546) [[Code]](https://github.com/manmanjun/Undoing_UDA)
- Adas: A direct adaptation strategy for multi-target domain adaptive semantic segmentation [[CVPR2022]]
- HRDA: Context-Aware High-Resolution Domain-Adaptive Semantic Segmentation [[ECCV2022]](https://arxiv.org/abs/2204.13132) [[Code]](https://github.com/lhoyer/HRDA)
- DecoupleNet: Decoupled Network for Domain Adaptive Semantic Segmentation [[ECCV2022]](https://arxiv.org/abs/2207.09988) [[Code]](https://github.com/dvlab-research/DecoupleNet)
- Prototypical Contrast Adaptation for Domain Adaptive Semantic Segmentation [[ECCV2022]](https://arxiv.org/abs/2207.06654) [[Code]](https://github.com/jiangzhengkai/ProCA)
- OnDA: Online Domain Adaptation for Semantic Segmentation in Ever-Changing Conditions [[ECCV2022]](https://arxiv.org/abs/2207.10667) [[Code]](https://github.com/theo2021/OnDA)
- D2ADA: Dynamic Density-aware Active Domain Adaptation for Semantic Segmentation [[ECCV2022]](https://arxiv.org/abs/2202.06484) [[Code]](https://github.com/tsunghan-wu/D2ADA)
- TACS: Taxonomy Adaptive Cross-Domain Semantic Segmentation [[ECCV2022]](https://arxiv.org/abs/2109.04813) [[Code]](https://github.com/ETHRuiGong/TADA)
- Style-Hallucinated Dual Consistency Learning for Domain Generalized Semantic Segmentation [[ECCV2022]](https://arxiv.org/abs/2204.02548) [[Code]](https://github.com/HeliosZhao/SHADE)
- Semantic-Aware Domain Generalized Segmentation [[CVPR2022]](https://arxiv.org/abs/2204.00822) [[Code]](https://github.com/leolyj/SAN-SAW)
- WildNet: Learning Domain Generalized Semantic Segmentation from the Wild [[CVPR2022]](https://arxiv.org/abs/2204.01446) [[Code]](https://github.com/suhyeonlee/WildNet)
- Towards Fewer Annotations: Active Learning via Region Impurity and Prediction Uncertainty for Domain Adaptive Semantic Segmentation [[CVPR2022]](https://arxiv.org/abs/2111.12940) [[Code]](https://github.com/BIT-DA/RIPU)
- Generalize Then Adapt: Source-Free Domain Adaptive Semantic Segmentation [[ICCV2021]](https://openaccess.thecvf.com/content/ICCV2021/papers/Kundu_Generalize_Then_Adapt_Source-Free_Domain_Adaptive_Semantic_Segmentation_ICCV_2021_paper.pdf)
- Prototypical Pseudo Label Denoising and Target Structure Learning for Domain Adaptive Semantic Segmentation [[CVPR2021]](https://arxiv.org/abs/2101.10979)
- Improving Domain Generalization in Urban-Scene Segmentationvia Instance Selective Whitening [[CVPR2021]](https://arxiv.org/abs/2103.15597)
- Rethinking Ensemble-Distillation for Semantic Segmentation Based Unsupervised Domain Adaptation [[CVPRW 2021]](https://arxiv.org/abs/2104.14203)
- Instance Adaptive Self-Training for Unsupervised Domain Adaptation [[ECCV 2020]](https://arxiv.org/abs/2008.12197)
- Two-phase Pseudo Label Densification for Self-training based Domain Adaptation [[ECCV 2020]](https://arxiv.org/abs/2012.04828)
- Unsupervised Scene Adaptation with Memory Regularization in vivo [[IJCAI 2020]](https://arxiv.org/abs/1912.11164) [[code]](https://github.com/layumi/Seg-Uncertainty)
- Adversarial Style Mining for One-Shot Unsupervised Domain Adaptation [[NeurIPS 2020]](https://proceedings.neurips.cc/paper/2020/hash/ed265bc903a5a097f61d3ec064d96d2e-Abstract.html)[[Pytorch]](https://github.com/RoyalVane/ASM)
- Content-Consistent Matching for Domain Adaptive Semantic Segmentation [[ECCV 2020]](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123590426.pdf) [[Code]](https://github.com/Solacex/CCM) 
- Differential Treatment for Stuff and Things: A Simple Unsupervised Domain Adaptation Method for Semantic Segmentation [[CVPR 2020]](https://arxiv.org/pdf/2003.08040.pdf) [[Code]](https://github.com/SHI-Labs/Unsupervised-Domain-Adaptation-with-Differential-Treatment)
- Contextual-Relation Consistent Domain Adaptation for Semantic Segmentation[[ECCV 2020]](https://arxiv.org/pdf/2007.02424.pdf)
- An Adversarial Perturbation Oriented Domain Adaptation Approach for Semantic Segmentation [[AAAI2020]](https://arxiv.org/abs/1912.08954v1)
- Category Anchor-Guided Unsupervised Domain Adaptation for Semantic Segmentation [[NeurIPS2019]](https://arxiv.org/abs/1910.13049)) [[code]](https://github.com/RogerZhangzz/CAG_UDA)
- MLSL: Multi-Level Self-Supervised Learning for Domain Adaptation with Spatially Independent and Semantically Consistent Labeling [[WACV2020]](https://arxiv.org/abs/1909.13776)
- Guided Curriculum Model Adaptation and Uncertainty-Aware Evaluation for
Semantic Nighttime Image Segmentation [[ICCV2019]](http://openaccess.thecvf.com/content_ICCV_2019/papers/Sakaridis_Guided_Curriculum_Model_Adaptation_and_Uncertainty-Aware_Evaluation_for_Semantic_Nighttime_ICCV_2019_paper.pdf)
- Constructing Self-motivated Pyramid Curriculums for Cross-Domain Semantic
Segmentation: A Non-Adversarial Approach [[ICCV2019]](http://openaccess.thecvf.com/content_ICCV_2019/papers/Lian_Constructing_Self-Motivated_Pyramid_Curriculums_for_Cross-Domain_Semantic_Segmentation_A_Non-Adversarial_ICCV_2019_paper.pdf) [[Pytorch]](https://github.com/lianqing11/pycda)
- SSF-DAN: Separated Semantic Feature Based Domain Adaptation Network for Semantic Segmentation [[ICCV2019]](http://openaccess.thecvf.com/content_ICCV_2019/papers/Du_SSF-DAN_Separated_Semantic_Feature_Based_Domain_Adaptation_Network_for_Semantic_ICCV_2019_paper.pdf)
- Significance-aware Information Bottleneck for Domain Adaptive Semantic Segmentation [[ICCV2019]](http://openaccess.thecvf.com/content_ICCV_2019/papers/Luo_Significance-Aware_Information_Bottleneck_for_Domain_Adaptive_Semantic_Segmentation_ICCV_2019_paper.pdf)
- Domain Adaptation for Semantic Segmentation with Maximum Squares Loss [[ICCV2019]](http://openaccess.thecvf.com/content_ICCV_2019/papers/Chen_Domain_Adaptation_for_Semantic_Segmentation_With_Maximum_Squares_Loss_ICCV_2019_paper.pdf) [[Pytorch]](https://github.com/ZJULearning/MaxSquareLoss)
- Self-Ensembling with GAN-based Data Augmentation for Domain Adaptation in Semantic Segmentation [[ICCV2019]](http://openaccess.thecvf.com/content_ICCV_2019/papers/Choi_Self-Ensembling_With_GAN-Based_Data_Augmentation_for_Domain_Adaptation_in_Semantic_ICCV_2019_paper.pdf)
- DADA: Depth-aware Domain Adaptation in Semantic Segmentation [[ICCV2019]](http://openaccess.thecvf.com/content_ICCV_2019/papers/Vu_DADA_Depth-Aware_Domain_Adaptation_in_Semantic_Segmentation_ICCV_2019_paper.pdf) [[code]](https://github.com/valeoai/DADA)
- Domain Adaptation for Structured Output via Discriminative Patch Representations [[ICCV2019 Oral]](http://openaccess.thecvf.com/content_ICCV_2019/papers/Tsai_Domain_Adaptation_for_Structured_Output_via_Discriminative_Patch_Representations_ICCV_2019_paper.pdf) [[Project]](https://sites.google.com/site/yihsuantsai/research/iccv19-adapt-seg)
- Not All Areas Are Equal: Transfer Learning for Semantic Segmentation via Hierarchical Region Selection [[CVPR2019(Oral)(PDF Coming Soon)]](http://openaccess.thecvf.com/content_CVPR_2019/papers/Sun_Not_All_Areas_Are_Equal_Transfer_Learning_for_Semantic_Segmentation_CVPR_2019_paper.pdf)
- CrDoCo: Pixel-level Domain Transfer with Cross-Domain Consistency [[CVPR2019]](http://openaccess.thecvf.com/content_CVPR_2019/papers/Chen_CrDoCo_Pixel-Level_Domain_Transfer_With_Cross-Domain_Consistency_CVPR_2019_paper.pdf) [[Project]](https://yunchunchen.github.io/CrDoCo/)
- Bidirectional Learning for Domain Adaptation of Semantic Segmentation [[CVPR2019]](http://openaccess.thecvf.com/content_CVPR_2019/papers/Li_Bidirectional_Learning_for_Domain_Adaptation_of_Semantic_Segmentation_CVPR_2019_paper.pdf) [[Pytorch]](https://github.com/liyunsheng13/BDL)
- Learning Semantic Segmentation from Synthetic Data: A Geometrically Guided Input-Output Adaptation Approach [[CVPR2019]](http://openaccess.thecvf.com/content_CVPR_2019/papers/Chen_Learning_Semantic_Segmentation_From_Synthetic_Data_A_Geometrically_Guided_Input-Output_CVPR_2019_paper.pdf)
- All about Structure: Adapting Structural Information across Domains for Boosting Semantic Segmentation [[CVPR2019]](http://openaccess.thecvf.com/content_CVPR_2019/papers/Chang_All_About_Structure_Adapting_Structural_Information_Across_Domains_for_Boosting_CVPR_2019_paper.pdf) [[Pytorch]](https://github.com/a514514772/DISE-Domain-Invariant-Structure-Extraction)
- DLOW: Domain Flow for Adaptation and Generalization [[CVPR2019 Oral]](http://openaccess.thecvf.com/content_CVPR_2019/papers/Gong_DLOW_Domain_Flow_for_Adaptation_and_Generalization_CVPR_2019_paper.pdf)
- Taking A Closer Look at Domain Shift: Category-level Adversaries for Semantics Consistent Domain Adaptation [[CVPR2019 Oral]](http://openaccess.thecvf.com/content_CVPR_2019/papers/Luo_Taking_a_Closer_Look_at_Domain_Shift_Category-Level_Adversaries_for_CVPR_2019_paper.pdf) [[Pytorch]](https://github.com/RoyalVane/CLAN)
- ADVENT: Adversarial Entropy Minimization for Domain Adaptation in Semantic Segmentation [[CVPR2019 Oral]](http://openaccess.thecvf.com/content_CVPR_2019/papers/Vu_ADVENT_Adversarial_Entropy_Minimization_for_Domain_Adaptation_in_Semantic_Segmentation_CVPR_2019_paper.pdf) [[Pytorch]](https://github.com/valeoai/ADVENT)
- SPIGAN: Privileged Adversarial Learning from Simulation [[ICLR2019]](https://openreview.net/forum?id=rkxoNnC5FQ)
- Penalizing Top Performers: Conservative Loss for Semantic Segmentation Adaptation [[ECCV2018]](http://openaccess.thecvf.com/content_ECCV_2018/papers/Xinge_Zhu_Penalizing_Top_Performers_ECCV_2018_paper.pdf)
- Domain transfer through deep activation matching [[ECCV2018]](http://openaccess.thecvf.com/content_ECCV_2018/papers/Haoshuo_Huang_Domain_transfer_through_ECCV_2018_paper.pdf)
- Unsupervised Domain Adaptation for Semantic Segmentation via Class-Balanced Self-Training [[ECCV2018]](http://openaccess.thecvf.com/content_ECCV_2018/papers/Yang_Zou_Unsupervised_Domain_Adaptation_ECCV_2018_paper.pdf)
- DCAN: Dual channel-wise alignment networks for unsupervised scene adaptation [[ECCV2018]](https://eccv2018.org/openaccess/content_ECCV_2018/papers/Zuxuan_Wu_DCAN_Dual_Channel-wise_ECCV_2018_paper.pdf) 
- Fully convolutional adaptation networks for semantic
segmentation [[CVPR2018]](http://openaccess.thecvf.com/content_cvpr_2018/papers/Zhang_Fully_Convolutional_Adaptation_CVPR_2018_paper.pdf)
- Learning to Adapt Structured Output Space for Semantic Segmentation [[CVPR2018]](http://openaccess.thecvf.com/content_cvpr_2018/papers/Tsai_Learning_to_Adapt_CVPR_2018_paper.pdf) [[Pytorch]](https://github.com/wasidennis/AdaptSegNet)
- Conditional Generative Adversarial Network for Structured Domain Adaptation [[CVPR2018]](http://openaccess.thecvf.com/content_cvpr_2018/papers/Hong_Conditional_Generative_Adversarial_CVPR_2018_paper.pdf)
- Learning From Synthetic Data: Addressing Domain Shift for Semantic Segmentation [[CVPR2018]](http://openaccess.thecvf.com/content_cvpr_2018/papers/Sankaranarayanan_Learning_From_Synthetic_CVPR_2018_paper.pdf)
- Curriculum Domain Adaptation for Semantic Segmentation of Urban Scenes [[ICCV2017]](http://openaccess.thecvf.com/content_ICCV_2017/papers/Zhang_Curriculum_Domain_Adaptation_ICCV_2017_paper.pdf) [[Journal Version]](https://arxiv.org/abs/1812.09953v3)
- No more discrimina- tion: Cross city adaptation of road scene segmenters [[ICCV2017]](http://openaccess.thecvf.com/content_ICCV_2017/supplemental/Chen_No_More_Discrimination_ICCV_2017_supplemental.pdf)

### Reference 
- https://github.com/zhaoxin94/awesome-domain-adaptation#semantic-segmentation
