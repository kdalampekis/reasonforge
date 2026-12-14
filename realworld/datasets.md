# Provenance and partition audit

Prior work at 48e844e includes the architecture roadmap, historical progress ledger, decisions 024/028/030/032 and learning through direct. The earlier Y6/Z1 vision pipeline used scripts/stage_rgb.py, prepare_rgb.py, vision_train.py and blind_panel.py with development-only RGB and patch experiments. All RGB training IDs and Fashion training rows count as previously exposed, even if an experiment sampled only a subset. All previous results and earlier holdouts remain in place. This is a repository audit, not a forensic guarantee about access outside the repository.

The downloads directory held compressed official test members. Historical allowlists staged Pet trainval only, Waterbirds metadata including the split column plus split 0 images, and CIFAR's five training batches only. Archival hashing and metadata enumeration are distinct from test prediction access. Fashion IDX loaders used train only. The local audit found no historical test-image fitting or test scoring in these pipelines. The ImageNet reference model's original training corpus cannot be checked for web duplicates.

| Task | Historical pool | LR-18 train pool | Validation | Official final | Origin |
|---|---:|---:|---:|---:|---|
| Pet species | 3,680 | 3,312 | 368 | 3,669 | Oxford-IIIT Pet images and trimaps |
| Waterbirds | 4,795 | 4,316 | 479 | 5,794 | WILDS Waterbirds v1.0, split 2 final |
| CIFAR-10 | 50,000 | 12,000 | 5,000 | 10,000 | Toronto binary archive |
| Fashion | 60,000 | 12,000 | 6,000 | 10,000 | Zalando IDX |
| Fashion 0/1 | 12,000 | 10,800 | 1,200 | 2,000 | Subset of the preceding task |

Validation is the first tenth in hashed source order within exposed training. It is development data. The 384 acquisition candidates are held out of residual head training. Training and evaluation stay within task. Fashion endpoints are dependent. Waterbirds split 1 was unused. Group labels were retained separately for evaluation and two named privileged methods. No annotation columns enter the unprivileged loaders for scoring or fitting.

Source index maps in artifacts/lr18/{task}-{dev,test}/ids.json contain original name, decoded RGB hash, target, group, donor and collision flag. The ix arrays map to these lists. Pet missing, misaligned or degenerate annotations excluded 14 development and 18 test images from eligibility for transformation. They remain in natural evaluation. No test image matched a training source ID or exact decoded RGB digest or repeated one within test. No final Waterbirds background donor matched development donors. This cannot exclude near duplicates, visually similar scenes or the same animal photographed twice. No generated composite crossed splits.

Respect Oxford attribution and original image rights, Waterbirds CUB and Places terms, CIFAR and Fashion source terms and model terms. Keep raw images, visual examples, derived records and weights local. Archive origins and prior hashes are in scripts/stage_rgb.py and scripts/fetch_idx.py. No license expansion is implied.
