SyncVerse/
├── configs/
│   ├── ablation/
│   │   ├── no_hybrid_encoder.yaml
│   │   └── no_tpn.yaml
│   └── base_config.yaml
├── data/
│   └── wav2lip_preprocessed/
│       ├── train/
│       │   ├── video1.mp4
│       │   └── video1.wav
│       └── val/
│           ├── video2.mp4
│           └── video2.wav
├── docs/
│   ├── ablation_plan.md
│   ├── DATASET_PREP.md
│   └── metrics.md
├── assets/
│   └── architecture.jpg
├── syncverse/
│   ├── init.py
│   ├── attention/
│   │   ├── init.py
│   │   ├── config.py
│   │   ├── cross_modal_attention.py
│   │   └── test_cross_modal_attention.py
│   ├── data/
│   │   ├── init.py
│   │   ├── config.py
│   │   ├── dataset.py
│   │   ├── preprocessing.py
│   │   └── test_dataset.py
│   ├── encoders/
│   │   ├── init.py
│   │   ├── config.py
│   │   ├── encoder.py
│   │   ├── test_encoder.py
│   │   ├── visual_encoder.py
│   │   └── test_visual_encoder.py
│   ├── evaluation/
│   │   ├── init.py
│   │   ├── metrics.py
│   │   └── run_eval.py
│   ├── heads/
│   │   ├── init.py
│   │   ├── config.py
│   │   ├── output_heads.py
│   │   └── test_output_heads.py
│   ├── lipsync/
│   │   └── lip_sync_generator.py
│   ├── temporal/
│   │   ├── init.py
│   │   ├── config.py
│   │   ├── temporal_modeling.py
│   │   └── test_temporal_modeling.py
│   ├── training/
│   │   ├── init.py
│   │   ├── config.py
│   │   ├── train.py
│   │   └── utils.py
│   ├── utils/
│   │   ├── init.py
│   │   └── video_utils.py
│   ├── vocoder/
│   │   └── hifigan_vocoder.py
│   ├── config.py (Master Config)
│   ├── flexisyncnet.py
│   └── test_flexisyncnet.py
├── scripts/
│   └── demo.py
├── .gitignore
├── environment.yml
├── README.md
├── requirements.txt
└── setup.sh