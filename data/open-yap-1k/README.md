# Open Yap 1k

Obtain your copy of Open Yap 1k from [https://theagenticdatacompany.com/open-yap-1k](https://theagenticdatacompany.com/open-yap-1k)
and extract the `conversations` directory here.

A preview and some usage information exists on HuggingFace at 
[https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k](https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k)

Intended structure:

```
open-yap-1k/
├── conversations/
│   ├── conv_0a1fcf931fa3/
│   ├── conv_0a2fe6721b85/
│   └── ...
├── processed/
│   ├── conv_0a1fcf931fa3/
│   ├── conv_0a2fe6721b85/
│   └── ...
└── README.md
```

Keep `conversations/` unchanged. The [preparation guide](../../docs/experiments.md#prepare-open-yap-conversations)
explains how to audit the full delivery and create the `processed/` mirror.
Both trees contain private data and stay out of Git.
