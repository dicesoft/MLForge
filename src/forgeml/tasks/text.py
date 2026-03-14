"""Text task type registrations."""

from forgeml.tasks.registry import register_task
from forgeml.tasks.types import Modality, TaskInfo, TaskType

# text/chat — ChatML format, default backend: unsloth
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="chat"),
        description="Chat fine-tuning with multi-turn conversation data (ChatML format).",
        default_backend="unsloth",
        supported_formats=("chatml", "sharegpt"),
    )
)

# text/instruction — Alpaca format, default backend: unsloth
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="instruction"),
        description="Instruction tuning with instruction/input/output data (Alpaca format).",
        default_backend="unsloth",
        supported_formats=("alpaca",),
    )
)

# text/completion — plain text, default backend: trl
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="completion"),
        description="Text completion fine-tuning with plain text data.",
        default_backend="trl",
        supported_formats=("text",),
    )
)

# text/dpo — DPO pairs, default backend: trl
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="dpo"),
        description="Direct Preference Optimization with chosen/rejected pairs.",
        default_backend="trl",
        supported_formats=("dpo",),
    )
)

# text/code — Code Alpaca format, default backend: trl (reuses SFT)
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="code"),
        description="Code fine-tuning with instruction/output data (Code Alpaca format).",
        default_backend="trl",
        supported_formats=("code_alpaca",),
    )
)

# text/rlhf — PPO with reward model, default backend: trl-ppo
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="rlhf"),
        description="RLHF training with PPO and a reward model.",
        default_backend="trl-ppo",
        supported_formats=("dpo_pairs",),
    )
)

# text/kto — KTO with binary preference data, default backend: trl-kto
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="kto"),
        description="Kahneman-Tversky Optimization with binary preference labels.",
        default_backend="trl-kto",
        supported_formats=("kto",),
    )
)

# text/orpo — ORPO with odds ratio loss, default backend: trl-orpo
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="orpo"),
        description="Odds Ratio Preference Optimization with chosen/rejected pairs.",
        default_backend="trl-orpo",
        supported_formats=("dpo_pairs",),
    )
)

# text/embedding — Embedding training, default backend: sentence-transformers
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="embedding"),
        description="Sentence embedding training with triplet or scored pair data.",
        default_backend="sentence-transformers",
        supported_formats=("triplet", "scored_pair"),
    )
)

# text/retrieval — Retrieval model training, default backend: sentence-transformers
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="retrieval"),
        description="Retrieval model training with triplet data for search/RAG.",
        default_backend="sentence-transformers",
        supported_formats=("triplet",),
    )
)

# text/ner — Named Entity Recognition, default backend: trl
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="ner"),
        description="Named Entity Recognition with token-level BIO/CONLL labels.",
        default_backend="trl",
        supported_formats=("conll",),
    )
)

# text/summarization — Text summarization, default backend: trl
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="summarization"),
        description="Text summarization with article/summary pairs.",
        default_backend="trl",
        supported_formats=("article_summary",),
    )
)

# text/translation — Machine translation, default backend: trl
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="translation"),
        description="Machine translation with parallel corpus data.",
        default_backend="trl",
        supported_formats=("parallel_corpus",),
    )
)

# text/qa — Extractive question answering, default backend: trl
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="qa"),
        description="Extractive question answering with SQuAD-format data.",
        default_backend="trl",
        supported_formats=("squad",),
    )
)
