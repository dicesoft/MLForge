# ML Glossary

Quick reference for machine learning terms used throughout ForgeML.

---

## Training Methods

**SFT (Supervised Fine-Tuning)**
:   Training a pre-trained model on labeled input-output pairs to adapt it for a specific task.

**LoRA (Low-Rank Adaptation)**
:   A parameter-efficient fine-tuning method that adds small trainable matrices to frozen model weights, dramatically reducing memory usage.

**QLoRA (Quantized LoRA)**
:   Combines 4-bit quantization of the base model with LoRA adapters, enabling fine-tuning of large models on consumer GPUs.

**DPO (Direct Preference Optimization)**
:   An alignment method that trains models directly on preference pairs (chosen vs rejected responses) without a separate reward model.

**PPO (Proximal Policy Optimization)**
:   A reinforcement learning algorithm used in RLHF to optimize model outputs against a reward signal while staying close to the reference policy.

**KTO (Kahneman-Tversky Optimization)**
:   An alignment method that learns from binary feedback (good/bad) rather than requiring paired preferences, based on prospect theory.

**ORPO (Odds Ratio Preference Optimization)**
:   A single-stage alignment method that combines SFT and preference alignment into one training step, eliminating the need for a reference model.

**RLHF (Reinforcement Learning from Human Feedback)**
:   A training paradigm where a model is fine-tuned using human preference data, typically involving reward model training followed by PPO optimization.

**Transfer Learning**
:   Using a model pre-trained on a large dataset as a starting point for training on a smaller, task-specific dataset.

**Fine-Tuning**
:   Continuing the training of a pre-trained model on new data to specialize it for a particular task or domain.

---

## Model Formats

**GGUF (GPT-Generated Unified Format)**
:   A binary format for storing quantized language models, designed for efficient CPU and GPU inference with llama.cpp.

**ONNX (Open Neural Network Exchange)**
:   An open format for representing machine learning models, enabling interoperability between different frameworks and runtimes.

**CoreML**
:   Apple's framework and model format for on-device machine learning on iOS, macOS, watchOS, and tvOS.

**TFLite (TensorFlow Lite)**
:   Google's lightweight format for deploying models on mobile and edge devices with minimal latency and binary size.

---

## Quantization

**Quantization**
:   Reducing the numerical precision of model weights (e.g., from 16-bit to 4-bit) to decrease model size and speed up inference with minimal quality loss.

**4-bit Quantization**
:   Representing each model weight with only 4 bits, reducing memory usage by roughly 4x compared to 16-bit. Used in QLoRA and GGUF formats like `q4_k_m`.

---

## Training Hyperparameters

**Epoch**
:   One complete pass through the entire training dataset. Multiple epochs allow the model to learn patterns more thoroughly.

**Batch Size**
:   The number of training examples processed together in one forward/backward pass. Larger batches use more memory but can improve training stability.

**Learning Rate**
:   Controls how much model weights are updated at each training step. Too high causes instability; too low causes slow convergence.

**Gradient Accumulation**
:   Simulating a larger batch size by accumulating gradients over multiple smaller batches before updating weights. Useful when GPU memory is limited.

---

## Data Formats

**ChatML**
:   A structured chat format using `<|im_start|>` and `<|im_end|>` tokens to delimit system, user, and assistant messages.

**Alpaca Format**
:   A simple instruction-following format with `instruction`, `input`, and `output` fields, originating from the Stanford Alpaca project.

**ShareGPT**
:   A multi-turn conversation format with alternating `human` and `gpt` messages, commonly used for chat model training datasets.

---

## Tasks

**NER (Named Entity Recognition)**
:   Identifying and classifying named entities (people, organizations, locations, etc.) in text.

**ASR (Automatic Speech Recognition)**
:   Converting spoken audio into written text, also known as speech-to-text.

**VLM (Vision-Language Model)**
:   A model that processes both images and text, enabling tasks like image captioning, visual question answering, and image-guided dialogue.
