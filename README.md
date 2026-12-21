# MediGuide – AI Medical Chatbot

An AI-powered medical question-answering chatbot built by fine-tuning **Qwen2.5-1.5B-Instruct** using parameter-efficient fine-tuning techniques.

The project compares **Prompt Tuning, LoRA, and QLoRA** to study their impact on answer quality, model performance, inference latency, and storage requirements.

## Project Objectives

- Build a medical question-answering model using the MedQuAD dataset.
- Apply and compare three parameter-efficient fine-tuning techniques.
- Evaluate generated answers using ROUGE metrics, test loss, and perplexity.
- Compare inference latency and adapter storage size.

## Tech Stack

- **Language:** Python
- **Base Model:** Qwen2.5-1.5B-Instruct
- **Dataset:** MedQuAD
- **Libraries:** PyTorch, Hugging Face Transformers, PEFT, Datasets, Evaluate
- **Platform:** Kaggle Notebooks

## Fine-Tuning Approaches

### 1. Prompt Tuning
Uses trainable virtual prompt tokens while keeping the base model frozen.

### 2. LoRA (Low-Rank Adaptation)
Fine-tunes small low-rank adapter matrices instead of updating all base model parameters.

### 3. QLoRA (Quantized LoRA)
Uses 4-bit NF4 quantization with LoRA adapters to reduce base-model memory requirements during training.

## Dataset and Preprocessing

- Used the MedQuAD medical question-answering dataset.
- Extracted and cleaned question-answer pairs from XML files.
- Removed duplicate and unusable entries.
- Applied an 80:10:10 train-validation-test split.
- Tokenized the data for model training.
- Evaluated all three methods on the same 500 test samples.

## Evaluation Results

The following results were obtained using 500 test samples for each method.

| Metric | Prompt Tuning | LoRA | QLoRA |
|---|---:|---:|---:|
| ROUGE-1 | 0.2580 | **0.5088** | 0.5022 |
| ROUGE-2 | 0.0693 | **0.3555** | 0.3490 |
| ROUGE-L | 0.1514 | **0.4172** | 0.4111 |
| Test Loss | 1.2214 | **0.7318** | 0.7442 |
| Perplexity | 3.3920 | **2.0789** | 2.1048 |
| Avg. Latency (sec) | **11.8883** | 26.9452 | 35.3969 |
| Adapter Size (MB) | **0.1173** | 35.27 | 35.27 |

### Key Findings

- **LoRA** achieved the best ROUGE scores and lowest test loss and perplexity.
- **QLoRA** achieved results close to LoRA while using 4-bit quantization during training.
- **Prompt Tuning** had the smallest adapter size and lowest average inference latency, but lower answer-quality scores.
- LoRA provided the best overall evaluation performance in these experiments.

## Project Structure

```text
MediGuide/
│
├── config.py
├── utils.py
├── dataset.py
├── train_prompt_tuning.py
├── train_lora.py
├── train_qlora.py
├── evaluate.py
├── chatbot.py
├── report_generator.py
├── main.py
│
├── README.md
└── notebooks/
    ├── Prompt_Tuning/
    ├── LoRA/
    ├── QLoRA/
    └── Medical_Chatbot_Final_Comparison/
```

*Adjust the structure above to match the actual files and folders in your repository.*

## Limitations

- The model is intended for medical information and educational purposes, not medical diagnosis.
- Generated answers may contain inaccurate or incomplete information.
- The evaluation uses automated text-overlap metrics, which do not fully measure medical correctness or safety.
- The dataset and preprocessing do not establish clinical validation or HIPAA compliance.
- The model should not replace consultation with qualified healthcare professionals.

## Future Improvements

- Improve medical answer accuracy and safety.
- Add a user-friendly chatbot interface.
- Evaluate responses using medical-domain and human evaluation.
- Explore larger datasets and additional fine-tuning approaches.
- Deploy the chatbot for demonstration purposes.

## Disclaimer

MediGuide is an educational AI/ML project. It is not intended to diagnose, treat, or provide professional medical advice. Always consult a qualified healthcare professional for medical concerns.
